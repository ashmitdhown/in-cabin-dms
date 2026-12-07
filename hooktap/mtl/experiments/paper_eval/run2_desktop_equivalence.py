"""
RUN 2 / step 1 (desktop) - is the gaze output of the combined model identical to the standalone gaze model on REAL frames?

Compares the raw gaze tensor (1x6x8400 per frame) and the post-NMS detections for:
  [1] PyTorch  : combined (hooks, unfused)  vs  standalone gaze (unfused)      -> expected exactly 0
  [2] PyTorch  : combined (fused)           vs  standalone gaze (fused)        -> expected exactly 0
  [3] ONNX RT  : hooktap_v2.onnx            vs  standalone-gaze ONNX           -> the number for the paper table
  [4] ONNX RT combined vs PyTorch combined (fused)                             -> export fidelity (gaze + logit)
It also saves the raw ORT gaze outputs so the Jetson TensorRT dumps can be compared against them.

    python run2_desktop_equivalence.py --inputs eval_out\\run2\\eval_inputs_u8.npy --gaze-weights <beh_best.pt> ^
        --branch runs\\hooktap_v2_b\\hooktap_branch_best.pt --onnx hooktap_v2.onnx --out-dir eval_out\\run2

It exports the standalone gaze model to ONNX itself (Ultralytics export, opset 17, static 1x3x640x640) and writes
gaze_only.onnx - build the gaze-only TensorRT engine from THAT file on the Jetson (see README).
"""
import argparse
import copy
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from ultralytics import YOLO

from combined_model import UnifiedInCabinNet
from eval_common import compare_gaze, get_device, grey_u8_to_tensor

ap = argparse.ArgumentParser()
ap.add_argument("--inputs", required=True)
ap.add_argument("--gaze-weights", required=True)
ap.add_argument("--branch", required=True)
ap.add_argument("--onnx", required=True, help="hooktap_v2.onnx (combined)")
ap.add_argument("--gaze-onnx", default="", help="existing standalone gaze ONNX (default: export a new one)")
ap.add_argument("--out-dir", default="eval_out/run2")
ap.add_argument("--device", default="")
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
dev = get_device(a.device)
X = np.load(a.inputs)                       # (N,640,640) uint8
N = len(X)
print(f"{N} frames on {dev}")


@torch.no_grad()
def run_torch(fn, bs=16):
    raws, logits = [], []
    for i in range(0, N, bs):
        r, l = fn(grey_u8_to_tensor(X[i:i + bs]).to(dev))
        raws.append(r.float().cpu().numpy()); logits.append(None if l is None else l.float().cpu().numpy())
    return np.concatenate(raws), (None if logits[0] is None else np.concatenate(logits).ravel())


# ---- PyTorch standalone gaze (unfused / fused) and combined (unfused / fused)
sa = YOLO(a.gaze_weights).model.to(dev).float().eval()
def sa_fn(m):
    return lambda x: ((lambda o: (o[0] if isinstance(o, (list, tuple)) else o))(m(x)), None)
raw_sa, _ = run_torch(sa_fn(sa))
sa_f = copy.deepcopy(sa).fuse(verbose=False).eval()
raw_sa_f, _ = run_torch(sa_fn(sa_f))

comb = UnifiedInCabinNet.load(a.gaze_weights, a.branch, map_location=dev).to(dev).eval()
raw_c, logit_c = run_torch(lambda x: comb(x)[:2])
comb.fuse_gaze()
raw_c_f, logit_c_f = run_torch(lambda x: comb(x)[:2])

res = {}
res["[1] torch unfused: combined vs standalone"] = compare_gaze(raw_c, raw_sa)
res["[2] torch fused:   combined vs standalone"] = compare_gaze(raw_c_f, raw_sa_f)

# ---- ONNX Runtime
gonnx = a.gaze_onnx
if not gonnx:
    p = YOLO(a.gaze_weights).export(format="onnx", imgsz=640, opset=17, simplify=False, dynamic=False, batch=1)
    gonnx = str(out / "gaze_only.onnx"); shutil.copy(p, gonnx)
    print("exported standalone gaze ONNX ->", gonnx)

def ort_run(path, with_logit):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    in_name = s.get_inputs()[0].name
    outs = [o.name for o in s.get_outputs()]
    R, L = [], []
    for i in range(N):
        x = grey_u8_to_tensor(X[i:i + 1]).numpy()
        o = s.run(outs, {in_name: x})
        R.append(o[0]); L.append(o[1].ravel()[0] if with_logit else 0.0)
    return np.concatenate(R), np.array(L)

raw_oc, logit_oc = ort_run(a.onnx, True)
raw_os, _ = ort_run(gonnx, False)
np.save(out / "gaze_ort_combined.npy", raw_oc); np.save(out / "gaze_ort_standalone.npy", raw_os)
np.save(out / "logit_ort_combined.npy", logit_oc)
res["[3] ORT: combined ONNX vs standalone-gaze ONNX"] = compare_gaze(raw_oc, raw_os)
r4 = compare_gaze(raw_oc, raw_c_f)
r4["max_abs_logit"] = float(np.abs(logit_oc - logit_c_f).max())
res["[4] ORT combined vs PyTorch combined (fused)"] = r4

for k, v in res.items():
    print(f"\n{k}")
    for kk, vv in v.items():
        print(f"    {kk:30s} {vv}")
(out / "equivalence_desktop.json").write_text(json.dumps(res, indent=2))
print("\nsaved", out / "equivalence_desktop.json")

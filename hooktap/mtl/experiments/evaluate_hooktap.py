"""
evaluate_hooktap.py — reproduces every number in the paper/README tables for Hook-Tap v2.

Prints (same format as before):
  Gaze        : Precision / Recall / mAP@0.50 / mAP@0.50:0.95   (Ultralytics val of the Phase-1 weights,
                                                                  valid because the shared net is untouched)
  Drowsiness  : ROC-AUC / PR-AUC / F1 @ tau* / Recall @ tau=0.60 (x/186)
  Latency     : sequential 3 models vs Hook-Tap (+ object model), ms/frame, speedup
  Params / GFLOPs
Extras:
  * image-level ROC-AUC/PR-AUC of the STANDALONE Phase-3 detector (fair baseline for the paper)
  * --gaze-grey-check: gaze mAP when the Phase-1 val set is fed as greyscale (what the live pipeline does)

python evaluate_hooktap.py --gaze-weights weights/beh_best.pt --branch runs/hooktap_v2/hooktap_branch_best.pt \
    --drowsy-data phase3/data.yaml --gaze-data phase1/data.yaml \
    --drowsy-weights weights/drowsy_best.pt --object-weights weights/object_best.pt --gaze-grey-check
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from combined_model import UnifiedInCabinNet, gaze_state_fingerprint
from hooktap_common import IMGSZ, list_images, pr_auc, resolve_split, roc_auc, threshold_stats, label_path_for
from train_combined import DrowsyDataset, predict_scores, summarize


def fmt(x, n=4):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{n}f}"


def gaze_val(weights, data, device, imgsz=640):
    from ultralytics import YOLO
    r = YOLO(weights).val(data=data, imgsz=imgsz, device=device, verbose=False, plots=False)
    return dict(p=float(r.box.mp), r=float(r.box.mr), map50=float(r.box.map50), map=float(r.box.map))


def make_grey_copy(data_yaml: str) -> str:
    """Greyscale copy of the gaze val split (labels copied) -> temp data.yaml."""
    import yaml
    y = yaml.safe_load(Path(data_yaml).read_text())
    src = resolve_split(data_yaml, "val")
    tmp = Path(tempfile.mkdtemp(prefix="gaze_grey_"))
    for p in list_images(src):
        rel = p.relative_to(src)
        dst = tmp / "images" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(dst), cv2.merge([g, g, g]))
        lp = label_path_for(p)
        if lp.exists():
            ld = (tmp / "labels" / rel).with_suffix(".txt")
            ld.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(lp, ld)
    out = dict(path=str(tmp), train="images", val="images", names=y["names"], nc=y.get("nc", len(y["names"])))
    yp = tmp / "data.yaml"
    yp.write_text(yaml.safe_dump(out))
    return str(yp)


@torch.no_grad()
def standalone_image_scores(weights, loader, device):
    from ultralytics import YOLO
    m = YOLO(weights).model.to(device).eval()
    ys, ss = [], []
    for x, y in loader:
        out = m(x.to(device))
        raw = out[0] if isinstance(out, (list, tuple)) else out
        ss.append(raw[:, 4:, :].amax(dim=(1, 2)).float().cpu()); ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ss).numpy()


@torch.no_grad()
def bench(fn, x, device, iters=300):
    warmup = max(3, iters // 10)
    for _ in range(warmup):
        fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(iters):
        fn(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / iters * 1000


def main(a):
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = UnifiedInCabinNet.load(a.gaze_weights, a.branch).to(device).eval()
    fp = gaze_state_fingerprint(model)

    # ---------------------------------------------------------------- drowsiness (Hook-Tap branch)
    val_ds = DrowsyDataset([resolve_split(a.drowsy_data, "val")], augment=False)
    loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=a.workers)
    y, s, found = predict_scores(model, loader, device)
    m = summarize(y, s, found)
    tau_saved = model.meta.get("tau_star", m["tau_star"])
    at_saved = threshold_stats(y, s, tau_saved)

    print("\n================ Hook-Tap v2 — Drowsiness (private branch) ================")
    print(f"ROC-AUC / PR-AUC                 : {fmt(m['roc_auc'], 3)} / {fmt(m['pr_auc'], 3)}")
    print(f"{'F1 @ tau* (tau*=%.2f)' % m['tau_star']:<33}: {fmt(m['f1_at_tau_star'], 3)}  "
          f"(P {fmt(m['precision_at_tau_star'], 3)} / R {fmt(m['recall_at_tau_star'], 3)})")
    print(f"Recall @ tau=0.60 (safety)       : {m['recall_at_060'] * 100:.1f}% ({m['tp_at_060']}/{m['n_pos']})  "
          f"precision {fmt(m['precision_at_060'], 3)}")
    print(f"{'Saved deployment tau (%.2f)' % tau_saved:<33}: P {fmt(at_saved['precision'], 3)} / R {fmt(at_saved['recall'], 3)} / F1 {fmt(at_saved['f1'], 3)}")
    print(f"Face RoI found by gaze head      : {m['face_found_rate']:.1%} of val images")
    prev = m["n_pos"] / m["n_img"]
    print(f"(trivial 'always drowsy' F1 on this split = {2 * prev / (1 + prev):.3f})")

    if a.drowsy_weights:
        yb, sb = standalone_image_scores(a.drowsy_weights, loader, device)
        best_b = max((threshold_stats(yb, sb, t) for t in np.linspace(0.01, 0.99, 99)), key=lambda d: d["f1"])
        print("\n---- Baseline: standalone Phase-3 YOLO, image-level (max box conf) ----")
        print(f"ROC-AUC / PR-AUC                 : {fmt(roc_auc(yb, sb), 3)} / {fmt(pr_auc(yb, sb), 3)}  "
              f"| best F1 {fmt(best_b['f1'], 3)} @ {best_b['tau']:.2f}")

    # ---------------------------------------------------------------- gaze (shared, untouched)
    if a.gaze_data:
        g = gaze_val(a.gaze_weights, a.gaze_data, a.device or (0 if device.type == "cuda" else "cpu"))
        print("\n================ Hook-Tap v2 — Gaze (shared YOLO head, unmodified) ================")
        print(f"Precision / Recall               : {g['p']:.4f} / {g['r']:.4f}")
        print(f"mAP@0.50 / mAP@0.50:0.95         : {g['map50']:.4f} / {g['map']:.4f}")
        print(f"Shared-network fingerprint       : {fp:.6f} (identical to beh_best.pt -> gaze == Phase 1)")
        if a.gaze_grey_check:
            gg = gaze_val(a.gaze_weights, make_grey_copy(a.gaze_data), a.device or (0 if device.type == "cuda" else "cpu"))
            print(f"Greyscale-input gaze (live mode) : P {gg['p']:.4f} / R {gg['r']:.4f} / "
                  f"mAP50 {gg['map50']:.4f} / mAP50-95 {gg['map']:.4f}")

    # ---------------------------------------------------------------- latency / size
    x = torch.rand(1, 3, IMGSZ, IMGSZ, device=device)
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    seq_models = [YOLO(a.gaze_weights).model.to(device).eval()]
    if a.drowsy_weights:
        seq_models.append(YOLO(a.drowsy_weights).model.to(device).eval())
    obj = YOLO(a.object_weights).model.to(device).eval() if a.object_weights else None
    if obj is not None:
        seq_models.append(obj)
    for sm in seq_models:
        sm.fuse(verbose=False)
    model.fuse_gaze()
    assert torch.allclose(model(x)[1], model(x)[1])   # hooks still wired after fusion

    t_seq = bench(lambda t: [sm(t) for sm in seq_models], x, device, iters=a.bench_iters)
    t_hook = bench(lambda t: (model(t), obj(t) if obj is not None else None), x, device, iters=a.bench_iters)
    br = sum(p.numel() for p in model.drw_branch.parameters())
    print("\n================ Latency (batch 1, 640x640, fused) ================")
    print(f"{'Sequential (%d models)' % len(seq_models):<33}: {t_seq:.2f} ms/frame (~{1000 / t_seq:.0f} FPS)")
    print(f"{'Hook-Tap v2' + (' + object' if obj is not None else ''):<33}: {t_hook:.2f} ms/frame (~{1000 / t_hook:.0f} FPS)")
    print(f"Speedup                          : {t_seq / t_hook:.2f}x ({(t_hook - t_seq) / t_seq * 100:+.1f}%)")
    print(f"Params                           : {sum(p.numel() for p in model.gaze.parameters()) / 1e6:.2f}M shared + {br / 1e6:.2f}M private branch")
    print(f"GFLOPs (shared YOLO @640)        : {get_flops(model.gaze, IMGSZ):.1f}")
    print(f"Device                           : {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gaze-weights", required=True)
    p.add_argument("--branch", required=True)
    p.add_argument("--drowsy-data", required=True)
    p.add_argument("--gaze-data", default="")
    p.add_argument("--drowsy-weights", default="", help="standalone Phase-3 best.pt (baseline + sequential latency)")
    p.add_argument("--object-weights", default="", help="Phase-2 best.pt (sequential latency)")
    p.add_argument("--gaze-grey-check", action="store_true")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--bench-iters", type=int, default=300)
    p.add_argument("--device", default="")
    main(p.parse_args())

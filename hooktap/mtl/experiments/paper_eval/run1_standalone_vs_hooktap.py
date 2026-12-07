"""
RUN 1 - standalone YOLOv11s drowsiness detector vs Hook-Tap head on the SAME 480 validation frames.

Fills: the missing standalone row of the accuracy table, and lets you delete the "no comparative accuracy" limitation.
Score definition for the standalone model = highest Drowsy-True confidence in the frame (same as the Teacher).
It is evaluated twice: greyscale input (what Hook-Tap sees) and colour input (how it was probably trained/deployed).

    python run1_standalone_vs_hooktap.py --data <drowsy data.yaml> --gaze-weights <beh_best.pt> ^
        --branch runs\\hooktap_v2_b\\hooktap_branch_best.pt --standalone <drowsy_best.pt> --out-dir eval_out\\run1

Optional: --cls N   restrict to class index N (print shows model.names; default = max over all classes, which is
                    right if the model has only Drowsy-True)
          --amp     use fp16 autocast for the head (the training-time validation used AMP on CUDA)
"""
import argparse
import json
from pathlib import Path

import numpy as np

from combined_model import UnifiedInCabinNet
from eval_common import (bootstrap, get_device, head_scores, labelled_folder, load_letterboxed,
                         standalone_scores, summarize_scores, write_csv)
from hooktap_common import resolve_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--gaze-weights", required=True)
ap.add_argument("--branch", required=True)
ap.add_argument("--standalone", required=True, help="standalone YOLOv11s drowsiness best.pt")
ap.add_argument("--out-dir", default="eval_out/run1")
ap.add_argument("--cls", type=int, default=-1)
ap.add_argument("--amp", action="store_true")
ap.add_argument("--device", default="")
ap.add_argument("--boot", type=int, default=1000)
a = ap.parse_args()

out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
dev = get_device(a.device)

paths, y = labelled_folder(resolve_split(a.data, "val"))
print(f"[data] {len(paths)} val frames | Drowsy-True {int(y.sum())} | null {int(len(y) - y.sum())}  (paper: 480 = 186/294)")

grey = np.stack([load_letterboxed(p, grey=True) for p in paths])          # N,640,640,3 (grey3)
colour = np.stack([load_letterboxed(p, grey=False) for p in paths])       # N,640,640,3 BGR

model = UnifiedInCabinNet.load(a.gaze_weights, a.branch, map_location=dev).to(dev).eval()
tau_head = float(model.meta.get("tau_star", 0.713))
print(f"[ckpt] tau_star in checkpoint = {tau_head:.4f}   (paper says 0.713)")
s_head, found = head_scores(model, grey[..., 0], dev, amp=a.amp)
print(f"[head] face box used on {100 * found.mean():.1f}% of frames")

s_sa_grey, names = standalone_scores(a.standalone, grey, dev, grey=True, cls=a.cls)
print("[standalone] class names:", names)
s_sa_col, _ = standalone_scores(a.standalone, colour, dev, grey=False, cls=a.cls)

res = {"Hook-Tap head (grey)": summarize_scores(y, s_head, tau=tau_head),
       "Standalone (colour)": summarize_scores(y, s_sa_col, tau=0.5),
       "Standalone (grey)": summarize_scores(y, s_sa_grey, tau=0.5)}
boot = bootstrap(y, {"Hook-Tap head (grey)": s_head, "Standalone (colour)": s_sa_col,
                     "Standalone (grey)": s_sa_grey}, n=a.boot)

print(f"\n{'model':24s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'F1*':>7s} {'P*':>7s} {'R*':>7s} {'tau*':>7s}")
for k, d in res.items():
    print(f"{k:24s} {d['roc_auc']:8.4f} {d['pr_auc']:8.4f} {d['val_opt_f1']:7.4f} {d['val_opt_precision']:7.4f} "
          f"{d['val_opt_recall']:7.4f} {d['val_opt_tau']:7.3f}")
print("(F1*, P*, R*, tau* = validation-optimal threshold for each model - same protocol as the head's tau*)")
print(f"Hook-Tap head at its frozen tau={tau_head:.3f}: F1 {res['Hook-Tap head (grey)']['f1']:.4f}")

print("\n95% bootstrap CIs (frames resampled):")
for k, d in boot.items():
    print(f"  {k:24s} ROC {d['roc_ci'][0]:.3f}-{d['roc_ci'][1]:.3f} | PR {d['pr_ci'][0]:.3f}-{d['pr_ci'][1]:.3f}")
    for m in ("roc", "pr"):
        key = f"{m}_diff_vs_Hook-Tap head (grey)_ci"
        if key in d:
            print(f"      paired diff (head - this) {m.upper()}: mean {d[f'{m}_diff_vs_Hook-Tap head (grey)_mean']:+.4f}, "
                  f"CI {d[key][0]:+.3f}..{d[key][1]:+.3f}  (CI containing 0 = not distinguishable)")

write_csv(out / "scores.csv", ["frame", "label", "head_grey", "standalone_colour", "standalone_grey", "face_found"],
          [(p.name, int(l), float(h), float(c), float(g), int(f)) for p, l, h, c, g, f in
           zip(paths, y, s_head, s_sa_col, s_sa_grey, found)])
(out / "run1_results.json").write_text(json.dumps({"results": res, "bootstrap": boot, "tau_head": tau_head,
                                                     "face_found_rate": float(found.mean())}, indent=2))
print("\nsaved:", out / "scores.csv", "and", out / "run1_results.json")

"""
RUN 5 / step 2 - ONE-SHOT evaluation of the frozen Hook-Tap checkpoint on the held-out test frames.

The threshold is NOT tuned here: it is read from the checkpoint (tau_star chosen on validation). Run this once and
report whatever comes out. Optionally scores the standalone detector on the same frames, using the threshold it got
on validation in Run 1 (--run1-json), so neither model sees test data for tuning.

    python run5_eval_test.py --images test_frames\\images --gaze-weights <beh_best.pt> ^
        --branch runs\\hooktap_v2_b\\hooktap_branch_best.pt --standalone <drowsy_best.pt> ^
        --run1-json eval_out\\run1\\run1_results.json --out-dir eval_out\\run5

Driver grouping: the part of the file name before the first '_' (change with --group-sep / --group-idx) is treated as the
driver id; CIs resample whole drivers (cluster bootstrap), which is the honest interval with a handful of drivers.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from combined_model import UnifiedInCabinNet
from eval_common import (bootstrap, get_device, head_scores, labelled_folder, load_letterboxed, standalone_scores,
                         summarize_scores, write_csv)

ap = argparse.ArgumentParser()
ap.add_argument("--images", required=True, help="folder with test images; labels in sibling 'labels' folder")
ap.add_argument("--gaze-weights", required=True)
ap.add_argument("--branch", required=True)
ap.add_argument("--standalone", default="")
ap.add_argument("--run1-json", default="")
ap.add_argument("--tau", type=float, default=-1, help="override; default = tau_star stored in the checkpoint")
ap.add_argument("--cls", type=int, default=-1)
ap.add_argument("--group-sep", default="_")
ap.add_argument("--group-idx", type=int, default=0)
ap.add_argument("--out-dir", default="eval_out/run5")
ap.add_argument("--device", default="")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
dev = get_device(a.device)

paths, y = labelled_folder(a.images)
groups = np.array([p.stem.split(a.group_sep)[a.group_idx] for p in paths])
print(f"[test] {len(paths)} frames | Drowsy-True {int(y.sum())} | null {int(len(y) - y.sum())} | "
      f"{len(np.unique(groups))} drivers: {sorted(set(groups))}")
assert 0 < y.sum() < len(y), "test set needs both classes (check the labels folder)"

grey = np.stack([load_letterboxed(p, grey=True) for p in paths])
model = UnifiedInCabinNet.load(a.gaze_weights, a.branch, map_location=dev).to(dev).eval()
tau = a.tau if a.tau > 0 else float(model.meta["tau_star"])
print(f"[ckpt] using frozen tau = {tau:.4f}  (paper tau* = 0.713)")
s_head, found = head_scores(model, grey[..., 0], dev)
res = {"Hook-Tap head": summarize_scores(y, s_head, tau=tau)}
scores = {"Hook-Tap head": s_head}

if a.standalone:
    colour = np.stack([load_letterboxed(p, grey=False) for p in paths])
    s_sa, _ = standalone_scores(a.standalone, colour, dev, grey=False, cls=a.cls)
    tau_sa = 0.5
    if a.run1_json:
        tau_sa = json.loads(Path(a.run1_json).read_text())["results"]["Standalone (colour)"]["val_opt_tau"]
    print(f"[standalone] using its validation-chosen tau = {tau_sa:.3f}")
    res["Standalone (colour)"] = summarize_scores(y, s_sa, tau=tau_sa)
    scores["Standalone (colour)"] = s_sa

boot = bootstrap(y, scores, n=a.boot, groups=groups)
print(f"\n{'model':22s} {'ROC-AUC':>8s} {'PR-AUC':>8s} {'F1':>7s} {'P':>7s} {'R':>7s}   (threshold fixed from validation)")
for k, d in res.items():
    print(f"{k:22s} {d['roc_auc']:8.4f} {d['pr_auc']:8.4f} {d['f1']:7.4f} {d['precision']:7.4f} {d['recall']:7.4f}"
          f"   tp/fp/fn/tn = {d['tp']}/{d['fp']}/{d['fn']}/{d['tn']}")
print(f"face box used on {100 * found.mean():.1f}% of test frames")
print("\n95% driver-level bootstrap CIs:")
for k, d in boot.items():
    print(f"  {k:22s} ROC {d['roc_ci'][0]:.3f}-{d['roc_ci'][1]:.3f} | PR {d['pr_ci'][0]:.3f}-{d['pr_ci'][1]:.3f}")
print("\nper-driver (head):")
for g in sorted(set(groups)):
    m = groups == g
    yy, ss = y[m], s_head[m]
    pred = ss >= tau
    print(f"  {g:>8s}  n={m.sum():4d}  pos={int(yy.sum()):4d}  acc={(pred == yy.astype(bool)).mean():.3f}")

write_csv(out / "test_scores.csv", ["frame", "driver", "label", "head"] + (["standalone"] if a.standalone else []),
          [(p.name, g, int(l), float(h)) + ((float(scores["Standalone (colour)"][i]),) if a.standalone else ())
           for i, (p, g, l, h) in enumerate(zip(paths, groups, y, s_head))])
(out / "run5_results.json").write_text(json.dumps({"results": res, "bootstrap": boot, "tau": tau,
                                                     "face_found_rate": float(found.mean())}, indent=2))

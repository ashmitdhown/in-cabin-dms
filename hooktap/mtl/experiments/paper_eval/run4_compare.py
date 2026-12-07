"""
RUN 4 / summary - mean +- std over seeds of the best-checkpoint validation metrics, per configuration.

    python run4_compare.py --group "face box=runs\\abl_facebox_s0,runs\\abl_facebox_s1" --group "full frame=runs\\abl_fullframe_s0,..."

Reads val_metrics stored inside hooktap_branch_best.pt (the EMA branch at the selected epoch, as logged in training).
Note: checkpoint selection used the validation set for BOTH configurations, so the comparison is fair but optimistic.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--group", action="append", required=True, help='"name=dir1,dir2,..."')
a = ap.parse_args()

print(f"{'config':14s} {'n':>2s} {'ROC-AUC':>16s} {'PR-AUC':>16s} {'S=PR+.5ROC':>16s} {'F1@tau*':>16s} {'face%':>6s}")
for g in a.group:
    name, dirs = g.split("=", 1)
    rows = []
    for d in dirs.split(","):
        ck = torch.load(Path(d) / "hooktap_branch_best.pt", map_location="cpu", weights_only=False)
        m = ck["val_metrics"]
        rows.append([m["roc_auc"], m["pr_auc"], m["pr_auc"] + 0.5 * m["roc_auc"], m["f1_at_tau_star"],
                     m.get("face_found_rate", float("nan")), ck.get("epoch", -1)])
    r = np.array(rows)
    f = lambda i: f"{r[:, i].mean():.4f}+-{r[:, i].std(ddof=1) if len(r) > 1 else 0:.4f}"
    print(f"{name:14s} {len(r):2d} {f(0):>16s} {f(1):>16s} {f(2):>16s} {f(3):>16s} {100 * r[:, 4].mean():5.0f}%")
    print("   per-seed S:", np.round(r[:, 2], 4).tolist(), "| epochs:", r[:, 5].astype(int).tolist())

"""
multiseed_variance.py — v2 update (Issue #6, part 1).

What changed from the original
-----------------------------------
The original built a hand-written `Tapped` wrapper around a nonexistent
`SpecializedDrowsinessNeckAndHead` class with `UnifiedInCabinNet(base_weights=...)` —
neither matches v2. This version trains the REAL `UnifiedInCabinNet` +
`DrowsinessRoIBranch` from combined_model.py across multiple seeds, using the SAME
DrowsyDataset/predict_scores/summarize functions train_combined.py uses, and reports
mean +/- std for ROC-AUC / PR-AUC / F1 — turning point estimates into proper
statistics as the original intended.

Usage:
    python multiseed_variance.py \
        --gaze-weights weights/beh_best.pt \
        --data phase3/data.yaml \
        --seeds 0 1 2 3 4 --epochs 15
"""
from __future__ import annotations

import argparse
import random
import statistics

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from combined_model import UnifiedInCabinNet
from hooktap_common import resolve_split
from train_combined import DrowsyDataset, predict_scores, summarize


def run_seed(seed, a, device, train_loader, val_loader):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

    model = UnifiedInCabinNet(a.gaze_weights, face_conf=a.face_conf,
                              box_expand_w=a.box_expand[0], box_expand_h=a.box_expand[1]).to(device)
    model.train()

    lab = train_loader.dataset.labels
    n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    opt = torch.optim.AdamW(model.drw_branch.parameters(), lr=a.lr, weight_decay=0.05)
    print(f"\n=== seed {seed} ===")

    best_score, best_metrics = -1.0, None
    for epoch in range(1, a.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            _, logit, _, _ = model(x, box_jitter=0.06)
            loss = F.binary_cross_entropy_with_logits(logit.view(-1), y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1

        y_v, s_v, f_v = predict_scores(model, val_loader, device)
        m = summarize(y_v, s_v, f_v)
        score = m["pr_auc"] + 0.5 * m["roc_auc"]
        if score > best_score:
            best_score, best_metrics = score, dict(m)
        print(f"  epoch {epoch}/{a.epochs}  loss={total/max(nb,1):.4f}  "
              f"ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  F1={m['f1_at_tau_star']:.3f}")

    best_metrics["seed"] = seed
    print(f"  seed {seed} best -> ROC-AUC={best_metrics['roc_auc']:.3f} "
          f"PR-AUC={best_metrics['pr_auc']:.3f} F1={best_metrics['f1_at_tau_star']:.3f}")
    return best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--face-conf", type=float, default=0.08)
    ap.add_argument("--box-expand", type=float, nargs=2, default=[1.7, 2.0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = DrowsyDataset([resolve_split(args.data, "train")], augment=True)
    val_ds = DrowsyDataset([resolve_split(args.data, "val")], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    results = [run_seed(s, args, device, train_loader, val_loader) for s in args.seeds]

    print("\n=== Variance summary (paste into paper) ===")
    for metric, key in [("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("F1", "f1_at_tau_star")]:
        vals = [r[key] for r in results]
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        print(f"{metric}: {mean:.3f} +/- {std:.3f}  (n={len(vals)} seeds)")


if __name__ == "__main__":
    main()

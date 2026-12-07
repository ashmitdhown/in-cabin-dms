"""
branch_hparam_ablation.py — v2 update (Issues #3, #5).

What changed from the original
-----------------------------------
The original swept a hand-written `ConfigurableBranch` (conv width/pool grid) that
doesn't match Hook-Tap v2's actual branch at all. v2's real branch is
`combined_model.DrowsinessRoIBranch`, which already exposes the relevant knobs as
constructor arguments: `mid` (per-scale projection width), `roi` (RoIAlign output
grid size), `width` (fusion conv width), `dropout`. This script sweeps THOSE, on the
REAL class that ships in the model — not a stand-in shaped like it.

Usage:
    python branch_hparam_ablation.py \
        --gaze-weights weights/beh_best.pt \
        --data phase3/data.yaml \
        --epochs 15
"""
from __future__ import annotations

import argparse
import copy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from combined_model import UnifiedInCabinNet
from hooktap_common import resolve_split
from train_combined import DrowsyDataset, predict_scores, summarize


def train_one_config(mid, roi, width, dropout, a, device, train_loader, val_loader):
    from combined_model import DrowsinessRoIBranch

    model = UnifiedInCabinNet(a.gaze_weights, face_conf=a.face_conf,
                              box_expand_w=a.box_expand[0], box_expand_h=a.box_expand[1]).to(device)
    model.drw_branch = DrowsinessRoIBranch(mid=mid, roi=roi, width=width, dropout=dropout).to(device)
    model.train()
    n_params = sum(p.numel() for p in model.drw_branch.parameters())

    lab = train_loader.dataset.labels
    n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    opt = torch.optim.AdamW(model.drw_branch.parameters(), lr=a.lr, weight_decay=0.05)
    print(f"\n=== mid={mid} roi={roi}x{roi} width={width} dropout={dropout}  ({n_params} params) ===")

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
        flag = ""
        if score > best_score:
            best_score, best_metrics, flag = score, dict(m), "  <- best"
        print(f"  epoch {epoch}/{a.epochs}  loss={total/max(nb,1):.4f}  "
              f"ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  F1={m['f1_at_tau_star']:.3f}{flag}")

    best_metrics.update(mid=mid, roi=roi, width=width, dropout=dropout, params=n_params)
    return best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True)
    ap.add_argument("--data", required=True)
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

    # (mid, roi, width, dropout) — includes the shipped default (96, 7, 128, 0.3) as baseline
    configs = [
        (48, 7, 64, 0.3), (96, 7, 128, 0.3), (160, 7, 192, 0.3),   # width sweep, roi grid fixed
        (96, 3, 128, 0.3), (96, 5, 128, 0.3), (96, 7, 128, 0.3), (96, 9, 128, 0.3),  # roi grid sweep
        (96, 7, 128, 0.1), (96, 7, 128, 0.5),                       # dropout sweep
    ]

    results = [train_one_config(mid, roi, width, dropout, args, device, train_loader, val_loader)
              for mid, roi, width, dropout in configs]

    print("\n=== Summary (paste into paper) ===")
    print(f"{'mid':>4} {'roi':>4} {'width':>6} {'drop':>5} {'params':>7} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>6}")
    for r in results:
        print(f"{r['mid']:>4} {r['roi']:>4} {r['width']:>6} {r['dropout']:>5} {r['params']:>7} "
              f"{r['roc_auc']:>8.3f} {r['pr_auc']:>8.3f} {r['f1_at_tau_star']:>6.3f}")


if __name__ == "__main__":
    main()

"""
eval_combined.py — v2 update: generate val_scores.npz from a trained Hook-Tap v2 model.

What changed from the original
-----------------------------------
The original built `UnifiedInCabinNet(base_weights=...)` and loaded
`state["model_state"]` — wrong constructor, wrong checkpoint format for v2 (whose
checkpoint only holds the branch). This version uses `UnifiedInCabinNet.load()`,
reuses the SAME `DrowsyDataset` train_combined.py trains on (so scores reflect the
real letterboxed/greyscale preprocessing, not a from-scratch resize), and additionally
dumps the val image filenames alongside logits/labels so subgroup_breakdown.py can
actually match filenames to metadata (the original produced val_scores.npz with no
way to recover which score belonged to which image).

Usage:
    python eval_combined.py \
        --gaze-weights weights/beh_best.pt \
        --branch runs/hooktap_v2_b/hooktap_branch_best.pt \
        --data phase3/data.yaml

Output:
    val_scores.npz     (logits, labels — for threshold_calibration.py)
    val_filenames.npy  (filenames in the same order — for subgroup_breakdown.py)
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from torch.utils.data import DataLoader

from combined_model import UnifiedInCabinNet
from hooktap_common import resolve_split
from train_combined import DrowsyDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True, help="Phase-1 gaze best.pt")
    ap.add_argument("--branch", required=True, help="hooktap_branch_best.pt from train_combined.py")
    ap.add_argument("--data", required=True, help="Phase-3 data.yaml")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="")
    ap.add_argument("--output", default="val_scores.npz")
    ap.add_argument("--filenames-output", default="val_filenames.npy")
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}\n")

    print(f"Loading Hook-Tap v2 from {args.gaze_weights} + {args.branch} ...")
    model = UnifiedInCabinNet.load(args.gaze_weights, args.branch, map_location=device).to(device).eval()
    print("Model loaded.\n")

    val_dir = resolve_split(args.data, "val")
    val_ds = DrowsyDataset([val_dir], augment=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)
    filenames = [str(p) for p, _ in val_ds.items]
    print(f"Validation set: {len(val_ds)} images from {val_dir}\n")

    print("Running inference on validation set...")
    all_logits, all_labels = [], []
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            x = x.to(device)
            _, logit, _, _ = model(x)
            all_logits.append(logit.view(-1).float().cpu())
            all_labels.append(y)
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(val_loader)} batches")

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    probs = 1 / (1 + np.exp(-logits))
    preds = (probs >= float(model.meta.get("tau_star", 0.5))).astype(int)

    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)

    print(f"\nInference complete ({len(logits)} frames)")
    print(f"tau_star from checkpoint: {model.meta.get('tau_star')}")
    print(f"Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")
    print(f"Positive: {int(labels.sum())}/{len(labels)}   Negative: {int((1 - labels).sum())}/{len(labels)}\n")

    np.savez(args.output, logits=logits, labels=labels)
    np.save(args.filenames_output, np.array(filenames))
    print(f"Saved {args.output} and {args.filenames_output}\n")
    print(f"Next: python threshold_calibration.py --scores {args.output}")


if __name__ == "__main__":
    main()

"""
threshold_calibration.py — v2 update (Issue #8).

What changed from the original
-----------------------------------
The analysis logic itself was already architecture-agnostic (it only reads a
logits/labels .npz) so it needed no rewrite there. The only real fix: the original
printed hardcoded comparisons against a specific paper's numbers ("compare to paper's
reported tau*=0.73", "compare to 97.3% recall (181/186) at tau=0.60"). Hook-Tap v2's
tau* is checkpoint-specific (train_combined.py computes and saves it fresh every run,
and it moved around a lot across your actual runs: 0.44 in one epoch, 0.80 in
another, 0.72 in your latest). Hardcoding an old number here would silently compare
against a stale target. This version takes --paper-tau-star / --paper-tau-safe as
OPTIONAL arguments so you can compare against whatever your current run actually
reported, instead of a number baked into the script.

Usage:
    python threshold_calibration.py --scores val_scores.npz \
        --safety-threshold 0.60 --paper-tau-star 0.72
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help=".npz with 'logits' and 'labels' arrays")
    ap.add_argument("--safety-threshold", type=float, default=0.60)
    ap.add_argument("--paper-tau-star", type=float, default=None,
                    help="optional: your run's saved tau_star, to compare against the grid-searched value here")
    ap.add_argument("--out", default="threshold_calibration.png")
    args = ap.parse_args()

    data = np.load(args.scores)
    logits, labels = data["logits"], data["labels"]
    probs = 1 / (1 + np.exp(-logits))

    roc_auc = roc_auc_score(labels, probs)
    pr_auc = average_precision_score(labels, probs)

    precision, recall, pr_thresholds = precision_recall_curve(labels, probs)
    fpr, tpr, roc_thresholds = roc_curve(labels, probs)

    f1s = np.array([f1_score(labels, (probs >= t).astype(int), zero_division=0) for t in pr_thresholds])
    best_idx = int(np.argmax(f1s))
    best_t, best_f1 = pr_thresholds[best_idx], f1s[best_idx]

    safety_preds = (probs >= args.safety_threshold).astype(int)
    safety_recall = (safety_preds[labels == 1] == 1).mean() if (labels == 1).any() else float("nan")
    safety_precision = (labels[safety_preds == 1] == 1).mean() if safety_preds.sum() > 0 else float("nan")
    safety_f1 = f1_score(labels, safety_preds, zero_division=0)

    print(f"ROC-AUC: {roc_auc:.3f}   PR-AUC: {pr_auc:.3f}")
    print(f"\nGrid-searched F1-optimal threshold: {best_t:.3f}  (F1={best_f1:.3f})")
    if args.paper_tau_star is not None:
        print(f"  -> compare to your run's saved tau_star = {args.paper_tau_star:.3f}")
    print(f"\nSafety threshold {args.safety_threshold}: "
          f"recall={safety_recall*100:.1f}%  precision={safety_precision*100:.1f}%  F1={safety_f1:.3f}")
    print(f"  n_pos={int((labels==1).sum())}  (recall x n_pos = {int(round(safety_recall*(labels==1).sum()))} caught)")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    axes[0].plot(recall, precision, label=f"PR curve (AUC={pr_auc:.3f})")
    axes[0].scatter([recall[best_idx]], [precision[best_idx]], color="red", zorder=5,
                     label=f"F1-optimal (t={best_t:.2f})")
    axes[0].set_xlabel("Recall"); axes[0].set_ylabel("Precision"); axes[0].legend(); axes[0].set_title("Precision-Recall")

    axes[1].plot(fpr, tpr, label=f"ROC (AUC={roc_auc:.3f})")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[1].set_xlabel("FPR"); axes[1].set_ylabel("TPR"); axes[1].legend(); axes[1].set_title("ROC")

    axes[2].plot(pr_thresholds, f1s, label="F1(t)")
    axes[2].axvline(best_t, color="red", linestyle="--", label=f"F1-opt t={best_t:.2f}")
    axes[2].axvline(args.safety_threshold, color="green", linestyle="--", label=f"safety t={args.safety_threshold}")
    if args.paper_tau_star is not None:
        axes[2].axvline(args.paper_tau_star, color="orange", linestyle=":", label=f"saved tau*={args.paper_tau_star:.2f}")
    axes[2].set_xlabel("Threshold"); axes[2].set_ylabel("F1"); axes[2].legend(); axes[2].set_title("F1 vs threshold")

    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"\nSaved figure: {args.out}")


if __name__ == "__main__":
    main()

"""
check_class_balance.py — v2 update.

What changed from the original scripts package
------------------------------------------------
The original script compared your dataset's real pos:neg ratio against a HARDCODED
`pos_weight = 0.2` in train_combined.py, which the original code never actually
computed from data (Issue #4 in SOLUTIONS.md — it was backwards for a
majority-negative dataset).

Hook-Tap v2's train_combined.py no longer hardcodes pos_weight at all — it computes
`pos_weight = n_neg / n_pos` from your actual training split every run (see the
`[data] ... pos_weight=...` line it prints). So Issue #4 is structurally fixed, not
just flagged: there's nothing left to get backwards. This script now exists to (a)
let you inspect the split BEFORE launching training, and (b) catch a mismatched
train/val distribution, which is a real issue Hook-Tap v2 ran into (train was 85%
positive, val was 39% positive — pos_weight computed from train doesn't match what
val is scored against, which destabilizes threshold selection epoch to epoch).

Usage:
    python check_class_balance.py --data /path/to/phase3/data.yaml

Reads your existing data.yaml (same file train_combined.py / evaluate_hooktap.py
use) — no separate --data-root convention, no duplicate dataset-loading code.
"""
import argparse

from hooktap_common import image_is_drowsy, list_images, resolve_split


def counts(split_dir):
    imgs = list_images(split_dir)
    pos = sum(image_is_drowsy(p) for p in imgs)
    neg = len(imgs) - pos
    return pos, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Phase-3 data.yaml (same file used by train_combined.py)")
    args = ap.parse_args()

    train_dir = resolve_split(args.data, "train")
    val_dir = resolve_split(args.data, "val")

    tp, tn = counts(train_dir)
    vp, vn = counts(val_dir)
    t_total, v_total = tp + tn, vp + vn

    print(f"Train ({train_dir}):")
    print(f"  Total: {t_total}  |  Drowsy-True: {tp} ({100*tp/max(t_total,1):.1f}%)  |  Null: {tn} ({100*tn/max(t_total,1):.1f}%)")
    if tp:
        print(f"  train_combined.py will compute pos_weight = n_neg/n_pos = {tn/tp:.3f}")

    print(f"\nVal ({val_dir}):")
    print(f"  Total: {v_total}  |  Drowsy-True: {vp} ({100*vp/max(v_total,1):.1f}%)  |  Null: {vn} ({100*vn/max(v_total,1):.1f}%)")

    print()
    if tp and vp:
        train_ratio = tp / t_total
        val_ratio = vp / v_total
        gap = abs(train_ratio - val_ratio)
        print(f"Train positive ratio: {train_ratio:.1%}   Val positive ratio: {val_ratio:.1%}   Gap: {gap:.1%}")
        if gap > 0.10:
            print("FLAG: train/val class balance differs by more than 10 points. pos_weight is "
                  "computed from TRAIN only, so it will not match what val is scored against — "
                  "this is exactly what caused tau* to swing between 0.44 and 0.80 across epochs "
                  "in an earlier Hook-Tap v2 run. Consider re-splitting train/val to match ratios "
                  "(e.g. stratified by the Drowsy-True label) before training, or at minimum report "
                  "this mismatch explicitly rather than treating tau* as stable.")
        else:
            print("Train/val class balance is reasonably matched (<=10pt gap) — pos_weight computed "
                  "from train should be a reasonable proxy for what val is scored against.")
    else:
        print("Could not compute a ratio comparison — one of the splits has zero positive frames.")

    print()
    print("Note: pos_weight is no longer a manually-set constant in Hook-Tap v2's train_combined.py "
          "— it's computed fresh from your training split every run and printed in the "
          "'[data] train: ... pos_weight=...' line. This script's job is now split-balance auditing, "
          "not catching a hardcoded value (that issue is resolved by construction in v2).")


if __name__ == "__main__":
    main()

"""
subgroup_breakdown.py — v2 update (Issue #6, part 2).

What changed from the original
-----------------------------------
The analysis logic was already architecture-agnostic — no rewrite needed there. The
only change: it now pairs naturally with the new eval_combined.py, which outputs
val_filenames.npy automatically (the original toolkit had no script that produced
filenames alongside logits/labels; you'd have had to hand-roll that array yourself).

This still needs metadata that is NOT auto-generated: a mapping from image filename to
driver_id and nationality. If this was recorded during data collection, point
--metadata-csv at it (columns: filename,driver_id,nationality). If it wasn't recorded
at all, the honest move is a limitations-section sentence stating the diversity claim
(18 drivers, several nationalities) describes the data collection protocol but
per-subgroup performance was not separately evaluated — not silently implying it was.

Usage:
    python eval_combined.py --gaze-weights ... --branch ... --data ...
    # produces val_scores.npz + val_filenames.npy
    python subgroup_breakdown.py --scores val_scores.npz --filenames val_filenames.npy \
        --metadata-csv driver_metadata.csv
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score


def load_metadata(path):
    meta = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            meta[row["filename"]] = (row["driver_id"], row["nationality"])
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--filenames", required=True)
    ap.add_argument("--metadata-csv", required=True)
    args = ap.parse_args()

    data = np.load(args.scores)
    logits, labels = data["logits"], data["labels"]
    probs = 1 / (1 + np.exp(-logits))
    filenames = np.load(args.filenames, allow_pickle=True)
    meta = load_metadata(args.metadata_csv)

    # match on basename in case eval_combined.py's full paths differ from the CSV's convention
    meta_by_basename = {Path(k).name: v for k, v in meta.items()}

    by_nationality, by_driver = {}, {}
    matched = 0
    for fn, p, y in zip(filenames, probs, labels):
        key = fn if fn in meta else Path(fn).name
        if key not in meta and Path(fn).name not in meta_by_basename:
            continue
        driver_id, nationality = meta.get(key) or meta_by_basename[Path(fn).name]
        matched += 1
        by_nationality.setdefault(nationality, []).append((p, y))
        by_driver.setdefault(driver_id, []).append((p, y))

    print(f"Matched {matched}/{len(filenames)} validation images to metadata.")
    if matched == 0:
        print("No matches — check that --metadata-csv filenames correspond to the image "
              "filenames/basenames in --filenames (val_filenames.npy from eval_combined.py).")
        return

    def report(groups, label):
        print(f"\n=== By {label} ===")
        for key, pairs in sorted(groups.items()):
            ps = np.array([p for p, _ in pairs])
            ys = np.array([y for _, y in pairs])
            if len(set(ys)) < 2:
                print(f"{key}: n={len(ys)}  (only one class present, ROC-AUC undefined)")
                continue
            auc = roc_auc_score(ys, ps)
            recall = ((ps >= 0.5) & (ys == 1)).sum() / max((ys == 1).sum(), 1)
            print(f"{key}: n={len(ys)}  ROC-AUC={auc:.3f}  recall@0.5={recall:.3f}")

    report(by_nationality, "nationality")
    report(by_driver, "driver_id")


if __name__ == "__main__":
    main()

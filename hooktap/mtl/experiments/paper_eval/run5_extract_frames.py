"""
RUN 5 / step 1 - pull frames from the NTHU-DDD EVALUATION-driver videos for a held-out test set.

    python run5_extract_frames.py --videos <folder with eval videos> --every 10 --out test_frames\\images

IMPORTANT: use the SAME sampling interval and annotation rule (Drowsy-True box = yawning / head dropping) that you used
for the training/validation frames, and confirm these drivers do NOT appear in train or val. File names keep the video
stem (which carries the driver id) so the evaluation can resample by driver.
Then annotate in Roboflow (export YOLO format), so you end with test_frames\\images and test_frames\\labels.
"""
import argparse
from pathlib import Path

import cv2

ap = argparse.ArgumentParser()
ap.add_argument("--videos", required=True)
ap.add_argument("--every", type=int, default=10, help="keep every Nth frame")
ap.add_argument("--out", default="test_frames/images")
ap.add_argument("--max-per-video", type=int, default=0, help="0 = no cap")
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

n_tot = 0
for v in sorted(p for p in Path(a.videos).rglob("*") if p.suffix.lower() in {".avi", ".mp4", ".mov", ".mkv"}):
    cap = cv2.VideoCapture(str(v))
    i = kept = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i % a.every == 0:
            cv2.imwrite(str(out / f"{v.stem}_{i:06d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95])
            kept += 1
            if a.max_per_video and kept >= a.max_per_video:
                break
        i += 1
    cap.release()
    n_tot += kept
    print(f"{v.name}: {kept} frames")
print("total frames:", n_tot, "->", out)

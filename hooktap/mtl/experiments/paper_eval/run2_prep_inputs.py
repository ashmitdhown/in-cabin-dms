"""
RUN 2 / step 0 - build ONE fixed set of real frames (480 drowsiness-val + 233 gaze-val = 713) as a uint8 array.
The same file is used on the desktop (ONNX Runtime / PyTorch) AND copied to the Jetson (TensorRT), so every
equivalence number is computed on identical inputs.

    python run2_prep_inputs.py --drowsy-data <drowsy data.yaml> --gaze-val-images <gaze\\valid\\images> --out-dir eval_out\\run2

Output: eval_inputs_u8.npy  (713,640,640) uint8 greyscale (the 3 identical channels are re-created at inference)
        eval_manifest.csv   (index, source, filename, label)
"""
import argparse
from pathlib import Path

import numpy as np

from eval_common import load_letterboxed, write_csv
from hooktap_common import image_is_drowsy, list_images, resolve_split

ap = argparse.ArgumentParser()
ap.add_argument("--drowsy-data", required=True)
ap.add_argument("--gaze-val-images", required=True)
ap.add_argument("--out-dir", default="eval_out/run2")
a = ap.parse_args()
out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

dz = list_images(resolve_split(a.drowsy_data, "val"))
gz = list_images(a.gaze_val_images)
print(f"drowsiness val: {len(dz)} (paper 480) | gaze val: {len(gz)} (paper 233)")
paths = [("drowsy", p) for p in dz] + [("gaze", p) for p in gz]
frames = np.stack([load_letterboxed(p, grey=True)[..., 0] for _, p in paths]).astype(np.uint8)
np.save(out / "eval_inputs_u8.npy", frames)
write_csv(out / "eval_manifest.csv", ["index", "source", "filename", "label"],
          [(i, s, p.name, image_is_drowsy(p) if s == "drowsy" else -1) for i, (s, p) in enumerate(paths)])
print("saved", out / "eval_inputs_u8.npy", frames.shape, frames.dtype)

"""
RUN 3 - gaze mAP on colour vs greyscale versions of the 233 gaze validation images.

The combined model always sees greyscale + square letterbox, but the gaze mAP in the paper was measured on colour.
This runs Ultralytics val on (a) the original colour images and (b) greyscale-3-channel copies made with your own
to_grey3(); rect=False = square 640 letterbox with pad 114, exactly like hooktap_common.letterbox.

    python run3_gaze_greyscale.py --gaze-weights <beh_best.pt> --gaze-val-images <gaze\\valid\\images> --out-dir eval_out\\run3

The gaze val folder must be YOLO layout (.../images/x.jpg with .../labels/x.txt).
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from hooktap_common import label_path_for, list_images, to_grey3

ap = argparse.ArgumentParser()
ap.add_argument("--gaze-weights", required=True)
ap.add_argument("--gaze-val-images", required=True)
ap.add_argument("--out-dir", default="eval_out/run3")
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--device", default="")
a = ap.parse_args()
out = Path(a.out_dir).resolve(); out.mkdir(parents=True, exist_ok=True)

model = YOLO(a.gaze_weights)
names = model.names
src = Path(a.gaze_val_images).resolve()
imgs = list_images(src)
print(f"{len(imgs)} gaze val images (paper: 233); classes: {names}")

grey_root = out / "val_grey"
(grey_root / "images").mkdir(parents=True, exist_ok=True); (grey_root / "labels").mkdir(parents=True, exist_ok=True)
for p in imgs:
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im.ndim == 3 and im.shape[2] == 4:
        im = im[..., :3]
    cv2.imwrite(str(grey_root / "images" / (p.stem + ".png")), to_grey3(im))     # png = lossless
    lp = label_path_for(p)
    if lp.exists():
        shutil.copy(lp, grey_root / "labels" / (p.stem + ".txt"))


def make_yaml(images_dir: Path, name: str) -> str:
    y = {"path": str(images_dir.parent), "train": images_dir.name, "val": images_dir.name, "names": dict(names)}
    f = out / f"{name}.yaml"; f.write_text(yaml.safe_dump(y)); return str(f)


results = {}
for tag, imgdir in (("colour", src), ("greyscale", grey_root / "images")):
    r = model.val(data=make_yaml(imgdir, tag), imgsz=640, batch=a.batch, rect=False, conf=0.001, iou=0.7,
                  plots=False, workers=0, device=a.device or None, project=str(out / "val_runs"), name=tag, exist_ok=True)
    b = r.box
    results[tag] = dict(precision=float(b.mp), recall=float(b.mr), map50=float(b.map50), map50_95=float(b.map),
                        per_class_map50_95={names[int(c)]: float(v) for c, v in zip(b.ap_class_index, b.maps[b.ap_class_index])},
                        per_class_ap50={names[int(c)]: float(v) for c, v in zip(b.ap_class_index, b.ap50)})

print("\n            mAP@0.50   mAP@0.50:0.95   P        R")
for k, d in results.items():
    print(f"{k:10s}  {d['map50']:.4f}     {d['map50_95']:.4f}        {d['precision']:.4f}   {d['recall']:.4f}")
print("difference (grey - colour): mAP50 %+.4f | mAP50-95 %+.4f" %
      (results["greyscale"]["map50"] - results["colour"]["map50"],
       results["greyscale"]["map50_95"] - results["colour"]["map50_95"]))
(out / "run3_results.json").write_text(json.dumps(results, indent=2))
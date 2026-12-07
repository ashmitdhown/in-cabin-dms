"""
eval_common.py - shared helpers for the paper evaluation scripts.
Put this file NEXT TO hooktap_common.py / combined_model.py (same folder), then run the run*.py scripts from there.

Everything reuses your own code (letterbox, greyscale, roc_auc, pr_auc, calibrate_thresholds) so the new numbers
are computed exactly like the ones already in the paper.
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
import torch

from hooktap_common import (IMGSZ, calibrate_thresholds, image_is_drowsy, letterbox, list_images, pr_auc,
                            roc_auc, threshold_stats, to_grey3)

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:  # older ultralytics
    from ultralytics.utils.ops import non_max_suppression


def get_device(name: str = ""):
    return torch.device(name if name else ("cuda" if torch.cuda.is_available() else "cpu"))


# ---------------------------------------------------------------- image loading (same path as DrowsyDataset)
def load_letterboxed(path, grey: bool = True) -> np.ndarray:
    """imread -> (greyscale-3ch | colour BGR) -> square 640 letterbox (pad 114). Returns HxWx3 uint8."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.dtype != np.uint8:
        img = cv2.convertScaleAbs(img)
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    if grey:
        img = to_grey3(img)
    elif img.ndim == 2:
        img = cv2.merge([img, img, img])
    return letterbox(img, IMGSZ)[0]


def grey_u8_to_tensor(g: np.ndarray) -> torch.Tensor:
    """(N,H,W) uint8 greyscale -> (N,3,H,W) float32 in [0,1] (identical channels)."""
    x = torch.from_numpy(np.ascontiguousarray(g)).float().div_(255.0)[:, None]
    return x.repeat(1, 3, 1, 1)


def bgr_u8_to_tensor_rgb(frames: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) BGR uint8 -> (N,3,H,W) RGB float [0,1] (what Ultralytics feeds a colour model)."""
    a = np.ascontiguousarray(frames[..., ::-1].transpose(0, 3, 1, 2))
    return torch.from_numpy(a).float().div_(255.0)


# ---------------------------------------------------------------- scoring
@torch.no_grad()
def head_scores(model, g_u8: np.ndarray, device, bs: int = 32, amp: bool = False):
    """Hook-Tap drowsiness probability per frame (+ whether the face box was used)."""
    model.eval()
    s, f = [], []
    for i in range(0, len(g_u8), bs):
        x = grey_u8_to_tensor(g_u8[i:i + bs]).to(device)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            _, logit, _, found = model(x)
        s.append(torch.sigmoid(logit.float()).view(-1).cpu())
        f.append(found.cpu())
    return torch.cat(s).numpy(), torch.cat(f).numpy()


@torch.no_grad()
def standalone_scores(weights: str, frames_bgr: np.ndarray, device, grey: bool, cls: int = -1, bs: int = 32):
    """Standalone YOLOv11s drowsiness detector -> image score = highest Drowsy-True confidence in the frame
    (same definition as Teacher in train_combined.py). cls=-1: max over all classes; else that class index.
    frames_bgr: (N,H,W,3) letterboxed uint8 (grey3 if grey=True, else colour BGR)."""
    from ultralytics import YOLO
    m = YOLO(weights).model.to(device).float().eval()
    names = m.names
    out_scores = []
    for i in range(0, len(frames_bgr), bs):
        x = bgr_u8_to_tensor_rgb(frames_bgr[i:i + bs]).to(device)
        out = m(x)
        raw = out[0] if isinstance(out, (list, tuple)) else out          # (B, 4+nc, N)
        sc = raw[:, 4:, :] if cls < 0 else raw[:, 4 + cls:5 + cls, :]
        out_scores.append(sc.amax(dim=(1, 2)).float().clamp(0, 1).cpu())
    return torch.cat(out_scores).numpy(), names


# ---------------------------------------------------------------- metrics
def summarize_scores(y: np.ndarray, s: np.ndarray, tau: float | None = None) -> dict:
    best, _ = calibrate_thresholds(y, s)
    d = dict(n=int(len(y)), n_pos=int(y.sum()), roc_auc=roc_auc(y, s), pr_auc=pr_auc(y, s),
             val_opt_tau=float(best["tau"]), val_opt_f1=float(best["f1"]),
             val_opt_precision=float(best["precision"]), val_opt_recall=float(best["recall"]))
    if tau is not None:
        st = threshold_stats(y, s, tau)
        d.update(fixed_tau=float(tau), f1=float(st["f1"]), precision=float(st["precision"]),
                 recall=float(st["recall"]), tp=st["tp"], fp=st["fp"], fn=st["fn"], tn=st["tn"])
    return d


def bootstrap(y: np.ndarray, scores: dict, n: int = 1000, seed: int = 0, groups=None):
    """Percentile bootstrap (95%) of ROC-AUC / PR-AUC for each score vector, plus PAIRED differences of every
    other vector against the first one. If `groups` is given, whole groups (drivers) are resampled."""
    rng = np.random.default_rng(seed)
    N = len(y)
    keys = list(scores)
    if groups is not None:
        groups = np.asarray(groups)
        ug = np.unique(groups)
        members = {g: np.where(groups == g)[0] for g in ug}
    vals = {k: {"roc": [], "pr": []} for k in keys}
    for _ in range(n):
        if groups is None:
            idx = rng.integers(0, N, N)
        else:
            pick = rng.choice(ug, size=len(ug), replace=True)
            idx = np.concatenate([members[g] for g in pick])
        yb = y[idx]
        if yb.sum() in (0, len(yb)):
            continue
        for k in keys:
            vals[k]["roc"].append(roc_auc(yb, scores[k][idx]))
            vals[k]["pr"].append(pr_auc(yb, scores[k][idx]))

    def ci(v):
        v = np.asarray(v)
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    out = {k: {"roc_ci": ci(vals[k]["roc"]), "pr_ci": ci(vals[k]["pr"]), "n_boot": len(vals[k]["roc"])} for k in keys}
    for k in keys[1:]:
        for m in ("roc", "pr"):
            d = np.asarray(vals[keys[0]][m]) - np.asarray(vals[k][m])
            out[k][f"{m}_diff_vs_{keys[0]}_ci"] = ci(d)
            out[k][f"{m}_diff_vs_{keys[0]}_mean"] = float(d.mean())
    return out


# ---------------------------------------------------------------- gaze-output comparison
def nms_dets(raw_np: np.ndarray, conf: float = 0.25, iou: float = 0.5, max_det: int = 300):
    out = non_max_suppression(torch.from_numpy(np.ascontiguousarray(raw_np, dtype=np.float32)),
                              conf_thres=conf, iou_thres=iou, max_det=max_det)
    return [o.cpu().numpy() for o in out]


def compare_gaze(a, b, conf: float = 0.25, iou: float = 0.5, chunk: int = 32) -> dict:
    """a, b: (N, 4+nc, A) raw gaze tensors (np arrays or memmaps). Reports raw max-abs differences and
    post-NMS agreement (same number of detections, same classes, box/conf deviation)."""
    assert a.shape == b.shape, (a.shape, b.shape)
    N = a.shape[0]
    max_all = max_box = max_cls = 0.0
    identical = 0
    same_count = same_cls = 0
    box_dev = conf_dev = 0.0
    for i in range(0, N, chunk):
        x = np.asarray(a[i:i + chunk], dtype=np.float32)
        y = np.asarray(b[i:i + chunk], dtype=np.float32)
        d = np.abs(x - y)
        max_all = max(max_all, float(d.max()))
        max_box = max(max_box, float(d[:, :4].max()))
        max_cls = max(max_cls, float(d[:, 4:].max()))
        identical += int((d.reshape(len(d), -1).max(1) == 0).sum())
        for da, db in zip(nms_dets(x, conf, iou), nms_dets(y, conf, iou)):
            if len(da) != len(db):
                continue
            same_count += 1
            if np.array_equal(da[:, 5], db[:, 5]):
                same_cls += 1
                if len(da):
                    box_dev = max(box_dev, float(np.abs(da[:, :4] - db[:, :4]).max()))
                    conf_dev = max(conf_dev, float(np.abs(da[:, 4] - db[:, 4]).max()))
    return dict(n_frames=int(N), max_abs_all=max_all, max_abs_box_px=max_box, max_abs_class_score=max_cls,
                frames_bit_identical=identical, nms_same_count=same_count, nms_same_count_and_classes=same_cls,
                nms_max_box_dev_px=box_dev, nms_max_conf_dev=conf_dev)


# ---------------------------------------------------------------- misc
def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def labelled_folder(images_dir):
    """images in a YOLO folder -> (paths, labels[0/1]) using the paper's rule (>=1 box == Drowsy-True)."""
    paths = list_images(images_dir)
    return paths, np.array([image_is_drowsy(p) for p in paths], dtype=np.float32)

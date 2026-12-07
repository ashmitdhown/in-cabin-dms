"""
hooktap_common.py — ONE preprocessing path shared by training, evaluation and live inference.

Every image that reaches the network (train / val / webcam) goes through exactly:
    greyscale -> 3-channel -> square letterbox (pad 114) -> float [0,1] tensor
so the drowsiness branch never sees a distribution at inference that it didn't see in training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch

IMGSZ = 640
PAD_VALUE = 114
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def to_grey3(img: np.ndarray) -> np.ndarray:
    """Any BGR / grey image -> 3-channel greyscale uint8 (channels identical, so BGR/RGB order is irrelevant)."""
    if img.ndim == 2:
        g = img
    elif img.shape[2] == 1:
        g = img[..., 0]
    else:
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.merge([g, g, g])


def letterbox(img: np.ndarray, size: int = IMGSZ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize keeping aspect ratio and pad to a SQUARE size x size canvas (always square — no 'auto' rect)."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = (size - nh) // 2
    left = (size - nw) // 2
    out = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    out[top:top + nh, left:left + nw] = img
    return out, r, (left, top)


def to_tensor(img: np.ndarray) -> torch.Tensor:
    """HWC uint8 -> CHW float32 in [0,1]."""
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div_(255.0)


def preprocess_frame(frame_bgr: np.ndarray, size: int = IMGSZ):
    """Webcam/video frame -> (1,3,S,S) tensor + letterbox params for mapping boxes back."""
    g3 = to_grey3(frame_bgr)
    lb, r, pad = letterbox(g3, size)
    return to_tensor(lb).unsqueeze(0), r, pad


def unletterbox_boxes(boxes_xyxy: torch.Tensor, r: float, pad: Tuple[int, int], orig_hw: Tuple[int, int]) -> torch.Tensor:
    """Map xyxy boxes from letterboxed coords back to the original frame."""
    b = boxes_xyxy.clone()
    b[:, [0, 2]] = (b[:, [0, 2]] - pad[0]) / r
    b[:, [1, 3]] = (b[:, [1, 3]] - pad[1]) / r
    b[:, [0, 2]] = b[:, [0, 2]].clamp(0, orig_hw[1])
    b[:, [1, 3]] = b[:, [1, 3]].clamp(0, orig_hw[0])
    return b


def list_images(folder: str | Path):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMG_EXTS)


def label_path_for(img_path: Path) -> Path:
    """Ultralytics convention: .../images/xxx.jpg -> .../labels/xxx.txt"""
    parts = list(img_path.parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def image_is_drowsy(img_path: Path) -> int:
    """1 if the YOLO label file has at least one box (Drowsy-True), 0 for the null class (empty/missing label)."""
    lp = label_path_for(img_path)
    if not lp.exists():
        return 0
    return int(any(line.strip() for line in lp.read_text().splitlines()))


def resolve_split(data_yaml: str, split: str) -> Path:
    """Read an Ultralytics data.yaml and return the absolute images folder for 'train' or 'val'."""
    import yaml
    y = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(y.get("path", Path(data_yaml).parent))
    if not root.is_absolute():
        root = (Path(data_yaml).parent / root).resolve()
    p = Path(y[split])
    return p if p.is_absolute() else (root / p)


# ------------------------------------------------------------------ metrics (numpy only, no sklearn)

def roc_auc(y: np.ndarray, s: np.ndarray) -> float:
    y = y.astype(bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    # average ranks for ties
    s_sorted = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision (area under PR curve, step interpolation)."""
    y = y.astype(bool)
    if y.sum() == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / y.sum())


def threshold_stats(y: np.ndarray, s: np.ndarray, tau: float):
    pred = s >= tau
    y = y.astype(bool)
    tp = int((pred & y).sum()); fp = int((pred & ~y).sum()); fn = int((~pred & y).sum()); tn = int((~pred & ~y).sum())
    p = tp / max(tp + fp, 1); r = tp / max(tp + fn, 1)
    f1 = 2 * p * r / max(p + r, 1e-9)
    return dict(tau=tau, precision=p, recall=r, f1=f1, tp=tp, fp=fp, fn=fn, tn=tn)


def calibrate_thresholds(y: np.ndarray, s: np.ndarray, safety_recall: float = 0.97):
    """tau_star = max-F1 threshold; tau_safe = highest threshold that still keeps recall >= safety_recall."""
    grid = np.unique(np.concatenate([s, np.linspace(0.01, 0.99, 99)]))
    stats = [threshold_stats(y, s, t) for t in grid]
    best = max(stats, key=lambda d: (d["f1"], d["tau"]))
    safe_ok = [d for d in stats if d["recall"] >= safety_recall]
    safe = max(safe_ok, key=lambda d: d["tau"]) if safe_ok else min(stats, key=lambda d: d["tau"])
    return best, safe
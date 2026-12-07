"""
train_combined.py — trains ONLY the private drowsiness branch of Hook-Tap v2.

Fixes vs v1
-----------
1. Shared YOLO stays in eval() the whole time (v1 put it in train() -> BN stats drifted).
2. No mosaic: one image = one label (v1 labelled a 4-tile mosaic positive if ANY tile was drowsy).
3. Correct class weighting: pos_weight = n_neg / n_pos (~1.5 for your 2:3 split), not 0.2.
4. Same greyscale + square-letterbox preprocessing as live inference (hooktap_common.py).
5. Augmentations that model the real cabin: camera placement, zoom, lighting, blur, sensor noise.
6. Optional knowledge distillation from your standalone Phase-3 drowsiness YOLO (the model that
   already works live) -> the branch learns what the good model knows.
7. EMA weights, cosine LR, early stopping on val PR-AUC, thresholds calibrated on val and saved.
8. Smoothed best-checkpoint selection (5-epoch window) to avoid picking noisy single-epoch spikes.

Usage
-----
python train_combined.py --gaze-weights weights/beh_best.pt --data path/to/phase3/data.yaml \
       --teacher weights/drowsy_best.pt --epochs 60 --batch 32 --face-conf 0.08 --patience 15
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from combined_model import UnifiedInCabinNet, gaze_state_fingerprint
from hooktap_common import (IMGSZ, PAD_VALUE, calibrate_thresholds, image_is_drowsy, letterbox,
                            list_images, pr_auc, resolve_split, roc_auc, threshold_stats, to_grey3,
                            to_tensor)


# ============================================================ dataset + greyscale-safe augmentation

class DrowsyDataset(Dataset):
    """YOLO-format folder. Label = 1 if the image's label file has a box (Drowsy-True), else 0.
    Unlabelled extra folders get label -1 (used only for distillation)."""

    def __init__(self, image_dirs, augment: bool, unlabeled_dirs=()):
        self.items = []
        for d in image_dirs:
            self.items += [(p, image_is_drowsy(p)) for p in list_images(d)]
        for d in unlabeled_dirs:
            self.items += [(p, -1) for p in list_images(d)]
        if not self.items:
            raise FileNotFoundError(f"No images found in {image_dirs}")
        self.augment = augment

    def __len__(self):
        return len(self.items)

    @property
    def labels(self):
        return np.array([y for _, y in self.items])

    def __getitem__(self, i):
        path, y = self.items[i]
        img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(path)
        img = to_grey3(img if img.dtype == np.uint8 else cv2.convertScaleAbs(img))
        img, _, _ = letterbox(img, IMGSZ)
        if self.augment:
            img = augment_grey(img)
        return to_tensor(img), torch.tensor(float(y))


def augment_grey(img: np.ndarray) -> np.ndarray:
    """Real-world cabin robustness. Everything stays greyscale (channels remain identical)."""
    h, w = img.shape[:2]
    g = img[..., 0].astype(np.float32)

    # camera placement / driver distance / seat position: scale, shift, roll
    if random.random() < 0.8:
        s = random.uniform(0.7, 1.3)
        a = random.uniform(-8, 8)
        tx, ty = random.uniform(-0.12, 0.12) * w, random.uniform(-0.10, 0.10) * h
        M = cv2.getRotationMatrix2D((w / 2, h / 2), a, s)
        M[:, 2] += (tx, ty)
        g = cv2.warpAffine(g, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=PAD_VALUE)

    if random.random() < 0.5:
        g = g[:, ::-1]

    # lighting: day glare, dusk, night IR (gamma + contrast + brightness)
    if random.random() < 0.8:
        gamma = math.exp(random.uniform(-0.6, 0.6))
        g = 255.0 * (np.clip(g, 0, 255) / 255.0) ** gamma
        g = (g - 128.0) * random.uniform(0.6, 1.4) + 128.0 + random.uniform(-35, 35)

    # uneven light across the face (sun from one window)
    if random.random() < 0.3:
        ramp = np.linspace(random.uniform(0.6, 1.0), random.uniform(1.0, 1.4), w, dtype=np.float32)
        g = g * (ramp[None, :] if random.random() < 0.5 else ramp[::-1][None, :])

    # motion blur / defocus
    if random.random() < 0.25:
        if random.random() < 0.5:
            k = random.choice([3, 5])
            g = cv2.GaussianBlur(g, (k, k), 0)
        else:
            k = random.choice([5, 7, 9])
            kern = np.zeros((k, k), np.float32)
            kern[k // 2, :] = 1.0 / k
            M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), random.uniform(0, 180), 1.0)
            g = cv2.filter2D(g, -1, cv2.warpAffine(kern, M, (k, k)))

    # sensor noise (cheap webcams / IR at night)
    if random.random() < 0.3:
        g = g + np.random.normal(0, random.uniform(2, 10), g.shape).astype(np.float32)

    # compression artefacts
    if random.random() < 0.2:
        ok, enc = cv2.imencode(".jpg", np.clip(g, 0, 255).astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, random.randint(35, 80)])
        if ok:
            g = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE).astype(np.float32)

    # small occlusion (hand, hair, mic)
    if random.random() < 0.15:
        eh, ew = int(h * random.uniform(0.05, 0.15)), int(w * random.uniform(0.05, 0.15))
        y0, x0 = random.randint(0, h - eh), random.randint(0, w - ew)
        g[y0:y0 + eh, x0:x0 + ew] = random.uniform(0, 255)

    g = np.clip(g, 0, 255).astype(np.uint8)
    return cv2.merge([g, g, g])


# ============================================================ teacher (standalone Phase-3 YOLO)

class Teacher:
    """Standalone drowsiness detector -> soft image-level target = best Drowsy-True confidence."""

    def __init__(self, weights: str, device):
        from ultralytics import YOLO
        self.model = YOLO(weights).model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, x):
        out = self.model(x)
        raw = out[0] if isinstance(out, (list, tuple)) else out
        return raw[:, 4:, :].amax(dim=(1, 2)).float().clamp(0, 1)      # (B,)


# ============================================================ EMA

class BranchEMA:
    def __init__(self, module: nn.Module, decay: float = 0.999):
        self.ema = copy.deepcopy(module).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, module: nn.Module):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / 500))
        msd = module.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


# ============================================================ evaluation

@torch.no_grad()
def predict_scores(model: UnifiedInCabinNet, loader, device, branch=None, amp=False):
    live_branch = model.drw_branch
    if branch is not None:
        model.drw_branch = branch
    model.eval()
    ys, ss, found_all = [], [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            _, logit, _, found = model(x)
        ss.append(torch.sigmoid(logit.float()).view(-1).cpu())
        ys.append(y)
        found_all.append(found.cpu())
    model.drw_branch = live_branch
    return torch.cat(ys).numpy(), torch.cat(ss).numpy(), torch.cat(found_all).numpy()


def summarize(y, s, found=None):
    best, safe = calibrate_thresholds(y, s)
    at60 = threshold_stats(y, s, 0.60)
    d = dict(roc_auc=roc_auc(y, s), pr_auc=pr_auc(y, s), tau_star=best["tau"], f1_at_tau_star=best["f1"],
             precision_at_tau_star=best["precision"], recall_at_tau_star=best["recall"],
             tau_safe=safe["tau"], recall_at_060=at60["recall"], tp_at_060=at60["tp"],
             n_pos=int(y.sum()), n_img=int(len(y)), precision_at_060=at60["precision"])
    if found is not None:
        d["face_found_rate"] = float(np.mean(found))
    return d


# ============================================================ training

def main(a):
    torch.manual_seed(a.seed); np.random.seed(a.seed); random.seed(a.seed)
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    out_dir = Path(a.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    model = UnifiedInCabinNet(a.gaze_weights, face_conf=a.face_conf,
                              box_expand_w=a.box_expand[0], box_expand_h=a.box_expand[1]).to(device)
    model.train()
    fp0 = gaze_state_fingerprint(model)

    train_dirs = [resolve_split(a.data, "train")]
    val_dir = resolve_split(a.data, "val")
    train_ds = DrowsyDataset(train_dirs, augment=True, unlabeled_dirs=a.unlabeled_dirs or ())
    val_ds = DrowsyDataset([val_dir], augment=False)

    lab = train_ds.labels
    n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)
    print(f"[data] train: {n_pos} Drowsy-True / {n_neg} null / {int((lab == -1).sum())} unlabeled | "
          f"val: {int(val_ds.labels.sum())} / {len(val_ds) - int(val_ds.labels.sum())} | pos_weight={pos_weight.item():.3f}")

    train_loader = DataLoader(train_ds, batch_size=a.batch, shuffle=True, num_workers=a.workers,
                              pin_memory=amp, drop_last=True, persistent_workers=a.workers > 0)
    val_loader = DataLoader(val_ds, batch_size=a.batch, shuffle=False, num_workers=a.workers,
                            pin_memory=amp, persistent_workers=a.workers > 0)

    teacher = Teacher(a.teacher, device) if a.teacher else None
    if teacher is None and a.unlabeled_dirs:
        raise ValueError("--unlabeled-dirs needs --teacher (unlabelled images are trained only on teacher targets)")

    params = [p for p in model.drw_branch.parameters() if p.requires_grad]
    print(f"[model] trainable branch params: {sum(p.numel() for p in params) / 1e6:.3f}M "
          f"(shared gaze network frozen: {sum(p.numel() for p in model.gaze.parameters()) / 1e6:.2f}M)")
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.weight_decay)
    total = a.epochs * len(train_loader)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.98 + 0.02)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = BranchEMA(model.drw_branch, decay=a.ema_decay)

    best_score, best_epoch, history = -1.0, 0, []
    history_scores = []

    for epoch in range(1, a.epochs + 1):
        model.train()
        t0, run_loss, nb = time.time(), 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True); y = y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                _, logit, _, _ = model(x, box_jitter=a.box_jitter)
            logit = logit.float().view(-1)

            labeled = y >= 0
            yh = y.clamp(min=0) * (1 - a.label_smoothing) + 0.5 * a.label_smoothing
            loss_h = F.binary_cross_entropy_with_logits(logit, yh, pos_weight=pos_weight, reduction="none")
            loss_h = (loss_h * labeled).sum() / labeled.sum().clamp(min=1)

            if teacher is not None:
                with torch.autocast(device_type=device.type, enabled=amp):
                    soft = teacher(x)
                loss_s = F.binary_cross_entropy_with_logits(logit, soft)
                loss = (1 - a.distill) * loss_h + a.distill * loss_s
            else:
                loss = loss_h

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(params, 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            ema.update(model.drw_branch)
            run_loss += loss.item(); nb += 1

        y_v, s_v, f_v = predict_scores(model, val_loader, device, branch=ema.ema, amp=amp)
        m = summarize(y_v, s_v, f_v)
        m.update(epoch=epoch, train_loss=run_loss / max(nb, 1), sec=time.time() - t0)
        history.append(m)

        score = m["pr_auc"] + 0.5 * m["roc_auc"]
        history_scores.append(score)
        window = history_scores[-5:]
        smoothed_score = sum(window) / len(window)

        flag = ""
        if smoothed_score > best_score:
            best_score, best_epoch = smoothed_score, epoch
            model_for_save = copy.deepcopy(ema.ema)
            live = model.drw_branch; model.drw_branch = model_for_save
            torch.save(model.branch_checkpoint(extra=dict(
                tau_star=m["tau_star"], tau_safe=m["tau_safe"], val_metrics=m,
                gaze_weights=str(a.gaze_weights), epoch=epoch)), out_dir / "hooktap_branch_best.pt")
            model.drw_branch = live
            flag = "  <- best"
        print(f"[{epoch:3d}/{a.epochs}] loss {m['train_loss']:.4f} | ROC-AUC {m['roc_auc']:.4f} "
              f"PR-AUC {m['pr_auc']:.4f} F1@tau*={m['tau_star']:.2f} {m['f1_at_tau_star']:.4f} | "
              f"R@0.60 {m['tp_at_060']}/{m['n_pos']} | face {m['face_found_rate']:.0%} | {m['sec']:.0f}s{flag}")
        if epoch - best_epoch >= a.patience:
            print(f"[early stop] no improvement for {a.patience} epochs")
            break

    torch.save(model.branch_checkpoint(extra=dict(val_metrics=history[-1], gaze_weights=str(a.gaze_weights))),
               out_dir / "hooktap_branch_last.pt")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    fp1 = gaze_state_fingerprint(model)
    assert abs(fp1 - fp0) < 1e-6, "Shared gaze network changed during training — isolation broken!"
    print(f"[ok] gaze network untouched (fingerprint {fp0:.6f}) — gaze metrics == Phase 1 standalone")
    print(f"[done] best epoch {best_epoch} -> {out_dir / 'hooktap_branch_best.pt'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gaze-weights", default="weights/beh_best.pt", help="Phase-1 gaze best.pt (shared, frozen)")
    p.add_argument("--data", required=True, help="Phase-3 drowsiness data.yaml (train/val image folders)")
    p.add_argument("--teacher", default="", help="Phase-3 standalone drowsiness best.pt (recommended)")
    p.add_argument("--unlabeled-dirs", nargs="*", default=[], help="optional extra frames, teacher-labelled only")
    p.add_argument("--distill", type=float, default=0.5, help="weight of teacher soft-target loss")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--face-conf", type=float, default=0.08, help="min gaze-head conf to use its box as face RoI")
    p.add_argument("--box-expand", type=float, nargs=2, default=[1.7, 2.0], help="RoI = gaze box scaled (w, h)")
    p.add_argument("--box-jitter", type=float, default=0.06)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="runs/hooktap_v2")
    main(p.parse_args())
"""
tap_scale_ablation.py — v2 replacement for layer_tap_ablation.py (Issue #1).

Why this is a different experiment, not a port
--------------------------------------------------
The original script swept a SINGLE tap layer (10, 13, 15, 17, 20) feeding a
single-scale branch with global pooling — that matched the v1 architecture.

Hook-Tap v2 does not use a single tap: `combined_model.py` fuses THREE fixed taps
(layer 16 = P3/stride 8, layer 19 = P4/stride 16, layer 22 = P5/stride 32) through
RoIAlign on the gaze head's own face box, then concatenates all three scales before
the classification head. There is no single "which layer" question left to answer —
the architecture decision that actually needs justifying now is: does fusing all
three scales outperform using any one scale alone, and is the extra RoIAlign/RoI-crop
step earning its cost?

This script trains the SAME `DrowsinessRoIBranch` class from combined_model.py
(genuinely the same code that ships in the model — not a stand-in) at four
configurations:
  - P3 only  (layer 16, stride 8,  128ch)
  - P4 only  (layer 19, stride 16, 256ch)
  - P5 only  (layer 22, stride 32, 512ch)
  - P3+P4+P5 (the current design — all three fused)
and reports ROC-AUC / PR-AUC / F1 / param count per configuration, using the SAME
DrowsyDataset, augmentation, and metrics functions train_combined.py uses (imported
directly, not reimplemented) so results are directly comparable to your real
training runs.

Usage:
    python tap_scale_ablation.py \
        --gaze-weights weights/beh_best.pt \
        --data phase3/data.yaml \
        --epochs 15

Backbone is frozen for every configuration (same as the real training script), so
this sweep only trains small branches — cheap relative to full retraining.
"""
from __future__ import annotations

import argparse
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from combined_model import DrowsinessRoIBranch, TAP_CHANNELS, TAP_LAYERS, TAP_STRIDES
from hooktap_common import resolve_split
from train_combined import DrowsyDataset, predict_scores, summarize

from ultralytics import YOLO


class SubsetTapModel(nn.Module):
    """Same shared-backbone-plus-tap wiring as UnifiedInCabinNet, but with a
    configurable SUBSET of (layer, stride, channels) taps, so we can compare the
    current 3-scale fusion against any single scale alone."""

    def __init__(self, gaze_weights: str, tap_layers, tap_strides, tap_channels,
                 face_conf: float = 0.08, box_expand=(1.7, 2.0)):
        super().__init__()
        self.yolo_wrapper = YOLO(gaze_weights)
        self.gaze = self.yolo_wrapper.model
        for p in self.gaze.parameters():
            p.requires_grad_(False)
        self.gaze.eval()

        self.tap_layers = list(tap_layers)
        self.tap_strides = list(tap_strides)
        self._taps = {}
        self._hooks = [self.gaze.model[i].register_forward_hook(self._make_hook(i)) for i in self.tap_layers]

        self.drw_branch = DrowsinessRoIBranch(in_chs=tuple(tap_channels), strides=tuple(tap_strides))
        self.face_conf = face_conf
        self.box_expand_w, self.box_expand_h = box_expand

    def _make_hook(self, idx):
        def hook(module, inp, out):
            self._taps[idx] = out
        return hook

    def train(self, mode: bool = True):
        self.training = mode
        self.drw_branch.train(mode)
        self.gaze.eval()
        return self

    def face_boxes(self, raw, img_hw):
        h, w = img_hw
        conf, idx = raw[:, 4:, :].amax(1).max(1)
        xywh = raw[:, :4, :].gather(2, idx[:, None, None].expand(-1, 4, 1)).squeeze(2).float()
        cx, cy, bw, bh = xywh.unbind(1)
        bw = bw * self.box_expand_w
        bh = bh * self.box_expand_h
        cy = cy + 0.05 * bh
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
        full = torch.tensor([0, 0, w, h], device=boxes.device, dtype=boxes.dtype).expand_as(boxes)
        found = (conf >= self.face_conf) & ((boxes[:, 2] - boxes[:, 0]) > 8) & ((boxes[:, 3] - boxes[:, 1]) > 8)
        return torch.where(found[:, None], boxes, full), found

    def forward(self, x):
        self._taps.clear()
        with torch.no_grad():
            out = self.gaze(x)
        raw = out[0] if isinstance(out, (list, tuple)) else out
        feats = [self._taps[i].detach() for i in self.tap_layers]
        boxes, found = self.face_boxes(raw.detach(), x.shape[-2:])
        logit = self.drw_branch(feats, boxes)
        return logit, found


def train_one_config(name, tap_layers, tap_strides, tap_channels, a, device, train_loader, val_loader):
    print(f"\n=== {name}  (taps={tap_layers}, strides={tap_strides}, channels={tap_channels}) ===")
    model = SubsetTapModel(a.gaze_weights, tap_layers, tap_strides, tap_channels,
                           face_conf=a.face_conf, box_expand=tuple(a.box_expand)).to(device)
    model.train()
    n_params = sum(p.numel() for p in model.drw_branch.parameters())

    # positive/negative balance from the actual training data (same convention as train_combined.py)
    lab = train_loader.dataset.labels
    n_pos, n_neg = int((lab == 1).sum()), int((lab == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    opt = torch.optim.AdamW(model.drw_branch.parameters(), lr=a.lr, weight_decay=0.05)
    best_score, best_state = -1.0, None

    for epoch in range(1, a.epochs + 1):
        model.train()
        total, nb = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logit, _ = model(x)
            loss = F.binary_cross_entropy_with_logits(logit.view(-1), y, pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item(); nb += 1

        # reuse the real predict_scores/summarize functions — this needs a full UnifiedInCabinNet-shaped
        # interface (`model(x)` -> 4-tuple), so wrap this SubsetTapModel to match that contract:
        class _Wrap:
            def __init__(self, m): self.m = m
            def __call__(self, x):
                logit, found = self.m(x)
                return None, logit, None, found
            def eval(self): self.m.eval(); return self
            def train(self, mode=True): self.m.train(mode); return self
            @property
            def drw_branch(self): return self.m.drw_branch
            @drw_branch.setter
            def drw_branch(self, v): self.m.drw_branch = v

        y_v, s_v, f_v = predict_scores(_Wrap(model), val_loader, device)
        m = summarize(y_v, s_v, f_v)
        score = m["pr_auc"] + 0.5 * m["roc_auc"]
        flag = ""
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.drw_branch.state_dict())
            best_metrics = dict(m)
            flag = "  <- best"
        print(f"  epoch {epoch}/{a.epochs}  loss={total/max(nb,1):.4f}  "
              f"ROC-AUC={m['roc_auc']:.3f}  PR-AUC={m['pr_auc']:.3f}  F1={m['f1_at_tau_star']:.3f}{flag}")

    best_metrics.update(name=name, params=n_params, taps=tap_layers)
    return best_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True)
    ap.add_argument("--data", required=True, help="Phase-3 data.yaml")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--face-conf", type=float, default=0.08)
    ap.add_argument("--box-expand", type=float, nargs=2, default=[1.7, 2.0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_ds = DrowsyDataset([resolve_split(args.data, "train")], augment=True)
    val_ds = DrowsyDataset([resolve_split(args.data, "val")], augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers)

    configs = [
        ("P3 only  (layer 16, stride 8)",  [TAP_LAYERS[0]], [TAP_STRIDES[0]], [TAP_CHANNELS[0]]),
        ("P4 only  (layer 19, stride 16)", [TAP_LAYERS[1]], [TAP_STRIDES[1]], [TAP_CHANNELS[1]]),
        ("P5 only  (layer 22, stride 32)", [TAP_LAYERS[2]], [TAP_STRIDES[2]], [TAP_CHANNELS[2]]),
        ("P3+P4+P5 (current design)",      list(TAP_LAYERS), list(TAP_STRIDES), list(TAP_CHANNELS)),
    ]

    results = [train_one_config(name, tl, ts, tc, args, device, train_loader, val_loader)
              for name, tl, ts, tc in configs]

    print("\n=== Summary (paste into paper) ===")
    print(f"{'Config':<32} {'Params':>8} {'ROC-AUC':>8} {'PR-AUC':>8} {'F1':>6}")
    for r in results:
        print(f"{r['name']:<32} {r['params']:>8} {r['roc_auc']:>8.3f} {r['pr_auc']:>8.3f} {r['f1_at_tau_star']:>6.3f}")


if __name__ == "__main__":
    main()

"""
combined_model.py — Hook-Tap v2: structurally gradient-isolated single-backbone fusion.

What is shared / what is private
--------------------------------
* The whole Phase-1 gaze YOLOv11s (backbone + neck + head) is FROZEN and permanently in eval()
  mode -> no gradients AND no BatchNorm running-stat drift. Gaze output is bit-identical to the
  standalone Phase-1 model.
* Forward hooks tap the three neck outputs that feed YOLO's Detect head:
      layer 16 -> P3 (stride 8,  128 ch)
      layer 19 -> P4 (stride 16, 256 ch)
      layer 22 -> P5 (stride 32, 512 ch)
* The gaze head already localises the driver's face in the SAME forward pass. Its top box
  (expanded to include chin/forehead) is used for RoIAlign on all three taps, so the drowsiness
  branch reads face-relative features -> it no longer depends on where the face sits in the
  frame (the v1 flatten-FC did, which is why it broke when camera placement changed).
* If no face is found, the RoI falls back to the full image, and a global P5 context vector is
  always concatenated, so head-drops that make the face hard to detect are still covered.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
from ultralytics import YOLO

TAP_LAYERS = (16, 19, 22)
TAP_CHANNELS = (128, 256, 512)   # YOLOv11s
TAP_STRIDES = (8, 16, 32)


def conv_bn_act(c_in, c_out, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, k, s, k // 2, bias=False),
        nn.BatchNorm2d(c_out),
        nn.SiLU(inplace=True),
    )


class DrowsinessRoIBranch(nn.Module):
    """Private drowsiness branch: multi-scale face-RoI features + global context -> 1 logit."""

    def __init__(self, in_chs=TAP_CHANNELS, strides=TAP_STRIDES, mid: int = 96, roi: int = 7,
                 width: int = 128, dropout: float = 0.3):
        super().__init__()
        self.strides = strides
        self.roi = roi
        self.proj = nn.ModuleList([conv_bn_act(c, mid, k=1) for c in in_chs])
        self.fuse = nn.Sequential(
            conv_bn_act(mid * len(in_chs), width, 3),
            conv_bn_act(width, width, 3),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 2 + mid, 128),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, feats, boxes_xyxy: torch.Tensor) -> torch.Tensor:
        # boxes_xyxy: (B,4) in network-input pixels (letterboxed 640x640)
        b = boxes_xyxy.shape[0]
        rois = torch.cat([torch.arange(b, device=boxes_xyxy.device, dtype=boxes_xyxy.dtype)[:, None],
                          boxes_xyxy], 1)
        pooled, projected = [], []
        for f, proj, s in zip(feats, self.proj, self.strides):
            p = proj(f.float())
            projected.append(p)
            pooled.append(roi_align(p, rois.float(), output_size=self.roi, spatial_scale=1.0 / s,
                                    sampling_ratio=2, aligned=True))
        x = self.fuse(torch.cat(pooled, 1))
        x = torch.cat([x.mean((2, 3)), x.amax((2, 3)), projected[-1].mean((2, 3))], 1)
        return self.head(x)


class UnifiedInCabinNet(nn.Module):
    """Frozen Phase-1 gaze YOLO + hook-tapped private drowsiness branch (one backbone pass)."""

    def __init__(self, gaze_weights: str, face_conf: float = 0.25,
                 box_expand_w: float = 1.5, box_expand_h: float = 1.7):
        super().__init__()
        self.yolo_wrapper = YOLO(gaze_weights)
        self.gaze = self.yolo_wrapper.model            # DetectionModel
        for p in self.gaze.parameters():
            p.requires_grad_(False)
        self.gaze.eval()
        self.gaze_names = self.gaze.names

        self._taps: Dict[int, torch.Tensor] = {}
        self._hooks = [self.gaze.model[i].register_forward_hook(self._make_hook(i)) for i in TAP_LAYERS]

        self.drw_branch = DrowsinessRoIBranch()
        self.face_conf = face_conf
        self.box_expand_w = box_expand_w
        self.box_expand_h = box_expand_h

    # -------------------------------------------------------------- hooks
    def _make_hook(self, idx):
        def hook(module, inp, out):
            self._taps[idx] = out
        return hook

    # -------------------------------------------------------------- frozen means frozen
    def train(self, mode: bool = True):
        self.training = mode
        self.drw_branch.train(mode)
        self.gaze.eval()          # BN running stats of the shared network are NEVER updated
        return self

    def fuse_gaze(self):
        """Conv+BN fusion for faster inference. Hooks survive (they sit on C3k2 containers)."""
        self.gaze.fuse(verbose=False)
        return self

    # -------------------------------------------------------------- face box from the gaze head
    @staticmethod
    def _raw_pred(out):
        return out[0] if isinstance(out, (list, tuple)) else out     # (B, 4+nc, N), xywh pixels

    def face_boxes(self, raw: torch.Tensor, img_hw: Tuple[int, int], jitter: float = 0.0):
        """Top-scoring gaze box per image, expanded; full-image box if nothing above face_conf."""
        h, w = img_hw
        conf, idx = raw[:, 4:, :].amax(1).max(1)                     # (B,)
        xywh = raw[:, :4, :].gather(2, idx[:, None, None].expand(-1, 4, 1)).squeeze(2).float()
        cx, cy, bw, bh = xywh.unbind(1)
        bw = bw * self.box_expand_w
        bh = bh * self.box_expand_h
        cy = cy + 0.05 * bh                                          # a little more chin (yawns)
        if jitter > 0:                                               # training-time robustness
            n = torch.randn_like(cx)
            cx = cx + jitter * bw * n
            cy = cy + jitter * bh * torch.randn_like(cy)
            s = 1 + jitter * torch.randn_like(bw)
            bw, bh = bw * s, bh * s
        boxes = torch.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, h)
        full = torch.tensor([0, 0, w, h], device=boxes.device, dtype=boxes.dtype).expand_as(boxes)
        found = (conf >= self.face_conf) & ((boxes[:, 2] - boxes[:, 0]) > 8) & ((boxes[:, 3] - boxes[:, 1]) > 8)
        return torch.where(found[:, None], boxes, full), found

    # -------------------------------------------------------------- forward
    def forward(self, x: torch.Tensor, box_jitter: float = 0.0):
        """
        Returns:
            gaze_raw         : raw gaze Detect output (B, 4+nc, N) -> run NMS on it for gaze boxes
            drowsiness_logit : (B, 1)
            face_box         : (B, 4) RoI used by the drowsiness branch (letterboxed coords)
            face_found       : (B,) bool
        """
        self._taps.clear()
        with torch.no_grad():
            out = self.gaze(x)
        raw = self._raw_pred(out)
        feats = [self._taps[i].detach() for i in TAP_LAYERS]
        boxes, found = self.face_boxes(raw.detach(), x.shape[-2:], jitter=box_jitter)
        logit = self.drw_branch(feats, boxes)
        return raw, logit, boxes, found

    # -------------------------------------------------------------- checkpoint helpers
    def branch_checkpoint(self, extra: Optional[dict] = None) -> dict:
        ck = {
            "branch_state": self.drw_branch.state_dict(),
            "tap_layers": TAP_LAYERS,
            "face_conf": self.face_conf,
            "box_expand": (self.box_expand_w, self.box_expand_h),
            "preprocess": "grey3_letterbox_square_640",
        }
        if extra:
            ck.update(extra)
        return ck

    @classmethod
    def load(cls, gaze_weights: str, branch_ckpt: str, map_location="cpu"):
        ck = torch.load(branch_ckpt, map_location=map_location, weights_only=False)
        bw, bh = ck.get("box_expand", (1.5, 1.7))
        m = cls(gaze_weights, face_conf=ck.get("face_conf", 0.25), box_expand_w=bw, box_expand_h=bh)
        m.drw_branch.load_state_dict(ck["branch_state"])
        m.meta = {k: v for k, v in ck.items() if k != "branch_state"}
        return m.eval()


def gaze_state_fingerprint(model: UnifiedInCabinNet) -> float:
    """Sum over every gaze parameter AND buffer (incl. BN running stats) — must never change."""
    with torch.no_grad():
        return float(sum(t.double().sum() for t in model.gaze.state_dict().values() if t.is_floating_point()))
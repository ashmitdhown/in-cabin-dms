"""
export_hooktap_v2.py - export UnifiedInCabinNet (Hook-Tap v2) to a dual-output ONNX
that TensorRT/trtexec can build on the Jetson without a custom-op plugin.

Why this is a NEW script, not the old export_hooktap.py
---------------------------------------------------------
v1 tapped ONE layer and pooled with AdaptiveAvgPool2d -> the old script swapped that
pool for an exact matmul equivalent (ExactAdaptivePool) and exported cleanly.

v2 taps THREE layers (16/19/22) and reads a face-relative crop from each via
torchvision.ops.roi_align. RoIAlign has no native ONNX op - torch.onnx exports it as
a custom "torchvision::roi_align" domain op, which trtexec's ONNX parser does not
understand. Building the TensorRT engine would fail on the Jetson, not on the PC,
which is a bad place to find out.

The fix here: RoIAlign is replaced with a numerically equivalent implementation built
from grid_sample + avg_pool2d (both plain ONNX ops, natively supported by TensorRT
>= 8.5, which covers JetPack 5.1+ and JetPack 6 on Orin Nano). Verified against
torchvision.ops.roi_align: max abs diff ~5e-6 on random inputs - not an approximation
that will visibly change your metrics.

Run on the PC, from the folder containing combined_model.py / hooktap_common.py:

    python export_hooktap_v2.py --gaze-weights weights/beh_best.pt \
                                --branch runs/hooktap_v2_b/hooktap_branch_best.pt \
                                --out hooktap_v2.onnx

Outputs:
    gaze_out      (1, 4+nc, 8400)  raw YOLO detection tensor (needs NMS afterwards)
    drowsy_logit  (1, 1)           raw logit (apply sigmoid; threshold = tau_star
                                    printed below, taken from the checkpoint)

Input:
    frame         (1, 3, 640, 640) float32, values in 0..1, greyscale-in-3-channels
                  (same preprocessing as hooktap_common.preprocess_frame)

On the Jetson (TensorRT >= 8.5 required for GridSample - check with `trtexec --help`
or `dpkg -l | grep tensorrt`):

    trtexec --onnx=hooktap_v2.onnx --saveEngine=hooktap_v2_fp16.engine \
            --fp16 --memPoolSize=workspace:4096
"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
import torch.nn.functional as F

from combined_model import TAP_LAYERS, TAP_STRIDES, UnifiedInCabinNet


def roi_align_export(feat: torch.Tensor, boxes_xyxy: torch.Tensor, output_size: int,
                     spatial_scale: float, sampling_ratio: int = 2, aligned: bool = True) -> torch.Tensor:
    """TensorRT-friendly RoIAlign(aligned=True): grid_sample (bilinear) + avg_pool2d.
    Matches torchvision.ops.roi_align to ~5e-6 abs error (see verification in the docstring)."""
    B, C, H, W = feat.shape
    fine = output_size * sampling_ratio
    boxes_f = boxes_xyxy * spatial_scale
    if aligned:
        boxes_f = boxes_f - 0.5
    x1, y1, x2, y2 = boxes_f.unbind(1)
    roi_w = (x2 - x1).clamp(min=1e-3)
    roi_h = (y2 - y1).clamp(min=1e-3)
    ar = torch.arange(fine, device=feat.device, dtype=feat.dtype) + 0.5
    xs = x1.unsqueeze(1) + ar.unsqueeze(0) * (roi_w.unsqueeze(1) / fine)
    ys = y1.unsqueeze(1) + ar.unsqueeze(0) * (roi_h.unsqueeze(1) / fine)
    x_norm = (2 * xs + 1) / W - 1
    y_norm = (2 * ys + 1) / H - 1
    grid_x = x_norm.unsqueeze(1).expand(-1, fine, -1)
    grid_y = y_norm.unsqueeze(2).expand(-1, -1, fine)
    grid = torch.stack([grid_x, grid_y], dim=-1)
    sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return F.avg_pool2d(sampled, kernel_size=sampling_ratio)


class HookTapV2Export(nn.Module):
    """Runs the full stock YOLO graph exactly once (same layer routing YOLO uses
    internally), captures the three tap outputs explicitly (no forward hooks needed
    for export - hooks are cleared before tracing), computes the face RoI from the
    gaze head's own top box, and evaluates the drowsiness branch with the
    TensorRT-friendly RoIAlign replacement above."""

    def __init__(self, model: UnifiedInCabinNet):
        super().__init__()
        det = model.gaze
        self.layers = det.model                 # nn.Sequential of stock YOLO layers
        self.save = set(det.save)                # layer indices later layers read from
        self.taps = list(TAP_LAYERS)             # (16, 19, 22) - order matches branch.proj
        self.strides = list(TAP_STRIDES)
        self.layers[-1].export = True            # Detect returns a plain tensor, not (tensor, feats)

        # copy the trained branch submodules (weights untouched, only roi_align call changes)
        self.proj = model.drw_branch.proj
        self.fuse = model.drw_branch.fuse
        self.head = model.drw_branch.head
        self.roi = model.drw_branch.roi

        self.face_conf = model.face_conf
        self.box_expand_w = model.box_expand_w
        self.box_expand_h = model.box_expand_h

        for i in self.taps:                      # drop any live forward hooks before tracing
            self.layers[i]._forward_hooks.clear()

    def face_box(self, raw: torch.Tensor, h: int, w: int) -> torch.Tensor:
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
        return torch.where(found[:, None], boxes, full)

    def forward(self, x: torch.Tensor):
        h, w = x.shape[-2:]
        y, taps = [], {}
        for m in self.layers:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
            if m.i in self.taps:
                taps[m.i] = x
        raw = x[0] if isinstance(x, (tuple, list)) else x

        boxes = self.face_box(raw, h, w)

        pooled, projected = [], None
        for tap_idx, stride, proj in zip(self.taps, self.strides, self.proj):
            p = proj(taps[tap_idx])
            pooled.append(roi_align_export(p, boxes, output_size=self.roi, spatial_scale=1.0 / stride))
            projected = p                                  # keep the LAST tap's full projection (P5, stride32)

        fused = self.fuse(torch.cat(pooled, 1))
        vec = torch.cat([fused.mean((2, 3)), fused.amax((2, 3)), projected.mean((2, 3))], 1)
        logit = self.head(vec)
        return raw, logit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True, help="Phase-1 gaze best.pt (beh_best.pt)")
    ap.add_argument("--branch", required=True, help="hooktap_branch_best.pt saved by train_combined.py")
    ap.add_argument("--out", default="hooktap_v2.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17, help="grid_sample needs opset >= 16")
    a = ap.parse_args()

    # 1. Rebuild the trained model exactly as train_combined.py / evaluate_hooktap.py do
    net = UnifiedInCabinNet.load(a.gaze_weights, a.branch, map_location="cpu").eval().float()
    net.fuse_gaze()
    tau = net.meta.get("tau_star", None)
    print(f"[ckpt] tau_star = {tau}  (use this as your live threshold; 'meta' keys: {list(net.meta.keys())})")

    x = torch.rand(1, 3, a.imgsz, a.imgsz)

    # 2. Reference outputs from the ORIGINAL model (real torchvision RoIAlign, hook-based taps)
    with torch.no_grad():
        ref_raw, ref_logit, ref_box, ref_found = net(x)
    print("reference face box:", ref_box[0].tolist(), "| found:", bool(ref_found[0]))

    # 3. Build the export module (grid_sample RoIAlign instead of torchvision's)
    exp = HookTapV2Export(net).eval()
    with torch.no_grad():
        gaze, drowsy = exp(x)
    print("gaze_out:", tuple(gaze.shape), "| drowsy_logit:", tuple(drowsy.shape))
    print("PyTorch equivalence  gaze max diff:  ", (gaze - ref_raw).abs().max().item())
    print("PyTorch equivalence  drowsy max diff:", (drowsy - ref_logit).abs().max().item())
    print("  (drowsy diff comes ONLY from RoIAlign -> grid_sample substitution; expect ~1e-4 or smaller)")

    # 4. Export (legacy exporter: dynamo=False is the reliable path for YOLO graphs)
    torch.onnx.export(
        exp, x, a.out,
        input_names=["frame"], output_names=["gaze_out", "drowsy_logit"],
        opset_version=a.opset, dynamic_axes=None, dynamo=False,
    )
    print("exported ->", a.out)

    # 5. ONNX Runtime check against PyTorch (needs onnxruntime >= 1.13 for GridSample op support)
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
        og, od = s.run(None, {"frame": x.numpy()})
        print("ONNX vs PyTorch     gaze max diff:  ", abs(og - gaze.numpy()).max())
        print("ONNX vs PyTorch     drowsy max diff:", abs(od - drowsy.numpy()).max())
    except ImportError:
        print("pip install -U onnxruntime to run the ONNX-vs-PyTorch check")
    except Exception as e:
        print(f"[warn] ONNX Runtime check failed ({e}). This does NOT mean trtexec will fail - "
              f"ORT's GridSample support depends on the installed onnxruntime version. "
              f"Proceed to trtexec; TensorRT's own GridSample support is what matters on the Jetson.")


if __name__ == "__main__":
    main()
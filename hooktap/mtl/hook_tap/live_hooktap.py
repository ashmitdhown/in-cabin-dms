"""
live_hooktap.py — real-time Hook-Tap v2 (gaze + drowsiness in ONE backbone pass) + Phase-2 object model.

* Frames go through the exact training preprocessing (greyscale -> square letterbox 640).
* Drowsiness is smoothed over time (EMA + hysteresis) so single-frame flicker never raises / drops
  the alarm; yawns and head-drops are events lasting seconds, not frames.

python live_hooktap.py --gaze-weights weights/beh_best.pt --branch runs/hooktap_v2/hooktap_branch_best.pt \
       --object-weights weights/object_best.pt --source 0
(--source can be a webcam index, a video file, or an image)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from combined_model import UnifiedInCabinNet
from hooktap_common import preprocess_frame, unletterbox_boxes

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:                                    # older ultralytics
    from ultralytics.utils.ops import non_max_suppression


class DrowsinessAlarm:
    """EMA-smoothed probability + time-based hysteresis (fps-independent)."""

    def __init__(self, tau_on: float, tau_off: float, on_sec=0.4, off_sec=1.0, ema=0.35):
        self.tau_on, self.tau_off = tau_on, tau_off
        self.on_sec, self.off_sec, self.a = on_sec, off_sec, ema
        self.p, self.active, self._since = None, False, None

    def update(self, prob: float, now: float) -> tuple[float, bool]:
        self.p = prob if self.p is None else self.a * prob + (1 - self.a) * self.p
        want = self.p >= self.tau_on if not self.active else self.p >= self.tau_off
        if want != self.active:
            self._since = self._since or now
            if now - self._since >= (self.on_sec if want else self.off_sec):
                self.active, self._since = want, None
        else:
            self._since = None
        return self.p, self.active


def draw_box(img, xyxy, label, color):
    x1, y1, x2, y2 = map(int, xyxy)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    cv2.rectangle(img, (x1, max(0, y1 - 24)), (x1 + w + 6, y1), color, -1)
    cv2.putText(img, label, (x1 + 3, max(12, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


def main(a):
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model = UnifiedInCabinNet.load(a.gaze_weights, a.branch).to(device).eval().fuse_gaze()
    names = model.gaze_names

    tau = a.tau if a.tau > 0 else float(model.meta.get("tau_star", 0.5))
    alarm = DrowsinessAlarm(tau_on=tau, tau_off=max(0.05, tau - a.hysteresis))
    print(f"[live] device={device} | drowsy tau_on={tau:.2f} tau_off={alarm.tau_off:.2f}")

    obj_model = None
    if a.object_weights:
        from ultralytics import YOLO
        obj_model = YOLO(a.object_weights)

    src = int(a.source) if str(a.source).isdigit() else a.source
    is_image = isinstance(src, str) and Path(src).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    cap = None if is_image else cv2.VideoCapture(src)
    if cap is not None and isinstance(src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.cam_w); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.cam_h)
    writer = None
    cv2.namedWindow("Hook-Tap v2", cv2.WINDOW_NORMAL)

    fps_t, fps = time.perf_counter(), 0.0
    while True:
        if is_image:
            frame = cv2.imread(src)
        else:
            ok, frame = cap.read()
            if not ok:
                break
        h0, w0 = frame.shape[:2]
        x, r, pad = preprocess_frame(frame)
        x = x.to(device, non_blocking=True)

        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            raw, logit, roi, found = model(x)
        prob = torch.sigmoid(logit.float()).item()
        dets = non_max_suppression(raw.float(), conf_thres=a.gaze_conf, iou_thres=0.5, max_det=5)[0]
        infer_ms = (time.perf_counter() - t0) * 1000

        now = time.monotonic()
        p_smooth, drowsy = alarm.update(prob, now)
        vis = frame.copy()

        gaze_status = "No Detection"
        if len(dets):
            boxes = unletterbox_boxes(dets[:, :4], r, pad, (h0, w0)).cpu().numpy()
            best = int(dets[:, 4].argmax())
            for i, (b, d) in enumerate(zip(boxes, dets.cpu().numpy())):
                if a.all_gaze_boxes or i == best:
                    draw_box(vis, b, f"Gaze-{names[int(d[5])]} {d[4]:.2f}", (0, 200, 0))
            gaze_status = f"{names[int(dets[best, 5])]} ({float(dets[best, 4]):.2f})"

        if a.show_roi:
            rb = unletterbox_boxes(roi, r, pad, (h0, w0))[0].cpu().numpy()
            cv2.rectangle(vis, tuple(map(int, rb[:2])), tuple(map(int, rb[2:])), (255, 200, 0), 1)

        obj_status = "No Detection"
        if obj_model is not None:
            res = obj_model(frame, verbose=False, conf=a.obj_conf, device=device)[0]
            if len(res.boxes):
                j = int(res.boxes.conf.argmax())
                for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
                    draw_box(vis, b, f"Object-{res.names[int(k)]} {c:.2f}", (0, 0, 255))
                obj_status = f"{res.names[int(res.boxes.cls[j])]} ({float(res.boxes.conf[j]):.2f})"

        # ---- status panel (same layout as pipeline.py)
        scale = 900 / w0
        disp = cv2.resize(vis, (int(w0 * scale), int(h0 * scale)))
        ov = disp.copy()
        cv2.rectangle(ov, (10, 10), (430, 140), (30, 30, 30), -1)
        cv2.addWeighted(ov, 0.6, disp, 0.4, 0, disp)
        dcol = (0, 0, 255) if drowsy else (255, 160, 0)
        cv2.putText(disp, f"Gaze: {gaze_status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, f"Drowsy: {'Drowsy-True' if drowsy else 'Alert'} (p={p_smooth:.2f})", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, dcol, 2)
        cv2.putText(disp, f"Object: {obj_status}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        now_p = time.perf_counter(); inst = 1.0 / max(now_p - fps_t, 1e-6); fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst; fps_t = now_p
        cv2.putText(disp, f"Hook-Tap {infer_ms:.1f} ms | {fps:.0f} FPS | face RoI {'yes' if bool(found[0]) else 'full-frame'}",
                    (20, 128), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
        if drowsy:
            cv2.rectangle(disp, (0, 0), (disp.shape[1] - 1, disp.shape[0] - 1), (0, 0, 255), 6)

        if a.save:
            if writer is None:
                writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), 30, (disp.shape[1], disp.shape[0]))
            writer.write(disp)
        cv2.imshow("Hook-Tap v2", disp)
        key = cv2.waitKey(0 if is_image else 1) & 0xFF
        if key in (27, ord("q")) or is_image:
            break

    if cap is not None:
        cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gaze-weights", required=True)
    p.add_argument("--branch", required=True)
    p.add_argument("--object-weights", default="")
    p.add_argument("--source", default="0")
    p.add_argument("--tau", type=float, default=-1, help="override drowsy threshold (default: tau* saved at training)")
    p.add_argument("--hysteresis", type=float, default=0.15)
    p.add_argument("--gaze-conf", type=float, default=0.25)
    p.add_argument("--obj-conf", type=float, default=0.25)
    p.add_argument("--all-gaze-boxes", action="store_true")
    p.add_argument("--show-roi", action="store_true", help="draw the face RoI the drowsiness branch reads")
    p.add_argument("--cam-w", type=int, default=1280)
    p.add_argument("--cam-h", type=int, default=720)
    p.add_argument("--save", default="", help="optional output .mp4")
    p.add_argument("--device", default="")
    main(p.parse_args())
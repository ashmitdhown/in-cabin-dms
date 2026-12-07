"""
combined_inference.py — Single-Pass Hook-Tap v2 Inference (Calibrated UI)
Loads the frozen gaze network + trained drowsiness branch, runs ONE shared
forward pass, and renders telemetry overlay matching target spec.
"""

import argparse
import cv2
import torch
from pathlib import Path

from combined_model import UnifiedInCabinNet
from hooktap_common import preprocess_frame, unletterbox_boxes

try:
    from ultralytics.utils.nms import non_max_suppression
except ImportError:
    from ultralytics.utils.ops import non_max_suppression

# Color Constants (BGR format)
COLOR_GREEN = (0, 255, 0)          # Green for True-Gaze
COLOR_RED = (0, 0, 255)            # Red for False-Gaze / Alert
TEXT_WHITE = (255, 255, 255)       # White text everywhere
TELEMETRY_TEXT = (220, 220, 220)   # Light gray header text

# Default file paths
DEFAULT_IMAGE = r"D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\Phase 1\Dataset\Dataset 4\valid\images\IMG_0762_jpg.rf.7aaa235befb023189e300f59fb7d9d4e.jpg"
DEFAULT_CHECKPOINT = r"D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\HookTap-V2\runs\hooktap_v2_b\hooktap_branch_best.pt"
DEFAULT_BEH_WEIGHTS = r"D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\Neck-level Fusion MTL\weights\beh_best.pt"


def run_inference(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Hook-Tap v2] Initializing on device: {device}")

    # 1. Load network
    print(f"[Hook-Tap v2] Gaze weights : {args.weights}")
    print(f"[Hook-Tap v2] Branch ckpt  : {args.checkpoint}")
    model = UnifiedInCabinNet.load(args.weights, args.checkpoint, map_location=device).to(device).eval()
    model.fuse_gaze()

    tau = args.tau if args.tau > 0 else float(model.meta.get("tau_star", 0.60))

    # 2. Read frame & preprocess
    img_path = Path(args.image)
    frame = cv2.imread(str(img_path))
    if frame is None:
        raise FileNotFoundError(f"Target frame input path not found: {img_path}")
    h0, w0 = frame.shape[:2]
    x, r, pad = preprocess_frame(frame)
    x = x.to(device)

    # 3. Single forward pass
    with torch.no_grad():
        raw, drowsiness_logit, face_box, face_found = model(x)
        drowsiness_prob = torch.sigmoid(drowsiness_logit.float()).item()
        dets = non_max_suppression(raw.float(), conf_thres=args.gaze_conf, iou_thres=0.5, max_det=5)[0]

    # 4. Render Target UI
    vis_frame = frame.copy()

    # Dark translucent header banner across top
    banner_height = 42
    overlay = vis_frame.copy()
    cv2.rectangle(overlay, (0, 0), (w0, banner_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.75, vis_frame, 0.25, 0, vis_frame)

    # Dynamic Threshold Status Logic (drowsy when >= tau)
    status_str = "drowsy" if drowsiness_prob >= tau else "nominal"
    telemetry_str = f"{status_str}  p={drowsiness_prob:.2f}  (tau={tau:.2f})"
    
    cv2.putText(vis_frame, telemetry_str, (16, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, TELEMETRY_TEXT, 2, cv2.LINE_AA)

    # Render bounding box & text tag
    if len(dets):
        boxes = unletterbox_boxes(dets[:, :4], r, pad, (h0, w0)).cpu().numpy()
        best = int(dets[:, 4].argmax())
        x1, y1, x2, y2 = map(int, boxes[best])
        cls_name = model.gaze_names[int(dets[best, 5])]
        conf = float(dets[best, 4])

        # Dynamic Color Logic: Green box for True-Gaze, Red for False-Gaze
        box_color = COLOR_GREEN if "true" in cls_name.lower() else COLOR_RED

        label_text = f"{cls_name} {conf:.2f}"
        font_scale = 0.65
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)

        # Bounding box around face/head
        cv2.rectangle(vis_frame, (x1, y1), (x2, y2), box_color, 2, cv2.LINE_AA)

        # Solid background tag aligned with box top edge
        tag_y1 = max(y1 - text_h - 10, 0)
        tag_y2 = y1
        cv2.rectangle(vis_frame, (x1, tag_y1), (x1 + text_w + 12, tag_y2), box_color, -1)

        # Pure white text inside the filled tag
        cv2.putText(vis_frame, label_text, (x1 + 6, tag_y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, TEXT_WHITE, thickness, cv2.LINE_AA)

    # Save output image
    output_filename = "combined_inference_result.png"
    cv2.imwrite(output_filename, vis_frame)
    print(f"[Hook-Tap v2] Diagnostic capture saved -> {output_filename}\n")

    cv2.imshow("Hook-Tap v2 Output", vis_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=str, default=DEFAULT_BEH_WEIGHTS, help="Phase-1 gaze best.pt (shared, frozen)")
    p.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT, help="hooktap_branch_best.pt from training")
    p.add_argument("--image", type=str, default=DEFAULT_IMAGE, help="Path to input driver frame")
    p.add_argument("--tau", type=float, default=0.60, help="Drowsy threshold (default: 0.60)")
    p.add_argument("--gaze-conf", type=float, default=0.25)
    return p.parse_args()


if __name__ == "__main__":
    run_inference(parse_args())
"""
trt_analysis.py - how different are the TensorRT engines from each other and from the FP32 reference?
numpy only (no torch). Run from HookTap-V2:

    python paper_eval\\trt_analysis.py

Needs in the current folder: trt_comb_fp16_gaze_out.npy, trt_gaze_fp16_output0.npy, trt_comb_fp32_gaze_out.npy,
trt_gaze_fp32_output0.npy and eval_out\\run2\\gaze_ort_standalone.npy (FP32 reference from run2_desktop_equivalence).

Raw max-abs differences are dominated by junk anchors (low-confidence candidates whose boxes are arbitrary), so this
script compares what actually matters: (1) the top-scoring candidate per frame, which is what the head uses as its face
box, and (2) the detections after NMS (conf 0.25, IoU 0.5), matched by class and IoU instead of by list position.
"""
import json
import os
import sys

import numpy as np

FILES = {
    "comb_fp16": "trt_comb_fp16_gaze_out.npy", "gaze_fp16": "trt_gaze_fp16_output0.npy",
    "comb_fp32": "trt_comb_fp32_gaze_out.npy", "gaze_fp32": "trt_gaze_fp32_output0.npy",
    "ref_fp32": os.path.join("eval_out", "run2", "gaze_ort_standalone.npy"),
}
PAIRS = [("comb_fp16", "gaze_fp16"), ("comb_fp32", "gaze_fp32"),
         ("comb_fp16", "ref_fp32"), ("gaze_fp16", "ref_fp32"),
         ("comb_fp32", "ref_fp32"), ("gaze_fp32", "ref_fp32")]


def xywh2xyxy(b):
    b = np.asarray(b, dtype=np.float64)
    return np.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2,
                     b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)


def iou_one_to_many(a, b):
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return inter / np.maximum(ua, 1e-9)


def top1(raw):
    n = raw.shape[0]
    sc = raw[:, 4:, :]
    conf_a = sc.max(1)
    idx = conf_a.argmax(1)
    ar = np.arange(n)
    conf = conf_a[ar, idx]
    cls = sc[ar, :, idx].argmax(1)
    box = xywh2xyxy(raw[ar, :4, idx])
    return conf, cls, box


def nms_frame(r, conf_thr=0.25, iou_thr=0.5, max_det=300):
    sc = r[4:, :]
    conf = sc.max(0); cls = sc.argmax(0)
    keep = conf > conf_thr
    if not keep.any():
        return np.zeros((0, 6))
    b = xywh2xyxy(r[:4, keep].T); c = conf[keep]; k = cls[keep]
    out = []
    for kk in np.unique(k):
        m = k == kk
        bb, cc = b[m], c[m]
        order = np.argsort(-cc)
        while len(order):
            i = order[0]
            out.append([*bb[i], cc[i], kk])
            if len(order) == 1:
                break
            order = order[1:][iou_one_to_many(bb[i], bb[order[1:]]) <= iou_thr]
    out = np.array(out)
    return out[np.argsort(-out[:, 4])][:max_det]


def match(da, db, thr=0.5):
    """greedy same-class matching by IoU; returns (all A matched, all B matched, conf diffs, ious)"""
    if len(da) == 0 and len(db) == 0:
        return True, True, [], []
    used = set(); cd = []; io = []; a_ok = True
    for d in da:
        best, bi = 0.0, -1
        for j, e in enumerate(db):
            if j in used or e[5] != d[5]:
                continue
            v = iou_one_to_many(d[:4], e[None, :4])[0]
            if v > best:
                best, bi = v, j
        if best >= thr:
            used.add(bi); cd.append(abs(d[4] - db[bi][4])); io.append(best)
        else:
            a_ok = False
    return a_ok, len(used) == len(db), cd, io


def main():
    for k, p in FILES.items():
        if not os.path.exists(p):
            sys.exit(f"MISSING FILE for {k}: {p}")
    data = {k: np.load(p) for k, p in FILES.items()}
    n = len(data["ref_fp32"])
    print("frames:", n, {k: v.shape for k, v in data.items()})
    t1 = {k: top1(v) for k, v in data.items()}
    dets = {k: [nms_frame(v[i]) for i in range(n)] for k, v in data.items()}
    report = {}
    for a, b in PAIRS:
        ca, ka, ba = t1[a]; cb, kb, bb = t1[b]
        dc = np.abs(ca - cb)
        ious = np.array([iou_one_to_many(ba[i], bb[i:i + 1])[0] for i in range(n)])
        cnt_eq = sum(len(dets[a][i]) == len(dets[b][i]) for i in range(n))
        full = 0; cdiffs = []; bad = []
        for i in range(n):
            ao, bo, cd, _ = match(dets[a][i], dets[b][i])
            if ao and bo:
                full += 1
            else:
                bad.append(i)
            cdiffs += cd
        r = dict(top1_conf_diff_max=float(dc.max()), top1_conf_diff_mean=float(dc.mean()),
                 top1_conf_diff_p99=float(np.percentile(dc, 99)),
                 top1_class_agree=float((ka == kb).mean()),
                 top1_box_iou_min=float(ious.min()), top1_box_iou_ge_0p9=float((ious >= 0.9).mean()),
                 nms_frames_same_count=int(cnt_eq), nms_frames_fully_matched=int(full),
                 nms_matched_conf_diff_max=float(max(cdiffs)) if cdiffs else 0.0,
                 frames_unmatched=bad[:15])
        report[f"{a} vs {b}"] = r
        print(f"\n=== {a} vs {b}")
        for kk, vv in r.items():
            print(f"   {kk:28s} {vv}")
        worst = np.argsort(-dc)[:3]
        print("   worst top-1 frames (idx: confA / confB / classA / classB):",
              [(int(i), round(float(ca[i]), 3), round(float(cb[i]), 3), int(ka[i]), int(kb[i])) for i in worst])
    with open(os.path.join("eval_out", "run2", "trt_analysis.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\nDONE (saved eval_out\\run2\\trt_analysis.json)", flush=True)


if __name__ == "__main__":
    main()
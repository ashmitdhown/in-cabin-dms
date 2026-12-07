"""
RUN 2 / step 3 (desktop) - compare two gaze dumps (e.g. TensorRT combined vs TensorRT gaze-only, same precision).

    python run2_compare_dumps.py --a trt_comb_fp16_gaze_out.npy --b trt_gaze_fp16_output0.npy
    python run2_compare_dumps.py --a trt_comb_fp32_gaze_out.npy --b trt_gaze_fp32_output0.npy
    python run2_compare_dumps.py --a trt_comb_fp16_gaze_out.npy --b eval_out\\run2\\gaze_ort_standalone.npy   (vs FP32 reference)

The clean non-interference test is TensorRT combined vs TensorRT gaze-only built with the SAME flags.
Files are loaded fully (no memory mapping); each is about 144 MB.
"""
import argparse
import json
import os
import sys

import numpy as np

from eval_common import compare_gaze

ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True); ap.add_argument("--b", required=True)
ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--iou", type=float, default=0.5)
a = ap.parse_args()

EXPECTED = 713 * 6 * 8400 * 4          # bytes of a (713,6,8400) float32 array, excluding the small header
arrays = []
for p in (a.a, a.b):
    if not os.path.exists(p):
        sys.exit(f"MISSING FILE: {p}\n  -> run 'dir trt_*.npy' in this folder and check which dumps were copied from the Jetson.")
    size = os.path.getsize(p)
    if size < EXPECTED:
        sys.exit(f"INCOMPLETE FILE: {p} is {size:,} bytes, expected about {EXPECTED:,}.\n  -> copy it again from the Jetson (scp may have been interrupted).")
    arrays.append(np.load(p))
x, y = arrays
print(f"A {a.a} {x.shape} {x.dtype} | B {a.b} {y.shape} {y.dtype}")
r = compare_gaze(x, y, conf=a.conf, iou=a.iou)
print(json.dumps(r, indent=2))
print("DONE: compared", a.a, "vs", a.b, flush=True)
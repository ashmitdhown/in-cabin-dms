import sys, os, json
import numpy as np
from eval_common import compare_gaze

a_path, b_path = sys.argv[1], sys.argv[2]
for p in (a_path, b_path):
    if not os.path.exists(p):
        sys.exit("MISSING FILE: " + p)
    print(p, os.path.getsize(p), "bytes", flush=True)
x = np.load(a_path)
y = np.load(b_path)
print("shapes:", x.shape, y.shape, flush=True)
r = compare_gaze(x, y, conf=0.25, iou=0.5)
print(json.dumps(r, indent=2), flush=True)
print("DONE", flush=True)
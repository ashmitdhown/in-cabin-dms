"""
latency_benchmark.py — v2 update (Issue #7).

What changed from the original
-----------------------------------
The original built `UnifiedInCabinNet(base_weights=...)` and loaded
`state["model_state"]` via `load_state_dict` — neither the constructor signature nor
the checkpoint format match v2 (v2's checkpoint only stores the branch; the full model
is rebuilt via `UnifiedInCabinNet.load(gaze_weights, branch_ckpt)`). This version fixes
that, keeps the same rigorous timing methodology (warm-up excluded, CUDA-synced,
mean +/- std over many trials, identical pre/post-processing), and additionally fuses
Conv+BN before timing (a legitimate optimization Hook-Tap v2 supports via
`model.fuse_gaze()`) so the reported numbers reflect deployable, not just
research-code, latency.

Usage:
    python latency_benchmark.py \
        --gaze-weights weights/beh_best.pt \
        --branch runs/hooktap_v2_b/hooktap_branch_best.pt \
        --drowsy-weights weights/drw_best.pt \
        --trials 100 --warmup 20 --batch 1
"""
from __future__ import annotations

import argparse
import statistics
import time

import torch

from combined_model import UnifiedInCabinNet
from ultralytics import YOLO


def timed_runs(fn, n_trials, n_warmup, device):
    for _ in range(n_warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()

    times = []
    for _ in range(n_trials):
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000.0)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gaze-weights", required=True, help="Phase-1 gaze best.pt")
    ap.add_argument("--branch", required=True, help="hooktap_branch_best.pt from train_combined.py")
    ap.add_argument("--drowsy-weights", required=True, help="standalone Phase-3 best.pt (sequential baseline)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--device", default="")
    args = ap.parse_args()

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    x = torch.rand(args.batch, 3, args.imgsz, args.imgsz, device=device)

    # --- Sequential baseline: two independent models, two full forward passes ---
    gaze_model = YOLO(args.gaze_weights).model.to(device).eval()
    drowsy_model = YOLO(args.drowsy_weights).model.to(device).eval()
    gaze_model.fuse(verbose=False)
    drowsy_model.fuse(verbose=False)

    def sequential_call():
        with torch.no_grad():
            gaze_model(x)
            drowsy_model(x)

    # --- Hook-Tap v2: single shared forward pass ---
    combined = UnifiedInCabinNet.load(args.gaze_weights, args.branch, map_location=device).to(device).eval()
    combined.fuse_gaze()

    def combined_call():
        with torch.no_grad():
            combined(x)

    print(f"Device: {device} | batch={args.batch} | imgsz={args.imgsz} | "
          f"trials={args.trials} | warmup={args.warmup}\n")

    seq_times = timed_runs(sequential_call, args.trials, args.warmup, device)
    hook_times = timed_runs(combined_call, args.trials, args.warmup, device)

    def summarize_times(name, times):
        mean = statistics.mean(times)
        std = statistics.stdev(times) if len(times) > 1 else 0.0
        print(f"{name}: {mean:.2f} +/- {std:.2f} ms/batch  "
              f"(min={min(times):.2f}, max={max(times):.2f}, n={len(times)})")
        return mean

    seq_mean = summarize_times("Sequential (2 models)", seq_times)
    hook_mean = summarize_times("Hook-Tap v2 (ours)   ", hook_times)

    speedup = seq_mean / hook_mean
    reduction = (1 - hook_mean / seq_mean) * 100

    print(f"\nSpeedup: {speedup:.2f}x   Latency reduction: {reduction:.1f}%")
    print("\n--- Methodology paragraph (paste into paper) ---")
    print(
        f"Latency was measured on {device} with batch size {args.batch}, over "
        f"{args.trials} timed trials preceded by {args.warmup} untimed warm-up "
        f"iterations to allow GPU kernels to reach steady state. Both the sequential "
        f"baseline and Hook-Tap models had Conv+BatchNorm layers fused before timing. "
        f"Each arm's timer bracket includes torch.cuda.synchronize() calls to account "
        f"for CUDA's asynchronous execution model. We report mean +/- standard "
        f"deviation across trials rather than a single measurement."
    )


if __name__ == "__main__":
    main()

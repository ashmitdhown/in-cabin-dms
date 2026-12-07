"""
diagnose_backbone_freeze.py — v2 update.

What changed from the original script
----------------------------------------
The original targeted `UnifiedInCabinNet(base_weights=...)` (v1: single tap, whole
backbone under one `torch.no_grad()` block inside forward()). This confirmed finding A
in SOLUTIONS.md: isolation came from `no_grad()`, not from the forward hook itself —
the paper's "hook boundary acts as an architectural gradient stop" language overstated
what the hook does.

Hook-Tap v2's combined_model.py addresses this directly and more strongly than the v1
diagnostic could show:
  1. Every gaze parameter has `requires_grad_(False)` set explicitly at construction
     (not just wrapped in no_grad at call time) — belt-and-suspenders freezing.
  2. `model.train(mode)` is OVERRIDDEN so calling `.train()` on the whole model does
     NOT put the gaze network in train mode — only `drw_branch.train(mode)` responds;
     `self.gaze.eval()` is forced every time. This fixes a real v1 bug where BatchNorm
     running stats drifted during training even though gradients were blocked.
  3. train_combined.py computes a "gaze state fingerprint" (sum over every gaze
     parameter AND buffer, including BN running_mean/running_var) before and after
     training and ASSERTS they are bit-identical — this is a stronger, automatic,
     every-run check than a one-off diagnostic script.

This script now verifies all three things explicitly, as a standalone artifact you can
cite/attach independently of a full training run.

Usage:
    python diagnose_backbone_freeze.py --weights /path/to/beh_best.pt
"""
import argparse

import torch

from combined_model import UnifiedInCabinNet, gaze_state_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Phase-1 gaze best.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UnifiedInCabinNet(args.weights).to(device)

    # --- Check 1: requires_grad is False on every gaze parameter, at construction time ---
    n_grad_true = sum(1 for p in model.gaze.parameters() if p.requires_grad)
    print("=== Check 1: requires_grad on gaze parameters ===")
    print(f"Gaze parameters with requires_grad=True: {n_grad_true} / "
          f"{sum(1 for _ in model.gaze.parameters())}  (expected: 0)")

    # --- Check 2: model.train() does NOT put gaze in train mode ---
    model.train()
    print("\n=== Check 2: model.train() leaves gaze in eval mode ===")
    print(f"model.training        = {model.training}  (expected: True)")
    print(f"model.gaze.training   = {model.gaze.training}  (expected: False — this is the BN-drift fix)")
    print(f"model.drw_branch.training = {model.drw_branch.training}  (expected: True)")

    fp_before = gaze_state_fingerprint(model)

    # --- Check 3: an actual backward pass produces zero gradient on gaze, nonzero on branch ---
    x = torch.randn(2, 3, args.imgsz, args.imgsz, device=device)
    y = torch.tensor([1.0, 0.0], device=device)
    model.zero_grad(set_to_none=True)
    _, logit, _, _ = model(x)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logit.view(-1), y)
    loss.backward()

    gaze_grad = sum(p.grad.abs().sum().item() for p in model.gaze.parameters() if p.grad is not None)
    branch_grad = sum(p.grad.abs().sum().item() for p in model.drw_branch.parameters() if p.grad is not None)

    print("\n=== Check 3: gradient after one forward+backward pass ===")
    print(f"Sum |grad| over gaze params    : {gaze_grad:.6f}  (expected: exactly 0.0)")
    print(f"Sum |grad| over private branch : {branch_grad:.6f}  (expected: > 0)")

    # --- Check 4: fingerprint (params + BN buffers) unchanged after a fake training step ---
    opt = torch.optim.AdamW(model.drw_branch.parameters(), lr=1e-3)
    opt.step()   # only branch params are in this optimizer, so this can't touch gaze either way
    fp_after = gaze_state_fingerprint(model)
    print("\n=== Check 4: gaze fingerprint (params + BN buffers) before vs after a training step ===")
    print(f"Before: {fp_before:.6f}")
    print(f"After : {fp_after:.6f}")
    print(f"Diff  : {abs(fp_after - fp_before):.2e}  (expected: 0.0 — this is what train_combined.py "
          f"asserts automatically at the end of every real training run)")

    print("\n=== Verdict ===")
    ok = (n_grad_true == 0) and (not model.gaze.training) and (gaze_grad == 0.0) and (abs(fp_after - fp_before) < 1e-9)
    if ok:
        print("CONFIRMED: gaze network is frozen by THREE independent mechanisms in Hook-Tap v2 — "
              "requires_grad=False on every parameter, an overridden train() that forces gaze.eval() "
              "(preventing the v1 BatchNorm-drift bug), and the standard no_grad() forward call. "
              "The forward hook is the tap mechanism (where features are read), not what stops "
              "gradient; freezing is what isolates gradient, exactly as the paper should describe it.")
    else:
        print("UNEXPECTED: one or more checks failed. Confirm your local combined_model.py matches "
              "the Hook-Tap v2 version (UnifiedInCabinNet with an overridden train() method).")


if __name__ == "__main__":
    main()

# Which Scripts Need a Dataset? Why? (v2 update)

**TL;DR unchanged:** only scripts that **retrain** need the dataset. The flag changed
from `--data-root <folder>` to `--data <data.yaml>`, matching how `train_combined.py`
and `evaluate_hooktap.py` already load your Phase-3 dataset — no separate convention.

---

## Scripts that DO need `--data <data.yaml>`

### 1. `check_class_balance.py`
Reads label files from both `train` and `val` splits via `resolve_split()` — no images
loaded, no GPU, instant.

### 2. `tap_scale_ablation.py`
Trains 4 branch configurations (P3/P4/P5 alone + fused). Needs full `images/`+`labels/`
for train and val, GPU recommended.

### 3. `branch_hparam_ablation.py`
Trains 9 branch configurations (width/roi-grid/dropout sweep). Same data needs as above.

### 4. `multiseed_variance.py`
Trains the branch once per seed. Same data needs as above.

### 5. `eval_combined.py`
Runs inference (no training) on the **val** split only, to produce `val_scores.npz` +
`val_filenames.npy`.

---

## Scripts that DON'T need a dataset

### 1. `diagnose_backbone_freeze.py`
Only needs `beh_best.pt`. Seconds, CPU fine.

### 2. `threshold_calibration.py`
Only needs `val_scores.npz` (from `eval_combined.py`). Seconds, CPU only.

### 3. `latency_benchmark.py`
Only needs `beh_best.pt` + your trained branch checkpoint + a standalone Phase-3
checkpoint. Timing only, no data needed.

### 4. `subgroup_breakdown.py`
Needs `val_scores.npz` + `val_filenames.npy` (both from `eval_combined.py`) + a
`driver_metadata.csv` you provide.

---

## Data layout expected

Same as your existing `data.yaml` — whatever `train_combined.py` and
`evaluate_hooktap.py` already read via `hooktap_common.resolve_split()`:

```yaml
path: D:\...\Phase 3\Dataset
train: train/images
val: valid/images
nc: 1
names: ['Drowsy-True']
```

If this file already works with `train_combined.py`, it works with every script in
this package unchanged — just pass `--data <same path>`.

## Minimum viable run (no retraining, all read-only/inference scripts)

```bash
# 1. Confirm the backbone-freeze design
python diagnose_backbone_freeze.py --weights beh_best.pt

# 2. Generate val scores from your already-trained branch
python eval_combined.py --gaze-weights beh_best.pt --branch hooktap_branch_best.pt --data phase3/data.yaml

# 3. Analyze thresholds
python threshold_calibration.py --scores val_scores.npz --paper-tau-star 0.72

# 4. Benchmark latency
python latency_benchmark.py --gaze-weights beh_best.pt --branch hooktap_branch_best.pt --drowsy-weights drw_best.pt
```

This covers Issues #7/#8 and repo finding A without touching the retraining scripts
(#1/#3/#6a — the ablations and multiseed variance), which do require the dataset.

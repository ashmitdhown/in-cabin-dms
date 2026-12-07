# RUN 4 (fixed) - face box vs full-frame-only, 3 seeds each.
# Save into HookTap-V2\paper_eval\ and run FROM the HookTap-V2 folder:
#   powershell -ExecutionPolicy Bypass -File paper_eval\run4_fixed.ps1
# --face-conf 2.0 can never be reached (confidences <= 1), so the RoI is always the full frame.

$PY      = "C:\Users\Student\AppData\Local\Programs\Python\Python314\python.exe"
# EDIT THESE THREE (full paths, from the dir commands):
$GAZE    = "D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\Neck-level Fusion MTL\weights\beh_best.pt"
$DATA    = "D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\Phase 3\Dataset\data.yaml"
$TEACHER = "D:\In Cabin Ai Monitoring System - Ashmit & Aarav\In Cabin Monitoring System (Combined)\Neck-level Fusion MTL\weights\drw_best.pt"
$SEEDS   = 0,1,2          # use 0,1 if short on time

foreach ($p in $PY,$GAZE,$DATA,$TEACHER) { if (-not (Test-Path $p)) { Write-Host "NOT FOUND: $p"; exit 1 } }

foreach ($seed in $SEEDS) {
  & $PY train_combined.py --gaze-weights $GAZE --data $DATA --teacher $TEACHER --epochs 60 --batch 32 `
      --face-conf 0.08 --box-expand 1.7 2.0 --patience 15 --seed $seed --output-dir "runs\abl_facebox_s$seed"
  if ($LASTEXITCODE -ne 0) { Write-Host "Training failed (facebox, seed $seed)"; exit 1 }

  & $PY train_combined.py --gaze-weights $GAZE --data $DATA --teacher $TEACHER --epochs 60 --batch 32 `
      --face-conf 2.0 --box-expand 1.7 2.0 --patience 15 --seed $seed --output-dir "runs\abl_fullframe_s$seed"
  if ($LASTEXITCODE -ne 0) { Write-Host "Training failed (fullframe, seed $seed)"; exit 1 }
}

$fb = ($SEEDS | ForEach-Object { "runs\abl_facebox_s$_" }) -join ","
$ff = ($SEEDS | ForEach-Object { "runs\abl_fullframe_s$_" }) -join ","
& $PY paper_eval\run4_compare.py --group "face box=$fb" --group "full frame=$ff"

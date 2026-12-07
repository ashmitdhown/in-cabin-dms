# RUN 4 - full-frame-only ablation (face box disabled) vs the adopted configuration, 3 seeds each.
# NO change to train_combined.py is needed: --face-conf 2.0 can never be reached (confidences are <= 1), so the gaze
# box is never used and the RoI is always the whole 640x640 frame; the global P5 context vector is unchanged.
# (Everything else - loss, teacher, augmentation, schedule, selection - is identical.)
#
# Run from the folder containing train_combined.py. Edit the three paths, then:  powershell -File run4_fullframe_ablation.ps1
# 6 trainings x up to 60 epochs. If time is short, use seeds 0 1 only.

$GAZE    = "weights\beh_best.pt"
$DATA    = "path\to\drowsiness\data.yaml"
$TEACHER = "weights\drowsy_best.pt"

foreach ($seed in 0,1,2) {
  # adopted configuration (face box, 1.7x / 2.0x, fallback below conf 0.08)
  python train_combined.py --gaze-weights $GAZE --data $DATA --teacher $TEACHER --epochs 60 --batch 32 `
      --face-conf 0.08 --box-expand 1.7 2.0 --patience 15 --seed $seed --output-dir "runs\abl_facebox_s$seed"

  # full-frame only
  python train_combined.py --gaze-weights $GAZE --data $DATA --teacher $TEACHER --epochs 60 --batch 32 `
      --face-conf 2.0 --box-expand 1.7 2.0 --patience 15 --seed $seed --output-dir "runs\abl_fullframe_s$seed"
}

python run4_compare.py --group "face box=runs\abl_facebox_s0,runs\abl_facebox_s1,runs\abl_facebox_s2" `
                       --group "full frame=runs\abl_fullframe_s0,runs\abl_fullframe_s1,runs\abl_fullframe_s2"

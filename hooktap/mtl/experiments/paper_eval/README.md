# Paper evaluation scripts (Hook-Tap)

Copy this whole folder's `.py` files into your `HookTap-V2` folder (next to `hooktap_common.py`, `combined_model.py`,
`train_combined.py`) and run from there. Windows paths shown with `^` line continuation (cmd); in PowerShell use a backtick.

Paths you need: `<drowsy data.yaml>`, `<beh_best.pt>` (gaze), `<drowsy_best.pt>` (standalone drowsiness),
`runs\hooktap_v2_b\hooktap_branch_best.pt`, `<gaze valid\images>`.

## Run 1 - standalone vs head (desktop, ~10 min)
    python run1_standalone_vs_hooktap.py --data <drowsy data.yaml> --gaze-weights <beh_best.pt> --branch runs\hooktap_v2_b\hooktap_branch_best.pt --standalone <drowsy_best.pt>
Check first that the head row reproduces the paper (ROC/PR near the table; tau* 0.713). Small differences = AMP vs FP32; try `--amp`.

## Run 3 - gaze mAP colour vs greyscale (desktop, ~5 min)
    python run3_gaze_greyscale.py --gaze-weights <beh_best.pt> --gaze-val-images <gaze valid\images>

## Run 2 - gaze equivalence on real frames
    python run2_prep_inputs.py --drowsy-data <drowsy data.yaml> --gaze-val-images <gaze valid\images>
    python run2_desktop_equivalence.py --inputs eval_out\run2\eval_inputs_u8.npy --gaze-weights <beh_best.pt> --branch runs\hooktap_v2_b\hooktap_branch_best.pt --onnx hooktap_v2.onnx
Then on the Jetson (copy `eval_inputs_u8.npy`, `run2_jetson_trt_dump.py`, `hooktap_v2.onnx`, `eval_out\run2\gaze_only.onnx`):

    # build the 4 engines with IDENTICAL flags (fp16 and fp32/TF32 as in your timing runs; add your usual flags)
    trtexec --onnx=hooktap_v2.onnx --saveEngine=comb_fp16.engine --fp16 --memPoolSize=workspace:4096
    trtexec --onnx=gaze_only.onnx  --saveEngine=gaze_fp16.engine --fp16 --memPoolSize=workspace:4096
    trtexec --onnx=hooktap_v2.onnx --saveEngine=comb_fp32.engine --memPoolSize=workspace:4096
    trtexec --onnx=gaze_only.onnx  --saveEngine=gaze_fp32.engine --memPoolSize=workspace:4096
    python3 run2_jetson_trt_dump.py --engine comb_fp16.engine --inputs eval_inputs_u8.npy --prefix trt_comb_fp16
    python3 run2_jetson_trt_dump.py --engine gaze_fp16.engine --inputs eval_inputs_u8.npy --prefix trt_gaze_fp16
    (same for fp32)
Copy the .npy dumps back (about 144 MB per gaze dump) and compare:
    python run2_compare_dumps.py --a trt_comb_fp16_gaze_out.npy --b trt_gaze_fp16_output0.npy
    python run2_compare_dumps.py --a trt_comb_fp32_gaze_out.npy --b trt_gaze_fp32_output0.npy
Note: use the same engine-build flags you used for the latency tables, and record them (fills the "TensorRT builder settings" red item).

## Run 4 - full-frame-only ablation (desktop, 6 trainings)
No code change: `--face-conf 2.0` disables the face box. Edit the 3 paths in `run4_fullframe_ablation.ps1` and run it.

## Run 5 - held-out test set
    python run5_extract_frames.py --videos <NTHU eval videos> --every 10 --out test_frames\images
    (annotate in Roboflow, export YOLO labels to test_frames\labels)
    python run5_eval_test.py --images test_frames\images --gaze-weights <beh_best.pt> --branch runs\hooktap_v2_b\hooktap_branch_best.pt --standalone <drowsy_best.pt> --run1-json eval_out\run1\run1_results.json
Run it ONCE; do not tune anything on the test frames.

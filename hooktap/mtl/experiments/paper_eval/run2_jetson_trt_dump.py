"""
RUN 2 / step 2 (JETSON) - run a TensorRT engine over the 713 real frames and dump every output tensor.
Needs only: tensorrt (JetPack) + numpy + torch (JetPack wheel, used just for GPU buffers). If you have no torch on
the Jetson, tell me and I will swap the buffers to pycuda.

    python3 run2_jetson_trt_dump.py --engine hooktap_v2_fp16.engine --inputs eval_inputs_u8.npy --prefix trt_comb_fp16
    python3 run2_jetson_trt_dump.py --engine gaze_only_fp16.engine   --inputs eval_inputs_u8.npy --prefix trt_gaze_fp16
(then the same for the fp32 engines)

Writes <prefix>_<output tensor name>.npy for every output (combined engine: gaze_out + drowsy_logit).
"""
import argparse

import numpy as np
import tensorrt as trt
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--engine", required=True)
ap.add_argument("--inputs", required=True)
ap.add_argument("--prefix", required=True)
a = ap.parse_args()

X = np.load(a.inputs)                                    # (N,640,640) uint8
N = len(X)
logger = trt.Logger(trt.Logger.WARNING)
eng = trt.Runtime(logger).deserialize_cuda_engine(open(a.engine, "rb").read())
ctx = eng.create_execution_context()
ins, outs = [], []
for i in range(eng.num_io_tensors):
    n = eng.get_tensor_name(i)
    (ins if eng.get_tensor_mode(n) == trt.TensorIOMode.INPUT else outs).append(n)
assert len(ins) == 1, ins
in_name = ins[0]
in_dt = trt.nptype(eng.get_tensor_dtype(in_name))
print("input", in_name, tuple(eng.get_tensor_shape(in_name)), in_dt, "| outputs", outs)

d_in = torch.empty(tuple(eng.get_tensor_shape(in_name)), dtype=torch.from_numpy(np.empty(0, in_dt)).dtype, device="cuda")
d_out = {n: torch.empty(tuple(eng.get_tensor_shape(n)),
                        dtype=torch.from_numpy(np.empty(0, trt.nptype(eng.get_tensor_dtype(n)))).dtype,
                        device="cuda") for n in outs}
ctx.set_tensor_address(in_name, d_in.data_ptr())
for n, t in d_out.items():
    ctx.set_tensor_address(n, t.data_ptr())
stream = torch.cuda.Stream()
res = {n: [] for n in outs}
for i in range(N):
    x = torch.from_numpy(X[i]).cuda().float().div_(255.0)[None, None].repeat(1, 3, 1, 1)
    d_in.copy_(x.to(d_in.dtype))
    with torch.cuda.stream(stream):
        ok = ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert ok
    for n, t in d_out.items():
        res[n].append(t.float().cpu().numpy().copy())
for n in outs:
    arr = np.concatenate(res[n])
    np.save(f"{a.prefix}_{n}.npy", arr)
    print("saved", f"{a.prefix}_{n}.npy", arr.shape)

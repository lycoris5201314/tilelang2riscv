"""Trusted golden reference for TileOps Conv1dFwdOp / Conv1dBiasFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_convolution.py::_conv_inputs:
``x = torch.randn(input_shape)``, ``weight = torch.randn(C_out, C_in // groups, kW)``
drawn in the manifest dtype (default float16) and upcast to FP32 for the bare-metal
ABI. The bias variant uses ``torch.randn`` bias so the add path is observable
(TileOPs' benchmark uses zeros). The expected output is ``F.conv1d`` on CPU in FP32.

Payload layout (little endian): 9 x uint64 header [N, C_in, L_in, C_out, kW, stride,
padding, dilation, groups] followed by x, weight and (bias variant only) bias as FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 9


def _dims(spec):
    n, c_in, l_in, c_out, kw = spec["shapes"]
    p = spec["params"]
    return n, c_in, l_in, c_out, kw, p["stride"], p["padding"], p["dilation"], p["groups"]


def generate(spec, seed=42):
    n, c_in, l_in, c_out, kw, stride, pad, dil, groups = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    c_in_g = c_in // groups
    if mode == "random":
        x = torch.randn(n, c_in, l_in, generator=gen, dtype=torch.float32).to(src_dtype)
        w = torch.randn(c_out, c_in_g, kw, generator=gen, dtype=torch.float32).to(src_dtype)
        b = torch.randn(c_out, generator=gen, dtype=torch.float32).to(src_dtype)
    elif mode == "zero":
        x = torch.zeros(n, c_in, l_in, dtype=src_dtype)
        w = torch.randn(c_out, c_in_g, kw, generator=gen, dtype=torch.float32).to(src_dtype)
        b = torch.randn(c_out, generator=gen, dtype=torch.float32).to(src_dtype)
    elif mode == "constant":
        x = torch.full((n, c_in, l_in), 1.0, dtype=src_dtype)
        w = torch.full((c_out, c_in_g, kw), 0.5, dtype=src_dtype)
        b = torch.ones(c_out, dtype=src_dtype)
    else:
        raise ValueError(mode)
    x32, w32, b32 = x.float(), w.float(), b.float()
    bias = b32 if spec.get("has_bias") else None
    y = torch.nn.functional.conv1d(
        x32, w32, bias=bias, stride=stride, padding=pad, dilation=dil, groups=groups
    )
    header = struct.pack("<9Q", n, c_in, l_in, c_out, kw, stride, pad, dil, groups)
    payload = header + x32.numpy().tobytes() + w32.numpy().tobytes()
    if bias is not None:
        payload += b32.numpy().tobytes()
    return payload, y.reshape(-1).tolist()


def compare(raw, expected, tolerance):
    if len(raw) != 4 * len(expected):
        return VerifyResult(False, None, None, {"bytes": len(raw), "expected": 4 * len(expected)})
    absolute = relative = 0.0
    for i, (v, ref) in enumerate(zip(struct.unpack(f"<{len(expected)}f", raw), expected)):
        if v != v or ref != ref:  # NaN on either side
            return VerifyResult(False, None, None, {"nonfinite_at": i, "value": v})
        err = abs(v - ref)
        absolute = max(absolute, err)
        relative = max(relative, err / max(abs(ref), 1e-30))
        if err > tolerance["atol"] + tolerance["rtol"] * abs(ref):
            return VerifyResult(False, absolute, relative, {"index": i, "value": v, "expected": ref})
    return VerifyResult(True, absolute, relative)

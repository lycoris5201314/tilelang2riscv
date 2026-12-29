"""Trusted golden reference for TileOps Conv3dFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_convolution.py::_conv_inputs:
``x = torch.randn(input_shape)``, ``weight = torch.randn(C_out, C_in // groups, kD, kH, kW)``
drawn in the manifest dtype (default float16) and upcast to FP32 for the bare-metal
ABI. The expected output is ``F.conv3d`` on CPU in FP32 (the manifest ref_api).

Suite axes (suite.yaml input.axes) are [n, c_in, d, h, w, c_out, kd, kh, kw, stride, pad,
dilation, groups]; stride, pad, dilation and groups are axes so regression rows can vary
them, so ``spec["shapes"]`` carries them at positions 9..12.

Payload layout (little endian): 15 x uint64 header [N, C_in, D, H, W, C_out, kD, kH, kW,
stride, padding, dilation, groups, reserved=0, reserved=0] followed by x and weight as FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 15


def _dims(spec):
    n, c_in, d, h, w, c_out, kd, kh, kw, stride, pad, dil, groups = spec["shapes"]
    return n, c_in, d, h, w, c_out, kd, kh, kw, stride, pad, dil, groups


def generate(spec, seed=42):
    n, c_in, d, h, w, c_out, kd, kh, kw, stride, pad, dil, groups = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    c_in_g = c_in // groups
    if mode == "random":
        x = torch.randn(n, c_in, d, h, w, generator=gen, dtype=torch.float32).to(src_dtype)
        wgt = torch.randn(c_out, c_in_g, kd, kh, kw, generator=gen, dtype=torch.float32).to(src_dtype)
    elif mode == "zero":
        x = torch.zeros(n, c_in, d, h, w, dtype=src_dtype)
        wgt = torch.randn(c_out, c_in_g, kd, kh, kw, generator=gen, dtype=torch.float32).to(src_dtype)
    elif mode == "constant":
        x = torch.full((n, c_in, d, h, w), 1.0, dtype=src_dtype)
        wgt = torch.full((c_out, c_in_g, kd, kh, kw), 0.5, dtype=src_dtype)
    else:
        raise ValueError(mode)
    x32, w32 = x.float(), wgt.float()
    y = torch.nn.functional.conv3d(
        x32, w32, bias=None, stride=stride, padding=pad, dilation=dil, groups=groups
    )
    header = struct.pack("<15Q", n, c_in, d, h, w, c_out, kd, kh, kw, stride, pad, dil, groups, 0, 0)
    payload = header + x32.numpy().tobytes() + w32.numpy().tobytes()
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

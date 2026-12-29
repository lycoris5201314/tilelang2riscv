"""Trusted golden reference for TileOps SSDChunkStateFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 workloads/mamba.py::SSDChunkStateFwdWorkload.gen_inputs:
``x = torch.randn(...)*0.1`` and ``Bmat = torch.randn(...)*0.1`` drawn in the manifest
dtype (default float16, scaled in that dtype exactly like the CUDA fixture),
``dA_cumsum = (-torch.rand(...)).cumsum(-1)`` and ``dt = torch.rand(...)*0.1 + 0.01`` in
FP32. The expected output is ``benchmarks/ops/bench_mamba.py::ssd_chunk_state_fwd_ref``
on CPU in FP32 (no seq_idx, has_seq_idx=false):

    w[l]      = exp(min(dA_cumsum[b,h,c,Q-1] - dA_cumsum[b,h,c,l], 0)) * dt[b,h,c,l]
    states[b,c,h,p,n] = sum_l x[b,cQ+l,h,p] * Bmat[b,cQ+l,h//(H//G),n] * w[l]

Output layout is (B, NC, H, P, N): P before N.

Payload layout (little endian): 8 x uint64 header [B, S, H, P, G, N, Q, NC] followed by
x[B*S*H*P], Bmat[B*S*G*N], dt[B*H*NC*Q], dA_cumsum[B*H*NC*Q] as FP32.
Output: states[B*NC*H*P*N] FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 8


def _dims(spec):
    b, s, h, p, g, n, q = spec["shapes"]
    return b, s, h, p, g, n, q


def ssd_chunk_state_ref(x32, b32, dt, dA, n_groups):
    """Benchmark-local reference (bench_mamba.py:267-301), FP32 throughout."""
    b, seq_len, h, p = x32.shape
    _, _, c, Q = dt.shape
    n = b32.shape[-1]
    heads_per_group = h // n_groups

    x_chunked = x32.float().reshape(b, c, Q, h, p)
    B_chunked = b32.float().reshape(b, c, Q, n_groups, n)
    B_heads = B_chunked[:, :, :, torch.arange(h) // heads_per_group, :]

    dA = dA.float().permute(0, 2, 1, 3)
    dA_end = dA[:, :, :, -1:]
    decay = torch.exp(torch.clamp(dA_end - dA, max=0.0))

    dt_chunked = dt.float().permute(0, 2, 1, 3)
    weight = decay * dt_chunked

    w = weight.permute(0, 1, 3, 2).unsqueeze(-1).unsqueeze(-1)
    contrib = w * B_heads.unsqueeze(-1) * x_chunked.unsqueeze(-2)
    out = contrib.sum(dim=2)
    return out.permute(0, 1, 2, 4, 3)


def generate(spec, seed=42):
    b, s, h, p, g, n, q = _dims(spec)
    nc = s // q
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        x = torch.randn(b, s, h, p, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        bmat = torch.randn(b, s, g, n, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        dA = -torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).cumsum(-1)
        dt = torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32) * 0.1 + 0.01
    elif mode == "zero":
        x = torch.zeros(b, s, h, p, dtype=src_dtype)
        bmat = torch.zeros(b, s, g, n, dtype=src_dtype)
        dA = -torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).cumsum(-1)
        dt = torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32) * 0.1 + 0.01
    elif mode == "constant":
        x = torch.full((b, s, h, p), 1.0, dtype=src_dtype)
        bmat = torch.full((b, s, g, n), 0.5, dtype=src_dtype)
        dA = torch.full((b, h, nc, q), -0.5, dtype=torch.float32).cumsum(-1)
        dt = torch.full((b, h, nc, q), 0.05, dtype=torch.float32)
    else:
        raise ValueError(mode)
    x32, b32 = x.float(), bmat.float()
    states = ssd_chunk_state_ref(x32, b32, dt, dA, g)
    header = struct.pack("<8Q", b, s, h, p, g, n, q, nc)
    payload = (
        header
        + x32.contiguous().numpy().tobytes()
        + b32.contiguous().numpy().tobytes()
        + dt.contiguous().numpy().tobytes()
        + dA.contiguous().numpy().tobytes()
    )
    return payload, states.reshape(-1).tolist()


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

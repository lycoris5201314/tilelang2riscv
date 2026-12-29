"""Trusted golden reference for TileOps SSDChunkScanFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 workloads/mamba.py::SSDChunkScanFwdWorkload.gen_inputs:
``x = torch.randn(...)*0.1``, ``cb = torch.randn(...)*0.1`` (random, NOT causal-masked) and
``C = torch.randn(...)*0.1`` drawn in the manifest dtype (default float16, scaled in that dtype
exactly like the CUDA fixture), ``dA_cumsum = (-torch.rand(...)).cumsum(-1)`` in FP32,
``prev_states = torch.randn(...)*0.1`` in FP32 and ``dt = torch.rand(...)*0.1 + 0.01`` in the
manifest dtype. The expected output is ``benchmarks/ops/bench_mamba.py::ssd_chunk_scan_fwd_ref``
on CPU in FP32:

    y_off[b,c,l,h,p]   = exp(dA_cumsum[b,h,c,l]) * sum_n C[b,cQ+l,g(h),n] * prev_states[b,c,h,p,n]
    y_diag[b,c,l,h,p]  = sum_{s<=l} cb[b,c,g(h),l,s] * exp(dA_cumsum[b,h,c,l] - dA_cumsum[b,h,c,s])
                                 * dt[b,h,c,s] * x[b,cQ+s,h,p]
    out[b,cQ+l,h,p]    = y_off + y_diag

Output layout is (B, S, H, P) FP32.

Payload layout (little endian): 8 x uint64 header [B, S, H, P, G, N, Q, NC] followed by
x[B*S*H*P], cb[B*NC*G*Q*Q], dA_cumsum[B*H*NC*Q], C[B*S*G*N], prev_states[B*NC*H*P*N],
dt[B*H*NC*Q] as FP32.
Output: out[B*S*H*P] FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 8


def _dims(spec):
    b, s, h, p, g, n, q = spec["shapes"]
    return b, s, h, p, g, n, q


def ssd_chunk_scan_ref(x32, cb32, dA_cumsum, c32, ps32, dt32, n_groups):
    """Benchmark-local reference (mamba2_reference.py:98-157), FP32 throughout."""
    b, S, h, p = x32.shape
    _, _, c, L = dA_cumsum.shape
    n = c32.shape[-1]
    heads_per_group = h // n_groups

    x_chunked = x32.float().reshape(b, c, L, h, p)
    C_chunked = c32.float().reshape(b, c, L, n_groups, n)
    C_heads = C_chunked[:, :, :, torch.arange(h) // heads_per_group, :]

    dA = dA_cumsum.float().permute(0, 2, 3, 1)  # [B, C, L, H]

    y_off = torch.einsum("bclhn,bchpn->bclhp", C_heads, ps32.float())
    y_off = y_off * torch.exp(dA).unsqueeze(-1)

    cb_heads = cb32.float()[:, :, torch.arange(h) // heads_per_group, :, :]
    dA_l = dA_cumsum.float().unsqueeze(-1)  # [B, H, C, L, 1]
    dA_s = dA_cumsum.float().unsqueeze(-2)  # [B, H, C, 1, L]
    decay = torch.exp(dA_l - dA_s)
    mask = torch.tril(torch.ones(L, L, dtype=torch.bool))
    decay = decay.masked_fill(~mask, 0.0)
    decay = decay.permute(0, 2, 1, 3, 4)  # [B, C, H, L, L]

    dt_s = dt32.float().permute(0, 2, 1, 3).unsqueeze(-2)  # [B, C, H, 1, L]
    lcb = cb_heads * decay * dt_s
    y_diag = torch.einsum("bchls,bcshp->bclhp", lcb, x_chunked)

    out = (y_off + y_diag).reshape(b, S, h, p)
    return out


def generate(spec, seed=42):
    b, s, h, p, g, n, q = _dims(spec)
    nc = s // q
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        x = torch.randn(b, s, h, p, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        cb = torch.randn(b, nc, g, q, q, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        dA = -torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).cumsum(-1)
        c = torch.randn(b, s, g, n, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        ps = torch.randn(b, nc, h, p, n, generator=gen, dtype=torch.float32) * 0.1
        dt = torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1 + 0.01
    elif mode == "zero":
        x = torch.zeros(b, s, h, p, dtype=src_dtype)
        cb = torch.zeros(b, nc, g, q, q, dtype=src_dtype)
        dA = -torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).cumsum(-1)
        c = torch.zeros(b, s, g, n, dtype=src_dtype)
        ps = torch.randn(b, nc, h, p, n, generator=gen, dtype=torch.float32) * 0.1
        dt = torch.rand(b, h, nc, q, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1 + 0.01
    elif mode == "constant":
        x = torch.full((b, s, h, p), 1.0, dtype=src_dtype)
        cb = torch.full((b, nc, g, q, q), 0.5, dtype=src_dtype)
        dA = torch.full((b, h, nc, q), -0.5, dtype=torch.float32).cumsum(-1)
        c = torch.full((b, s, g, n), 0.5, dtype=src_dtype)
        ps = torch.full((b, nc, h, p, n), 0.5, dtype=torch.float32)
        dt = torch.full((b, h, nc, q), 0.05, dtype=torch.float32)
    else:
        raise ValueError(mode)
    x32, cb32, c32, dt32 = x.float(), cb.float(), c.float(), dt.float()
    out = ssd_chunk_scan_ref(x32, cb32, dA, c32, ps, dt32, g)
    header = struct.pack("<8Q", b, s, h, p, g, n, q, nc)
    payload = (
        header
        + x32.contiguous().numpy().tobytes()
        + cb32.contiguous().numpy().tobytes()
        + dA.contiguous().numpy().tobytes()
        + c32.contiguous().numpy().tobytes()
        + ps.contiguous().numpy().tobytes()
        + dt32.contiguous().numpy().tobytes()
    )
    return payload, out.reshape(-1).tolist()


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

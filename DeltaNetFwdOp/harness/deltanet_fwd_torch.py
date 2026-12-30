"""Trusted golden reference for TileOps DeltaNetFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 workloads/linear_attention.py::DeltaNetFwdWorkload:
``q, k, v = torch.randn(...) * 0.1``, ``beta = torch.rand(...) * 0.5`` drawn in the
manifest dtype (float16) and upcast to FP32 for the bare-metal ABI. The expected
outputs are computed on CPU in FP32 with the chunkwise procedure of
benchmarks/ops/bench_deltanet.py::_differentiable_fwd / kernels/deltanet/*:

    per chunk c (rows K_c, V_c, q_c, beta_c), state h (FP32, initially 0):
        G    = K_c K_c^T
        P    = strict_lower(-diag(beta_c) G)              (i > j, else 0)
        Ainv = sum_{r<C} P^r   (ceil(log2 C) doubling rounds: S += P S; P = P P)
        w    = Ainv (beta_c K_c)        u = Ainv (beta_c V_c)
        v_new = u - w h                 h' = h + K_c^T v_new
        o_c  = q_c h + tril(q_c K_c^T, 0) v_new

TileOps requires S % C == 0. For S not a multiple of C the last chunk is treated as
zero padded (k = v = q = beta = 0 on rows >= S); rows only depend on earlier rows of
the same chunk, so the real rows are exactly the unpadded computation. NC = ceil(S/C)
states S[0..NC] are emitted (S[0] = 0).

Payload layout (little endian): 6 x uint64 header [B, H, S, DK, DV, C] followed by
q[B*H*S*DK], k[B*H*S*DK], v[B*H*S*DV] and beta[B*H*S] as FP32.
Output (one FP32 buffer): o[B,H,S,DV], S[B,H,NC+1,DK,DV], Aw[B,H,S,C], Au[B,H,S,C],
w[B,H,S,DK], u[B,H,S,DV] flattened in that order. Aw = Au = Ainv (per chunk rows).
"""

import math
import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 6


def _dims(spec):
    b, h, s, dk, dv, c = spec["shapes"]
    return b, h, s, dk, dv, c


def rounds_for(c):
    """Doubling rounds so that sum_{i<2^r} P^i covers all r < C (exact for nilpotent P)."""
    return max(0, int(math.ceil(math.log2(c)))) if c > 1 else 0


def reference(q, k, v, beta, c):
    """FP32 chunkwise forward. q,k [B,H,S,DK], v [B,H,S,DV], beta [B,H,S] (FP32 tensors)."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = -(-S // c)
    rounds = rounds_for(c)
    h = q.new_zeros(B, H, DK, DV)
    states = [h]
    o_chunks, aw_chunks, au_chunks, w_chunks, u_chunks = [], [], [], [], []
    strict = torch.ones(c, c, dtype=torch.bool).tril(-1)
    causal = torch.ones(c, c, dtype=torch.bool).tril(0)
    for ci in range(NC):
        lo, hi = ci * c, min((ci + 1) * c, S)
        n = hi - lo
        qc = q.new_zeros(B, H, c, DK)
        kc = q.new_zeros(B, H, c, DK)
        vc = q.new_zeros(B, H, c, DV)
        bc = q.new_zeros(B, H, c)
        qc[:, :, :n] = q[:, :, lo:hi]
        kc[:, :, :n] = k[:, :, lo:hi]
        vc[:, :, :n] = v[:, :, lo:hi]
        bc[:, :, :n] = beta[:, :, lo:hi]
        gram = torch.matmul(kc, kc.transpose(-1, -2))
        p = torch.where(strict, -(bc.unsqueeze(-1) * gram), torch.zeros((), dtype=q.dtype))
        ainv = torch.eye(c, dtype=q.dtype)
        pp = p
        for _ in range(rounds):
            ainv = ainv + torch.matmul(pp, ainv)
            pp = torch.matmul(pp, pp)
        kb = kc * bc.unsqueeze(-1)
        vb = vc * bc.unsqueeze(-1)
        w = torch.matmul(ainv, kb)
        u = torch.matmul(ainv, vb)
        v_new = u - torch.matmul(w, h)
        attn = torch.where(causal, torch.matmul(qc, kc.transpose(-1, -2)), torch.zeros((), dtype=q.dtype))
        o = torch.matmul(qc, h) + torch.matmul(attn, v_new)
        h = h + torch.matmul(kc.transpose(-1, -2), v_new)
        o_chunks.append(o[:, :, :n])
        aw_chunks.append(ainv[:, :, :n])
        au_chunks.append(ainv[:, :, :n])
        w_chunks.append(w[:, :, :n])
        u_chunks.append(u[:, :, :n])
        states.append(h)
    return dict(
        o=torch.cat(o_chunks, dim=2),
        S=torch.stack(states, dim=2),
        Aw=torch.cat(aw_chunks, dim=2),
        Au=torch.cat(au_chunks, dim=2),
        w=torch.cat(w_chunks, dim=2),
        u=torch.cat(u_chunks, dim=2),
    )


def output_count(b, h, s, dk, dv, c):
    nc = -(-s // c)
    return b * h * (s * dv + (nc + 1) * dk * dv + 2 * s * c + s * dk + s * dv)


def generate(spec, seed=42):
    b, h, s, dk, dv, c = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        q = (torch.randn(b, h, s, dk, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        k = (torch.randn(b, h, s, dk, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        v = (torch.randn(b, h, s, dv, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
    elif mode == "zero":
        q = torch.zeros(b, h, s, dk, dtype=src_dtype)
        k = torch.zeros(b, h, s, dk, dtype=src_dtype)
        v = torch.zeros(b, h, s, dv, dtype=src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
    elif mode == "constant":
        # Same scale as the random mode (|q|,|k|,|v| = 0.1, beta = 0.25): keeps
        # beta*|k|^2*DK < 1 so the chunk inverse stays well conditioned.
        q = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        k = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        v = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
        beta = torch.full((b, h, s), 0.25, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32, beta32 = q.float(), k.float(), v.float(), beta.float()
    ref = reference(q32, k32, v32, beta32, c)
    header = struct.pack("<6Q", b, h, s, dk, dv, c)
    payload = header + q32.numpy().tobytes() + k32.numpy().tobytes()
    payload += v32.numpy().tobytes() + beta32.numpy().tobytes()
    expected = (
        ref["o"].reshape(-1).tolist()
        + ref["S"].reshape(-1).tolist()
        + ref["Aw"].reshape(-1).tolist()
        + ref["Au"].reshape(-1).tolist()
        + ref["w"].reshape(-1).tolist()
        + ref["u"].reshape(-1).tolist()
    )
    assert len(expected) == output_count(b, h, s, dk, dv, c)
    return payload, expected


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

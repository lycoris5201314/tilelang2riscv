"""Trusted golden reference for TileOps GLAFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 workloads/linear_attention.py::GLAChunkwiseWorkload:
``q, k, v = torch.randn(...) * 0.1`` and ``g = -torch.rand(...)`` (per-channel
log-forget gates, bench ``-rand``) drawn in the manifest dtype (float16) and
upcast to FP32 for the bare-metal ABI. The expected outputs are computed on CPU in
FP32 with the chunkwise procedure of benchmarks/ops/bench_gla_chunkwise.py::
gla_fwd_chunked_torch (``initial_state = None``, ``scale = K ** -0.5``,
``output_final_state = True``):

    g_cum = chunk-local cumsum(g)         h = 0  (FP32, [B, H, K, V])
    per chunk c (rows q_c, k_c, v_c, g_c):
        q_gated   = q_c * exp(g_c)                    (q already scaled)
        o_inter   = q_gated . h                       [C, V]
        k_ungated = k_c * exp(-g_c)
        A         = (q_gated . k_ungated^T) * tril    [C, C], j <= i else 0
        o_intra   = A . v_c                           [C, V]
        o_c       = o_inter + o_intra
        h         = h * exp(g_last)[k] + (k_c * exp(g_last - g_c))^T . v_c

TileOps requires T % C == 0. Outputs: o[B, T, H, V] and final_state[B, H, K, V]
(FP32; the manifest says ``same_as(q)`` but the kernel keeps ``_h_out`` in FP32).

Payload layout (little endian): 6 x uint64 header [B, T, H, K, V, C] followed by
q[B*T*H*K], k[B*T*H*K], v[B*T*H*V], g[B*T*H*K] as FP32 (BTHD, contiguous).
Output (one FP32 buffer): o[B*T*H*V] then final_state[B*H*K*V].
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 6


def _dims(spec):
    b, t, h, k, v, c = spec["shapes"]
    return b, t, h, k, v, c


def reference(q, k, v, g, c):
    """FP32 chunkwise GLA forward (gla_fwd_chunked_torch, initial_state=None).

    q, k, g [B, T, H, K]; v [B, T, H, V] (FP32 tensors). Returns (o, final_state).
    """
    B, T, H, K = q.shape
    V = v.shape[-1]
    NC = T // c
    scale = K ** -0.5
    qs = q * scale
    g_cum = g.reshape(B, NC, c, H, K).cumsum(dim=2).reshape(B, T, H, K)
    h = q.new_zeros(B, H, K, V)
    mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.float32))
    o_chunks = []
    for ci in range(NC):
        sl = slice(ci * c, (ci + 1) * c)
        qc, kc, vc = qs[:, sl], k[:, sl], v[:, sl]
        gc = g_cum[:, sl]
        g_last = gc[:, -1:, :, :]
        q_gated = qc * torch.exp(gc)
        o_inter = torch.einsum("bthk,bhkv->bthv", q_gated, h)
        k_ungated = kc * torch.exp(-gc)
        attn = torch.einsum("bihk,bjhk->bhij", q_gated, k_ungated)
        attn = attn * mask
        o_intra = torch.einsum("bhij,bjhv->bihv", attn, vc)
        o_chunks.append(o_inter + o_intra)
        k_adj = kc * torch.exp(g_last - gc)
        h = h * torch.exp(g_last).permute(0, 2, 3, 1).squeeze(-1).unsqueeze(-1)
        h = h + torch.einsum("bthk,bthv->bhkv", k_adj, vc)
    return torch.cat(o_chunks, dim=1), h


def output_count(b, t, h, k, v, c):
    return b * t * h * v + b * h * k * v


def generate(spec, seed=42):
    b, t, h, k, v, c = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        q = (torch.randn(b, t, h, k, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        k_ = (torch.randn(b, t, h, k, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        v_ = (torch.randn(b, t, h, v, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        g = (-torch.rand(b, t, h, k, generator=gen, dtype=torch.float32)).to(src_dtype)
    elif mode == "zero":
        q = torch.zeros(b, t, h, k, dtype=src_dtype)
        k_ = torch.zeros(b, t, h, k, dtype=src_dtype)
        v_ = torch.zeros(b, t, h, v, dtype=src_dtype)
        g = (-torch.rand(b, t, h, k, generator=gen, dtype=torch.float32)).to(src_dtype)
    elif mode == "constant":
        # Same scale as the random mode (|q|,|k|,|v| = 0.1, g = -0.5): keeps the
        # intra-chunk attention and the exp() terms in a benign range.
        q = torch.full((b, t, h, k), 0.1, dtype=src_dtype)
        k_ = torch.full((b, t, h, k), 0.1, dtype=src_dtype)
        v_ = torch.full((b, t, h, v), 0.1, dtype=src_dtype)
        g = torch.full((b, t, h, k), -0.5, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32, g32 = q.float(), k_.float(), v_.float(), g.float()
    o, final = reference(q32, k32, v32, g32, c)
    header = struct.pack("<6Q", b, t, h, k, v, c)
    payload = header + q32.contiguous().numpy().tobytes() + k32.contiguous().numpy().tobytes()
    payload += v32.contiguous().numpy().tobytes() + g32.contiguous().numpy().tobytes()
    expected = o.reshape(-1).tolist() + final.reshape(-1).tolist()
    assert len(expected) == output_count(b, t, h, k, v, c)
    return payload, expected


def compare(raw, expected, tolerance):
    if len(raw) != 4 * len(expected):
        return VerifyResult(False, None, None, {"bytes": len(raw), "expected": 4 * len(expected)})
    absolute = relative = 0.0
    for i, (val, ref) in enumerate(zip(struct.unpack(f"<{len(expected)}f", raw), expected)):
        if val != val or ref != ref:  # NaN on either side
            return VerifyResult(False, None, None, {"nonfinite_at": i, "value": val})
        err = abs(val - ref)
        absolute = max(absolute, err)
        relative = max(relative, err / max(abs(ref), 1e-30))
        if err > tolerance["atol"] + tolerance["rtol"] * abs(ref):
            return VerifyResult(False, absolute, relative, {"index": i, "value": val, "expected": ref})
    return VerifyResult(True, absolute, relative)

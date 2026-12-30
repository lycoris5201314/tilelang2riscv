"""Trusted golden reference for TileOps GLABwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_gla_chunkwise.py::test_gla_bwd_bench:
``q, k, v, do = torch.randn(...) * 0.1`` and ``g = -torch.rand(...)`` drawn in the manifest
dtype (float16) and upcast to FP32 for the bare-metal ABI; ``h = fwd.kernel._h_out`` is the
FP32 ``[B, NC+1, H, K, V]`` tensor of per-chunk input states produced by the FP32 forward
reference (``gla_fwd_chunked_torch``, ``initial_state = None``, ``scale = K ** -0.5``), and
``dht`` is an FP32 zero tensor ``[B, H, K, V]``. The expected gradients are the CPU FP32
autograd gradients of ``gla_fwd_chunked_torch`` (``gla_autograd_bwd_torch``): the loss is
``(o * do).sum()`` so ``dht`` carries no contribution (it is zero by construction).

Outputs (all FP32): dq[B, T, H, K], dk[B, T, H, K], dv[B, T, H, V], dg[B, T, H, K].

Payload layout (little endian): 6 x uint64 header [B, T, H, K, V, C] followed by
q[B*T*H*K], k[B*T*H*K], v[B*T*H*V], g[B*T*H*K], h[B*(T//C+1)*H*K*V], do[B*T*H*V],
dht[B*H*K*V] as FP32 (BTHD, contiguous). Output (one FP32 buffer): dq, dk, dv, dg.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 6


def _dims(spec):
    b, t, h, k, v, c = spec["shapes"]
    return b, t, h, k, v, c


def gla_fwd_chunked_torch(q, k, v, g, chunk_size, scale=None):
    """Fully differentiable chunked GLA forward in float32 (TileOps verbatim)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    BC = chunk_size
    NC = T // BC
    if scale is None:
        scale = K ** -0.5
    q = q.float() * scale
    k = k.float()
    v = v.float()
    g = g.float()
    g_cum = g.reshape(B, NC, BC, H, K).cumsum(dim=2).reshape(B, T, H, K)
    h = q.new_zeros(B, H, K, V)
    mask = torch.tril(torch.ones(BC, BC, device=q.device, dtype=torch.float32))
    o_chunks = []
    for c in range(NC):
        sl = slice(c * BC, (c + 1) * BC)
        qc = q[:, sl, :, :]
        kc = k[:, sl, :, :]
        vc = v[:, sl, :, :]
        gc = g_cum[:, sl, :, :]
        g_last = gc[:, -1:, :, :]
        q_gated = qc * torch.exp(gc)
        o_inter = torch.einsum("bthk,bhkv->bthv", q_gated, h)
        k_ungated = kc * torch.exp(-gc)
        A = torch.einsum("bihk,bjhk->bhij", q_gated, k_ungated)
        A = A * mask.unsqueeze(0).unsqueeze(0)
        o_intra = torch.einsum("bhij,bjhv->bihv", A, vc)
        o_chunks.append(o_inter + o_intra)
        k_adj = kc * torch.exp(g_last - gc)
        h = h * torch.exp(g_last).permute(0, 2, 3, 1).squeeze(-1).unsqueeze(-1)
        h = h + torch.einsum("bthk,bthv->bhkv", k_adj, vc)
    return torch.cat(o_chunks, dim=1)


def forward_states(q, k, v, g, c):
    """FP32 chunkwise GLA forward returning every per-chunk input state h[B, NC+1, H, K, V]
    (the forward kernel's ``_h_out``: h[:, ci] is the state entering chunk ci)."""
    B, T, H, K = q.shape
    V = v.shape[-1]
    NC = T // c
    scale = K ** -0.5
    qs = q * scale
    g_cum = g.reshape(B, NC, c, H, K).cumsum(dim=2).reshape(B, T, H, K)
    h = q.new_zeros(B, H, K, V)
    states = [h.clone()]
    for ci in range(NC):
        sl = slice(ci * c, (ci + 1) * c)
        kc, vc, gc = k[:, sl], v[:, sl], g_cum[:, sl]
        k_adj = kc * torch.exp(gc[:, -1:, :, :] - gc)
        h = h * torch.exp(gc[:, -1:, :, :]).permute(0, 2, 3, 1).squeeze(-1).unsqueeze(-1)
        h = h + torch.einsum("bthk,bthv->bhkv", k_adj, vc)
        states.append(h.clone())
    return torch.stack(states, dim=1)


def reference(q, k, v, g, h, do, dht, c):
    """FP32 GLA backward gradients (dq, dk, dv, dg) = autograd of gla_fwd_chunked_torch
    on loss (o * do).sum(); dht must be zero (the autograd loss has no final-state term)."""
    assert (dht == 0).all(), "reference golden (autograd on o only) requires dht = 0"
    K = q.shape[-1]
    q_ = q.detach().requires_grad_(True)
    k_ = k.detach().requires_grad_(True)
    v_ = v.detach().requires_grad_(True)
    g_ = g.detach().requires_grad_(True)
    o = gla_fwd_chunked_torch(q_, k_, v_, g_, c, scale=K ** -0.5)
    loss = (o * do).sum()
    dq, dk, dv, dg = torch.autograd.grad(loss, [q_, k_, v_, g_])
    return dq, dk, dv, dg


def output_count(b, t, h, k, v, c):
    return b * t * h * (3 * k + v)


def input_count(b, t, h, k, v, c):
    return b * t * h * (3 * k + 2 * v) + b * (t // c + 1) * h * k * v + b * h * k * v


def generate(spec, seed=42):
    torch.set_num_threads(1)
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
        do = (torch.randn(b, t, h, v, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
    elif mode == "zero":
        q = torch.zeros(b, t, h, k, dtype=src_dtype)
        k_ = torch.zeros(b, t, h, k, dtype=src_dtype)
        v_ = torch.zeros(b, t, h, v, dtype=src_dtype)
        g = (-torch.rand(b, t, h, k, generator=gen, dtype=torch.float32)).to(src_dtype)
        do = torch.zeros(b, t, h, v, dtype=src_dtype)
    elif mode == "constant":
        # Same scale as the random mode (|q|,|k|,|v|,|do| = 0.1, g = -0.5): keeps the
        # intra-chunk attention and the exp() terms in a benign range.
        q = torch.full((b, t, h, k), 0.1, dtype=src_dtype)
        k_ = torch.full((b, t, h, k), 0.1, dtype=src_dtype)
        v_ = torch.full((b, t, h, v), 0.1, dtype=src_dtype)
        g = torch.full((b, t, h, k), -0.5, dtype=src_dtype)
        do = torch.full((b, t, h, v), 0.1, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32, g32, do32 = q.float(), k_.float(), v_.float(), g.float(), do.float()
    h32 = forward_states(q32, k32, v32, g32, c)
    dht32 = torch.zeros(b, h, k, v, dtype=torch.float32)
    dq, dk, dv, dg = reference(q32, k32, v32, g32, h32, do32, dht32, c)
    header = struct.pack("<6Q", b, t, h, k, v, c)
    payload = header + q32.contiguous().numpy().tobytes() + k32.contiguous().numpy().tobytes()
    payload += v32.contiguous().numpy().tobytes() + g32.contiguous().numpy().tobytes()
    payload += h32.contiguous().numpy().tobytes() + do32.contiguous().numpy().tobytes()
    payload += dht32.contiguous().numpy().tobytes()
    assert len(payload) == 48 + 4 * input_count(b, t, h, k, v, c)
    expected = (dq.reshape(-1).tolist() + dk.reshape(-1).tolist()
                + dv.reshape(-1).tolist() + dg.reshape(-1).tolist())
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

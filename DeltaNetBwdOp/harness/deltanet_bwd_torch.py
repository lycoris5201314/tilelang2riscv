"""Trusted golden reference for TileOps DeltaNetBwdOp (f32 ABI).

Forward signature (ops/deltanet.py:146 ``DeltaNetBwdOp``):
    forward(do[B,H,S,DV], q[B,H,S,DK], k[B,H,S,DK], v[B,H,S,DV], beta[B,H,S],
            S[B,H,NC+1,DK,DV], Aw[B,H,S,C], Au[B,H,S,C], w[B,H,S,DK], u[B,H,S,DV])
        -> (dq, dk[B,H,S,DK], dv[B,H,S,DV], dbeta[B,H,S])

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_deltanet.py::test_deltanet_vs_fla_bwd:
``q, k, v, do = torch.randn(...) * 0.1``, ``beta = torch.rand(...) * 0.5`` drawn in the
manifest dtype (float16) and upcast to FP32. The forward-saved tensors S, Aw, Au, w, u
are produced by the FP32 chunkwise forward reference (bench_deltanet.py::_differentiable_fwd)
on the same FP32 inputs, exactly as the deltanet_fwd golden does.

Golden = torch autograd on ``_differentiable_fwd`` with ``loss = sum(o * do)``
(bench_deltanet.py::deltanet_autograd_bwd_torch), computed on CPU in FP32.

Payload layout (little endian): 6 x uint64 header [B, H, S, DK, DV, C], then
do[B*H*S*DV], q[B*H*S*DK], k[B*H*S*DK], v[B*H*S*DV], beta[B*H*S],
S[B*H*(NC+1)*DK*DV], Aw[B*H*S*C], Au[B*H*S*C], w[B*H*S*DK], u[B*H*S*DV] as FP32.
Output (one FP32 buffer): dq[B,H,S,DK], dk[B,H,S,DK], dv[B,H,S,DV], dbeta[B,H,S]
flattened in that order.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 6


def _dims(spec):
    b, h, s, dk, dv, c = spec["shapes"]
    return b, h, s, dk, dv, c


def _differentiable_fwd(q, k, v, beta, chunk_size):
    """Fully differentiable chunked forward matching DeltaNet (ungated)."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    BC = chunk_size
    NC = S // BC
    h = q.new_zeros(B, H, DK, DV)
    o_chunks = []
    eye = torch.eye(BC, device=q.device, dtype=torch.float32)
    mask = torch.tril(torch.ones(BC, BC, device=q.device, dtype=torch.float32))
    for c in range(NC):
        sl = slice(c * BC, (c + 1) * BC)
        qc = q[:, :, sl, :].float()
        kc = k[:, :, sl, :].float()
        vc = v[:, :, sl, :].float()
        bc = beta[:, :, sl].float()
        Gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        M = bc.unsqueeze(-1) * Gram
        A = eye + torch.tril(M, diagonal=-1)
        A_inv = torch.linalg.inv(A)
        wc = A_inv @ (kc * bc.unsqueeze(-1))
        uc = A_inv @ (vc * bc.unsqueeze(-1))
        v_new = uc - wc @ h
        o_part = qc @ h
        attn = (qc @ kc.transpose(-2, -1)) * mask
        o_c = o_part + attn @ v_new
        o_chunks.append(o_c)
        h = h + kc.transpose(-2, -1) @ v_new
    return torch.cat(o_chunks, dim=2)


def forward_saved(q, k, v, beta, chunk_size):
    """FP32 chunkwise forward: returns S[NC+1 states], Aw=Au=A_inv rows, w, u."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    BC = chunk_size
    NC = S // BC
    h = q.new_zeros(B, H, DK, DV)
    states = [h]
    aw_c, au_c, w_c, u_c = [], [], [], []
    eye = torch.eye(BC, dtype=q.dtype)
    for c in range(NC):
        sl = slice(c * BC, (c + 1) * BC)
        kc, vc, bc = k[:, :, sl], v[:, :, sl], beta[:, :, sl]
        Gram = kc @ kc.transpose(-2, -1)
        M = bc.unsqueeze(-1) * Gram
        A = eye + torch.tril(M, diagonal=-1)
        A_inv = torch.linalg.inv(A)
        w = A_inv @ (kc * bc.unsqueeze(-1))
        u = A_inv @ (vc * bc.unsqueeze(-1))
        v_new = u - w @ h
        h = h + kc.transpose(-2, -1) @ v_new
        states.append(h)
        aw_c.append(A_inv)
        au_c.append(A_inv)
        w_c.append(w)
        u_c.append(u)
    return (torch.stack(states, dim=2), torch.cat(aw_c, dim=2), torch.cat(au_c, dim=2),
            torch.cat(w_c, dim=2), torch.cat(u_c, dim=2))


def autograd_bwd(do, q, k, v, beta, chunk_size):
    q_ = q.detach().requires_grad_(True)
    k_ = k.detach().requires_grad_(True)
    v_ = v.detach().requires_grad_(True)
    b_ = beta.detach().requires_grad_(True)
    o = _differentiable_fwd(q_, k_, v_, b_, chunk_size)
    loss = (o * do).sum()
    return torch.autograd.grad(loss, [q_, k_, v_, b_])


def output_count(b, h, s, dk, dv, c):
    return b * h * (s * dk + s * dk + s * dv + s)


def input_count(b, h, s, dk, dv, c):
    nc = s // c
    bh = b * h
    return (bh * s * dv  # do
            + bh * s * dk  # q
            + bh * s * dk  # k
            + bh * s * dv  # v
            + bh * s       # beta
            + bh * (nc + 1) * dk * dv  # S
            + bh * s * c   # Aw
            + bh * s * c   # Au
            + bh * s * dk  # w
            + bh * s * dv)  # u


def generate(spec, seed=42):
    torch.set_num_threads(1)
    b, h, s, dk, dv, c = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))

    def r(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.float32) * 0.1

    if mode == "random":
        q = r(b, h, s, dk).to(src_dtype)
        k = r(b, h, s, dk).to(src_dtype)
        v = r(b, h, s, dv).to(src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
        do = r(b, h, s, dv).to(src_dtype)
    elif mode == "zero":
        # q = k = v = do = 0: every gradient must be exactly 0; beta stays random so the
        # forward-saved tensors are still non-trivial (Aw = Au = I rows).
        q = torch.zeros(b, h, s, dk, dtype=src_dtype)
        k = torch.zeros(b, h, s, dk, dtype=src_dtype)
        v = torch.zeros(b, h, s, dv, dtype=src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
        do = torch.zeros(b, h, s, dv, dtype=src_dtype)
    elif mode == "constant":
        # Same scale as the random mode (|q|,|k|,|v|,|do| = 0.1, beta = 0.25): keeps
        # beta*|k|^2*DK < 1 so the chunk inverse stays well conditioned.
        q = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        k = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        v = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
        beta = torch.full((b, h, s), 0.25, dtype=src_dtype)
        do = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32, beta32, do32 = q.float(), k.float(), v.float(), beta.float(), do.float()
    S, Aw, Au, w, u = forward_saved(q32, k32, v32, beta32, c)
    gdq, gdk, gdv, gdbeta = autograd_bwd(do32, q32, k32, v32, beta32, c)
    header = struct.pack("<6Q", b, h, s, dk, dv, c)
    payload = (header + do32.numpy().tobytes() + q32.numpy().tobytes()
               + k32.numpy().tobytes() + v32.numpy().tobytes() + beta32.numpy().tobytes()
               + S.numpy().tobytes() + Aw.numpy().tobytes() + Au.numpy().tobytes()
               + w.numpy().tobytes() + u.numpy().tobytes())
    assert len(payload) == 48 + 4 * input_count(b, h, s, dk, dv, c)
    expected = (gdq.reshape(-1).tolist() + gdk.reshape(-1).tolist()
                + gdv.reshape(-1).tolist() + gdbeta.reshape(-1).tolist())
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

"""Trusted golden reference for TileOps GatedDeltaNetOp (fwd + autograd bwd, f32 ABI).

GatedDeltaNetOp (TileOPs f34b03f4 tileops/ops/gated_deltanet.py:535) is the composite
autograd wrapper ``forward(q, k, v, g, beta) -> o`` whose ``backward(do)`` yields
``dq, dk, dv, dg, dbeta``. The reference is the benchmark oracle
benchmarks/ops/bench_gated_deltanet.py::_differentiable_fwd (FP32 chunked gated
DeltaRule via the WY representation); the gradients are the per-chunk autograd of
that forward with the reverse state-gradient chain (same oracle as the
already-accepted gated_deltanet_bwd golden):

    per chunk c (gc = chunk-local inclusive cumsum of g, g_last = gc[-1], h = state entering c):
        Gram  = k_c k_c^T            Gamma = exp(gc_i - gc_j)
        M     = diag(beta_c) Gamma Gram      A = I + tril(M, -1)      Ainv = A^-1
        w     = Ainv (beta_c k_c)    u     = Ainv (beta_c v_c)
        v_new = u - (w * exp(gc + g_last)) h
        o_c   = (q_c h) * exp(gc) + ((q_c k_c^T) * Gamma * tril(0)) v_new
        h'    = h * exp(g_last) + (k_c * exp(g_last - gc))^T v_new
    loss_c = <o_c, do_c> + <h', dh_next>   (dh_next = dL/dh' from later chunks, 0 for the last)
    dq, dk, dv, dg, dbeta += grad_c(loss_c);  dh_next <- grad_c(h)
    dg = chunk-local reverse cumsum of d/dgc (the Jacobian of the chunk-local cumsum)

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_gated_deltanet.py
(test_gated_deltanet_vs_fla_fwd / _bwd: ``q, k, v, do = randn * 0.1``, ``g = -rand``,
``beta = rand * 0.5``), drawn in the manifest dtype (float16) and upcast to FP32 for the
bare-metal ABI. Expected outputs are computed on CPU in FP32 (single thread) on those
same f32 inputs. TileOps requires S % C == 0.

Payload layout (little endian): 6 x uint64 header [B, H, S, DK, DV, C] followed by
q[B,H,S,DK], k[B,H,S,DK], v[B,H,S,DV], g[B,H,S], beta[B,H,S], do[B,H,S,DV] as FP32.
Output (one FP32 buffer): o[B,H,S,DV], dq[B,H,S,DK], dk[B,H,S,DK], dv[B,H,S,DV],
dg[B,H,S], dbeta[B,H,S] flattened in that order.
"""

import random
import struct

import torch

from backends.base import VerifyResult

torch.set_num_threads(1)

HEADER = 6


def _dims(spec):
    b, h, s, dk, dv, c = spec["shapes"]
    return b, h, s, dk, dv, c


def forward_states(q, k, v, g, beta, c):
    """FP32 differentiable forward (bench_gated_deltanet.py::_differentiable_fwd).

    q, k [B, H, S, DK]; v [B, H, S, DV]; g, beta [B, H, S]. Returns (o, S) with
    S[B, H, NC + 1, DK, DV] (states entering each chunk plus the final state).
    """
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    BC = c
    NC = S // BC
    g_cum = g.reshape(B, H, NC, BC).cumsum(-1).reshape(B, H, S)
    h = q.new_zeros(B, H, DK, DV)
    states = [h]
    o_chunks = []
    eye = torch.eye(BC, device=q.device, dtype=torch.float32)
    mask = torch.tril(torch.ones(BC, BC, device=q.device, dtype=torch.float32))
    for ci in range(NC):
        sl = slice(ci * BC, (ci + 1) * BC)
        qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        gc, bc = g_cum[:, :, sl], beta[:, :, sl]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        gamma = torch.exp(gc.unsqueeze(-1) - gc.unsqueeze(-2))
        m = bc.unsqueeze(-1) * (gamma * gram)
        a = eye + torch.tril(m, diagonal=-1)
        a_inv = torch.linalg.inv(a)
        w = a_inv @ (kc * bc.unsqueeze(-1))
        u = a_inv @ (vc * bc.unsqueeze(-1))
        g_last = gc[:, :, -1:]
        v_new = u - (w * torch.exp(gc + g_last).unsqueeze(-1)) @ h
        o_part = (qc @ h) * torch.exp(gc).unsqueeze(-1)
        attn = (qc @ kc.transpose(-2, -1)) * gamma * mask
        o_chunks.append(o_part + attn @ v_new)
        k_sc = kc * torch.exp(g_last - gc).unsqueeze(-1)
        h = h * torch.exp(g_last).unsqueeze(-1) + k_sc.transpose(-1, -2) @ v_new
        states.append(h)
    return torch.cat(o_chunks, dim=2).detach(), torch.stack(states, dim=2)


def reference(do, q, k, v, g, beta, c):
    """Per-chunk autograd of the differentiable forward with the reverse dh chain.

    Returns dict(o, dq, dk, dv, dg, dbeta) (FP32). dg is the chunk-local reverse
    cumsum of d/dgc.
    """
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = S // c
    o, s_in = forward_states(q, k, v, g, beta, c)
    q_ = q.detach().requires_grad_(True)
    k_ = k.detach().requires_grad_(True)
    v_ = v.detach().requires_grad_(True)
    g_ = g.detach().requires_grad_(True)
    beta_ = beta.detach().requires_grad_(True)
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.float32))
    g_cum = g_.reshape(B, H, NC, c).cumsum(-1).reshape(B, H, S)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dg = torch.zeros_like(g)
    dbeta = torch.zeros_like(beta)
    dh_next = q.new_zeros(B, H, DK, DV)
    for ci in range(NC - 1, -1, -1):
        sl = slice(ci * c, (ci + 1) * c)
        h = s_in[:, :, ci].detach().requires_grad_(True)
        qc, kc, vc = q_[:, :, sl], k_[:, :, sl], v_[:, :, sl]
        gc, bc = g_cum[:, :, sl], beta_[:, :, sl]
        gram = torch.einsum("bhik,bhjk->bhij", kc, kc)
        gamma = torch.exp(gc.unsqueeze(-1) - gc.unsqueeze(-2))
        m = bc.unsqueeze(-1) * (gamma * gram)
        a = eye + torch.tril(m, diagonal=-1)
        a_inv = torch.linalg.inv(a)
        w = a_inv @ (kc * bc.unsqueeze(-1))
        u = a_inv @ (vc * bc.unsqueeze(-1))
        g_last = gc[:, :, -1:]
        v_new = u - (w * torch.exp(gc + g_last).unsqueeze(-1)) @ h
        o_part = (qc @ h) * torch.exp(gc).unsqueeze(-1)
        attn = (qc @ kc.transpose(-2, -1)) * gamma * mask
        o_c = o_part + attn @ v_new
        k_sc = kc * torch.exp(g_last - gc).unsqueeze(-1)
        h_next = h * torch.exp(g_last).unsqueeze(-1) + k_sc.transpose(-1, -2) @ v_new
        loss = (o_c * do[:, :, sl]).sum() + (h_next * dh_next).sum()
        grads = torch.autograd.grad(loss, [q_, k_, v_, g_, beta_, h])
        dq[:, :, sl] = grads[0][:, :, sl]
        dk[:, :, sl] = grads[1][:, :, sl]
        dv[:, :, sl] = grads[2][:, :, sl]
        dg[:, :, sl] = grads[3][:, :, sl]
        dbeta[:, :, sl] = grads[4][:, :, sl]
        dh_next = grads[5].detach()
    # grads[3] is already dL/dg: autograd passes through the chunk-local cumsum
    # (its Jacobian is the chunk-local reverse cumsum), so no extra transform here.
    return dict(o=o, dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta)


def output_count(b, h, s, dk, dv):
    return b * h * s * (dv + 2 * dk + dv + 2)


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
        g = (-torch.rand(b, h, s, generator=gen, dtype=torch.float32)).to(src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
        do = (torch.randn(b, h, s, dv, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
    elif mode == "zero":
        q = torch.zeros(b, h, s, dk, dtype=src_dtype)
        k = torch.zeros(b, h, s, dk, dtype=src_dtype)
        v = torch.zeros(b, h, s, dv, dtype=src_dtype)
        g = torch.zeros(b, h, s, dtype=src_dtype)
        beta = torch.zeros(b, h, s, dtype=src_dtype)
        do = torch.zeros(b, h, s, dv, dtype=src_dtype)
    elif mode == "constant":
        # Typical magnitudes of the random mode: |q|,|k|,|v|,|do| = 0.1, g = -0.5,
        # beta = 0.25 (keeps beta*|k|^2*DK well below 1, chunk inverse well conditioned).
        q = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        k = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        v = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
        g = torch.full((b, h, s), -0.5, dtype=src_dtype)
        beta = torch.full((b, h, s), 0.25, dtype=src_dtype)
        do = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32 = q.float(), k.float(), v.float()
    g32, beta32, do32 = g.float(), beta.float(), do.float()
    ref = reference(do32, q32, k32, v32, g32, beta32, c)
    header = struct.pack("<6Q", b, h, s, dk, dv, c)
    payload = header + q32.numpy().tobytes() + k32.numpy().tobytes()
    payload += v32.numpy().tobytes() + g32.numpy().tobytes()
    payload += beta32.numpy().tobytes() + do32.numpy().tobytes()
    expected = (
        ref["o"].reshape(-1).tolist()
        + ref["dq"].reshape(-1).tolist()
        + ref["dk"].reshape(-1).tolist()
        + ref["dv"].reshape(-1).tolist()
        + ref["dg"].reshape(-1).tolist()
        + ref["dbeta"].reshape(-1).tolist()
    )
    assert len(expected) == output_count(b, h, s, dk, dv)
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

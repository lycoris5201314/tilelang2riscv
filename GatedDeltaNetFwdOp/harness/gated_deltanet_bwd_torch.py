"""Trusted golden reference for TileOps GatedDeltaNetBwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 benchmarks/ops/bench_gated_deltanet.py::
test_gated_deltanet_vs_fla_bwd: ``q, k, v, do = torch.randn(...) * 0.1``,
``g = -torch.rand(...)``, ``beta = torch.rand(...) * 0.5`` drawn in the manifest dtype
(float16) and upcast to FP32 for the bare-metal ABI. ``S`` is the FP32 chunk-state
tensor produced by the differentiable FP32 forward (bench_gated_deltanet.py::
_differentiable_fwd): S[:, :, c] is the recurrent state entering chunk c (S[0] = 0).

Expected gradients = autograd on the differentiable forward, split per chunk with the
given state S[c] as the chunk input and the reverse state-gradient chain

    per chunk c (gc = chunk-local cumsum(g), g_last = gc[-1], h = S[c]):
        Gram = k_c k_c^T          Gamma = exp(gc_i - gc_j)
        M    = diag(beta_c) Gamma Gram        A = I + tril(M, -1)       Ainv = A^-1
        w    = Ainv (beta_c k_c)   u = Ainv (beta_c v_c)
        v_new = u - (w * exp(gc + g_last)) h
        o_c   = (q_c h) * exp(gc) + ((q_c k_c^T) * Gamma * tril) v_new
        h'    = h * exp(g_last) + (k_c * exp(g_last - gc))^T v_new

    loss_c = <o_c, do_c> + <h', dh_next>       (dh_next = dL/dh' from later chunks, 0 last)
    dq, dk, dv, dg_cum, dbeta += grad_c(loss_c)   dh_next <- grad_c(S[c])
    dg = chunk-local reverse cumsum of dg_cum  (g_cum = chunk-local cumsum of g)

Payload layout (little endian): 6 x uint64 header [B, H, S, DK, DV, C] followed by
do[B*H*S*DV], q[B*H*S*DK], k[B*H*S*DK], v[B*H*S*DV], g[B*H*S], beta[B*H*S] and
S[B*H*(NC+1)*DK*DV] as FP32 (BHSD, contiguous).
Output (one FP32 buffer): dq, dk, dv, dg, dbeta flattened in that order.
"""

import random
import struct

import torch

from backends.base import VerifyResult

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
        h = h * torch.exp(g_last).unsqueeze(-1) + k_sc.transpose(-2, -1) @ v_new
        states.append(h)
    return torch.cat(o_chunks, dim=2), torch.stack(states, dim=2)


def reference(do, q, k, v, g, beta, s_in, c):
    """Per-chunk autograd of the differentiable forward with given chunk states.

    Returns dict(dq, dk, dv, dg, dbeta) (FP32). dg = chunk-local reverse cumsum of dg_cum.
    """
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = S // c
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
        h_next = h * torch.exp(g_last).unsqueeze(-1) + k_sc.transpose(-2, -1) @ v_new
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
    return dict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta)


def reference_cum(do, q, k, v, g, beta, s_in, c):
    """Like reference() but also returns dL/dg_cum (gradient w.r.t. the chunk-local cumsum,
    before its reverse-cumsum Jacobian is applied). Diagnostic for manual_bwd()."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = S // c
    q_ = q.detach().requires_grad_(True)
    k_ = k.detach().requires_grad_(True)
    v_ = v.detach().requires_grad_(True)
    beta_ = beta.detach().requires_grad_(True)
    g_cum_leaf = g.detach().reshape(B, H, NC, c).cumsum(-1).reshape(B, H, S).requires_grad_(True)
    eye = torch.eye(c, device=q.device, dtype=torch.float32)
    mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.float32))
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dg_cum = torch.zeros_like(g)
    dbeta = torch.zeros_like(beta)
    dh_next = q.new_zeros(B, H, DK, DV)
    dhs = []
    for ci in range(NC - 1, -1, -1):
        sl = slice(ci * c, (ci + 1) * c)
        h = s_in[:, :, ci].detach().requires_grad_(True)
        qc, kc, vc = q_[:, :, sl], k_[:, :, sl], v_[:, :, sl]
        gc, bc = g_cum_leaf[:, :, sl], beta_[:, :, sl]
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
        h_next = h * torch.exp(g_last).unsqueeze(-1) + k_sc.transpose(-2, -1) @ v_new
        loss = (o_c * do[:, :, sl]).sum() + (h_next * dh_next).sum()
        grads = torch.autograd.grad(loss, [q_, k_, v_, g_cum_leaf, beta_, h])
        dq[:, :, sl] = grads[0][:, :, sl]
        dk[:, :, sl] = grads[1][:, :, sl]
        dv[:, :, sl] = grads[2][:, :, sl]
        dg_cum[:, :, sl] = grads[3][:, :, sl]
        dbeta[:, :, sl] = grads[4][:, :, sl]
        dh_next = grads[5].detach()
        dhs.append(dh_next.clone())
    dg = dg_cum.reshape(B, H, NC, c).flip(-1).cumsum(-1).flip(-1).reshape(B, H, S)
    return dict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta, dg_cum=dg_cum, dhs=dhs)


def manual_bwd(do, q, k, v, g, beta, s_in, c):
    """Closed-form chunkwise backward (no autograd); used as a self-check of reference()."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = S // c
    g_cum = g.reshape(B, H, NC, c).cumsum(-1).reshape(B, H, S)
    dq = torch.zeros_like(q)
    dk = torch.zeros_like(k)
    dv = torch.zeros_like(v)
    dg_cum = torch.zeros_like(g)
    dbeta = torch.zeros_like(beta)
    mask = torch.tril(torch.ones(c, c, device=q.device, dtype=torch.float32))
    dh_next = q.new_zeros(B, H, DK, DV)
    dhs = []
    for ci in range(NC - 1, -1, -1):
        sl = slice(ci * c, (ci + 1) * c)
        h = s_in[:, :, ci]
        qc, kc, vc = q[:, :, sl], k[:, :, sl], v[:, :, sl]
        do_c = do[:, :, sl]
        gc, bc = g_cum[:, :, sl], beta[:, :, sl]
        gram = kc @ kc.transpose(-2, -1)
        gamma = torch.exp(gc.unsqueeze(-1) - gc.unsqueeze(-2))
        m = bc.unsqueeze(-1) * (gamma * gram)
        a = torch.eye(c, device=q.device) + torch.tril(m, diagonal=-1)
        a_inv = torch.linalg.inv(a)
        w = a_inv @ (kc * bc.unsqueeze(-1))
        u = a_inv @ (vc * bc.unsqueeze(-1))
        e = torch.exp(gc).unsqueeze(-1)
        g_last = gc[:, :, -1:]
        big_e = torch.exp(g_last)
        eg = torch.exp(gc + g_last).unsqueeze(-1)
        es = torch.exp(g_last - gc).unsqueeze(-1)
        k_sc = kc * es
        wh = (w * eg) @ h
        v_new = u - wh
        o_part = (qc @ h) * e
        qk = qc @ kc.transpose(-2, -1)
        attn = qk * gamma * mask
        # --- o = o_part + attn @ v_new ---
        d_v_new = attn.transpose(-2, -1) @ do_c
        d_attn = do_c @ v_new.transpose(-2, -1)
        dq_c = (do_c * e) @ h.transpose(-2, -1)
        dh = (qc * e).transpose(-2, -1) @ do_c
        dqk = d_attn * gamma * mask
        dq_c = dq_c + dqk @ kc
        dk_c = dqk.transpose(-2, -1) @ qc
        d_gamma = d_attn * qk * mask
        t = d_gamma * gamma
        dg_c = t.sum(-1) - t.sum(-2)
        # --- h' = h * E + k_sc^T @ v_new ---
        dh = dh + dh_next * big_e.unsqueeze(-1)
        d_v_new = d_v_new + k_sc @ dh_next
        d_ksc = v_new @ dh_next.transpose(-2, -1)
        dk_c = dk_c + d_ksc * es
        u_es = (d_ksc * k_sc).sum(-1)
        d_e_last = (dh_next * h).sum((-1, -2)).unsqueeze(-1) * big_e
        # --- v_new = u - (w * eg) @ h ---
        du_c = d_v_new
        dweg = -d_v_new @ h.transpose(-2, -1)
        dh = dh - (w * eg).transpose(-2, -1) @ d_v_new
        dw_c = dweg * eg
        # eg_i = exp(gc_i + g_last): d wh[i,v] / d gc_i = wh[i,v]  (no division)
        u_eg = -((d_v_new * wh).sum(-1))
        # --- o_part = (q h) * e :  d o_part[i,v] / d gc_i = o_part[i,v]
        dg_c = dg_c + (do_c * o_part).sum(-1)
        dg_c = dg_c + u_eg - u_es
        # --- w, u = Ainv @ (beta k), Ainv @ (beta v) ---
        d_a_inv = dw_c @ (kc * bc.unsqueeze(-1)).transpose(-2, -1) + du_c @ (vc * bc.unsqueeze(-1)).transpose(-2, -1)
        # d(A^-1) = -A^-1 dA A^-1  =>  dL/dA = -A^-T (dL/dA^-1) A^-T
        a_inv_t = a_inv.transpose(-2, -1)
        d_a = -(a_inv_t @ d_a_inv @ a_inv_t)
        d_m = torch.tril(d_a, diagonal=-1)
        d_gram = d_m * bc.unsqueeze(-1) * gamma
        dk_c = dk_c + (d_gram + d_gram.transpose(-2, -1)) @ kc
        dbeta_c = (d_m * gamma * gram).sum(-1)
        d_gamma2 = d_m * bc.unsqueeze(-1) * gram
        t2 = d_gamma2 * gamma
        dg_c = dg_c + t2.sum(-1) - t2.sum(-2)
        dk_c = dk_c + (a_inv.transpose(-2, -1) @ dw_c) * bc.unsqueeze(-1)
        dbeta_c = dbeta_c + ((a_inv.transpose(-2, -1) @ dw_c) * kc).sum(-1)
        dv_c = (a_inv.transpose(-2, -1) @ du_c) * bc.unsqueeze(-1)
        dbeta_c = dbeta_c + ((a_inv.transpose(-2, -1) @ du_c) * vc).sum(-1)
        # --- g_last terms (g_last = gc[-1]) ---
        dg_last = u_es.sum(-1, keepdim=True) + d_e_last + u_eg.sum(-1, keepdim=True)
        dg_c = torch.cat([dg_c[:, :, :-1], dg_c[:, :, -1:] + dg_last], dim=-1)
        dq[:, :, sl] = dq_c
        dk[:, :, sl] = dk_c
        dv[:, :, sl] = dv_c
        dg_cum[:, :, sl] = dg_c
        dbeta[:, :, sl] = dbeta_c
        dh_next = dh
        dhs.append(dh.clone())
    dg = dg_cum.reshape(B, H, NC, c).flip(-1).cumsum(-1).flip(-1).reshape(B, H, S)
    return dict(dq=dq, dk=dk, dv=dv, dg=dg, dbeta=dbeta, dg_cum=dg_cum, dhs=dhs)


def _count(b, h, s, dk, dv, c):
    return b * h * (2 * s * dk + s * dv + 2 * s)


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
        q = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        k = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        v = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
        g = torch.full((b, h, s), -0.5, dtype=src_dtype)
        beta = torch.full((b, h, s), 0.25, dtype=src_dtype)
        do = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
    else:
        raise ValueError(mode)
    q32, k32, v32 = q.float(), k.float(), v.float()
    g32, b32, do32 = g.float(), beta.float(), do.float()
    _, s_ref = forward_states(q32, k32, v32, g32, b32, c)
    ref = reference(do32, q32, k32, v32, g32, b32, s_ref, c)
    header = struct.pack("<6Q", b, h, s, dk, dv, c)
    payload = header + do32.numpy().tobytes() + q32.numpy().tobytes() + k32.numpy().tobytes()
    payload += v32.numpy().tobytes() + g32.numpy().tobytes() + b32.numpy().tobytes()
    payload += s_ref.numpy().tobytes()
    expected = (
        ref["dq"].reshape(-1).tolist()
        + ref["dk"].reshape(-1).tolist()
        + ref["dv"].reshape(-1).tolist()
        + ref["dg"].reshape(-1).tolist()
        + ref["dbeta"].reshape(-1).tolist()
    )
    assert len(expected) == _count(b, h, s, dk, dv, c)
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

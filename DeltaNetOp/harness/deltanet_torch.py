"""Golden reference for TileOps DeltaNetOp (fwd + bwd, f32 ABI).

Reference = f32 forward (_differentiable_fwd, bench_deltanet.py:29-60) followed by
torch.autograd.grad of loss = sum(o * do). This module also carries a hand-written
backward (the DeltaNetBwdOp kernel math) used ONLY to cross-check the autograd golden.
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
    return max(0, int(math.ceil(math.log2(c)))) if c > 1 else 0


def forward(q, k, v, beta, c):
    """Differentiable chunkwise forward (golden). Returns dict with o and saved tensors."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = -(-S // c)
    rounds = rounds_for(c)
    h = q.new_zeros(B, H, DK, DV)
    states = [h]
    outs, awl, aul, wl, ul = [], [], [], [], []
    strict = torch.ones(c, c, dtype=torch.bool).tril(-1)
    causal = torch.ones(c, c, dtype=torch.bool).tril(0)
    for ci in range(NC):
        lo, hi = ci * c, min((ci + 1) * c, S)
        n = hi - lo
        qc = q.new_zeros(B, H, c, DK); qc[:, :, :n] = q[:, :, lo:hi]
        kc = q.new_zeros(B, H, c, DK); kc[:, :, :n] = k[:, :, lo:hi]
        vc = q.new_zeros(B, H, c, DV); vc[:, :, :n] = v[:, :, lo:hi]
        bc = q.new_zeros(B, H, c); bc[:, :, :n] = beta[:, :, lo:hi]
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
        outs.append(o[:, :, :n])
        awl.append(ainv[:, :, :n]); aul.append(ainv[:, :, :n])
        wl.append(w[:, :, :n]); ul.append(u[:, :, :n])
        states.append(h)
    return dict(o=torch.cat(outs, dim=2), Aw=torch.cat(awl, dim=2), Au=torch.cat(aul, dim=2),
                w=torch.cat(wl, dim=2), u=torch.cat(ul, dim=2), S=torch.stack(states, dim=2),
                NC=NC)


def backward_manual(q, k, v, beta, do, c):
    """Hand-written chunkwise backward (DeltaNetBwdOp math) on the FP32 inputs.
    Used only as a cross-check of the autograd golden; not used by generate()."""
    B, H, S, DK = q.shape
    DV = v.shape[-1]
    NC = -(-S // c)
    rounds = rounds_for(c)
    strict = torch.ones(c, c, dtype=torch.bool).tril(-1)
    causal = torch.ones(c, c, dtype=torch.bool).tril(0)
    dq = torch.zeros_like(q); dk = torch.zeros_like(k); dv = torch.zeros_like(v); dbeta = torch.zeros_like(beta)
    # forward pass saving per-chunk quantities
    hs = q.new_zeros(B, H, DK, DV)
    saved = []
    for ci in range(NC):
        lo, hi = ci * c, min((ci + 1) * c, S)
        n = hi - lo
        qc = q.new_zeros(B, H, c, DK); qc[:, :, :n] = q[:, :, lo:hi]
        kc = q.new_zeros(B, H, c, DK); kc[:, :, :n] = k[:, :, lo:hi]
        vc = q.new_zeros(B, H, c, DV); vc[:, :, :n] = v[:, :, lo:hi]
        bc = q.new_zeros(B, H, c); bc[:, :, :n] = beta[:, :, lo:hi]
        doc = q.new_zeros(B, H, c, DV); doc[:, :, :n] = do[:, :, lo:hi]
        gram = torch.matmul(kc, kc.transpose(-1, -2))
        p = torch.where(strict, -(bc.unsqueeze(-1) * gram), torch.zeros((), dtype=q.dtype))
        ainv = torch.eye(c, dtype=q.dtype)
        pp = p
        for _ in range(rounds):
            ainv = ainv + torch.matmul(pp, ainv)
            pp = torch.matmul(pp, pp)
        kb = kc * bc.unsqueeze(-1); vb = vc * bc.unsqueeze(-1)
        w = torch.matmul(ainv, kb); u = torch.matmul(ainv, vb)
        h = hs
        v_new = u - torch.matmul(w, h)
        attn = torch.where(causal, torch.matmul(qc, kc.transpose(-1, -2)), torch.zeros((), dtype=q.dtype))
        saved.append((qc, kc, vc, bc, doc, ainv, w, u, h, v_new, attn))
        hs = h + torch.matmul(kc.transpose(-1, -2), v_new)
    # local backward pieces
    dh_next = q.new_zeros(B, H, DK, DV)
    for ci in range(NC - 1, -1, -1):
        qc, kc, vc, bc, doc, ainv, w, u, h, v_new, attn = saved[ci]
        dv_p = torch.matmul(attn.transpose(-1, -2), doc)
        d_attn = torch.where(causal, torch.matmul(doc, v_new.transpose(-1, -2)), torch.zeros((), dtype=q.dtype))
        dq_c = torch.matmul(doc, h.transpose(-1, -2)) + torch.matmul(d_attn, kc)
        dk_p = torch.matmul(d_attn.transpose(-1, -2), qc)
        dh_local = torch.matmul(qc.transpose(-1, -2), doc) - torch.matmul(w.transpose(-1, -2), dv_p)
        dw = -torch.matmul(dv_p, h.transpose(-1, -2))
        du_corr = torch.matmul(kc, dh_next)
        dk_corr = torch.matmul(v_new, dh_next.transpose(-1, -2))
        dh = dh_local + dh_next - torch.matmul(w.transpose(-1, -2), torch.matmul(kc, dh_next))
        du = dv_p + du_corr
        dw_t = dw - torch.matmul(du_corr, h.transpose(-1, -2))
        kb = kc * bc.unsqueeze(-1)
        vb = vc * bc.unsqueeze(-1)
        dk_wu = torch.matmul(ainv.transpose(-1, -2), dw_t) * bc.unsqueeze(-1)
        dv_c = torch.matmul(ainv.transpose(-1, -2), du) * bc.unsqueeze(-1)
        dA_inv = torch.matmul(dw_t, kb.transpose(-1, -2)) + torch.matmul(du, vb.transpose(-1, -2))
        dP = torch.where(strict, -torch.matmul(torch.matmul(ainv.transpose(-1, -2), dA_inv), ainv.transpose(-1, -2)), torch.zeros((), dtype=q.dtype))
        dk_c = dk_p + dk_corr + dk_wu + torch.matmul(dP, kc) * bc.unsqueeze(-1) + torch.matmul(dP.transpose(-1, -2), kb)
        dkb = torch.matmul(ainv.transpose(-1, -2), dw_t)
        dvb = torch.matmul(ainv.transpose(-1, -2), du)
        kk = torch.matmul(kc, kc.transpose(-1, -2))
        dbc = (dkb * kc).sum(-1) + (dvb * vc).sum(-1) + ((dP * kk).sum(-1))
        lo, hi = ci * c, min((ci + 1) * c, S)
        n = hi - lo
        dq[:, :, lo:hi] = dq_c[:, :, :n]
        dk[:, :, lo:hi] = dk_c[:, :, :n]
        dv[:, :, lo:hi] = dv_c[:, :, :n]
        dbeta[:, :, lo:hi] = dbc[:, :, :n]
        dh_next = dh
    return dq, dk, dv, dbeta


def output_count(b, h, s, dk, dv, c):
    return b * h * (s * dv + 2 * s * dk + s * dv + s)


def _draw(mode, b, h, s, dk, dv, gen, src_dtype):
    if mode == "random":
        q = (torch.randn(b, h, s, dk, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        k = (torch.randn(b, h, s, dk, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        v = (torch.randn(b, h, s, dv, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
        do = (torch.randn(b, h, s, dv, generator=gen, dtype=torch.float32) * 0.1).to(src_dtype)
    elif mode == "zero":
        q = torch.zeros(b, h, s, dk, dtype=src_dtype)
        k = torch.zeros(b, h, s, dk, dtype=src_dtype)
        v = torch.zeros(b, h, s, dv, dtype=src_dtype)
        beta = (torch.rand(b, h, s, generator=gen, dtype=torch.float32) * 0.5).to(src_dtype)
        do = torch.zeros(b, h, s, dv, dtype=src_dtype)
    elif mode == "constant":
        q = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        k = torch.full((b, h, s, dk), 0.1, dtype=src_dtype)
        v = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
        beta = torch.full((b, h, s), 0.25, dtype=src_dtype)
        do = torch.full((b, h, s, dv), 0.1, dtype=src_dtype)
    else:
        raise ValueError(mode)
    return q, k, v, beta, do


def generate(spec, seed=42):
    torch.set_num_threads(1)
    b, h, s, dk, dv, c = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    q, k, v, beta, do = _draw(mode, b, h, s, dk, dv, gen, src_dtype)
    q32, k32, v32, beta32, do32 = q.float(), k.float(), v.float(), beta.float(), do.float()
    qg = q32.detach().requires_grad_(True)
    kg = k32.detach().requires_grad_(True)
    vg = v32.detach().requires_grad_(True)
    bg = beta32.detach().requires_grad_(True)
    o = forward(qg, kg, vg, bg, c)["o"]
    loss = (o * do32).sum()
    dq, dk_g, dv_g, dbeta = torch.autograd.grad(loss, [qg, kg, vg, bg])
    header = struct.pack("<6Q", b, h, s, dk, dv, c)
    payload = header + q32.numpy().tobytes() + k32.numpy().tobytes() + v32.numpy().tobytes()
    payload += beta32.numpy().tobytes() + do32.numpy().tobytes()
    expected = (o.detach().reshape(-1).tolist() + dq.reshape(-1).tolist() + dk_g.reshape(-1).tolist()
                + dv_g.reshape(-1).tolist() + dbeta.reshape(-1).tolist())
    assert len(expected) == output_count(b, h, s, dk, dv, c)
    return payload, expected


def compare(raw, expected, tolerance):
    if len(raw) != 4 * len(expected):
        return VerifyResult(False, None, None, {"bytes": len(raw), "expected": 4 * len(expected)})
    absolute = relative = 0.0
    for i, (v, ref) in enumerate(zip(struct.unpack(f"<{len(expected)}f", raw), expected)):
        if v != v or ref != ref:
            return VerifyResult(False, None, None, {"nonfinite_at": i, "value": v})
        err = abs(v - ref)
        absolute = max(absolute, err)
        relative = max(relative, err / max(abs(ref), 1e-30))
        if err > tolerance["atol"] + rtol_safe(tolerance, ref):
            return VerifyResult(False, absolute, relative, {"index": i, "value": v, "expected": ref})
    return VerifyResult(True, absolute, relative)


def rtol_safe(tolerance, ref):
    return tolerance["rtol"] * abs(ref)

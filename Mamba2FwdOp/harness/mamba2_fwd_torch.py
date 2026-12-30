"""Trusted golden reference for TileOps Mamba2FwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 workloads/mamba2_e2e.py::Mamba2FwdWorkload.gen_inputs:
``x, B, C = torch.randn(...)*0.1`` drawn in the manifest dtype (float16, scaled in that
dtype exactly like the CUDA fixture), ``dt = torch.randn(...)*0.5``, ``A = -torch.rand(H)``
and ``dt_bias = torch.randn(H)*0.1`` in FP32. The expected outputs are computed on CPU in
FP32 with the chunkwise procedure of tileops/testing/mamba2_reference.py::mamba2_fwd_ref
(``chunk_size = Q``, ``dt_softplus = True``, ``has_initial_states = False``,
``return_final_states = True``). All intermediate values stay FP32 (``dt_out`` is NOT
rounded to the input dtype):

    d[b,t,h]   = softplus(dt[b,t,h] + dt_bias[h])  (d > 20 -> d), then clamp(d, 0, inf)
    dA[b,h,c,l] = sum_{i<=l} d[c,i] * A[h]
    cb[b,c,g,l,s] = sum_n C[cQ+l,g,n] * B[cQ+s,g,n]   for s <= l, else 0
    w[l]       = exp(dA[b,h,c,Q-1] - dA[b,h,c,l]) * d[b,h,c,l]
    states[b,c,h,p,n] = sum_l x[b,cQ+l,h,p] * B[b,cQ+l,g(h),n] * w[l]
    s_0 = 0;  s_{c+1} = exp(dA[b,h,c,Q-1]) * s_c + states[c];  prev[c] = s_c
    y[b,cQ+l,h,p] = exp(dA[b,h,c,l]) * sum_n C[b,cQ+l,g,n] * prev[c,h,p,n]
                  + sum_{s<=l} cb[b,c,g,l,s] * exp(dA[b,h,c,l] - dA[b,h,c,s]) * d[b,h,c,s] * x[b,cQ+s,h,p]
    final_states[b,h,p,n] = s_{NC}

Payload layout (little endian): 8 x uint64 header [B, S, H, P, G, N, Q, NC] followed by
x[B*S*H*P], dt[B*S*H], A[H], B[B*S*G*N], C[B*S*G*N], dt_bias[H] as FP32.
Output (one FP32 buffer): y[B*S*H*P] then final_states[B*H*P*N].
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 8


def _dims(spec):
    b, s, h, p, g, n, q = spec["shapes"]
    return b, s, h, p, g, n, q


def softplus32(v):
    """softplus in FP32 with the >20 bypass of kernels/mamba/da_cumsum.py (T.log(1+T.exp(x)))."""
    return torch.where(v > 20.0, v, torch.log(1.0 + torch.exp(v)))


def mamba2_fwd_ref(x32, dt32, a32, b32, c32, dtb32, q):
    """FP32 chunkwise Mamba-2 SSD forward (mamba2_reference.py::mamba2_fwd_ref) + final states.

    x [B,S,H,P], dt [B,S,H], A [H], B/C [B,S,G,N], dt_bias [H] (all FP32 tensors).
    Returns (y [B,S,H,P], final_states [B,H,P,N]).
    """
    b, S, h, p = x32.shape
    n = b32.shape[-1]
    g = b32.shape[2]
    hpg = h // g
    nc = S // q
    dev = x32.device

    # Step 1: DaCumsum
    d = dt32 + dtb32.view(1, 1, h)
    d = softplus32(d)
    d = torch.clamp(d, min=0.0)
    d_c = d.reshape(b, nc, q, h).permute(0, 3, 1, 2)                # [B,H,NC,Q]
    dA = d_c * a32.view(1, h, 1, 1)
    dA_cumsum = dA.cumsum(dim=-1)                                    # [B,H,NC,Q]

    # Step 2: CB (lower triangular, group owned)
    B_c = b32.reshape(b, nc, q, g, n)
    C_c = c32.reshape(b, nc, q, g, n)
    cb = torch.einsum("bcqgn,bcsgn->bcgqs", C_c, B_c)
    mask = torch.ones(q, q, device=dev, dtype=torch.bool).tril()
    cb = cb * mask.view(1, 1, 1, q, q)

    # Step 3: SSDChunkState
    decay = torch.exp(dA_cumsum[:, :, :, -1:] - dA_cumsum)           # [B,H,NC,Q]
    decay_c = decay.permute(0, 2, 3, 1)                              # [B,NC,Q,H]
    d_cc = d_c.permute(0, 2, 3, 1)                                   # [B,NC,Q,H]
    x_c = x32.reshape(b, nc, q, h, p)
    B_heads = B_c[:, :, :, torch.arange(h, device=dev) // hpg, :]
    wx = x_c * (decay_c * d_cc).unsqueeze(-1)
    chunk_states = torch.einsum("bcqhp,bcqhn->bchpn", wx, B_heads)   # [B,NC,H,P,N]

    # Step 4: SSDStatePassing
    exp_dA_chunk = torch.exp(dA_cumsum[:, :, :, -1])                 # [B,H,NC]
    s = torch.zeros(b, h, p, n, device=dev, dtype=torch.float32)
    prev_list = []
    for ci in range(nc):
        prev_list.append(s.unsqueeze(1))
        scale = exp_dA_chunk[:, :, ci].view(b, h, 1, 1)
        s = scale * s + chunk_states[:, ci]
    prev_states = torch.cat(prev_list, dim=1)                        # [B,NC,H,P,N]
    final_states = s                                                 # [B,H,P,N]

    # Step 5: SSDChunkScan
    dA_c = dA_cumsum.permute(0, 2, 3, 1)                             # [B,NC,Q,H]
    C_heads = C_c[:, :, :, torch.arange(h, device=dev) // hpg, :]
    y_hist = torch.einsum("bcqhn,bchpn->bcqhp", C_heads, prev_states)
    y_hist = y_hist * torch.exp(dA_c).unsqueeze(-1)

    dA_l = dA_cumsum.unsqueeze(-1)
    dA_s = dA_cumsum.unsqueeze(-2)
    decay_ls = torch.exp(dA_l - dA_s).masked_fill(
        ~mask.view(1, 1, 1, q, q), 0.0).permute(0, 2, 1, 3, 4)       # [B,NC,H,Q,Q]
    cb_heads = cb[:, :, torch.arange(h, device=dev) // hpg, :, :]
    lcb = cb_heads * decay_ls * d_cc.permute(0, 1, 3, 2).unsqueeze(-2)
    wx_t = x_c.permute(0, 1, 3, 2, 4)
    y_intra = torch.einsum("bchls,bchsp->bchlp", lcb, wx_t).permute(0, 1, 3, 2, 4)

    y = (y_hist + y_intra).reshape(b, S, h, p)
    return y, final_states


def output_count(b, s, h, p, g, n, q):
    return b * s * h * p + b * h * p * n


def generate(spec, seed=42):
    b, s, h, p, g, n, q = _dims(spec)
    nc = s // q
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        x = torch.randn(b, s, h, p, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        dt = torch.randn(b, s, h, generator=gen, dtype=torch.float32) * 0.5
        a = -torch.rand(h, generator=gen, dtype=torch.float32)
        bm = torch.randn(b, s, g, n, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        cm = torch.randn(b, s, g, n, generator=gen, dtype=torch.float32).to(src_dtype) * 0.1
        dtb = torch.randn(h, generator=gen, dtype=torch.float32) * 0.1
    elif mode == "zero":
        x = torch.zeros(b, s, h, p, dtype=src_dtype)
        dt = torch.zeros(b, s, h, dtype=torch.float32)
        a = -torch.rand(h, generator=gen, dtype=torch.float32)
        bm = torch.zeros(b, s, g, n, dtype=src_dtype)
        cm = torch.zeros(b, s, g, n, dtype=src_dtype)
        dtb = torch.zeros(h, dtype=torch.float32)
    elif mode == "constant":
        x = torch.full((b, s, h, p), 0.1, dtype=src_dtype)
        dt = torch.full((b, s, h), 0.5, dtype=torch.float32)
        a = torch.full((h,), -0.5, dtype=torch.float32)
        bm = torch.full((b, s, g, n), 0.1, dtype=src_dtype)
        cm = torch.full((b, s, g, n), 0.1, dtype=src_dtype)
        dtb = torch.full((h,), 0.1, dtype=torch.float32)
    else:
        raise ValueError(mode)
    x32, dt32, a32, b32, c32, dtb32 = x.float(), dt.float(), a.float(), bm.float(), cm.float(), dtb.float()
    y, final = mamba2_fwd_ref(x32, dt32, a32, b32, c32, dtb32, q)
    header = struct.pack("<8Q", b, s, h, p, g, n, q, nc)
    payload = (
        header
        + x32.contiguous().numpy().tobytes()
        + dt32.contiguous().numpy().tobytes()
        + a32.contiguous().numpy().tobytes()
        + b32.contiguous().numpy().tobytes()
        + c32.contiguous().numpy().tobytes()
        + dtb32.contiguous().numpy().tobytes()
    )
    expected = y.reshape(-1).tolist() + final.reshape(-1).tolist()
    assert len(expected) == output_count(b, s, h, p, g, n, q)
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

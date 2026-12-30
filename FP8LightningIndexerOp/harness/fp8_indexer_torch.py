"""Trusted golden reference for TileOps FP8LightningIndexerOp (f32 ABI, int32 index tensors).

Inputs follow TileOPs f34b03f4 workloads/fp8_lightning_indexer.py::gen_inputs:
``index_q, index_k = torch.randn(...)`` drawn in bfloat16 (-> the op quantizes inside,
``torch_quant_forward``), ``weights = torch.randn(seq_len, heads)`` fp32 (signed), and
per-query windows ``cu_seqlen_ks/ke`` generated with the *idea* of
``generate_random_cu_seqlens`` (several variable-length documents, causal ``ke`` per query,
cp_rank slice), deterministically from the suite seed. ABI: floats as FP32, cu_seqlen as int32.

Expected output follows the op's quantization path (ops/fp8_lightning_indexer.py:153-161,
kernels/fp8_lightning_indexer.py:134-182, all in FP32 on CPU):

    q8 = index_q.to(float8_e4m3fn)                    (no scale; torch's own RNE conversion)
    per (b, n, g): absmax = clamp(amax_d |index_k|, 1e-4); sf = absmax / 448
                   k8 = (index_k / sf).to(float8_e4m3fn)
    logits[b,q,n,g] = (sum_{h in g} relu(q8[b,q,h,:].k8[b,n,g,:]) * weights[q,h]) * sf[b,n,g]
    clean_logits: ks = clamp(cu_ks[q], 0, S_kv); ke = clamp(cu_ke[q], ks, S_kv);
                  logits[b,q,:ks,:] = logits[b,q,ke:,:] = -inf

Payload layout (little endian): 6 x uint64 header [B, S, H, D, S_kv, G], then
index_q[B*S*H*D], index_k[B*S_kv*G*D], weights[S*H] as FP32, then cu_seqlen_ks[S],
cu_seqlen_ke[S] as int32. Output: logits[B*S*S_kv*G] FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 6
NEG_INF = float("-inf")


def _dims(spec):
    b, s, h, d, skv, g = spec["shapes"]
    return b, s, h, d, skv, g


def _to_e4m3(x32):
    """torch's own float8_e4m3fn conversion (RNE, overflow -> NaN)."""
    return x32.to(torch.float8_e4m3fn).float()


def windows(s, skv, rng):
    """Deterministic non-trivial per-query windows [ks, ke) following the bench idea
    (generate_random_cu_seqlens: several variable-length documents, causal ke per query,
    kv_stride 1, cp_rank slice of a longer total sequence).

    Returns two int32 lists of length s with 0 <= ks < ke <= skv (so every query has a
    non-empty window) and windows that differ between queries.
    """
    # Total "document stack" longer than s; we keep the cp_rank-style chunk of s queries.
    total = s * 2
    # random document lengths that sum to exactly total
    lens = []
    remaining = total
    while remaining > 0:
        # document length in [1, max(2, s // 2 + 1)]
        cap = max(2, s // 2 + 1)
        L = rng.randint(1, cap)
        L = min(L, remaining)
        lens.append(L)
        remaining -= L
    if len(lens) < 2 and s >= 2:
        lens = [lens[0] - 1, 1]
    # per-query document start (kv offset) and position in document
    starts = []
    pos = []
    off = 0
    for L in lens:
        for i in range(L):
            starts.append(off)
            pos.append(i)
        off += L
    # pick the middle s queries (cp_rank-like slice)
    base = (total - s) // 2
    ks_list, ke_list = [], []
    for q in range(s):
        st = starts[base + q]
        p = pos[base + q]
        # the kv cache of this document is a slice of [0, skv): map document index to a kv window
        # proportional to its position so windows are distinct and inside [0, skv].
        lo = (st * skv) // total
        hi = ((st + p + 1) * skv) // total  # causal: this query may see up to its own position
        if s >= 2 and q % 3 == 1 and hi + 1 <= skv:
            hi = hi + 1  # some queries see one more kv (non-causal mix, like cp_rank long slice)
        lo = max(0, min(lo, skv - 1))
        hi = max(lo + 1, min(hi, skv))
        ks_list.append(lo)
        ke_list.append(hi)
    return ks_list, ke_list


def quantize_and_score(q32, k32, w32, b, s, h, d, skv, g):
    """Golden math in FP32 (see module docstring). q32 [B,S,H,D], k32 [B,S_kv,G,D], w32 [S,H].

    Mirrors the TileLang kernel order: s[n, (q,h)] = k8[n,:] . q8[(q,h),:] (one dot per (n,q,h)),
    then s = relu(s) * weights[q,h] * sf[n,g], then logits[q,n,g] = sum_{h in g} s.
    """
    hpg = h // g
    q8 = _to_e4m3(q32)
    absmax = k32.abs().amax(dim=-1, keepdim=True).clamp(1e-4)  # [B,S_kv,G,1]
    sf = absmax / 448.0
    k8 = _to_e4m3(k32 / sf)
    # score[b,n,q,h] = sum_d k8[b,n,h//hpg,d] * q8[b,q,h,d]   (FP32 matmul, FP32 accumulate)
    # einsum "bnhd,bqhd->bnqh" with k8 broadcast over the head group: expand k8 to [B,S_kv,H,D].
    k8h = k8.repeat_interleave(hpg, dim=2)  # [B,S_kv,H,D]
    s_bnqh = torch.einsum("bnhd,bqhd->bnqh", k8h, q8)  # [B,N,Q,H]
    s_bnqh = torch.relu(s_bnqh) * w32.view(1, 1, s, h)
    # scale per (b,n,g): sf [B,S_kv,G,1] -> [B,N,H]
    sf_h = sf.squeeze(-1).repeat_interleave(hpg, dim=2)  # [B,S_kv,H]
    s_bnqh = s_bnqh * sf_h[:, :, None, :]
    # logits[b,q,n,g] = sum_{h in g} s[b,n,q,h]
    logits = s_bnqh.view(b, skv, s, g, hpg).sum(dim=4).permute(0, 2, 1, 3).contiguous()  # [B,Q,N,G]
    return logits


def reference(q32, k32, w32, cu_ks, cu_ke):
    """Full reference (quantize + score + clean) on FP32 CPU tensors.
    q32 [B,S,H,D] f32, k32 [B,S_kv,G,D] f32, w32 [S,H] f32, cu_ks/cu_ke int32 [S]."""
    b, s, h, d = q32.shape
    _, skv, g, _ = k32.shape
    logits = quantize_and_score(q32, k32, w32, b, s, h, d, skv, g)
    ar = torch.arange(skv, dtype=torch.int32)
    ks = cu_ks.clamp(0, skv)
    ke = torch.minimum(torch.maximum(cu_ke, ks), torch.tensor(skv, dtype=torch.int32))
    mask = (ar[None, :] >= ks[:, None]) & (ar[None, :] < ke[:, None])  # [S, S_kv]
    logits = logits.masked_fill(~mask[None, :, :, None], NEG_INF)
    return logits


def generate(spec, seed=42):
    torch.set_num_threads(1)
    b, s, h, d, skv, g = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    if mode == "random":
        q = torch.randn(b, s, h, d, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        k = torch.randn(b, skv, g, d, generator=gen, dtype=torch.float32).to(torch.bfloat16)
        w = torch.randn(s, h, generator=gen, dtype=torch.float32)
    elif mode == "zero":
        q = torch.zeros(b, s, h, d, dtype=torch.bfloat16)
        k = torch.zeros(b, skv, g, d, dtype=torch.bfloat16)
        w = torch.randn(s, h, generator=gen, dtype=torch.float32)
    elif mode == "constant":
        q = torch.full((b, s, h, d), 1.0, dtype=torch.bfloat16)
        k = torch.full((b, skv, g, d), 1.0, dtype=torch.bfloat16)
        w = torch.full((s, h), 0.5, dtype=torch.float32)
    else:
        raise ValueError(mode)
    q32, k32, w32 = q.float(), k.float(), w.float()
    ks_list, ke_list = windows(s, skv, rng)
    cu_ks = torch.tensor(ks_list, dtype=torch.int32)
    cu_ke = torch.tensor(ke_list, dtype=torch.int32)
    logits = reference(q32, k32, w32, cu_ks, cu_ke)
    header = struct.pack("<6Q", b, s, h, d, skv, g)
    payload = header + q32.numpy().tobytes() + k32.numpy().tobytes() + w32.numpy().tobytes()
    payload += cu_ks.numpy().tobytes() + cu_ke.numpy().tobytes()
    return payload, logits.reshape(-1).tolist()


def compare(raw, expected, tolerance):
    if len(raw) != 4 * len(expected):
        return VerifyResult(False, None, None, {"bytes": len(raw), "expected": 4 * len(expected)})
    absolute = relative = 0.0
    for i, (v, ref) in enumerate(zip(struct.unpack(f"<{len(expected)}f", raw), expected)):
        if v != v or ref != ref:  # NaN on either side
            return VerifyResult(False, None, None, {"nonfinite_at": i, "value": v})
        if v == ref:  # includes -inf == -inf
            continue
        if ref == NEG_INF or ref == float("inf") or v == NEG_INF or v == float("inf"):
            # sign of infinity must match exactly
            return VerifyResult(False, absolute, relative, {"index": i, "value": v, "expected": ref})
        err = abs(v - ref)
        absolute = max(absolute, err)
        relative = max(relative, err / max(abs(ref), 1e-30))
        if err > tolerance["atol"] + tolerance["rtol"] * abs(ref):
            return VerifyResult(False, absolute, relative, {"index": i, "value": v, "expected": ref})
    return VerifyResult(True, absolute, relative)

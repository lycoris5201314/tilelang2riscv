"""Trusted golden reference for TileOps MoeGroupedGemmNopad3WGFusedActFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 ``tests/ops/test_fused_moe_experts.py::test_fused_act_fwd_op_shape_and_values``
(``A = randn(numel, K) * 0.02``-style random activations; here ``a = randn(numel, K)`` and the
expert weight ``b = randn(E, 2F, K) * 0.02`` like the MoE weight scale of the sibling
``bench_fused_moe_experts`` fixture), drawn in the source dtype (float16) and upcast to FP32
for the bare-metal ABI. The tight per-expert row counts ``sizes[E]`` are generated
deterministically from ``numel`` by proportional apportionment of the fixed profile
``[5, 3, 6, 4, 2, 7, 1, 4]`` (cycled for other E), with ``offsets`` the exclusive prefix sum.

The op (``ops/moe/routed_expert/moe_grouped_gemm_nopad_fused_act.py``, golden
``tests/ops/test_fused_moe_experts.py:569-585``) assigns row ``slot`` to expert
``e = max{j : offsets[j] <= slot}`` and computes on the FP32 accumulators

    gate[slot, n] = sum_k a[slot, k] * b[e, n, k]
    up[slot, n]   = sum_k a[slot, k] * b[e, F + n, k]
    c[slot, n]    = silu(gate) * up           (silu(g) = g / (1 + exp(-g)))

Payload layout (little endian): uint64 header [numel, E, F, K], then a[numel*K] FP32,
b[E*2F*K] FP32, sizes[E] int32, offsets[E] int32.
Output: c[numel*F] FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 4
PROFILE = [5, 3, 6, 4, 2, 7, 1, 4]


def _dims(spec):
    return tuple(spec["shapes"])


def split_sizes(numel, e):
    """Deterministic tight sizes[E] summing to numel (each >= 1 when numel >= E)."""
    if numel < e:
        sizes = [1] * numel + [0] * (e - numel)
        return sizes
    w = [PROFILE[i % len(PROFILE)] for i in range(e)]
    total = sum(w)
    base = [numel * wi // total for wi in w]
    rem = numel - sum(base)
    order = sorted(range(e), key=lambda i: (-(numel * w[i] % total), -w[i], i))
    for i in order[:rem]:
        base[i] += 1
    # guarantee at least one row per expert: borrow from the largest
    for i in range(e):
        while base[i] < 1:
            j = max(range(e), key=lambda t: base[t])
            base[j] -= 1
            base[i] += 1
    assert sum(base) == numel
    return base


def moe_gg_act_reference(a32, b32, sizes, offsets):
    """FP32 CPU reference (test_fused_moe_experts.py:569-585), activation on the f32 accumulator."""
    numel, k = a32.shape
    e, two_f, _ = b32.shape
    ffn = two_f // 2
    out = torch.empty(numel, ffn, dtype=torch.float32)
    for ei in range(e):
        n, o = int(sizes[ei]), int(offsets[ei])
        if n == 0:
            continue
        gu = a32[o : o + n] @ b32[ei].t()
        out[o : o + n] = torch.nn.functional.silu(gu[:, :ffn]) * gu[:, ffn:]
    return out


def generate(spec, seed=42):
    numel, e, ffn, k = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    sizes = split_sizes(numel, e)
    offsets = [0] * e
    acc = 0
    for i in range(e):
        offsets[i] = acc
        acc += sizes[i]
    sizes_t = torch.tensor(sizes, dtype=torch.int32)
    offsets_t = torch.tensor(offsets, dtype=torch.int32)
    if mode == "random":
        a = torch.randn(numel, k, generator=gen, dtype=torch.float32).to(src_dtype)
        b = (torch.randn(e, 2 * ffn, k, generator=gen, dtype=torch.float32) * 0.02).to(src_dtype)
    elif mode == "zero":
        a = torch.zeros(numel, k, dtype=src_dtype)
        b = (torch.randn(e, 2 * ffn, k, generator=gen, dtype=torch.float32) * 0.02).to(src_dtype)
    elif mode == "constant":
        a = torch.full((numel, k), 1.0, dtype=src_dtype)
        b = torch.full((e, 2 * ffn, k), 0.02, dtype=src_dtype)
    else:
        raise ValueError(mode)
    a32, b32 = a.float(), b.float()
    c = moe_gg_act_reference(a32, b32, sizes_t, offsets_t)
    header = struct.pack("<4Q", numel, e, ffn, k)
    payload = (
        header
        + a32.numpy().tobytes()
        + b32.numpy().tobytes()
        + sizes_t.numpy().tobytes()
        + offsets_t.numpy().tobytes()
    )
    return payload, c.reshape(-1).tolist()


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

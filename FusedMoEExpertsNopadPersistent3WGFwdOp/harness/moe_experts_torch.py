"""Trusted golden reference for TileOps FusedMoEExpertsNopadPersistent3WGFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 ``workloads/moe.py::MoeExpertsWorkload.gen_inputs``:
``hidden = randn(T, H)``, ``w_gate_up = randn(E, 2F, H) * 0.02``, ``w_down = randn(E, H, F) * 0.02``
drawn in the manifest dtype (float16) and upcast to FP32 for the bare-metal ABI,
``topk_weights = softmax(randn(T, K), dim=-1)`` (f32, already normalised by the
benchmark) and ``topk_ids = randint(0, E, [T, K])`` int32 (duplicates are legal).

The op (``ops/moe/routed_expert/fused_routed_expert.py``, golden
``benchmarks/ops/bench_fused_moe_experts.py::_torch_fn``) permutes the T*K (token, k)
pairs by expert, computes ``gate_up = h @ w1[e].T``, ``act = silu(gate_up[:F]) *
gate_up[F:]``, ``down = act @ w2[e].T`` per pair and unpermutes with a weighted
reduction: ``out[t] = sum_k topk_weights[t, k] * down[t, k]``. The nopad permute only
moves rows, so this reference iterates the (t, k) pairs directly (row-independent
GEMMs make the within-expert order irrelevant). All accumulation is FP32 on CPU
(routed_scaling_factor is 1).

Payload layout (little endian): uint64 header [T, E, K, H, F] followed by hidden[T*H],
w1[E*2F*H], w2[E*H*F], topk_weights[T*K] as FP32 and topk_ids[T*K] as int32.
Output: out[T*H] FP32.
"""

import random
import struct

import torch

from backends.base import VerifyResult

HEADER = 5


def _dims(spec):
    return tuple(spec["shapes"])


def _rand_weights(shape, gen, src_dtype):
    return (torch.randn(*shape, generator=gen, dtype=torch.float32) * 0.02).to(src_dtype)


def moe_experts_reference(hidden, w1, w2, topk_weights, topk_ids):
    """FP32 CPU reference: per (t, k) pair, expert e = topk_ids[t, k]."""
    t, h = hidden.shape
    f = w2.shape[-1]
    output = torch.zeros(t, h, dtype=torch.float32)
    ids_i64 = topk_ids.to(torch.int64)
    for ti in range(t):
        for ki in range(ids_i64.shape[1]):
            e = int(ids_i64[ti, ki])
            gu = hidden[ti] @ w1[e].t()
            act = torch.nn.functional.silu(gu[:f]) * gu[f:]
            down = act @ w2[e].t()
            output[ti] = output[ti] + topk_weights[ti, ki] * down
    return output


def generate(spec, seed=42):
    t, e, k, h, f = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    if mode == "random":
        hidden = torch.randn(t, h, generator=gen, dtype=torch.float32).to(src_dtype)
        w1 = _rand_weights((e, 2 * f, h), gen, src_dtype)
        w2 = _rand_weights((e, h, f), gen, src_dtype)
        topk_w = torch.softmax(
            torch.randn(t, k, generator=gen, dtype=torch.float32), dim=-1
        )
        topk_ids = torch.randint(0, e, (t, k), generator=gen, dtype=torch.int32)
    elif mode == "zero":
        hidden = torch.zeros(t, h, dtype=src_dtype)
        w1 = _rand_weights((e, 2 * f, h), gen, src_dtype)
        w2 = _rand_weights((e, h, f), gen, src_dtype)
        topk_w = torch.softmax(
            torch.randn(t, k, generator=gen, dtype=torch.float32), dim=-1
        )
        topk_ids = torch.randint(0, e, (t, k), generator=gen, dtype=torch.int32)
    elif mode == "constant":
        # Every token routes to expert 0 with weight 1/K; expert weights keep the
        # benchmark scale so the fixed-point range of the expert path is exercised.
        hidden = torch.full((t, h), 1.0, dtype=src_dtype)
        w1 = torch.full((e, 2 * f, h), 0.02, dtype=src_dtype)
        w2 = torch.full((e, h, f), 0.02, dtype=src_dtype)
        topk_w = torch.full((t, k), 1.0 / k, dtype=torch.float32)
        topk_ids = torch.zeros(t, k, dtype=torch.int32)
    else:
        raise ValueError(mode)
    hidden32, w1_32, w2_32 = hidden.float(), w1.float(), w2.float()
    topk_w32 = topk_w.to(torch.float32)
    output = moe_experts_reference(hidden32, w1_32, w2_32, topk_w32, topk_ids)
    header = struct.pack("<5Q", t, e, k, h, f)
    payload = (
        header
        + hidden32.numpy().tobytes()
        + w1_32.numpy().tobytes()
        + w2_32.numpy().tobytes()
        + topk_w32.numpy().tobytes()
        + topk_ids.numpy().tobytes()
    )
    return payload, output.reshape(-1).tolist()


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

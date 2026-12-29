"""Trusted golden reference for TileOps FusedMoeFwdCbFwdOp (f32 ABI).

Inputs follow TileOPs f34b03f4 ``workloads/moe.py::FusedMoeWorkload.gen_inputs``:
``hidden = randn(T, H)``, ``gating = randn(T, E)`` (f32), ``correction_bias = randn(E) * 0.1``
(f32), ``w_gate_up = randn(E, 2F, H) * 0.02``, ``w_down = randn(E, H, F) * 0.02`` drawn in the
manifest dtype (float16) and upcast to FP32 for the bare-metal ABI.

Routing (``tileops/kernels/moe/fused_topk.py`` sigmoid + correction_bias variant,
``renormalize=True``): ``s_e = sigmoid(gating[t, e])``; a K-pass argmax selects by the **biased**
score ``s_e + bias[e]`` with strict ``>`` so ties go to the lower expert index; the written
weight is the **unbiased** sigmoid ``s_e``, divided by the sum of the K selected unbiased sigmoids
(``inv_sel_sum = 1 / sel_sum`` then ``sel_vals[k] * inv_sel_sum``). Experts:
``gate_up = h @ w1[e].T``, ``act = silu(gate_up[:F]) * gate_up[F:]``, ``down = act @ w2[e].T``;
the output accumulates ``weight * down`` per expert in expert order (the bench ``_ref_fn``) and is
scaled by ``routed_scaling_factor`` (2.827). Everything is computed in FP32 on CPU.

Payload layout (little endian): uint64 header [T, E, K, H, F] followed by hidden[T*H],
gating[T*E], correction_bias[E], w1[E*2F*H], w2[E*H*F] as FP32. Output: out[T*H] FP32.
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


def _topk_sigmoid_cb(prob, bias, k):
    """K-pass argmax over prob + bias (strict >, ties -> lower index); returns the unbiased prob."""
    t, e = prob.shape
    ids = torch.empty(t, k, dtype=torch.long)
    vals = torch.empty(t, k, dtype=torch.float32)
    biased = prob + bias.unsqueeze(0)
    for ti in range(t):
        row = biased[ti].clone()
        for ki in range(k):
            best, best_val = 0, row[0].item()
            for j in range(1, e):
                v = row[j].item()
                if v > best_val:
                    best, best_val = j, v
            ids[ti, ki] = best
            vals[ti, ki] = prob[ti, best].item()
            row[best] = float("-inf")
    return ids, vals


def fused_moe_cb_reference(hidden, gating, bias, w1, w2, k, scale):
    """FP32 CPU reference mirroring FusedTopKOp (sigmoid + cb, renormalize) + _ref_fn experts."""
    t, h = hidden.shape
    e = gating.shape[1]
    f = w2.shape[-1]
    prob = torch.sigmoid(gating)
    ids, weights = _topk_sigmoid_cb(prob, bias, k)
    inv_sum = 1.0 / weights.sum(dim=1, keepdim=True)
    weights = weights * inv_sum
    output = torch.zeros(t, h, dtype=torch.float32)
    for ei in range(e):
        for ti in range(t):
            for ki in range(k):
                if ids[ti, ki].item() != ei:
                    continue
                gu = hidden[ti] @ w1[ei].t()
                act = torch.nn.functional.silu(gu[:f]) * gu[f:]
                down = act @ w2[ei].t()
                output[ti] = output[ti] + weights[ti, ki] * down
    return output * scale


def generate(spec, seed=42):
    t, e, k, h, f = _dims(spec)
    rng = random.Random(seed)
    mode = spec.get("distribution", "random")
    gen = torch.Generator(device="cpu").manual_seed(rng.getrandbits(63))
    src_dtype = getattr(torch, spec.get("source_dtype", "float16"))
    scale = float(spec.get("params", {}).get("routed_scaling_factor", 2.827))
    if mode == "random":
        hidden = torch.randn(t, h, generator=gen, dtype=torch.float32).to(src_dtype)
        gating = torch.randn(t, e, generator=gen, dtype=torch.float32)
        bias = torch.randn(e, generator=gen, dtype=torch.float32) * 0.1
        w1 = _rand_weights((e, 2 * f, h), gen, src_dtype)
        w2 = _rand_weights((e, h, f), gen, src_dtype)
    elif mode == "zero":
        hidden = torch.zeros(t, h, dtype=src_dtype)
        gating = torch.randn(t, e, generator=gen, dtype=torch.float32)
        bias = torch.randn(e, generator=gen, dtype=torch.float32) * 0.1
        w1 = _rand_weights((e, 2 * f, h), gen, src_dtype)
        w2 = _rand_weights((e, h, f), gen, src_dtype)
    elif mode == "constant":
        # Uniform logits: every sigmoid is 0.5 so selection is decided purely by the
        # correction bias (exercises the biased argmax + tie rule); weights keep the
        # benchmark scale so the expert path stays in range.
        hidden = torch.full((t, h), 1.0, dtype=src_dtype)
        gating = torch.zeros(t, e, dtype=torch.float32)
        bias = torch.randn(e, generator=gen, dtype=torch.float32) * 0.1
        w1 = torch.full((e, 2 * f, h), 0.02, dtype=src_dtype)
        w2 = torch.full((e, h, f), 0.02, dtype=src_dtype)
    else:
        raise ValueError(mode)
    hidden32, gating32, bias32 = hidden.float(), gating.float(), bias.float()
    w1_32, w2_32 = w1.float(), w2.float()
    output = fused_moe_cb_reference(hidden32, gating32, bias32, w1_32, w2_32, k, scale)
    header = struct.pack("<5Q", t, e, k, h, f)
    payload = (
        header
        + hidden32.numpy().tobytes()
        + gating32.numpy().tobytes()
        + bias32.numpy().tobytes()
        + w1_32.numpy().tobytes()
        + w2_32.numpy().tobytes()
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

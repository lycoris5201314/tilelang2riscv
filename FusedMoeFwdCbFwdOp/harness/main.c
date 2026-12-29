// Trusted ROI driver for the TileOps FusedMoeFwdCbFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [T, E, K, H, F], then hidden[T*H], gating[T*E], correction_bias[E],
// w1[E*2F*H] (w_gate_up, [E, 2F, H]) and w2[E*H*F] (w_down, [E, H, F]) as FP32.
// Output: out[T*H] FP32.
extern int32_t ame_fused_moe_cb(const float *, const float *, const float *, const float *,
                                const float *, float *, uint64_t, uint64_t, uint64_t, uint64_t,
                                uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[5];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t t = h[0], e = h[1], k = h[2], hd = h[3], f = h[4];
  if (!t || !e || !k || !hd || !f || k > e) return 11;
  float *hidden = read_buffer(input, t * hd * 4);
  float *gating = read_buffer(input, t * e * 4);
  float *cb = read_buffer(input, e * 4);
  float *w1 = read_buffer(input, e * 2 * f * hd * 4);
  float *w2 = read_buffer(input, e * hd * f * 4);
  float *out = output_buffer(t * hd * 4);
  if (!hidden || !gating || !cb || !w1 || !w2 || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_fused_moe_cb(hidden, gating, cb, w1, w2, out, t, e, k, hd, f);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, t * hd * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=fused_moe_cb cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

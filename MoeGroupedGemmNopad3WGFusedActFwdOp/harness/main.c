// Trusted ROI driver for the TileOps MoeGroupedGemmNopad3WGFusedActFwdOp workload
// (f32 ABI, bare-metal). Payload: uint64 header [numel, E, F, K], then a[numel*K] FP32,
// b[E*2F*K] FP32 ([E, 2F, K] gate||up), true_sizes[E] int32, true_offsets[E] int32.
// Output: c[numel*F] FP32.
extern int32_t ame_moe_gg_act(const float *, const float *, const int32_t *,
                              const int32_t *, float *, uint64_t, uint64_t, uint64_t,
                              uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[4];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t numel = h[0], e = h[1], ffn = h[2], k = h[3];
  if (!numel || !e || !ffn || !k) return 11;
  float *a = read_buffer(input, numel * k * 4);
  float *b = read_buffer(input, e * 2 * ffn * k * 4);
  int32_t *sizes = (int32_t *)read_buffer(input, e * 4);
  int32_t *offsets = (int32_t *)read_buffer(input, e * 4);
  float *out = output_buffer(numel * ffn * 4);
  if (!a || !b || !sizes || !offsets || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_moe_gg_act(a, b, sizes, offsets, out, numel, e, ffn, k);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, numel * ffn * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=moe_gg_act cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

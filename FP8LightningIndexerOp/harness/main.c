// Trusted ROI driver for the TileOps FP8LightningIndexerOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, S, H, D, S_kv, G], then index_q[B*S*H*D], index_k[B*S_kv*G*D],
// weights[S*H] as FP32, then cu_seqlen_ks[S], cu_seqlen_ke[S] as int32.
// Output: logits[B*S*S_kv*G] as FP32 (-inf outside each query's [ks, ke) window).
extern int32_t ame_fp8_indexer(const float *, const float *, const float *, const int32_t *,
                               const int32_t *, float *, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[6];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], s = h[1], heads = h[2], d = h[3], s_kv = h[4], g = h[5];
  if (!b || !s || !heads || !d || !s_kv || !g || heads % g) return 11;
  if (!product(b, product(s, product(heads, d)))) return 11;
  if (!product(b, product(s_kv, product(g, d)))) return 11;
  uint64_t n_out = product(b, product(s, product(s_kv, g)));
  if (!n_out || !product(s, heads)) return 11;
  float *q = read_buffer(input, b * s * heads * d * 4);
  float *k = read_buffer(input, b * s_kv * g * d * 4);
  float *w = read_buffer(input, s * heads * 4);
  int32_t *ks = (int32_t *)read_buffer(input, s * 4);
  int32_t *ke = (int32_t *)read_buffer(input, s * 4);
  float *out = output_buffer(n_out * 4);
  if (!q || !k || !w || !ks || !ke || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_fp8_indexer(q, k, w, ks, ke, out, b, s, heads, d, s_kv, g);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=fp8_indexer cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

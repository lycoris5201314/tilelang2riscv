// Trusted ROI driver for the TileOps GatedDeltaNetBwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, H, S, DK, DV, C], then do[B*H*S*DV], q[B*H*S*DK],
// k[B*H*S*DK], v[B*H*S*DV], g[B*H*S], beta[B*H*S], S[B*H*(S/C+1)*DK*DV] as FP32
// (BHSD, contiguous). Output (one FP32 buffer): dq[B*H*S*DK], dk[B*H*S*DK],
// dv[B*H*S*DV], dg[B*H*S], dbeta[B*H*S].
extern int32_t ame_gated_deltanet_bwd(const float *, const float *, const float *,
                                      const float *, const float *, const float *,
                                      const float *, float *, uint64_t, uint64_t,
                                      uint64_t, uint64_t, uint64_t, uint64_t);

static int bad(uint64_t n) { return !n || n == SIZE_MAX; }

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[6];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], heads = h[1], s = h[2], dk = h[3], dv = h[4], c = h[5];
  if (!b || !heads || !s || !dk || !dv || !c || s % c) return 11;
  uint64_t bhs = product(product(b, heads), s);
  uint64_t nc1 = s / c + 1;
  uint64_t nqk = product(bhs, dk);
  uint64_t nv = product(bhs, dv);
  uint64_t nstate = product(product(product(b, heads), nc1), product(dk, dv));
  if (bad(bhs) || bad(nqk) || bad(nv) || bad(nstate)) return 11;
  // dq[B*H*S*DK] + dk[B*H*S*DK] + dv[B*H*S*DV] + dg[B*H*S] + dbeta[B*H*S]
  uint64_t n_out = product(nqk, 2) + nv + product(bhs, 2);
  float *do_ = read_buffer(input, nv * 4);
  float *q = read_buffer(input, nqk * 4);
  float *k = read_buffer(input, nqk * 4);
  float *v = read_buffer(input, nv * 4);
  float *g = read_buffer(input, bhs * 4);
  float *beta = read_buffer(input, bhs * 4);
  float *s_in = read_buffer(input, nstate * 4);
  float *out = output_buffer(n_out * 4);
  if (!do_ || !q || !k || !v || !g || !beta || !s_in || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_gated_deltanet_bwd(do_, q, k, v, g, beta, s_in, out, b, heads, s, dk, dv, c);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=gated_deltanet_bwd cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

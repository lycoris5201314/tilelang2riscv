// Trusted ROI driver for the TileOps GatedDeltaNetFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, H, S, DK, DV, C], then q[B*H*S*DK], k[B*H*S*DK],
// v[B*H*S*DV], g[B*H*S], beta[B*H*S] as FP32. Output (one FP32 buffer, NC = ceil(S/C)):
// o[B*H*S*DV], S[B*H*(NC+1)*DK*DV], Aw[B*H*S*C], Au[B*H*S*C].
extern int32_t ame_gated_deltanet_fwd(const float *, const float *, const float *,
                                      const float *, const float *, float *, uint64_t,
                                      uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

static int bad(uint64_t n) { return !n || n == SIZE_MAX; }

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[6];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], heads = h[1], s = h[2], dk = h[3], dv = h[4], c = h[5];
  if (!b || !heads || !s || !dk || !dv || !c || s + c < s) return 11;
  uint64_t nc = (s + c - 1) / c;
  uint64_t bhs = product(product(b, heads), s);
  uint64_t nqk = product(bhs, dk);
  uint64_t nv = product(bhs, dv);
  uint64_t nstate = product(product(bhs / s, nc + 1), product(dk, dv));
  uint64_t ninv = product(bhs, c);
  if (bad(nqk) || bad(nv) || bad(nstate) || bad(ninv)) return 11;
  uint64_t n_out = nv + nstate + 2 * ninv;
  float *q = read_buffer(input, nqk * 4);
  float *k = read_buffer(input, nqk * 4);
  float *v = read_buffer(input, nv * 4);
  float *g = read_buffer(input, bhs * 4);
  float *beta = read_buffer(input, bhs * 4);
  float *out = output_buffer(n_out * 4);
  if (!q || !k || !v || !g || !beta || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_gated_deltanet_fwd(q, k, v, g, beta, out, b, heads, s, dk, dv, c);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=gated_deltanet_fwd cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

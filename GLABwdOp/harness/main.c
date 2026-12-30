// Trusted ROI driver for the TileOps GLABwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, T, H, K, V, C], then q[B*T*H*K], k[B*T*H*K],
// v[B*T*H*V], g[B*T*H*K], h[B*(T/C+1)*H*K*V], do[B*T*H*V], dht[B*H*K*V] as FP32
// (BTHD, contiguous; NC = T / C). Output (one FP32 buffer): dq[B*T*H*K],
// dk[B*T*H*K], dv[B*T*H*V], dg[B*T*H*K].
extern int32_t ame_gla_bwd(const float *, const float *, const float *, const float *,
                           const float *, const float *, const float *, float *,
                           uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

static int bad(uint64_t n) { return !n || n == SIZE_MAX; }

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[6];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], t = h[1], heads = h[2], k = h[3], v = h[4], c = h[5];
  if (!b || !t || !heads || !k || !v || !c || t % c) return 11;
  uint64_t nc = t / c;
  uint64_t bth = product(product(b, t), heads);
  uint64_t nqk = product(bth, k);
  uint64_t nv = product(bth, v);
  uint64_t nstate = product(product(b, heads), product(k, v));
  uint64_t nh = product(product(b, nc + 1), product(heads, product(k, v)));
  if (bad(nqk) || bad(nv) || bad(nstate) || bad(nh)) return 11;
  uint64_t n_in = 3 * nqk + 2 * nv + nh + nstate;
  uint64_t n_out = 3 * nqk + nv;
  if (bad(n_in) || bad(n_out)) return 11;
  float *q = read_buffer(input, nqk * 4);
  float *k_in = read_buffer(input, nqk * 4);
  float *v_in = read_buffer(input, nv * 4);
  float *g = read_buffer(input, nqk * 4);
  float *h_in = read_buffer(input, nh * 4);
  float *do_ = read_buffer(input, nv * 4);
  float *dht = read_buffer(input, nstate * 4);
  float *out = output_buffer(n_out * 4);
  if (!q || !k_in || !v_in || !g || !h_in || !do_ || !dht || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_gla_bwd(q, k_in, v_in, g, h_in, do_, dht, out,
                               b, t, heads, k, v, c);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=gla_bwd cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

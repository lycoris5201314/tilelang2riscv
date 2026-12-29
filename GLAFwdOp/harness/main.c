// Trusted ROI driver for the TileOps GLAFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, T, H, K, V, C], then q[B*T*H*K], k[B*T*H*K],
// v[B*T*H*V], g[B*T*H*K] as FP32 (BTHD, contiguous). Output (one FP32 buffer):
// o[B*T*H*V], final_state[B*H*K*V].
extern int32_t ame_gla_fwd(const float *, const float *, const float *,
                           const float *, float *, uint64_t, uint64_t,
                           uint64_t, uint64_t, uint64_t, uint64_t);

static int bad(uint64_t n) { return !n || n == SIZE_MAX; }

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[6];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], t = h[1], heads = h[2], k = h[3], v = h[4], c = h[5];
  if (!b || !t || !heads || !k || !v || !c || t % c) return 11;
  uint64_t bth = product(product(b, t), heads);
  uint64_t nqk = product(bth, k);
  uint64_t nv = product(bth, v);
  uint64_t nstate = product(product(b, heads), product(k, v));
  if (bad(nqk) || bad(nv) || bad(nstate)) return 11;
  uint64_t n_out = nv + nstate;
  float *q = read_buffer(input, nqk * 4);
  float *k_in = read_buffer(input, nqk * 4);
  float *v_in = read_buffer(input, nv * 4);
  float *g = read_buffer(input, nqk * 4);
  float *out = output_buffer(n_out * 4);
  if (!q || !k_in || !v_in || !g || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_gla_fwd(q, k_in, v_in, g, out, b, t, heads, k, v, c);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=gla_fwd cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

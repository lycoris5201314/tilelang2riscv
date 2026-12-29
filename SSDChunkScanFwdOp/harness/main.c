// Trusted ROI driver for the TileOps SSDChunkScanFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, S, H, P, G, N, Q, NC], then x[B*S*H*P], cb[B*NC*G*Q*Q],
// dA_cumsum[B*H*NC*Q], C[B*S*G*N], prev_states[B*NC*H*P*N], dt[B*H*NC*Q] as FP32.
// Output: out[B*S*H*P] FP32.
extern int32_t ame_ssd_chunk_scan(const float *, const float *, const float *,
                                  const float *, const float *, const float *,
                                  float *, uint64_t, uint64_t, uint64_t, uint64_t,
                                  uint64_t, uint64_t, uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[8];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], s = h[1], nh = h[2], p = h[3], g = h[4], n = h[5], q = h[6], nc = h[7];
  if (!b || !s || !nh || !p || !g || !n || !q || !nc || s != nc * q || nh % g) return 11;
  size_t bs = product(b, s);
  size_t x_n = product(bs, product(nh, p));
  size_t cb_n = product(product(b, nc), product(g, product(q, q)));
  size_t hq = product(b, product(nh, product(nc, q)));
  size_t c_n = product(bs, product(g, n));
  size_t ps_n = product(product(b, nc), product(nh, product(p, n)));
  size_t out_n = x_n;
  if (!x_n || !cb_n || !hq || !c_n || !ps_n || x_n * 4 / 4 != x_n) return 11;
  float *x = read_buffer(input, x_n * 4);
  float *cb = read_buffer(input, cb_n * 4);
  float *da = read_buffer(input, hq * 4);
  float *c = read_buffer(input, c_n * 4);
  float *ps = read_buffer(input, ps_n * 4);
  float *dt = read_buffer(input, hq * 4);
  float *out = output_buffer(out_n * 4);
  if (!x || !cb || !da || !c || !ps || !dt || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_ssd_chunk_scan(x, cb, da, c, ps, dt, out, b, s, nh, p, g, n, q);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, out_n * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=ssd_chunk_scan cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

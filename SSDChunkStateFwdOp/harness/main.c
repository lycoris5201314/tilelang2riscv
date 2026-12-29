// Trusted ROI driver for the TileOps SSDChunkStateFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, S, H, P, G, N, Q, NC], then x[B*S*H*P], Bmat[B*S*G*N],
// dt[B*H*NC*Q], dA_cumsum[B*H*NC*Q] as FP32. Output: states[B*NC*H*P*N] FP32 (P before N).
extern int32_t ame_ssd_chunk_state(const float *, const float *, const float *,
                                   const float *, float *, uint64_t, uint64_t,
                                   uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[8];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], s = h[1], nh = h[2], p = h[3], g = h[4], n = h[5], q = h[6], nc = h[7];
  if (!b || !s || !nh || !p || !g || !n || !q || !nc || s != nc * q || nh % g) return 11;
  size_t bs = product(b, s);
  size_t x_n = product(bs, product(nh, p));
  size_t bmat_n = product(bs, product(g, n));
  size_t hq = product(b, product(nh, nc * q));
  size_t out_n = product(product(b, nc), product(nh, product(p, n)));
  if (!x_n || !bmat_n || !hq || !out_n || x_n * 4 / 4 != x_n) return 11;
  float *x = read_buffer(input, x_n * 4);
  float *bmat = read_buffer(input, bmat_n * 4);
  float *dt = read_buffer(input, hq * 4);
  float *da = read_buffer(input, hq * 4);
  float *out = output_buffer(out_n * 4);
  if (!x || !bmat || !dt || !da || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_ssd_chunk_state(x, bmat, dt, da, out, b, s, nh, p, g, n, q);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, out_n * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=ssd_chunk_state cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

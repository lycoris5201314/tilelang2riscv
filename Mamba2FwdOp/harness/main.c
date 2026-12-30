// Trusted ROI driver for the TileOps Mamba2FwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [B, S, H, P, G, N, Q, NC], then x[B*S*H*P], dt[B*S*H], A[H],
// B[B*S*G*N], C[B*S*G*N], dt_bias[H] as FP32 (contiguous row-major).
// Output (one FP32 buffer): y[B*S*H*P] then final_states[B*H*P*N].
extern int32_t ame_mamba2_fwd(const float *, const float *, const float *,
                              const float *, const float *, const float *, float *,
                              uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                              uint64_t, uint64_t);

static int bad(uint64_t n) { return !n || n == SIZE_MAX; }

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[8];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t b = h[0], s = h[1], nh = h[2], p = h[3], g = h[4], n = h[5], q = h[6], nc = h[7];
  if (!b || !s || !nh || !p || !g || !n || !q || !nc || s != nc * q || nh % g) return 11;
  size_t bs = product(b, s);
  size_t x_n = product(bs, product(nh, p));
  size_t dt_n = product(bs, nh);
  size_t bc_n = product(bs, product(g, n));
  size_t y_n = x_n;
  size_t fs_n = product(product(b, nh), product(p, n));
  if (bad(x_n) || bad(dt_n) || bad(bc_n) || bad(fs_n)) return 11;
  uint64_t n_out = y_n + fs_n;
  float *x = read_buffer(input, x_n * 4);
  float *dt = read_buffer(input, dt_n * 4);
  float *a = read_buffer(input, nh * 4);
  float *bmat = read_buffer(input, bc_n * 4);
  float *cmat = read_buffer(input, bc_n * 4);
  float *dtb = read_buffer(input, nh * 4);
  float *out = output_buffer(n_out * 4);
  if (!x || !dt || !a || !bmat || !cmat || !dtb || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_mamba2_fwd(x, dt, a, bmat, cmat, dtb, out, b, s, nh, p, g, n, q);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n_out * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=mamba2_fwd cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

// Trusted ROI driver for the TileOps Conv2dBiasFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [N, C_in, H, W, C_out, kH, kW, stride, padding, dilation, groups],
// then x[N*C_in*H*W], weight[C_out*(C_in/groups)*kH*kW], bias[C_out] as FP32 (NCHW).
// Output: y[N*C_out*outH*outW] as FP32.
extern int32_t ame_conv2d_bias(const float *, const float *, const float *, float *,
                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[12];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t n = h[0], c_in = h[1], hin = h[2], win = h[3], c_out = h[4];
  uint64_t kh = h[5], kw = h[6], stride = h[7], pad = h[8], dil = h[9], groups = h[10];
  if (!n || !c_in || !hin || !win || !c_out || !kh || !kw || !stride || !dil || !groups) return 11;
  if (!product(n, c_in) || !product(c_out, kh) || !product(hin, win)) return 11;
  uint64_t c_in_g = c_in / groups;
  uint64_t hout = (hin + 2 * pad - dil * (kh - 1) - 1) / stride + 1;
  uint64_t wout = (win + 2 * pad - dil * (kw - 1) - 1) / stride + 1;
  float *x = read_buffer(input, n * c_in * hin * win * 4);
  float *w = read_buffer(input, c_out * c_in_g * kh * kw * 4);
  float *b = read_buffer(input, c_out * 4);
  float *out = output_buffer(n * c_out * hout * wout * 4);
  if (!x || !w || !b || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_conv2d_bias(x, w, b, out, n, c_in, hin, win, c_out, kh, kw,
                                   stride, pad, dil, groups);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n * c_out * hout * wout * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=conv2d_bias cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

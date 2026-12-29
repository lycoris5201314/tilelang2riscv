// Trusted ROI driver for the TileOps Conv3dBiasFwdOp workload (f32 ABI, bare-metal).
// Payload: uint64 header [N, C_in, D, H, W, C_out, kD, kH, kW, stride, padding, dilation, groups],
// then x[N*C_in*D*H*W], weight[C_out*(C_in/groups)*kD*kH*kW], bias[C_out] as FP32 (NCDHW).
// Output: y[N*C_out*outD*outH*outW] as FP32.
extern int32_t ame_conv3d_bias(const float *, const float *, const float *, float *,
                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t,
                               uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);

int main(int argc, char **argv) {
  if (argc != 3) return 10;
  long input = open_file(argv[1], 1);
  uint64_t h[13];
  if (input < 0 || transfer(6, input, h, sizeof(h))) return 11;
  uint64_t n = h[0], c_in = h[1], din = h[2], hin = h[3], win = h[4], c_out = h[5];
  uint64_t kd = h[6], kh = h[7], kw = h[8], stride = h[9], pad = h[10], dil = h[11], groups = h[12];
  if (!n || !c_in || !din || !hin || !win || !c_out || !kd || !kh || !kw || !stride || !dil || !groups) return 11;
  if (!product(n, c_in) || !product(c_out, kd) || !product(din, hin) || !product(c_in, din)) return 11;
  uint64_t c_in_g = c_in / groups;
  uint64_t dout = (din + 2 * pad - dil * (kd - 1) - 1) / stride + 1;
  uint64_t hout = (hin + 2 * pad - dil * (kh - 1) - 1) / stride + 1;
  uint64_t wout = (win + 2 * pad - dil * (kw - 1) - 1) / stride + 1;
  float *x = read_buffer(input, n * c_in * din * hin * win * 4);
  float *w = read_buffer(input, c_out * c_in_g * kd * kh * kw * 4);
  float *b = read_buffer(input, c_out * 4);
  float *out = output_buffer(n * c_out * dout * hout * wout * 4);
  if (!x || !w || !b || !out) return 12;
  struct measurement begin = begin_measurement();
  int32_t status = ame_conv3d_bias(x, w, b, out, n, c_in, din, hin, win, c_out, kd, kh, kw,
                                   stride, pad, dil, groups);
  struct measurement m = end_measurement(begin);
  if (status) return status;
  close_file(input);
  long output = open_file(argv[2], 5);
  if (output < 0 || transfer(5, output, out, n * c_out * dout * hout * wout * 4)) return 13;
  close_file(output);
  fprintf(stderr, "AME_ROI name=conv3d_bias cycles=%llu instructions=%llu\n",
          (unsigned long long)m.cycles, (unsigned long long)m.instructions);
  return 0;
}

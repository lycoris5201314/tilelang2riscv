/* RVV+AME mixed candidate. Original contiguous FP32 [N,4,4].
 * Lane XORs never cross a 16-element matrix. Only 16 or 32 active lanes.
 * Adds eps on every normalization. Fixed requested rounds, no convergence exit.
 * Pairwise FP32 sum order differs from AME; validate against original reference.
 */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
typedef __rvv_float32m2_t vec;
typedef __rvv_uint32m2_t uvec;
static __attribute__((always_inline)) inline vec
norm(vec x,uvec first,uvec second,size_t vl) {
 vec pair=__riscv_vrgather_vv_f32m2(x,first,vl);
 vec sum=__riscv_vfadd_vv_f32m2(x,pair,vl);
 pair=__riscv_vrgather_vv_f32m2(sum,second,vl);
 sum=__riscv_vfadd_vv_f32m2(sum,pair,vl);
 sum=__riscv_vfadd_vf_f32m2(sum,1.0e-6f,vl);
 vec inv=__riscv_vfrdiv_vf_f32m2(sum,1.0f,vl);
 return __riscv_vfmul_vv_f32m2(x,inv,vl);
}
void sink_rvv_normalize(float *out,uint64_t n,int64_t rounds) {
 const size_t full=16;
 uvec lane=__riscv_vid_v_u32m2(full);
 uvec ix1=__riscv_vxor_vx_u32m2(lane,1,full);
 uvec ix2=__riscv_vxor_vx_u32m2(lane,2,full);
 uvec ix4=__riscv_vxor_vx_u32m2(lane,4,full);
 uvec ix8=__riscv_vxor_vx_u32m2(lane,8,full);
 uint64_t total=n*16;
 for(uint64_t i=0;i<total;i+=full) {
  size_t vl=(total-i<full)?(size_t)(total-i):full;
  vec value=__riscv_vle32_v_f32m2(out+i,vl);
  value=norm(value,ix4,ix8,vl);
  for(int64_t r=1;r<rounds;++r) {
   value=norm(value,ix1,ix2,vl);
   value=norm(value,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,value,vl);
 }
}

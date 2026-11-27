/* RVV+AME mixed candidate. Original contiguous FP32 [N,4,4].
 * Lane XORs never cross a 16-element matrix. Only 16 or 32 active lanes.
 * Adds eps on every normalization. Fixed requested rounds, no convergence exit.
 * Pairwise FP32 sum order differs from AME; validate against original reference.
 */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
typedef __rvv_float32m4_t vec;
typedef __rvv_uint32m4_t uvec;
static __attribute__((always_inline)) inline vec
norm(vec x,uvec first,uvec second,size_t vl) {
 vec pair=__riscv_vrgather_vv_f32m4(x,first,vl);
 vec sum=__riscv_vfadd_vv_f32m4(x,pair,vl);
 pair=__riscv_vrgather_vv_f32m4(sum,second,vl);
 sum=__riscv_vfadd_vv_f32m4(sum,pair,vl);
 sum=__riscv_vfadd_vf_f32m4(sum,1.0e-6f,vl);
 vec inv=__riscv_vfrdiv_vf_f32m4(sum,1.0f,vl);
 return __riscv_vfmul_vv_f32m4(x,inv,vl);
}
/* RVV+AME mixed candidate. Original contiguous FP32 [N,4,4].
 * Lane XORs never cross a 16-element matrix. Only 16 or 32 active lanes.
 * Adds eps on every normalization. Fixed requested rounds, no convergence exit.
 * Pairwise FP32 sum order differs from AME; validate against original reference.
 */
#include <stddef.h>
#include <stdint.h>
#include <riscv_vector.h>
typedef __rvv_float32m2_t vec16;
typedef __rvv_uint32m2_t uvec16;
static __attribute__((always_inline)) inline vec16
norm16(vec16 x,uvec16 first,uvec16 second,size_t vl) {
 vec16 pair=__riscv_vrgather_vv_f32m2(x,first,vl);
 vec16 sum=__riscv_vfadd_vv_f32m2(x,pair,vl);
 pair=__riscv_vrgather_vv_f32m2(sum,second,vl);
 sum=__riscv_vfadd_vv_f32m2(sum,pair,vl);
 sum=__riscv_vfadd_vf_f32m2(sum,1.0e-6f,vl);
 vec16 inv=__riscv_vfrdiv_vf_f32m2(sum,1.0f,vl);
 return __riscv_vfmul_vv_f32m2(x,inv,vl);
}
static __attribute__((noinline)) void sink_rvv_tail(float *out,uint64_t n,int64_t rounds) {
 const size_t full=16;
 uvec16 lane=__riscv_vid_v_u32m2(full);
 uvec16 ix1=__riscv_vxor_vx_u32m2(lane,1,full);
 uvec16 ix2=__riscv_vxor_vx_u32m2(lane,2,full);
 uvec16 ix4=__riscv_vxor_vx_u32m2(lane,4,full);
 uvec16 ix8=__riscv_vxor_vx_u32m2(lane,8,full);
 uint64_t total=n*16;
 uint64_t i=0;
 for(;i+full<=total;i+=full) {
  const size_t vl=full;
  vec16 value=__riscv_vle32_v_f32m2(out+i,vl);
  value=norm16(value,ix4,ix8,vl);
  for(int64_t r=1;r<rounds;++r) {
   value=norm16(value,ix1,ix2,vl);
   value=norm16(value,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,value,vl);
 }
}

static __attribute__((noinline)) void sink_rvv_tail32(float *out,uint64_t n,int64_t rounds) {
 const size_t full=32;
 uvec lane=__riscv_vid_v_u32m4(full);
 uvec ix1=__riscv_vxor_vx_u32m4(lane,1,full);
 uvec ix2=__riscv_vxor_vx_u32m4(lane,2,full);
 uvec ix4=__riscv_vxor_vx_u32m4(lane,4,full);
 uvec ix8=__riscv_vxor_vx_u32m4(lane,8,full);
 uint64_t total=n*16;
 uint64_t i=0;
 for(;i+full<=total;i+=full) {
  const size_t vl=full;
  vec value=__riscv_vle32_v_f32m4(out+i,vl);
  value=norm(value,ix4,ix8,vl);
  for(int64_t r=1;r<rounds;++r) {
   value=norm(value,ix1,ix2,vl);
   value=norm(value,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m4(out+i,value,vl);
 }
 if(i<total) sink_rvv_tail(out+i,1,rounds);
}

/* A register holds one fixed (row,column) element from eight matrices.
 * All sixteen data vectors remain live across normalization rounds.
 * Row/column sums use (a+b)+(c+d), FP32 eps and reciprocal/multiply.
 * Strided loads/stores do not allocate or transpose a separate memory buffer.
 */
typedef __rvv_float32m1_t vec8;
#define NORM4(A,B,C,D) do { \
 vec8 ab=__riscv_vfadd_vv_f32m1(A,B,8); \
 vec8 cd=__riscv_vfadd_vv_f32m1(C,D,8); \
 vec8 s=__riscv_vfadd_vv_f32m1(ab,cd,8); \
 s=__riscv_vfadd_vf_f32m1(s,1.0e-6f,8); \
 vec8 inv=__riscv_vfrdiv_vf_f32m1(s,1.0f,8); \
 A=__riscv_vfmul_vv_f32m1(A,inv,8); \
 B=__riscv_vfmul_vv_f32m1(B,inv,8); \
 C=__riscv_vfmul_vv_f32m1(C,inv,8); \
 D=__riscv_vfmul_vv_f32m1(D,inv,8); \
} while(0)
__attribute__((noinline)) void sink_rvv_soa8(float *out,uint64_t n,int64_t rounds) {
 uint64_t t=0;
 for(;t+8<=n;t+=8) {
  float *p=out+t*16;
  vec8 a00=__riscv_vlse32_v_f32m1(p+0,64,8);
  vec8 a01=__riscv_vlse32_v_f32m1(p+1,64,8);
  vec8 a02=__riscv_vlse32_v_f32m1(p+2,64,8);
  vec8 a03=__riscv_vlse32_v_f32m1(p+3,64,8);
  vec8 a10=__riscv_vlse32_v_f32m1(p+4,64,8);
  vec8 a11=__riscv_vlse32_v_f32m1(p+5,64,8);
  vec8 a12=__riscv_vlse32_v_f32m1(p+6,64,8);
  vec8 a13=__riscv_vlse32_v_f32m1(p+7,64,8);
  vec8 a20=__riscv_vlse32_v_f32m1(p+8,64,8);
  vec8 a21=__riscv_vlse32_v_f32m1(p+9,64,8);
  vec8 a22=__riscv_vlse32_v_f32m1(p+10,64,8);
  vec8 a23=__riscv_vlse32_v_f32m1(p+11,64,8);
  vec8 a30=__riscv_vlse32_v_f32m1(p+12,64,8);
  vec8 a31=__riscv_vlse32_v_f32m1(p+13,64,8);
  vec8 a32=__riscv_vlse32_v_f32m1(p+14,64,8);
  vec8 a33=__riscv_vlse32_v_f32m1(p+15,64,8);
  NORM4(a00,a10,a20,a30);
  NORM4(a01,a11,a21,a31);
  NORM4(a02,a12,a22,a32);
  NORM4(a03,a13,a23,a33);
  for(int64_t repeat=1;repeat<rounds;++repeat) {
   NORM4(a00,a01,a02,a03);
   NORM4(a10,a11,a12,a13);
   NORM4(a20,a21,a22,a23);
   NORM4(a30,a31,a32,a33);
   NORM4(a00,a10,a20,a30);
   NORM4(a01,a11,a21,a31);
   NORM4(a02,a12,a22,a32);
   NORM4(a03,a13,a23,a33);
  }
  __riscv_vsse32_v_f32m1(p+0,64,a00,8);
  __riscv_vsse32_v_f32m1(p+1,64,a01,8);
  __riscv_vsse32_v_f32m1(p+2,64,a02,8);
  __riscv_vsse32_v_f32m1(p+3,64,a03,8);
  __riscv_vsse32_v_f32m1(p+4,64,a10,8);
  __riscv_vsse32_v_f32m1(p+5,64,a11,8);
  __riscv_vsse32_v_f32m1(p+6,64,a12,8);
  __riscv_vsse32_v_f32m1(p+7,64,a13,8);
  __riscv_vsse32_v_f32m1(p+8,64,a20,8);
  __riscv_vsse32_v_f32m1(p+9,64,a21,8);
  __riscv_vsse32_v_f32m1(p+10,64,a22,8);
  __riscv_vsse32_v_f32m1(p+11,64,a23,8);
  __riscv_vsse32_v_f32m1(p+12,64,a30,8);
  __riscv_vsse32_v_f32m1(p+13,64,a31,8);
  __riscv_vsse32_v_f32m1(p+14,64,a32,8);
  __riscv_vsse32_v_f32m1(p+15,64,a33,8);
 }
 if(t<n) sink_rvv_tail32(out+t*16,n-t,rounds);
}
#undef NORM4

/* Measurements favor SoA8 for R=20, whereas R=3 is slower.
 * Dispatch by the public iteration count; do not reduce or approximate it.
 * A batch smaller than eight cannot use the full SoA8 path.
 */
void sink_rvv_normalize(float *out,uint64_t n,int64_t rounds) {
 if(rounds==20 && n>=8) sink_rvv_soa8(out,n,rounds);
 else sink_rvv_tail32(out,n,rounds);
}

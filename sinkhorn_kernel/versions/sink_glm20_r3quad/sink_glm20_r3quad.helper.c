/* Experiment: direct vfdiv replaces reciprocal then multiply; no fast math. */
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
 return __riscv_vfdiv_vv_f32m4(x,sum,vl);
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
 return __riscv_vfdiv_vv_f32m2(x,sum,vl);
}

/* Initial row softmax has no epsilon in its denominator.
 * Only the output receives epsilon; subsequent normalizations keep denominator epsilon.
 */
static __attribute__((always_inline)) inline vec
soft32(vec x,uvec ix1,uvec ix2,size_t vl) {
 vec pair=__riscv_vrgather_vv_f32m4(x,ix1,vl);
 vec sum=__riscv_vfadd_vv_f32m4(x,pair,vl);
 pair=__riscv_vrgather_vv_f32m4(sum,ix2,vl);
 sum=__riscv_vfadd_vv_f32m4(sum,pair,vl);
 return __riscv_vfadd_vf_f32m4(__riscv_vfdiv_vv_f32m4(x,sum,vl),1.0e-6f,vl);
}
static __attribute__((always_inline)) inline vec16
soft16(vec16 x,uvec16 ix1,uvec16 ix2,size_t vl) {
 vec16 pair=__riscv_vrgather_vv_f32m2(x,ix1,vl);
 vec16 sum=__riscv_vfadd_vv_f32m2(x,pair,vl);
 pair=__riscv_vrgather_vv_f32m2(sum,ix2,vl);
 sum=__riscv_vfadd_vv_f32m2(sum,pair,vl);
 return __riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(x,sum,vl),1.0e-6f,vl);
}
/* GLM-SINK-005: interleaved two-matrix step. Each stage applies the identical
 * norm16 tree to a and b; writing the a and b halves of one stage adjacently
 * gives the scheduler two independent six-latency FP chains instead of one. */
static __attribute__((always_inline)) inline void
norm16_pair(vec16 *pa,vec16 *pb,uvec16 first,uvec16 second,size_t vl) {
 vec16 pair_a=__riscv_vrgather_vv_f32m2(*pa,first,vl);
 vec16 pair_b=__riscv_vrgather_vv_f32m2(*pb,first,vl);
 vec16 sum_a=__riscv_vfadd_vv_f32m2(*pa,pair_a,vl);
 vec16 sum_b=__riscv_vfadd_vv_f32m2(*pb,pair_b,vl);
 pair_a=__riscv_vrgather_vv_f32m2(sum_a,second,vl);
 pair_b=__riscv_vrgather_vv_f32m2(sum_b,second,vl);
 sum_a=__riscv_vfadd_vv_f32m2(sum_a,pair_a,vl);
 sum_b=__riscv_vfadd_vv_f32m2(sum_b,pair_b,vl);
 sum_a=__riscv_vfadd_vf_f32m2(sum_a,1.0e-6f,vl);
 sum_b=__riscv_vfadd_vf_f32m2(sum_b,1.0e-6f,vl);
 *pa=__riscv_vfdiv_vv_f32m2(*pa,sum_a,vl);
 *pb=__riscv_vfdiv_vv_f32m2(*pb,sum_b,vl);
}
static __attribute__((always_inline)) inline void
soft16_pair(vec16 *pa,vec16 *pb,uvec16 ix1,uvec16 ix2,size_t vl) {
 vec16 pair_a=__riscv_vrgather_vv_f32m2(*pa,ix1,vl);
 vec16 pair_b=__riscv_vrgather_vv_f32m2(*pb,ix1,vl);
 vec16 sum_a=__riscv_vfadd_vv_f32m2(*pa,pair_a,vl);
 vec16 sum_b=__riscv_vfadd_vv_f32m2(*pb,pair_b,vl);
 pair_a=__riscv_vrgather_vv_f32m2(sum_a,ix2,vl);
 pair_b=__riscv_vrgather_vv_f32m2(sum_b,ix2,vl);
 sum_a=__riscv_vfadd_vv_f32m2(sum_a,pair_a,vl);
 sum_b=__riscv_vfadd_vv_f32m2(sum_b,pair_b,vl);
 *pa=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pa,sum_a,vl),1.0e-6f,vl);
 *pb=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pb,sum_b,vl),1.0e-6f,vl);
}

/* GLM-SINK-020: interleaved four-matrix steps for the R==3 quad main.
 * Each matrix receives exactly the same per-matrix FP32 operation order as
 * soft16_pair/norm16_pair: identical pairwise gather/add tree, denominator
 * eps rules (softmax denominator without eps, output +eps; normalizations
 * denominator +eps) and direct vfdiv. Processing matrix-by-matrix at each
 * stage keeps temporaries short-lived: only pair_x/sum_x exist per matrix,
 * they die at that matrix's vfdiv, so peak vector pressure is the four data
 * m2 (8 physical) + four index m2 (8 physical) + at most a few m2
 * temporaries, well under 32 registers. */
static __attribute__((always_inline)) inline void
norm16_quad(vec16 *pa,vec16 *pb,vec16 *pc,vec16 *pd,
            uvec16 first,uvec16 second,size_t vl) {
 vec16 pair_a=__riscv_vrgather_vv_f32m2(*pa,first,vl);
 vec16 sum_a=__riscv_vfadd_vv_f32m2(*pa,pair_a,vl);
 pair_a=__riscv_vrgather_vv_f32m2(sum_a,second,vl);
 sum_a=__riscv_vfadd_vv_f32m2(sum_a,pair_a,vl);
 sum_a=__riscv_vfadd_vf_f32m2(sum_a,1.0e-6f,vl);
 *pa=__riscv_vfdiv_vv_f32m2(*pa,sum_a,vl);
 vec16 pair_b=__riscv_vrgather_vv_f32m2(*pb,first,vl);
 vec16 sum_b=__riscv_vfadd_vv_f32m2(*pb,pair_b,vl);
 pair_b=__riscv_vrgather_vv_f32m2(sum_b,second,vl);
 sum_b=__riscv_vfadd_vv_f32m2(sum_b,pair_b,vl);
 sum_b=__riscv_vfadd_vf_f32m2(sum_b,1.0e-6f,vl);
 *pb=__riscv_vfdiv_vv_f32m2(*pb,sum_b,vl);
 vec16 pair_c=__riscv_vrgather_vv_f32m2(*pc,first,vl);
 vec16 sum_c=__riscv_vfadd_vv_f32m2(*pc,pair_c,vl);
 pair_c=__riscv_vrgather_vv_f32m2(sum_c,second,vl);
 sum_c=__riscv_vfadd_vv_f32m2(sum_c,pair_c,vl);
 sum_c=__riscv_vfadd_vf_f32m2(sum_c,1.0e-6f,vl);
 *pc=__riscv_vfdiv_vv_f32m2(*pc,sum_c,vl);
 vec16 pair_d=__riscv_vrgather_vv_f32m2(*pd,first,vl);
 vec16 sum_d=__riscv_vfadd_vv_f32m2(*pd,pair_d,vl);
 pair_d=__riscv_vrgather_vv_f32m2(sum_d,second,vl);
 sum_d=__riscv_vfadd_vv_f32m2(sum_d,pair_d,vl);
 sum_d=__riscv_vfadd_vf_f32m2(sum_d,1.0e-6f,vl);
 *pd=__riscv_vfdiv_vv_f32m2(*pd,sum_d,vl);
}
static __attribute__((always_inline)) inline void
soft16_quad(vec16 *pa,vec16 *pb,vec16 *pc,vec16 *pd,
            uvec16 ix1,uvec16 ix2,size_t vl) {
 vec16 pair_a=__riscv_vrgather_vv_f32m2(*pa,ix1,vl);
 vec16 sum_a=__riscv_vfadd_vv_f32m2(*pa,pair_a,vl);
 pair_a=__riscv_vrgather_vv_f32m2(sum_a,ix2,vl);
 sum_a=__riscv_vfadd_vv_f32m2(sum_a,pair_a,vl);
 *pa=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pa,sum_a,vl),1.0e-6f,vl);
 vec16 pair_b=__riscv_vrgather_vv_f32m2(*pb,ix1,vl);
 vec16 sum_b=__riscv_vfadd_vv_f32m2(*pb,pair_b,vl);
 pair_b=__riscv_vrgather_vv_f32m2(sum_b,ix2,vl);
 sum_b=__riscv_vfadd_vv_f32m2(sum_b,pair_b,vl);
 *pb=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pb,sum_b,vl),1.0e-6f,vl);
 vec16 pair_c=__riscv_vrgather_vv_f32m2(*pc,ix1,vl);
 vec16 sum_c=__riscv_vfadd_vv_f32m2(*pc,pair_c,vl);
 pair_c=__riscv_vrgather_vv_f32m2(sum_c,ix2,vl);
 sum_c=__riscv_vfadd_vv_f32m2(sum_c,pair_c,vl);
 *pc=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pc,sum_c,vl),1.0e-6f,vl);
 vec16 pair_d=__riscv_vrgather_vv_f32m2(*pd,ix1,vl);
 vec16 sum_d=__riscv_vfadd_vv_f32m2(*pd,pair_d,vl);
 pair_d=__riscv_vrgather_vv_f32m2(sum_d,ix2,vl);
 sum_d=__riscv_vfadd_vv_f32m2(sum_d,pair_d,vl);
 *pd=__riscv_vfadd_vf_f32m2(__riscv_vfdiv_vv_f32m2(*pd,sum_d,vl),1.0e-6f,vl);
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
  value=soft16(value,ix1,ix2,vl);
  value=norm16(value,ix4,ix8,vl);
  for(int64_t r=1;r<rounds;++r) {
   value=norm16(value,ix1,ix2,vl);
   value=norm16(value,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,value,vl);
 }
}

/* GLM-SINK-005: the 32-element tail loop is now two interleaved full
 * VL16/m2 vectors per iteration (two whole matrices). The lane/XOR indices
 * are built once outside the loop and shared by both vectors. Each matrix
 * receives exactly soft16 then norm16(column) then (rounds-1) row+column
 * pairs, using the same pairwise FP32 trees and direct vfdiv as before.
 * Loads of both matrices happen before any store, so in-place operation on
 * out keeps identical semantics. */
static __attribute__((noinline)) void sink_rvv_tail32(float *out,uint64_t n,int64_t rounds) {
 const size_t full=16;
 uvec16 lane=__riscv_vid_v_u32m2(full);
 uvec16 ix1=__riscv_vxor_vx_u32m2(lane,1,full);
 uvec16 ix2=__riscv_vxor_vx_u32m2(lane,2,full);
 uvec16 ix4=__riscv_vxor_vx_u32m2(lane,4,full);
 uvec16 ix8=__riscv_vxor_vx_u32m2(lane,8,full);
 uint64_t total=n*16;
 uint64_t i=0;
 for(;i+32<=total;i+=32) {
  const size_t vl=full;
  vec16 a=__riscv_vle32_v_f32m2(out+i,vl);
  vec16 b=__riscv_vle32_v_f32m2(out+i+16,vl);
  soft16_pair(&a,&b,ix1,ix2,vl);
  norm16_pair(&a,&b,ix4,ix8,vl);
  for(int64_t r=1;r<rounds;++r) {
   norm16_pair(&a,&b,ix1,ix2,vl);
   norm16_pair(&a,&b,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,a,vl);
  __riscv_vse32_v_f32m2(out+i+16,b,vl);
 }
 if(i<total) sink_rvv_tail(out+i,1,rounds);
}

/* GLM-SINK-020: rounds==3 constant specialization, quad main.
 * Main loop handles FOUR full VL16/m2 matrices (64 elements) per iteration;
 * all four are loaded before any store. Shared XOR indices are built once.
 * Per matrix the sequence is exactly the GLM-SINK-010 sequence: one soft16
 * (denominator without eps, result +eps), then column norm, then two fully
 * unrolled constant row+column pairs. Full work per four-matrix group is
 * 24 m2 vfdiv and 48 m2 vrgather, versus two baseline pair groups of 12
 * vfdiv / 24 vrgather each (instruction counts, not cycles). Quad helpers
 * apply identical per-matrix arithmetic so the compiler has four independent
 * FP chains to interleave; temporaries are scoped per matrix to limit live
 * vector registers. The residual two-matrix loop and the odd single-matrix
 * tail keep the original behavior, so N==2 and N==3 are unchanged paths. */
__attribute__((noinline,section(".sink3"))) void sink_rvv_r3_pair(float *out,uint64_t n) {
 const size_t full=16;
 uvec16 lane=__riscv_vid_v_u32m2(full);
 uvec16 ix1=__riscv_vxor_vx_u32m2(lane,1,full);
 uvec16 ix2=__riscv_vxor_vx_u32m2(lane,2,full);
 uvec16 ix4=__riscv_vxor_vx_u32m2(lane,4,full);
 uvec16 ix8=__riscv_vxor_vx_u32m2(lane,8,full);
 uint64_t total=n*16;
 uint64_t i=0;
 /* Quad main: four whole matrices per iteration. */
 for(;i+64<=total;i+=64) {
  const size_t vl=full;
  vec16 a=__riscv_vle32_v_f32m2(out+i,vl);
  vec16 b=__riscv_vle32_v_f32m2(out+i+16,vl);
  vec16 c=__riscv_vle32_v_f32m2(out+i+32,vl);
  vec16 d=__riscv_vle32_v_f32m2(out+i+48,vl);
  soft16_quad(&a,&b,&c,&d,ix1,ix2,vl);
  norm16_quad(&a,&b,&c,&d,ix4,ix8,vl);
  /* Constant count for r=1..2: two row+column pairs, fully unrolled. */
  #pragma clang loop unroll(full)
  for(int r=1;r<3;++r) {
   norm16_quad(&a,&b,&c,&d,ix1,ix2,vl);
   norm16_quad(&a,&b,&c,&d,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,a,vl);
  __riscv_vse32_v_f32m2(out+i+16,b,vl);
  __riscv_vse32_v_f32m2(out+i+32,c,vl);
  __riscv_vse32_v_f32m2(out+i+48,d,vl);
 }
 /* Residual pair: original two-matrix loop, same bounds. */
 for(;i+32<=total;i+=32) {
  const size_t vl=full;
  vec16 a=__riscv_vle32_v_f32m2(out+i,vl);
  vec16 b=__riscv_vle32_v_f32m2(out+i+16,vl);
  soft16_pair(&a,&b,ix1,ix2,vl);
  norm16_pair(&a,&b,ix4,ix8,vl);
  #pragma clang loop unroll(full)
  for(int r=1;r<3;++r) {
   norm16_pair(&a,&b,ix1,ix2,vl);
   norm16_pair(&a,&b,ix4,ix8,vl);
  }
  __riscv_vse32_v_f32m2(out+i,a,vl);
  __riscv_vse32_v_f32m2(out+i+16,b,vl);
 }
 if(i<total) sink_rvv_tail(out+i,1,3);
}

/* A register holds one fixed (row,column) element from eight matrices.
 * All sixteen data vectors remain live across normalization rounds.
 * Row/column sums use (a+b)+(c+d), FP32 eps and direct division.
 * Strided loads/stores do not allocate or transpose a separate memory buffer.
 */
typedef __rvv_float32m1_t vec8;
#define NORM4(A,B,C,D) do { \
 vec8 ab=__riscv_vfadd_vv_f32m1(A,B,8); \
 vec8 cd=__riscv_vfadd_vv_f32m1(C,D,8); \
 vec8 s=__riscv_vfadd_vv_f32m1(ab,cd,8); \
 s=__riscv_vfadd_vf_f32m1(s,1.0e-6f,8); \
 A=__riscv_vfdiv_vv_f32m1(A,s,8); \
 B=__riscv_vfdiv_vv_f32m1(B,s,8); \
 C=__riscv_vfdiv_vv_f32m1(C,s,8); \
 D=__riscv_vfdiv_vv_f32m1(D,s,8); \
} while(0)

#define SOFT4(A,B,C,D) do { \
 vec8 ab=__riscv_vfadd_vv_f32m1(A,B,8); \
 vec8 cd=__riscv_vfadd_vv_f32m1(C,D,8); \
 vec8 sum=__riscv_vfadd_vv_f32m1(ab,cd,8); \
 A=__riscv_vfadd_vf_f32m1(__riscv_vfdiv_vv_f32m1(A,sum,8),1.0e-6f,8); \
 B=__riscv_vfadd_vf_f32m1(__riscv_vfdiv_vv_f32m1(B,sum,8),1.0e-6f,8); \
 C=__riscv_vfadd_vf_f32m1(__riscv_vfdiv_vv_f32m1(C,sum,8),1.0e-6f,8); \
 D=__riscv_vfadd_vf_f32m1(__riscv_vfdiv_vv_f32m1(D,sum,8),1.0e-6f,8); \
} while(0)

__attribute__((noinline,section(".sink20"))) void sink_rvv_soa8(float *out,uint64_t n,int64_t rounds) {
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
  SOFT4(a00,a01,a02,a03);
  SOFT4(a10,a11,a12,a13);
  SOFT4(a20,a21,a22,a23);
  SOFT4(a30,a31,a32,a33);
  NORM4(a00,a10,a20,a30);
  NORM4(a01,a11,a21,a31);
  NORM4(a02,a12,a22,a32);
  NORM4(a03,a13,a23,a33);
  /* Only reachable from rounds==20 dispatch. Keep all 19 row/column pairs. */
  #pragma clang loop unroll_count(10)
  for(int64_t repeat=1;repeat<20;++repeat) {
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
#undef SOFT4

/* Measurements favor SoA8 for R=20, whereas R=3 is slower.
 * Dispatch by the public iteration count; do not reduce or approximate it.
 * A batch smaller than eight cannot use the full SoA8 path.
 * GLM-SINK-010: R=3 with n>=2 uses the constant pair specialization;
 * n<2 keeps the generic path. */
void sink_rvv_finish(float *out,uint64_t n,int64_t rounds) {
 if(rounds==20 && n>=8) sink_rvv_soa8(out,n,rounds);
 else if(rounds==3 && n>=2) sink_rvv_r3_pair(out,n);
 else sink_rvv_tail32(out,n,rounds);
}

/* log2(e) is the exact same FP32 bit pattern 0x3fb8aa3b as the AME baseline.
 * Every four adjacent lanes form one matrix row; XOR never crosses that row.
 */
static __attribute__((always_inline)) inline vec
prepare32(vec x,uvec ix1,uvec ix2,size_t vl) {
 vec p=__riscv_vrgather_vv_f32m4(x,ix1,vl);
 vec mx=__riscv_vfmax_vv_f32m4(x,p,vl);
 p=__riscv_vrgather_vv_f32m4(mx,ix2,vl);
 mx=__riscv_vfmax_vv_f32m4(mx,p,vl);
 vec arg=__riscv_vfsub_vv_f32m4(x,mx,vl);
 return __riscv_vfmul_vf_f32m4(arg,0x1.715476p+0f,vl);
}
/* GLM-SINK-003: same per-element math as prepare32, on one full VL16/m2
 * vector (one 4x4 matrix). XOR1/XOR2 stay inside each 4-lane row. */
static __attribute__((always_inline)) inline vec16
prepare16(vec16 x,uvec16 ix1,uvec16 ix2,size_t vl) {
 vec16 p=__riscv_vrgather_vv_f32m2(x,ix1,vl);
 vec16 mx=__riscv_vfmax_vv_f32m2(x,p,vl);
 p=__riscv_vrgather_vv_f32m2(mx,ix2,vl);
 mx=__riscv_vfmax_vv_f32m2(mx,p,vl);
 vec16 arg=__riscv_vfsub_vv_f32m2(x,mx,vl);
 return __riscv_vfmul_vf_f32m2(arg,0x1.715476p+0f,vl);
}
static __attribute__((noinline)) void
prepare_tail16(const float *x,float *out) {
 const size_t vl=16;
 uvec16 lane=__riscv_vid_v_u32m2(vl);
 uvec16 ix1=__riscv_vxor_vx_u32m2(lane,1,vl);
 uvec16 ix2=__riscv_vxor_vx_u32m2(lane,2,vl);
 vec16 a=__riscv_vle32_v_f32m2(x,vl);
 vec16 p=__riscv_vrgather_vv_f32m2(a,ix1,vl);
 vec16 mx=__riscv_vfmax_vv_f32m2(a,p,vl);
 p=__riscv_vrgather_vv_f32m2(mx,ix2,vl);
 mx=__riscv_vfmax_vv_f32m2(mx,p,vl);
 a=__riscv_vfsub_vv_f32m2(a,mx,vl);
 a=__riscv_vfmul_vf_f32m2(a,0x1.715476p+0f,vl);
 __riscv_vse32_v_f32m2(out,a,vl);
}
void sink_rvv_prepare(const float *x,float *out,uint64_t n) {
 const size_t vl=16;
 uvec16 lane=__riscv_vid_v_u32m2(vl);
 uvec16 ix1=__riscv_vxor_vx_u32m2(lane,1,vl);
 uvec16 ix2=__riscv_vxor_vx_u32m2(lane,2,vl);
 uint64_t total=n*16,i=0;
 /* Four full VL16/m2 vectors per iteration = 64 elements. All four inputs
  * are loaded before any store, so in-place operation (x==out) keeps the
  * same semantics. Per-matrix math is the unchanged prepare16. */
 for(;i+64<=total;i+=64) {
  vec16 a=__riscv_vle32_v_f32m2(x+i,vl);
  vec16 b=__riscv_vle32_v_f32m2(x+i+16,vl);
  vec16 c=__riscv_vle32_v_f32m2(x+i+32,vl);
  vec16 d=__riscv_vle32_v_f32m2(x+i+48,vl);
  a=prepare16(a,ix1,ix2,vl);
  b=prepare16(b,ix1,ix2,vl);
  c=prepare16(c,ix1,ix2,vl);
  d=prepare16(d,ix1,ix2,vl);
  __riscv_vse32_v_f32m2(out+i,a,vl);
  __riscv_vse32_v_f32m2(out+i+16,b,vl);
  __riscv_vse32_v_f32m2(out+i+32,c,vl);
  __riscv_vse32_v_f32m2(out+i+48,d,vl);
 }
 /* Remaining full pair: original two-matrix logic, same bounds. */
 for(;i+32<=total;i+=32) {
  vec16 a=__riscv_vle32_v_f32m2(x+i,vl);
  vec16 b=__riscv_vle32_v_f32m2(x+i+16,vl);
  a=prepare16(a,ix1,ix2,vl);
  b=prepare16(b,ix1,ix2,vl);
  __riscv_vse32_v_f32m2(out+i,a,vl);
  __riscv_vse32_v_f32m2(out+i+16,b,vl);
 }
 if(i<total) prepare_tail16(x+i,out+i);
}

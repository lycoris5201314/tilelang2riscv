// RV64GCV port for hybrid16_vzero. No e64 vector data or indices.
#include <stdint.h>
void aux_rvv_count(const int64_t*,uint64_t,int32_t*,uint64_t);

__attribute__((noinline))
int64_t kernel(const int64_t *x,float *out,int64_t n,int64_t k,
               int64_t e,int64_t q,int64_t unused,int32_t *tmp) {
  (void)unused; (void)tmp;
  if(e==0) return 0;
  if(n==0) {for(int64_t j=0;j<e;++j) out[j]=0.f;return 0;}
  int64_t padded=(e+15)&~15L;
  int64_t routes=n*k;
  int scalar=(e<=4 || routes<8192 || routes<128*e);
  if(scalar) {
    for(int64_t j=0;j<e;++j) tmp[j]=0;
    for(int64_t t=0;t<routes;++t) if(x[t]>=0) ++tmp[x[t]];
    float factor=(float)e/(float)(n*q);
    for(int64_t j=0;j<e;++j) out[j]=(float)tmp[j]*factor;
    return 0;
  }
  int32_t *hist=(int32_t*)__builtin_alloca_with_align((padded*16+48)*sizeof(int32_t),512)+32;
  for(int64_t j=-16;j<padded*16;j+=16) {
    __asm__ volatile("vsetivli zero,16,e32,m2,ta,ma\nvmv.v.i v8,0\nvse32.v v8,(%0)\n"
                     : : "r"(hist+j) : "v8","v9","memory");
  }
  aux_rvv_count(x,(uint64_t)(n*k),hist,(uint64_t)e);
  // Each row is fully consumed before compacting to a lower address.
  // Original MLIR also reduces integer counters before converting to f32.
  for(int64_t ex=0;ex<e;++ex) {
    int32_t sum=0;
    for(int64_t lane=0;lane<16;++lane) sum+=hist[ex*16+lane];
    hist[ex]=sum;
  }
  float ef=(float)e,inv=1.0f/(float)(n*q);
  for(int64_t j=0;j<e;) {
    unsigned long vl;
    __asm__ volatile(
      "vsetvli %0,%3,e32,m2,ta,ma\n"
      "vle32.v v8,(%1)\n"
      "vfcvt.f.x.v v8,v8\n"
      "vfmul.vf v8,v8,%4\n"
      "vfmul.vf v8,v8,%5\n"
      "vse32.v v8,(%2)\n"
      : "=&r"(vl) : "r"(hist+j),"r"(out+j),"r"(e-j),"f"(ef),"f"(inv)
      : "v8","v9","memory");
    j+=(int64_t)vl;
  }
  return 0;
}

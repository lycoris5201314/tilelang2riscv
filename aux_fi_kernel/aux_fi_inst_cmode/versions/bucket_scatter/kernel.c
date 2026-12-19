// bucket_scatter port: int64 IDs, int32 histogram, FP32 output.
#include <stdint.h>
__attribute__((noinline))
int64_t kernel(const int64_t *x,float *out,int64_t n,int64_t k,
               int64_t e,int64_t q,int64_t unused,int32_t *tmp) {
  (void)unused;
  if(e==0) return 0;
  if(n==0) {for(int64_t j=0;j<e;++j) out[j]=0.f;return 0;}
  int32_t *hist=tmp+16;
  // Four experts per group, four private columns and sixteen buffered routes.
  int64_t groups=(e+3)/4;
  int32_t *bins=hist, *buf=bins+groups*16, *used=buf+groups*16;
  for(int64_t g=0;g<groups;++g) {
    used[g]=0;
    for(int j=0;j<16;++j) bins[16*g+j]=0;
  }
  for(int64_t t=0;t<n*k;++t) {
    int64_t id=x[t];
    if(id<0) continue;
    int64_t g=id/4;
    buf[g*16+used[g]++]=(int32_t)(id%4);
    if(used[g]==16) {
      for(int j=0;j<16;++j) ++bins[g*16+4*buf[g*16+j]+j%4];
      used[g]=0;
    }
  }
  for(int64_t g=0;g<groups;++g)
    for(int j=0;j<used[g];++j) ++bins[g*16+4*buf[g*16+j]+j%4];
  for(int64_t j=0;j<e;++j)
    hist[j]=bins[4*j]+bins[4*j+1]+bins[4*j+2]+bins[4*j+3];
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

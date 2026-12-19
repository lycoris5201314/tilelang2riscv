// direct4 port: int64 IDs, int32 histogram, FP32 output.
#include <stdint.h>
static inline void add_route(int32_t *hist,int64_t id) {
  if(id<0) id=-1;
  ++hist[id];
}
__attribute__((noinline))
int64_t kernel(const int64_t *x,float *out,int64_t n,int64_t k,
               int64_t e,int64_t q,int64_t unused,int32_t *tmp) {
  (void)unused;
  if(e==0) return 0;
  if(n==0) {for(int64_t j=0;j<e;++j) out[j]=0.f;return 0;}
  int32_t *hist=tmp+16;
  int64_t padded=(e+15)&~15L;
  for(int64_t j=-1;j<padded;++j) hist[j]=0;
  int64_t p=0,total=n*k;
  for(;p+4<=total;p+=4) {
    int64_t a=x[p],b=x[p+1],c=x[p+2],d=x[p+3];
    add_route(hist,a);add_route(hist,b);add_route(hist,c);add_route(hist,d);
  }
  for(;p<total;++p) add_route(hist,x[p]);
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

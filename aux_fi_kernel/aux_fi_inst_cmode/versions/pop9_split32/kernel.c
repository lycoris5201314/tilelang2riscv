// Extension of the four-expert population-count strategy to E=9.
// Little-endian int64 stays intact: only a zero HIGH word and a matching LOW word count.
// The E=9 path keeps nine independent counters across 32-element batches.
// Other expert counts use an ordinary one-pass histogram.
#include <stdint.h>
__attribute__((noinline))
int64_t kernel(const int64_t *x,float *out,int64_t n,int64_t k,
               int64_t e,int64_t q,int64_t unused,int32_t *tmp) {
  if(e==0) return 0;
  if(n==0) { for(int64_t j=0;j<e;j++) out[j]=0.f; return 0; }
  int64_t count=n*k;
  if(e==9) {
    uint64_t batches=count/32;
    const int64_t *p=x;
    uint64_t c0=0, c1=0, c2=0, c3=0, c4=0, c5=0, c6=0, c7=0, c8=0;
    if(batches) {
      __asm__ volatile(
        "fence rw,rw\n"
        "li t2,32\n"
        "vsetvli zero,t2,e32,m4,ta,ma\n"
        "1:\n"
        "vlseg2e32.v v8,(%[p])\n"
        "vmseq.vi v0,v12,0\n"
        "vmseq.vi v1,v8,0\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c0],%[c0],t2\n"
        "vmseq.vi v1,v8,1\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c1],%[c1],t2\n"
        "vmseq.vi v1,v8,2\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c2],%[c2],t2\n"
        "vmseq.vi v1,v8,3\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c3],%[c3],t2\n"
        "vmseq.vi v1,v8,4\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c4],%[c4],t2\n"
        "vmseq.vi v1,v8,5\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c5],%[c5],t2\n"
        "vmseq.vi v1,v8,6\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c6],%[c6],t2\n"
        "vmseq.vi v1,v8,7\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c7],%[c7],t2\n"
        "vmseq.vi v1,v8,8\n"
        "vmand.mm v1,v1,v0\n"
        "vcpop.m t2,v1\n"
        "add %[c8],%[c8],t2\n"
        "addi %[p],%[p],256\n"
        "addi %[b],%[b],-1\n"
        "bnez %[b],1b\n"
        "fence rw,rw\n"
        : [p] "+&r"(p), [b] "+&r"(batches),
          [c0] "+&r"(c0),
          [c1] "+&r"(c1),
          [c2] "+&r"(c2),
          [c3] "+&r"(c3),
          [c4] "+&r"(c4),
          [c5] "+&r"(c5),
          [c6] "+&r"(c6),
          [c7] "+&r"(c7),
          [c8] "+&r"(c8)
        : : "t2","v0","v1","v8","v9","v10","v11","v12","v13","v14","v15","memory");
    }
    tmp[0]=(int32_t)c0;
    tmp[1]=(int32_t)c1;
    tmp[2]=(int32_t)c2;
    tmp[3]=(int32_t)c3;
    tmp[4]=(int32_t)c4;
    tmp[5]=(int32_t)c5;
    tmp[6]=(int32_t)c6;
    tmp[7]=(int32_t)c7;
    tmp[8]=(int32_t)c8;
    for(int64_t j=0;j<count%32;++j)
      if((uint64_t)p[j]<9) ++tmp[p[j]];
  } else {
    for(int64_t j=0;j<e;++j) tmp[j]=0;
    for(int64_t j=0;j<count;++j)
      if((uint64_t)x[j]<(uint64_t)e) ++tmp[x[j]];
  }
  int32_t *hist=tmp;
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

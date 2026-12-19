// 16 private counters per expert, tu policy. Little-endian int64 pairs.
// v8 begins the two-field load, v16 holds byte lane offsets, v20 the indices.
// v24 holds counts and v28 is reserved for a compacted copy.
#include <stdint.h>
__attribute__((noinline))
void aux_rvv_count(const int64_t *p,uint64_t count,int32_t *hist,uint64_t e) {
  uint64_t b=count/16;
  if(b) {
    __asm__ volatile(
      "fence rw,rw\n"
      "vsetvli zero,%[width],e32,m2,tu,ma\n"
      "vid.v v16\n"
      "vsll.vi v16,v16,2\n"
      "1:\n"
      "vlseg2e32.v v8,(%[p])\n"
      "vmseq.vi v0,v10,0\n"
      "vmsltu.vx v1,v8,%[e]\n"
      "vmand.mm v0,v0,v1\n"
      "vmv.v.i v28,-1\n"
      "vcompress.vm v28,v8,v0\n"
      "vmsgt.vi v0,v28,-1\n"
      "vsll.vi v20,v28,6\n"
      "vadd.vv v20,v20,v16\n"
      "vluxei32.v v24,(%[hist]),v20,v0.t\n"
      "vadd.vi v24,v24,1\n"
      "vsuxei32.v v24,(%[hist]),v20,v0.t\n"
      "3:\n"
      "addi %[p],%[p],128\n"
      "addi %[b],%[b],-1\n"
      "bnez %[b],1b\n"
      "fence rw,rw\n"
      : [p] "+&r"(p), [b] "+&r"(b)
      : [hist] "r"(hist), [width] "r"((uint64_t)16), [e] "r"(e)
      : "t0","t1","memory","v0","v1","v8","v9","v10","v11","v12","v13","v14","v15","v16","v17","v18","v19","v20","v21","v22","v23","v24","v25","v26","v27","v28","v29","v30","v31");
  }
  for(uint64_t t=0;t<count%16;++t)
    if((uint64_t)p[t]<e) ++hist[p[t]*16];
}

// Actual port iteration 48: pending final build/audit/measurement.
// Port of published r3/aux_rvv8masked. External kernel ABI stays unchanged.
// Valid domain: -1 or [0,E); negative int64 diagnostics are also ignored.
// Compile this translation unit with the published helper flag:
//   -mllvm -align-all-blocks=6
#include <stdint.h>

__attribute__((noinline))
void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist,
                   uint64_t experts) {
  const int64_t *p=x;
  uint64_t batches=count/8,tail=count%8;
  if(batches) {
    __asm__ volatile(
      "fence rw,rw\n"
      "vsetivli zero,8,e32,m2,ta,ma\n"
      "vid.v v12\n"
      "vsll.vi v12,v12,2\n"
      // Inline-asm loop labels do not inherit LLVM basic-block alignment.
      ".p2align 6\n"
      "1:\n"
      // Little-endian int64 records: field0=low32, field1=high32.
      // EMUL=2, NF=2: v8-v9 low, v10-v11 high, 4 registers total.
      "vlseg2e32.v v8,(%[p])\n"
      "vmseq.vi v0,v10,0\n"
      "vmsltu.vx v1,v8,%[experts]\n"
      "vmand.mm v0,v0,v1\n"
      // Byte offset = (expert*8 + lane)*sizeof(int32_t).
      "vsll.vi v14,v8,5\n"
      "vadd.vv v14,v14,v12\n"
      "vluxei32.v v16,(%[hist]),v14,v0.t\n"
      "vadd.vi v16,v16,1\n"
      "vsuxei32.v v16,(%[hist]),v14,v0.t\n"
      "addi %[p],%[p],64\n"
      "addi %[batches],%[batches],-1\n"
      "bnez %[batches],1b\n"
      // Complete vector histogram stores before scalar tail/reduction.
      "fence rw,rw\n"
      : [p] "+&r"(p),[batches] "+&r"(batches)
      : [hist] "r"(hist),[experts] "r"(experts)
      : "v0","v1","v8","v9","v10","v11","v12","v13",
        "v14","v15","v16","v17","memory");
  }
  for(uint64_t j=0;j<tail;++j) {
    int64_t id=p[j];
    if(id>=0 && (uint64_t)id<experts) ++hist[(uint64_t)id*8];
  }
}

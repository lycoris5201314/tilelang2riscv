/* Codex-3 fixed VL=32, SEW=32: read exactly 32 mask bits as one scalar.
 * Only zero means empty. Bit31 sign extension MUST NOT mean empty.
 * Mask tail bits above bit31 are never read. No vcpop is needed.
 * Supported benchmark target has VLEN=256 and no full-batch VL change.
 */
/* Fixed-VL32 compaction experiment: mask packed inactive lanes; no per-loop VL change. */
/* Valid-ID direct indexing: hist + (id*L+lane)*4. Negative lanes are masked. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
typedef __rvv_int64m8_t vint64m8_t;
typedef __rvv_int32m4_t vint32m4_t;
typedef __rvv_uint32m4_t vuint32m4_t;
typedef __rvv_bool8_t vbool8_t;

/* Thirty-two private counters per expert eliminate collisions within each vector.
 * hist points directly to expert 0; negative routes are masked out.
 * Public input is still the original contiguous signed int64 route table.
 */
void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist) {
    uint64_t batches=count/32;
    const int64_t *p=x;
    if(batches) {
        __asm__ volatile(
        "vsetvli zero, %[vl], e32, m4, tu, ma\n"
        "vid.v v8\n"
        "vsll.vi v8, v8, 2\n"
        "1:\n"
        "vle64.v v16, (%[p])\n"
        "vnsra.wi v24, v16, 0\n"
        "vmsgt.vi v0, v24, -1\n"
        "vmv.x.s t0, v0\n"
        "beqz t0, 2f\n"
        "vmv.v.i v16, -1\n"
        "vcompress.vm v16, v24, v0\n"
        "vmsgt.vi v0, v16, -1\n"
        "vsll.vi v16, v16, 7\n"
        "vadd.vv v16, v16, v8\n"
        "vluxei32.v v24, (%[hist]), v16, v0.t\n"
        "vadd.vi v24, v24, 1\n"
        "vsuxei32.v v24, (%[hist]), v16, v0.t\n"
        "2:\n"
        "addi %[p], %[p], 256\n"
        "addi %[batches], %[batches], -1\n"
        "bnez %[batches], 1b\n"
        : [p] "+&r"(p), [batches] "+&r"(batches)
        : [hist] "r"(hist), [vl] "r"((uint64_t)32)
        : "t0", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    }
    for(uint64_t j=0;j<count%32;++j) if(p[j]>=0) ++hist[p[j]*32];
}
/* Private kernel contract: elements = padded_E * lane_count, divisible by 16.
 * Keep every padded expert count zero so the final partial AME tile is safe.
 */
void aux_rvv_zero(int32_t *hist, uint64_t elements) {
    const size_t vl=16;
    vint32m2_t zero=__riscv_vmv_v_x_i32m2(0,vl);
    for(uint64_t i=0;i<elements;i+=16)
        __riscv_vse32_v_i32m2(hist+i,zero,vl);
}

/* Valid-ID direct indexing: hist + (id*L+lane)*4. Negative lanes are masked. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
typedef __rvv_bool16_t vbool16_t;

/* Sixteen private counters per expert eliminate collisions within each vector.
 * hist points directly to expert 0; negative routes are masked out.
 * Public input is still the original contiguous signed int64 route table.
 */

static __attribute__((always_inline)) inline void
update_one(vint64m4_t raw, int32_t *hist, vuint32m2_t lane) {
    const size_t vl=16;
    vint32m2_t narrow=__riscv_vnsra_wx_i32m2(raw,0,vl);
    vbool16_t valid=__riscv_vmsge_vx_i32m2_b16(narrow,0,vl);
    vuint32m2_t idx=__riscv_vreinterpret_v_i32m2_u32m2(narrow);
    idx=__riscv_vsll_vx_u32m2(idx,6,vl);
    idx=__riscv_vadd_vv_u32m2(idx,lane,vl);
    vint32m2_t acc=__riscv_vluxei32_v_i32m2_m(valid,hist,idx,vl);
    acc=__riscv_vadd_vx_i32m2(acc,1,vl);
    __riscv_vsuxei32_v_i32m2_m(valid,hist,idx,acc,vl);
}
void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist) {
    const size_t vl=16;
    vuint32m2_t lane=__riscv_vid_v_u32m2(vl);
    lane=__riscv_vsll_vx_u32m2(lane,2,vl);
    uint64_t i=0;
    for(;i+32<=count;i+=32) {
        vint64m4_t raw0=__riscv_vle64_v_i64m4(x+i,vl);
        vint64m4_t raw1=__riscv_vle64_v_i64m4(x+i+16,vl);
        update_one(raw0,hist,lane);
        update_one(raw1,hist,lane);
    }
    for(;i+16<=count;i+=16) {
        vint64m4_t raw=__riscv_vle64_v_i64m4(x+i,vl);
        update_one(raw,hist,lane);
    }
    for(;i<count;++i) if(x[i]>=0) ++hist[x[i]*16];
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

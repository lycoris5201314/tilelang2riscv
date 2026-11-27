#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
typedef __rvv_bool16_t vbool16_t;

/* Sixteen private counters per expert eliminate collisions within each vector.
 * hist points to expert 0; the sixteen preceding counters are the -1 sentinel.
 * Public input is still the original contiguous signed int64 route table.
 */
void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist) {
    const size_t vl=16;
    vuint32m2_t lane=__riscv_vid_v_u32m2(vl);
    lane=__riscv_vsll_vx_u32m2(lane,2,vl);
    uint64_t i=0;
    for(;i+16<=count;i+=16) {
        vint64m4_t raw=__riscv_vle64_v_i64m4(x+i,vl);
        vint32m2_t narrow=__riscv_vnsra_wx_i32m2(raw,0,vl);
        vbool16_t valid=__riscv_vmsge_vx_i32m2_b16(narrow,0,vl);
        vint32m2_t shifted=__riscv_vadd_vx_i32m2(narrow,1,vl);
        vuint32m2_t idx=__riscv_vreinterpret_v_i32m2_u32m2(shifted);
        idx=__riscv_vsll_vx_u32m2(idx,6,vl);
        idx=__riscv_vadd_vv_u32m2(idx,lane,vl);
        vint32m2_t acc=__riscv_vluxei32_v_i32m2_m(valid,hist-16,idx,vl);
        acc=__riscv_vadd_vx_i32m2(acc,1,vl);
        __riscv_vsuxei32_v_i32m2_m(valid,hist-16,idx,acc,vl);
    }
    for(;i<count;++i) if(x[i]>=0) ++hist[x[i]*16];
}

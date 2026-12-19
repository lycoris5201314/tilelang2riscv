/* Thresholded compaction: choose per batch between compacting and counting in place.
 *
 * Why: the simulator emits one micro-op per lane of a masked gather regardless of the mask, and
 * the micro-ops flow through the vector unit in lane order.  When the active lanes are scattered,
 * inactive micro-ops sit between active ones and the active memory waits cannot run back to back.
 * vcompress moves the active ids to the front, which is worth ~10% per batch at ~50% valid routes,
 * but costs a fixed ~16 cycles/batch that is not recovered when almost the whole batch is invalid.
 * So: run vcpop (cheap), and only pay for vcompress when enough routes are active.
 *
 * Counting result is identical to aux_rvv32direct: every route increments a private counter of its
 * expert (32 private counters per expert; the reduction sums all of them), and within one batch two
 * routes of the same expert always land on different private slots in either path.
 * Public input is the original contiguous signed int64 route table; -1 is ignored. */
#include <stdint.h>
#include <stddef.h>
#include <riscv_vector.h>
typedef __rvv_int64m8_t vint64m8_t;
typedef __rvv_int32m4_t vint32m4_t;
typedef __rvv_uint32m4_t vuint32m4_t;
typedef __rvv_bool8_t vbool8_t;

#define AUX_COMPACT_MIN_ACTIVE 6

void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist) {
    const size_t vl=32;
    vuint32m4_t lane=__riscv_vid_v_u32m4(vl);
    lane=__riscv_vsll_vx_u32m4(lane,2,vl);
    uint64_t i=0;
    for(;i+32<=count;i+=32) {
        vint64m8_t raw=__riscv_vle64_v_i64m8(x+i,vl);
        vint32m4_t narrow=__riscv_vnsra_wx_i32m4(raw,0,vl);
        vbool8_t valid=__riscv_vmsge_vx_i32m4_b8(narrow,0,vl);
        size_t active=__riscv_vcpop_m_b8(valid,vl);
        if (active==0) continue;                    /* whole batch invalid: nothing to count */
        vint32m4_t id=narrow;
        vbool8_t use=valid;
        if (active>=AUX_COMPACT_MIN_ACTIVE) {
            id=__riscv_vcompress_vm_i32m4(narrow,valid,vl);      /* active ids to the front */
            use=__riscv_vmsltu_vx_u32m4_b8(lane,active*4,vl);    /* lane < active */
        }
        vuint32m4_t idx=__riscv_vreinterpret_v_i32m4_u32m4(id);
        idx=__riscv_vsll_vx_u32m4(idx,7,vl);
        idx=__riscv_vadd_vv_u32m4(idx,lane,vl);
        vint32m4_t acc=__riscv_vluxei32_v_i32m4_m(use,hist,idx,vl);
        acc=__riscv_vadd_vx_i32m4(acc,1,vl);
        __riscv_vsuxei32_v_i32m4_m(use,hist,idx,acc,vl);
    }
    for(;i<count;++i) if(x[i]>=0) ++hist[x[i]*32];
}

void aux_rvv_zero(int32_t *hist, uint64_t elements) {
    const size_t vl=16;
    vint32m2_t zero=__riscv_vmv_v_x_i32m2(0,vl);
    for(uint64_t i=0;i<elements;i+=16)
        __riscv_vse32_v_i32m2(hist+i,zero,vl);
}

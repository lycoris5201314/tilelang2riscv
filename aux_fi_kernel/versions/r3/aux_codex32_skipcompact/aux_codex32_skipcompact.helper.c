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
    const size_t vl=32;
    vuint32m4_t lane=__riscv_vid_v_u32m4(vl);
    lane=__riscv_vsll_vx_u32m4(lane,2,vl);
    uint64_t i=0;
    for(;i+32<=count;i+=32) {
        vint64m8_t raw=__riscv_vle64_v_i64m8(x+i,vl);
        vint32m4_t narrow=__riscv_vnsra_wx_i32m4(raw,0,vl);
        vbool8_t valid=__riscv_vmsge_vx_i32m4_b8(narrow,0,vl);
        size_t active=__riscv_vcpop_m_b8(valid,vl);
        if (active==0) continue; /* exact all-invalid batch bypass */
        vint32m4_t packed=__riscv_vcompress_vm_i32m4(narrow,valid,vl);
        vbool8_t packed_valid=__riscv_vmsltu_vx_u32m4_b8(lane,active*4,vl);
        vuint32m4_t idx=__riscv_vreinterpret_v_i32m4_u32m4(packed);
        idx=__riscv_vsll_vx_u32m4(idx,7,vl);
        idx=__riscv_vadd_vv_u32m4(idx,lane,vl);
        vint32m4_t acc=__riscv_vluxei32_v_i32m4_m(packed_valid,hist,idx,vl);
        acc=__riscv_vadd_vx_i32m4(acc,1,vl);
        __riscv_vsuxei32_v_i32m4_m(packed_valid,hist,idx,acc,vl);
    }
    for(;i<count;++i) if(x[i]>=0) ++hist[x[i]*32];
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

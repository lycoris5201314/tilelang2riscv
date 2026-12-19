/* GLM-generated counter, reviewed by Codex; one VL encoding repair, see task diff. */
#include <stdint.h>
#include <stddef.h>

/* Count how many int64 elements equal 0, 1, 2, 3.
 * Negative values (including INT64_MIN) never match 0..3.
 * Writes exactly four uint64 counts, nothing else.
 *
 * REQUIREMENT: compiled for RV64GCV with VLEN=256 (so VL=32 for e64/m8).
 * Compilation without the V extension is a hard error (no silent fallback).
 */
#if !defined(__riscv_v)
#error "route_count4 requires RV64GCV (V extension) with VLEN=256"
#endif

void route_count4(const int64_t *x, uint64_t count, uint64_t out[4])
{
    uint64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    const int64_t *p = x;
    uint64_t batches = count >> 5;   /* count / 32 */
    uint64_t tail = count & 31u;     /* count % 32 */

    if (batches != 0) {
        __asm__ volatile (
            "   li t2, 32\n"
            "   vsetvli zero, t2, e64, m8, ta, ma\n"
            "1:\n"
            "   vle64.v v8, (%[p])\n"
            "   addi %[p], %[p], 256\n"
            "   addi %[nb], %[nb], -1\n"
            "   vmseq.vi v0, v8, 0\n"
            "   vcpop.m t2, v0\n"
            "   add %[c0], %[c0], t2\n"
            "   vmseq.vi v0, v8, 1\n"
            "   vcpop.m t2, v0\n"
            "   add %[c1], %[c1], t2\n"
            "   vmseq.vi v0, v8, 2\n"
            "   vcpop.m t2, v0\n"
            "   add %[c2], %[c2], t2\n"
            "   vmseq.vi v0, v8, 3\n"
            "   vcpop.m t2, v0\n"
            "   add %[c3], %[c3], t2\n"
            "   bnez %[nb], 1b\n"
            : [c0] "+&r"(c0), [c1] "+&r"(c1),
              [c2] "+&r"(c2), [c3] "+&r"(c3),
              [p] "+&r"(p), [nb] "+&r"(batches)
            :
            : "t2", "v0", "v8", "v9", "v10", "v11", "v12",
              "v13", "v14", "v15", "memory");
    }

    /* Scalar tail: count % 32 elements. */
    uint64_t i;
    for (i = 0; i < tail; i++) {
        int64_t v = p[i];
        if (v >= 0 && v <= 3) {
            if (v == 0) c0++;
            else if (v == 1) c1++;
            else if (v == 2) c2++;
            else c3++;
        }
    }

    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

/* Locally authored adapter; generic route_count4 is supplied by GLM. */
void aux_rvv_count(const int64_t *x, uint64_t count, int32_t *hist) {
    uint64_t c[4];
    route_count4(x, count, c);
    for (unsigned e=0;e<4;++e) hist[e*4]=(int32_t)c[e];
}
void aux_rvv_zero(int32_t *hist, uint64_t elements) {
    for(uint64_t i=0;i<elements;i+=16) {
        __asm__ volatile(
            "vsetivli zero, 16, e32, m2, ta, ma\n"
            "vmv.v.i v8, 0\n"
            "vse32.v v8, (%0)\n"
            : : "r"(hist+i) : "memory", "v8", "v9");
    }
}

/* Minimal declaration subset of the bundled LLVM riscv_vector.h.
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 * The Clang pragma supplies the intrinsic function declarations.
 */
#ifndef BENCH_RVV_H
#define BENCH_RVV_H
#include <stdint.h>
#include <stddef.h>
#pragma clang riscv intrinsic vector
typedef __rvv_int32m2_t vint32m2_t;
typedef __rvv_uint32m2_t vuint32m2_t;
typedef __rvv_int64m4_t vint64m4_t;
#endif

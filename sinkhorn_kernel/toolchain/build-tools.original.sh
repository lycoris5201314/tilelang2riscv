#!/usr/bin/env bash
set -euo pipefail
w="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$w/../.." && pwd)"
sdk="$root/toolchains/buddy-mlir-0.1.0"
export PATH="$root/.venv-cpu/bin:$sdk/bin:$PATH"
export LD_LIBRARY_PATH="$sdk/lib:$root/toolchains/zlib/lib:${LD_LIBRARY_PATH:-}"
export TMPDIR="$root/work/tmp" XDG_CACHE_HOME="$root/work/cache"
cmake -G Ninja -S "$w/llvm-src/llvm" -B "$w/build" \
  -DCMAKE_MODULE_PATH="$w/llvm-src/mlir/cmake/modules" \
  -DLLVM_ENABLE_PROJECTS=mlir -DLLVM_EXTERNAL_PROJECTS=ame_tuning \
  -DLLVM_EXTERNAL_AME_TUNING_SOURCE_DIR="$w/driver" -DBUDDY_SRC="$w/buddy-src" \
  -DCMAKE_C_COMPILER="$sdk/bin/clang" -DCMAKE_CXX_COMPILER="$sdk/bin/clang++" \
  -DCMAKE_BUILD_TYPE=Release '-DCMAKE_CXX_FLAGS_RELEASE=-O0 -g0 -DNDEBUG' '-DCMAKE_C_FLAGS_RELEASE=-O1 -g0 -DNDEBUG' \
  -DLLVM_TARGETS_TO_BUILD=RISCV -DLLVM_USE_LINKER=lld -DLLVM_PARALLEL_LINK_JOBS=1 \
  -DLLVM_INCLUDE_TESTS=OFF -DMLIR_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
  -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_ZLIB=OFF \
  -DLLVM_ENABLE_LIBXML2=OFF -DLLVM_ENABLE_TERMINFO=OFF
ninja -C "$w/build" -j4 ame-tuning-translate llc

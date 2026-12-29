#!/usr/bin/env bash
# Common environment for AME v0.6 AKO-Sim work (source this).
#
# ame-optimized-kernels/scripts/env.sh computes its defaults from AME_DEPS_ROOT and is
# re-sourced by backends/gem5/special.sh at every build, so make BOTH layouts resolve:
#   $R/ame-optimized-kernels/deps/{toolchains,AME_gem5}  (upstream default, via symlinks)
#   AKO_DEPS_ROOT=$R with $R/AME_gem5 -> AME_gen5          (AKO4ALL toolchain.yaml paths)
R=/home/sun/RuYi_AI_RISCV
[ -e "$R/ame-optimized-kernels/deps/toolchains" ] || ln -s ../../toolchains "$R/ame-optimized-kernels/deps/toolchains" 2>/dev/null || { mkdir -p "$R/ame-optimized-kernels/deps" && ln -s ../../toolchains "$R/ame-optimized-kernels/deps/toolchains"; }
[ -e "$R/ame-optimized-kernels/deps/AME_gem5" ] || ln -s ../../AME_gen5 "$R/ame-optimized-kernels/deps/AME_gem5"
[ -e "$R/AME_gem5" ] || ln -s AME_gen5 "$R/AME_gem5"
# env.sh first (defaults), then explicit overrides so ours always win.
source $R/ame-optimized-kernels/scripts/env.sh
export AME_DEPS_ROOT=$R
export AME_GEM5_ROOT=$R/AME_gen5
export BUDDY_AME_ROOT=$R/toolchains/buddy-0.1.7
export LLVM_AME_ROOT=$R/toolchains/llvm-24.0.0git-v0.1.7
export AME_GEM5=$AME_GEM5_ROOT/build/RISCV/gem5.opt
export AME_GEM5_CONFIG=$AME_GEM5_ROOT/example/ame_config.py
export PATH="$BUDDY_AME_ROOT/bin:$LLVM_AME_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$BUDDY_AME_ROOT/lib64:$LLVM_AME_ROOT/lib64:$BUDDY_AME_ROOT/lib:$LLVM_AME_ROOT/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source "$R/AME_V0.6算子库/.venv-ako/bin/activate"
export TMPDIR=$R/work/tmp
mkdir -p "$TMPDIR"
# AKO4ALL archives runs (ELFs, gem5 logs) here; heavy artifacts live under work/.
export AKO_RUNS=$R/work/ame-v06/ako-runs
export AKO_EVIDENCE_DIR=$R/work/ame-v06/ako-evidence
mkdir -p "$AKO_RUNS" "$AKO_EVIDENCE_DIR"
export AKO_EFFECTIVE_EVALS_LIMIT=${AKO_EFFECTIVE_EVALS_LIMIT:-8}
export AKO_INVOCATION_SOURCE=agent_autonomous AKO_CLIENT=zcode AKO_MODEL=glm-5.4 AKO_ORIGIN=model

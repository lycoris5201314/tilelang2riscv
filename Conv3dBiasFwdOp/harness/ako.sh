#!/usr/bin/env bash
# Thin wrapper around the AKO-Sim CLI with the project environment loaded.
#   ako.sh target-info --task T --workload W
#   ako.sh precheck   --task T --workload W --src PATH [--parent RUN]
#   ako.sh eval       --task T --workload W --src PATH --hypothesis TEXT [--parent RUN]
#   ako.sh profile    --task T --json '{...}'
#   ako.sh runs       --task T
#   ako.sh restore    --task T --run best|baseline|accepted_best|RUN --dest PATH
#   ako.sh accept     --task T            (trace_analyzer --accept-best)
#   ako.sh inspect    --task T --kernel SYMBOL   (mnemonic histogram of the latest run)
#   ako.sh pin        --workload W              (fill sha256 PENDING regression pins)
#   ako.sh publish    collect|package|manifest ...   (iterations/ + publish/ package)
# SHIM_FAST=1 uses gem5.fast through the throw-away shim (smoke tests only, never formal).
set -u
source /home/sun/RuYi_AI_RISCV/AME_V0.6算子库/_tools/ame_env.sh
if [ "${SHIM_FAST:-0}" = 1 ]; then
  S=$R/work/ame-v06/shim-fast
  mkdir -p "$S/AME_gem5/build/RISCV"
  [ -e "$S/toolchains" ] || ln -s "$R/toolchains" "$S/toolchains"
  [ -e "$S/ame-optimized-kernels" ] || ln -s "$R/ame-optimized-kernels" "$S/ame-optimized-kernels"
  [ -e "$S/AME_gem5/example" ] || ln -s "$R/AME_gen5/example" "$S/AME_gem5/example"
  [ -e "$S/AME_gem5/build/RISCV/gem5.opt" ] || ln -s "$R/AME_gen5/build/RISCV/gem5.fast" "$S/AME_gem5/build/RISCV/gem5.opt"
  export AKO_DEPS_ROOT=$S
fi
cd "$R/AKO4ALL" || exit 1
cmd=$1; shift
case "$cmd" in
  accept)  python3 -m evaluation.trace_analyzer --task "$@" --accept-best ;;
  inspect) bash "$R/AME_V0.6算子库/_tools/inspect_run.sh" "$@" ;;
  pin)     wl=$1; shift; python3 "$R/AME_V0.6算子库/_tools/pin_regression.py" "evaluation/workloads/$wl/suite.yaml" ;;
  publish) python3 "$R/AME_V0.6算子库/_tools/publish_op.py" "$@" ;;
  *)       python3 -m interfaces.cli "$cmd" "$@" ;;
esac

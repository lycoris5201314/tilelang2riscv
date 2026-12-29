# tilelang2riscv

算子在 RISC-V / AME_gem5 上的实现、验证与性能优化记录。

- [sinkhorn_kernel](sinkhorn_kernel/)：26个已验收优化版本、纯AME基线、逐版性能总结与复现说明。
- [aux_fi_kernel](aux_fi_kernel/) 收录[原 gem5 版本](aux_fi_kernel/aux_fi_inst_gem5/)及[按 cmodel 支持指令改写、在 gem5 实测的 11 个优化里程碑](aux_fi_kernel/aux_fi_inst_cmode/性能与版本总结.md)。

## v0.6 Ztt AME 算子库（gem5 / Ztt-v0.6 / AKO-Sim）

TileOps 的 21 个 syc 算子在 AME Dialect 层（Buddy MLIR Ztt v0.6 `ame.*`，目标 `ame_current`：RV64IMAFDC + AME i32 4×4，无 cache 128 MiB DRAM 模型）上的实现与优化。每个算子一个目录，结构同 `sinkhorn_kernel`（`versions/`、`evidence/`、`harness/`、`performance.json`、`复现说明.md`、`性能与版本总结.md`、`迭代总结.md`）。正确性对 PyTorch CPU 参考（atol=rtol=1e-4），评测预算 8 次有效评测/算子，框架签发 `accepted_best`。

| 算子 | 目录 | 形状 | 基线 cycles | 最佳 cycles | 加速 | 策略 |
|---|---|---|---:|---:|---:|---|
| Conv1dFwdOp | [Conv1dFwdOp/](Conv1dFwdOp/) | [1,8,192,64,3] | 61,557,735 | 10,281,720 | 5.99× | AME 精确模定点 matmul（Q16.16，共享 im2col，纯整数 epilogue） |

（其余算子陆续添加。）

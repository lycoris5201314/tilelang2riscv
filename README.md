# tilelang2riscv

算子在 RISC-V / AME_gem5 上的实现、验证与性能优化记录。

- [sinkhorn_kernel](sinkhorn_kernel/)：26个已验收优化版本、纯AME基线、逐版性能总结与复现说明。
- [aux_fi_kernel](aux_fi_kernel/) 收录[原 gem5 版本](aux_fi_kernel/aux_fi_inst_gem5/)及[按 cmodel 支持指令改写、在 gem5 实测的 11 个优化里程碑](aux_fi_kernel/aux_fi_inst_cmode/性能与版本总结.md)。

## v0.6 Ztt AME 算子库（gem5 / Ztt-v0.6 / AKO-Sim）

TileOps 的 21 个 syc 算子在 AME Dialect 层（Buddy MLIR Ztt v0.6 `ame.*`，目标 `ame_current`：RV64IMAFDC + AME i32 4×4，无 cache 128 MiB DRAM 模型）上的实现与优化。每个算子一个目录，结构同 `sinkhorn_kernel`（`versions/`、`evidence/`、`harness/`、`performance.json`、`复现说明.md`、`性能与版本总结.md`、`迭代总结.md`）。正确性对 PyTorch CPU 参考（atol=rtol=1e-4），评测预算 8 次有效评测/算子，框架签发 `accepted_best`。

| 算子 | 目录 | 形状 | 基线 cycles | 最佳 cycles | 加速 | 策略 |
|---|---|---|---:|---:|---:|---|
| Conv1dFwdOp | [Conv1dFwdOp/](Conv1dFwdOp/) | [1,8,192,64,3] | 61,557,735 | 6,728,957 | 9.15× | AME 精确模定点 + XP 零填充 im2col + 全展开 fmadd epilogue + co-tile 配对 + `!m` 作 iter_args 跨拍复用（K 循环内 0 msettyp） + epilogue mmov.m.a 复用循环的 !m |
| Conv2dBiasFwdOp | [Conv2dBiasFwdOp/](Conv2dBiasFwdOp/) | x[1,8,12,12] w[16,8,3,3] p1 | 50,425,786 | 2580941 | 19.54× | AME 定点 shared-B + co-tile 配对（4 ACC）+ 线性 im2col + epilogue 瘦身 + `!m` 作 iter_args 跨拍复用（K 循环内 0 msettyp）+ K 循环 ×2 展开 |
| Conv3dFwdOp | [Conv3dFwdOp/](Conv3dFwdOp/) | x[1,3,4,6,6] w[16,3,3,3,3] p1 | 62,573,900 | 4130300 | 15.15× | conv3d 作 GEMM K=81，AME 精确定点 + K 步展开 ×2 |
| Conv3dBiasFwdOp | [Conv3dBiasFwdOp/](Conv3dBiasFwdOp/) | 同上 + bias | 63,458,229 | 5514328 | 11.51× | AME 定点 + 零填充 X′ + 融合 K 偏移表 + K 步展开 ×2 |
| SSDChunkStateFwdOp | [SSDChunkStateFwdOp/](SSDChunkStateFwdOp/) | B1 S16 H4 P32 N32 Q16 | 14,844,499 | 765544 | 19.39x, -9.07% vs v5; budget 5/8; K full unroll +2.1% (4-iteration K loop is the local optimum); one eval-script bug (set -u ${#H}) aborted pre-eval, history checked, no duplicate× | T3′ AME 定点，+2³¹ 偏置行（单次 i32 matmul） |
| FusedMoEExpertsNopadPersistent3WGFwdOp | [FusedMoEExpertsNopadPersistent3WGFwdOp/](FusedMoEExpertsNopadPersistent3WGFwdOp/) | T16 E8 K2 H64 F32 | 30,391,338 | 7094769 | 4.284x (unchanged); converged, remaining 3 evals unused× | T1/T2 标量寄存器分块 M=2×N=4 + fma |
| GLAFwdOp | [GLAFwdOp/](GLAFwdOp/) | B1 T32 H1 K32 V32 chunk 16 | 129,729,678 | 3,490,760 | 37.16× | T3 AME hybrid + ka=ku·egl 复用 + A 项 4 路展开 + VCT/HT 截断打包 |
| GatedDeltaNetFwdOp | [GatedDeltaNetFwdOp/](GatedDeltaNetFwdOp/) | B1 H1 S16 DK32 DV32 C16 | 57,132,269 | 4055364 | 14.09× | T1 标量寄存器分块 2×4 + fma |
| FusedMoeFwdCbFwdOp | [FusedMoeFwdCbFwdOp/](FusedMoeFwdCbFwdOp/) | T16 E8 K2 H64 F32 + cb | 28,861,257 | 6124956 | 4.712x, -7.27% vs T5; budget 5/8; routing segment <1% of inst; ifetch 89.5% of DRAM traffic× | 标量寄存器分块 M=2×N=4 + running-ptr silu + fma |
| MoeGroupedGemmNopad3WGFusedActFwdOp | [MoeGroupedGemmNopad3WGFusedActFwdOp/](MoeGroupedGemmNopad3WGFusedActFwdOp/) | T32 E8 K32 H64 | 18,116,678 | 4399169 | 4.118x (unchanged); converged, remaining 3 evals unused× | 标量寄存器分块 M=2×N=2 div-free + 软件流水 K 循环 |
| FusedMoeFwdOp | [FusedMoeFwdOp/](FusedMoeFwdOp/) | T16 E8 K2 H64 F32 softmax | 30,646,583 | 6237585 | 4.913x, -5.05% vs v4x1; budget 4/8; first conclusion section written for this operator (predecessor stopped after v4x1 with none); shim -4.93% vs formal -5.054% disclosed× | 标量寄存器分块 + running ptr |
| SSDChunkScanFwdOp | [SSDChunkScanFwdOp/](SSDChunkScanFwdOp/) | B1 S16 H4 P32 N32 Q16 | 24,550,626 | 2236701 | 10.98× | AME 定点 + exp 表共享 + pack B/A 各拆两段（无 select）+ K 范围裁剪 |
| Conv1dBiasFwdOp | [Conv1dBiasFwdOp/](Conv1dBiasFwdOp/) | [1,8,128,64,3] + bias | 56,034,515 | 4,628,732 | 12.11× | AME 精确模定点 + 行分组 + fma + K 展开 ×2 + 全 K 快速 im2col + 权重转换融入 repack + co-tile 配对 + im2col 瘦身 + repack 展开 + !m 跨拍复用(0 msettyp) + !m 跨拍复用(0 msettyp) |
| Mamba2FwdOp |[Mamba2FwdOp/](Mamba2FwdOp/)| [1,16,4,32,1,32,16] | 38,592,360 | 5367405 | 7.19× | T2 exp 不变量外提（w/g/eL 表），bitwise 等价 |
| FP8LightningIndexerOp |[FP8LightningIndexerOp/](FP8LightningIndexerOp/)| [1,16,2,32,16,1] | 9,076,793 | 376011 | 24.14x, -14.15% vs v5b; budget 7/8 (one duplicate eval wasted - Store-stub python3 exit 49 misread as eval-not-run); closed at 24.14x: the only remaining lever (drop e4m3 overflow mask) is not bit-exact× | q8/k8 预量化（转换 32K→1.5K）+ 窗口外跳过 + 分支版 e4m3 RNE + fma 单链 |
| DeltaNetOp |[DeltaNetOp/](DeltaNetOp/)| [1,1,16,16,16,8] | 11,995,239 | 2033107 | 5.900x, -6.18% vs v6_alx; budget 7/8; converged at 5.90x - no whole deletable loop remains× | 运行时特化（c=8/dk=16/dv=16 快路径）+ 常量折叠，IntMult 6450→7 |
| DeltaNetBwdOp |[DeltaNetBwdOp/](DeltaNetBwdOp/)| [1,1,16,16,16,8] | 10293438 | 2135247 | 4.821x, -10.25% vs T3_zl; budget 4/8; scalar convergence declared at 4.82x - no whole deletable pure-store/copy loops remain (IL/epilogue fold est. <3%)× | baseline 直译（接入修复 3 个数值 bug + 5 类语法错）；T2c 寄存器 GEMM + intr.fma 候选待送评 |
| GatedDeltaNetBwdOp |[GatedDeltaNetBwdOp/](GatedDeltaNetBwdOp/)| [1,1,16,16,16,8] | 12486216 | 1708120 | 7.31× | baseline 直译（接入修复 4 个生成器 bug）；与 deltanet_bwd 同构，优化待送评 |
| DeltaNetFwdOp |[DeltaNetFwdOp/](DeltaNetFwdOp/)| [1,1,16,32,32,16] | 16449034 | 2195533 | 7.492x, -19.83% vs T2; budget 4/8; bit-identical to shim; slow path s24c8 +9.7% layout effect (source unchanged, correctness pass)× | 运行时特化（c=8/dk=16/dv=16）+ 常量折叠 GEMM 地址 + M 展开；baseline 经用户批准的 clamp-before-load 修复（5 处 chunk 尾部越界 load） |
| GLABwdOp |[GLABwdOp/](GLABwdOp/)| [1,1,16,16,16,64] | 22372842 | 4761918 | 4.698x (unchanged); convergence declared, budget 7/8 with the 8th eval unused× | 提升 exp + 各梯度项化为纯 GEMM（指令 −41%）；接入修复 5 个生成器 bug；r2 重做（r1 因 .o 误删 guard 链接失败） |
| GatedDeltaNetOp |[GatedDeltaNetOp/](GatedDeltaNetOp/)| [1,1,16,16,16,8] | 15267935 | 2303441 | 6.63× | baseline 直译（首次接入：golden 与 whole-autograd oracle bit-exact，numpy 镜像 vs FD 真值 rel 1e-7）；T1 快路径 + fma 候选待送评（估 ~7×） |

（其余算子陆续添加。）

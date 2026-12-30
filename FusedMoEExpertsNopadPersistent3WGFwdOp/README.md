# FusedMoEExpertsNopadPersistent3WGFwdOp

TileOps `FusedMoEExpertsNopadPersistent3WGFwdOp` 在 AME_gem5（Ztt v0.6，AKO-Sim `ame_current` 目标）上的 AME 方言实现与优化记录。评测 workload：`moe_experts`。

| 版本 | ROI cycles | 指令数 | 相对基线 |
|---|---:|---:|---:|
| baseline（直译） | 30,391,338 | 1,688,993 | 1.000× |
| best | 7,094,769 | 677,937 | **4.284×**（周期减少 76.66%） |

- 独立留出验收（`--accept-best`，保护构建 + MemoryAccess 追踪）：已通过
- 评测形状、来源行与缩放说明：[harness/suite.yaml](harness/suite.yaml)、[harness/workload_spec.json](harness/workload_spec.json)
- 每版源码、编译参数、验证范围：[versions/](versions/)；逐轮证据：[evidence/](evidence/)；结构与复现：[复现说明.md](复现说明.md)、[性能与版本总结.md](性能与版本总结.md)
- 这是**模拟结果**，不是真实芯片实测；与 cmodel 成绩不混算。

[性能数据](performance.json) · [文件清单](MANIFEST.json) · [原始 TileOps 源码](reference/)

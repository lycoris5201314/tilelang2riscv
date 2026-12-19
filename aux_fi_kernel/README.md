# aux_fi_kernel

| 目录 | 收录内容 | 详细结果 |
|---|---|---|
| [aux_fi_inst_gem5](aux_fi_inst_gem5/) | 原 AME_gem5 优化，37 个条件性优化版本和 7 个对照源码包 | [原性能与版本总结](aux_fi_inst_gem5/性能与版本总结.md) |
| [aux_fi_inst_cmode](aux_fi_inst_cmode/) | 按 cmodel 支持的指令重写，在 gem5 测量。收录直编基线及 11 个达标版本 | [新性能与版本总结](aux_fi_inst_cmode/性能与版本总结.md) |

**当前 E9 单例**　[pop9_split32](aux_fi_inst_cmode/versions/pop9_split32/) 为 325,107 周期，较直编标量回退的 8,041,941 周期减少 95.957%。两组实验的输入、基线和计时协议不同，不能跨表直接比较。

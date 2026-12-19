# aux_fi 兼容指令版 · gem5

当前最佳为 [pop9_split32](versions/pop9_split32/)，固定 E9 输入下为 **325,107 周期**，是直编标量基线的 **24.736×**，周期减少 **95.957%**。这是专门针对九专家的实现。其他专家数的表现需要另测。

本目录按 cmodel 的指令范围重写，所有实测来自 AME_gem5。完整输入仍是 int64，向量路径使用 32 位字段。旧版专用矩阵指令改写为标量及标准 RVV。原历史版本保存在[相邻目录](../aux_fi_inst_gem5/)。

- [性能与版本总结](性能与版本总结.md)包含每次迭代的变动、原因、效果和不适用的分支。
- [复现说明](REPRODUCE.md)提供单版及批量命令。
- [唯一当前版本](current.json)、[直编基线](baseline/)、[达标版本](versions/)与[验证证据](evidence/)。

| 版本 | 周期 | 较直编减少 | 较直编加速 |
|---|---:|---:|---:|
| 50 [TileLang 直编标量回退](baseline/) | 8,041,941 | 0.000% | 1.000× |
| 52 [bucket_scatter](versions/bucket_scatter/) | 3,882,556 | 51.721% | 2.071× |
| 53 [hist_normalize](versions/hist_normalize/) | 2,093,751 | 73.965% | 3.841× |
| 55 [direct4](versions/direct4/) | 1,410,571 | 82.460% | 5.701× |
| 58 [rvv4](versions/rvv4/) | 1,074,964 | 86.633% | 7.481× |
| 59 [rvv8](versions/rvv8/) | 836,302 | 89.601% | 9.616× |
| 63 [rvv8masked](versions/rvv8masked/) | 693,384 | 91.378% | 11.598× |
| 66 [rvv16stackmasked](versions/rvv16stackmasked/) | 645,481 | 91.974% | 12.459× |
| 68 [hybrid16_vzero](versions/hybrid16_vzero/) | 582,375 | 92.758% | 13.809× |
| 73 [rvv32compact](versions/rvv32compact/) | 558,082 | 93.060% | 14.410× |
| 81 [codex16_tuasm](versions/codex16_tuasm/) | 513,152 | 93.619% | 15.672× |
| 95 [pop9_split32](versions/pop9_split32/) | 325,107 | 95.957% | 24.736× |

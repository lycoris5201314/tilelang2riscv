# aux_hybrid16_l64

角色：性能提升版本。

aux_hybrid16加循环对齐：MLIR、helper、policy与之逐字节相同，只多一个flags.json给llc传-align-loops=64，使fast_small热循环入口落在64字节取指行首。用于E<=4的小专家数路径在大N（新增a_smallE16k/a_smallE64k，K=3/E=4）下：每迭代取指32->31次，周期-3.1%（三个N一致）；机制是无缓存下每次取指都停在关键路径上。原始291回归尚未跑。

仅增加 llc 循环 64 字节对齐；收益与无缓存取指和 ELF 布局有关。未发现本版本完整 291 回归。

当前源码哈希对应的有效性能运行：3 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 322,316 |
| a_smallE16k | direct-guards-v5 | 16384 / 3 / 4 / 2 | 1,288,544 |
| a_smallE64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,152,900 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

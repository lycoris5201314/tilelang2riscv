# aux_rvv16stackmasked

角色：性能提升版本。

RVV+AME混合；核内栈分配16份私有计数，RVV掩码屏蔽-1的gather/scatter，保留重复编号计数正确性。没有额外helper对齐选项；E<=1025，分配/清零/计数/归约均计时。

强制走大规模路径，不能直接替代统一入口。

当前源码哈希对应的有效性能运行：8 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,333,364 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 365,046 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,290,315 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,291,233 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,579,134 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 31,017,183 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,513,607 |
| a_scaleodd | direct-guards-v5 | 65537 / 3 / 256 / 2 | 10,717,613 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

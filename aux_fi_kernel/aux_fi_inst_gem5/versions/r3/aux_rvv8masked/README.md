# aux_rvv8masked

角色：性能提升版本。

RVV+AME混合；8份私有计数保证重复专家编号不丢计数；RVV mask只对非负编号执行gather/scatter，尾部显式跳过-1。保留原输入输出与AME归一化，测试能否减少高掩码访存。

高掩码分布收益明显；普通分布不保证改善。

当前源码哈希对应的有效性能运行：9 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,274,555 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 226,088 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,516,338 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,088,482 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 35,205,520 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 31,362,509 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 28,010,871 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 23,946,909 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 17,010,295 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

# aux_smallscatter

角色：性能提升版本。

E≤4 时用寄存器循环状态累计 AME 散射直方图，只做一次列归约；E>4 走16路扫描。

保留 volatile-guards-v3 同驱动对比；历史小专家路径，非当前推荐入口。

当前源码哈希对应的有效性能运行：17 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 8,794 |
| a_e2 | legacy | 129 / 2 / 2 / 2 | 15,102 |
| a_e2 | volatile-guards-v3 | 129 / 2 / 2 / 2 | 15,056 |
| a_e3 | legacy | 129 / 3 / 3 / 2 | 19,952 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 20,092 |
| a_empty | legacy | 0 / 3 / 4 / 2 | 875 |
| a_hot | legacy | 4096 / 8 / 256 / 8 | 2,779,271 |
| a_large | legacy | 16384 / 8 / 256 / 8 | 10,959,971 |
| a_many | legacy | 4096 / 8 / 1024 / 8 | 3,064,256 |
| a_odd | legacy | 127 / 5 / 130 / 2 | 81,329 |
| a_prod | legacy | 4096 / 8 / 256 / 8 | 2,782,501 |
| a_prod | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 2,944,653 |
| a_shortE | legacy | 17 / 3 / 4 / 2 | 5,699 |
| a_smallE | legacy | 4096 / 3 / 4 / 2 | 580,391 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 580,285 |
| a_tiny | legacy | 16 / 3 / 4 / 2 | 5,291 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 5,062 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

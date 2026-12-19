# aux_hybrid16_unroll16

角色：性能提升版本。

在aux_hybrid16_l64上把fast_small的热循环从4组展开到16组（256条路由/迭代），块大小64->256；large/rvv_large/kernel逐字节不变。19个边界前置通过。大N相对aux_hybrid16_unroll8再快3.38%（累计相对aux_hybrid16快10.84%），但路由数在128-255之间时走16条一组的余数循环，比unroll8慢18-19%、比原版慢11%。是取舍不是无条件改进，不单独采用。

每批 256 路由，大 N 比 unroll8 再快约3.38%；128/129 路由用例反而慢约18–19%，未完成本版本完整291回归。

当前源码哈希对应的有效性能运行：22 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | direct-guards-v5 | 129 / 1 / 1 / 2 | 6,549 |
| a_e2 | direct-guards-v5 | 129 / 2 / 2 / 2 | 8,887 |
| a_e3 | direct-guards-v5 | 129 / 3 / 3 / 2 | 13,039 |
| a_empty | direct-guards-v5 | 0 / 3 / 4 / 2 | 889 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,238 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,341,840 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 76,161 |
| a_r127 | direct-guards-v5 | 127 / 1 / 4 / 1 | 7,987 |
| a_r128 | direct-guards-v5 | 128 / 1 / 4 / 1 | 6,776 |
| a_r129 | direct-guards-v5 | 129 / 1 / 4 / 1 | 6,979 |
| a_r255 | direct-guards-v5 | 255 / 1 / 4 / 1 | 11,775 |
| a_r256 | direct-guards-v5 | 256 / 1 / 4 / 1 | 8,821 |
| a_r257 | direct-guards-v5 | 257 / 1 / 4 / 1 | 9,002 |
| a_routes63 | direct-guards-v5 | 63 / 1 / 5 / 2 | 11,331 |
| a_routes64 | direct-guards-v5 | 64 / 1 / 5 / 2 | 10,504 |
| a_routes65 | direct-guards-v5 | 65 / 1 / 5 / 2 | 10,959 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,294,992 |
| a_shortE | direct-guards-v5 | 17 / 3 / 4 / 2 | 4,464 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 296,580 |
| a_smallE16k | direct-guards-v5 | 16384 / 3 / 4 / 2 | 1,185,474 |
| a_smallE64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,741,293 |
| a_tiny | direct-guards-v5 | 16 / 3 / 4 / 2 | 4,260 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

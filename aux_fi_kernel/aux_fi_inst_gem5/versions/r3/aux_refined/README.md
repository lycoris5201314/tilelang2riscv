# aux_refined

角色：性能提升版本。

组合已分开验证的 normscalar 大专家路径与 selectindices 小专家路径；保留热点函数前置、运行时 E 分派和原始 int64 输入。

小专家收益与大专家路径分开理解；本表 headline 是历史 v3，小专家路径。百万规模 v5 基线另列。

当前源码哈希对应的有效性能运行：50 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 5,922 |
| a_e1025 | volatile-guards-v3 | 129 / 5 / 1025 / 3 | 213,516 |
| a_e15 | volatile-guards-v3 | 31 / 3 / 15 / 2 | 15,835 |
| a_e16 | volatile-guards-v3 | 33 / 4 / 16 / 3 | 15,851 |
| a_e17 | volatile-guards-v3 | 17 / 4 / 17 / 2 | 12,968 |
| a_e2 | volatile-guards-v3 | 129 / 2 / 2 / 2 | 9,548 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 13,250 |
| a_e31 | volatile-guards-v3 | 63 / 4 / 31 / 3 | 30,782 |
| a_e32 | volatile-guards-v3 | 64 / 4 / 32 / 3 | 28,811 |
| a_e33 | volatile-guards-v3 | 65 / 5 / 33 / 2 | 37,494 |
| a_e5 | volatile-guards-v3 | 17 / 5 / 5 / 3 | 12,440 |
| a_empty17 | volatile-guards-v3 | 0 / 3 / 17 / 2 | 2,351 |
| a_hot | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 2,775,353 |
| a_large | volatile-guards-v3 | 16384 / 8 / 256 / 8 | 10,930,035 |
| a_many | volatile-guards-v3 | 4096 / 8 / 1024 / 8 | 3,057,163 |
| a_mask | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 1,590,322 |
| a_med16 | volatile-guards-v3 | 4096 / 3 / 16 / 2 | 1,015,125 |
| a_med5 | volatile-guards-v3 | 4096 / 3 / 5 / 2 | 964,714 |
| a_med8 | volatile-guards-v3 | 4096 / 3 / 8 / 2 | 990,395 |
| a_med9 | volatile-guards-v3 | 4096 / 3 / 9 / 2 | 1,000,772 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 83,617 |
| a_odd | volatile-guards-v3 | 127 / 5 / 130 / 2 | 83,603 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,815,351 |
| a_prod | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 2,776,656 |
| a_same | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 1,644,775 |
| a_scale1m | direct-guards-v5 | 1048576 / 8 / 256 / 8 | 713,767,563 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 178,462,904 |
| a_scale256k | volatile-guards-v3 | 262144 / 8 / 256 / 8 | 174,009,009 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 44,405,051 |
| a_scale64k | volatile-guards-v3 | 65536 / 8 / 256 / 8 | 43,581,062 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 46,151,406 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 48,463,567 |
| a_scale64k1024 | volatile-guards-v3 | 65536 / 8 / 1024 / 8 | 46,620,925 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 37,774,575 |
| a_scale64k50 | volatile-guards-v3 | 65536 / 8 / 256 / 8 | 36,811,175 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,144,456 |
| a_scale64k75 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 31,411,801 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,129,593 |
| a_scale64k90 | volatile-guards-v3 | 65536 / 8 / 256 / 8 | 26,872,699 |
| a_scale64k_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 44,406,772 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 29,928,631 |
| a_scale64khot | direct-guards-v5 | 65536 / 8 / 256 / 8 | 44,406,617 |
| a_scale64khot | volatile-guards-v3 | 65536 / 8 / 256 / 8 | 43,578,791 |
| a_scale64khotset | direct-guards-v5 | 65536 / 8 / 256 / 8 | 43,465,445 |
| a_scale64ksame | direct-guards-v5 | 65536 / 8 / 256 / 8 | 25,527,414 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,291,386 |
| a_scaleodd | direct-guards-v5 | 65537 / 3 / 256 / 2 | 16,851,238 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 17,983,284 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 322,092 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 4,278 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

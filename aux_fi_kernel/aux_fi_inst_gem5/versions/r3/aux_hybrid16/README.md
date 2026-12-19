# aux_hybrid16

角色：性能提升版本。

统一入口：E<=4沿用AME小专家路径；routes<max(8192,128E)沿用标量+AME；长输入用核内栈16私有计数+RVV掩码+AME归约，无掩码率采样。初始化、计数和栈分配全计时，E<=1025实验。

已验证百万 token 的旧统一入口；小 E / 短输入 / 长输入分别分派。

当前源码哈希对应的有效性能运行：44 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1025 | direct-guards-v5 | 129 / 5 / 1025 / 3 | 209,620 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_glm_e4_64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,448 |
| a_glm_e4_64k90 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,518 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 84,053 |
| a_policy8191_exact | direct-guards-v5 | 8191 / 1 / 64 / 1 | 696,017 |
| a_policy8192 | direct-guards-v5 | 1024 / 8 / 64 / 8 | 578,677 |
| a_policy8193 | direct-guards-v5 | 2731 / 3 / 5 / 3 | 435,132 |
| a_policy_short | direct-guards-v5 | 4095 / 8 / 256 / 8 | 2,857,598 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,305,358 |
| a_r127 | direct-guards-v5 | 127 / 1 / 4 / 1 | 8,252 |
| a_r128 | direct-guards-v5 | 128 / 1 / 4 / 1 | 6,067 |
| a_r129 | direct-guards-v5 | 129 / 1 / 4 / 1 | 6,313 |
| a_r255 | direct-guards-v5 | 255 / 1 / 4 / 1 | 11,585 |
| a_r256 | direct-guards-v5 | 256 / 1 / 4 / 1 | 9,387 |
| a_r257 | direct-guards-v5 | 257 / 1 / 4 / 1 | 9,779 |
| a_scale1m | direct-guards-v5 | 1048576 / 8 / 256 / 8 | 432,481,444 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 108,573,411 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,619,376 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 29,398,638 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 30,955,292 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 21,788,180 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 18,719,661 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,528,205 |
| a_scale64k_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,629,828 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,628,323 |
| a_scale64khotset | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,240,948 |
| a_scale64ksame | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,639,056 |
| a_scaleodd | direct-guards-v5 | 65537 / 3 / 256 / 2 | 10,734,981 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 13,134,753 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 332,672 |
| a_smallE16k | direct-guards-v5 | 16384 / 3 / 4 / 2 | 1,329,309 |
| a_smallE1e_k1 | direct-guards-v5 | 65536 / 1 / 1 / 1 | 1,717,326 |
| a_smallE2e_k2 | direct-guards-v5 | 65536 / 2 / 2 / 2 | 3,434,823 |
| a_smallE3e_k3 | direct-guards-v5 | 65536 / 3 / 3 / 2 | 5,152,466 |
| a_smallE63k_k3 | direct-guards-v5 | 65535 / 3 / 4 / 2 | 4,990,774 |
| a_smallE64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,508 |
| a_smallE64k0 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,448 |
| a_smallE64k90 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,031 |
| a_smallE64k_k1 | direct-guards-v5 | 65536 / 1 / 4 / 2 | 1,772,159 |
| a_smallE64k_k2 | direct-guards-v5 | 65536 / 2 / 4 / 2 | 3,544,780 |
| a_smallE64k_s2 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,518 |
| a_smallE64kmask | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,379 |
| a_smallE64ksame | direct-guards-v5 | 65536 / 3 / 4 / 2 | 5,317,379 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

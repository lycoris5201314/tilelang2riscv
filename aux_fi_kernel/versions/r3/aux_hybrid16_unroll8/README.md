# aux_hybrid16_unroll8

角色：性能提升版本。

在aux_hybrid16_l64上把fast_small的热循环从4组（64条路由）展开到8组（128条路由），块大小64->128；每组仍是mls.rm+mselge.ew+mcolscatadd.ew。余数仍走16条一组和标量尾部。large/rvv_large/kernel逐字节不变。相对aux_hybrid16：E=4时-7.7%（三个N、两个种子、五种有效率、K=1/2/3一致），E=1/2/3时-4.8%（基线在那些ELF里碰巧少跨一行取指）。每条路由固定24.96周期，与E、K、有效率无关。14个边界前置、原始291回归通过；批边界127-257无回退。目前小专家数路径上最均衡的候选。

小 E 每批 128 路由；E=4 相对旧版约7.7%，E=1/2/3 约4.8%。同一源码的其他路径也可能因布局产生周期变化。

当前源码哈希对应的有效性能运行：44 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | direct-guards-v5 | 129 / 1 / 1 / 2 | 5,810 |
| a_e1025 | direct-guards-v5 | 129 / 5 / 1025 / 3 | 209,735 |
| a_e2 | direct-guards-v5 | 129 / 2 / 2 / 2 | 9,135 |
| a_e3 | direct-guards-v5 | 129 / 3 / 3 / 2 | 12,667 |
| a_empty | direct-guards-v5 | 0 / 3 / 4 / 2 | 903 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,238 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,341,538 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 76,226 |
| a_policy8191_exact | direct-guards-v5 | 8191 / 1 / 64 / 1 | 691,014 |
| a_policy8192 | direct-guards-v5 | 1024 / 8 / 64 / 8 | 577,621 |
| a_policy_short | direct-guards-v5 | 4095 / 8 / 256 / 8 | 2,888,560 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,309,183 |
| a_r127 | direct-guards-v5 | 127 / 1 / 4 / 1 | 7,969 |
| a_r128 | direct-guards-v5 | 128 / 1 / 4 / 1 | 5,679 |
| a_r129 | direct-guards-v5 | 129 / 1 / 4 / 1 | 5,897 |
| a_r255 | direct-guards-v5 | 255 / 1 / 4 / 1 | 11,215 |
| a_r256 | direct-guards-v5 | 256 / 1 / 4 / 1 | 9,030 |
| a_r257 | direct-guards-v5 | 257 / 1 / 4 / 1 | 9,206 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 8,636 |
| a_routes63 | direct-guards-v5 | 63 / 1 / 5 / 2 | 11,306 |
| a_routes64 | direct-guards-v5 | 64 / 1 / 5 / 2 | 10,472 |
| a_routes65 | direct-guards-v5 | 65 / 1 / 5 / 2 | 10,964 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,294,782 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 109,615,502 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,860,725 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 31,531,091 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 13,357,403 |
| a_shortE | direct-guards-v5 | 17 / 3 / 4 / 2 | 4,464 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 306,951 |
| a_smallE16k | direct-guards-v5 | 16384 / 3 / 4 / 2 | 1,226,815 |
| a_smallE1e_k1 | direct-guards-v5 | 65536 / 1 / 1 / 1 | 1,635,474 |
| a_smallE2e_k2 | direct-guards-v5 | 65536 / 2 / 2 / 2 | 3,271,255 |
| a_smallE3e_k3 | direct-guards-v5 | 65536 / 3 / 3 / 2 | 4,906,819 |
| a_smallE63k_k3 | direct-guards-v5 | 65535 / 3 / 4 / 2 | 4,908,923 |
| a_smallE64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,907,091 |
| a_smallE64k0 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,906,955 |
| a_smallE64k90 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,906,750 |
| a_smallE64k_k1 | direct-guards-v5 | 65536 / 1 / 4 / 2 | 1,635,828 |
| a_smallE64k_k2 | direct-guards-v5 | 65536 / 2 / 4 / 2 | 3,271,352 |
| a_smallE64k_s2 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,907,135 |
| a_smallE64kmask | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,907,135 |
| a_smallE64ksame | direct-guards-v5 | 65536 / 3 / 4 / 2 | 4,906,924 |
| a_tiny | direct-guards-v5 | 16 / 3 / 4 / 2 | 4,260 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

# aux_codex32_skipcompact

角色：性能提升版本。

Codex-1: compactfixed加active==0整批跳过；不加入active>=6阈值，单独衡量空批跳过及其分支/布局开销。

只增加全无效批跳过；block/slot 分布受益，50% 掩码比 compactfixed 略慢。

当前源码哈希对应的有效性能运行：22 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 765,093 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 193,698 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 18,124 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 15,768 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 16,023 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,750,801 |
| a_scale1m | direct-guards-v5 | 1048576 / 8 / 256 / 8 | 422,089,427 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 105,742,313 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,652,751 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 28,908,628 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 27,780,113 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,841,399 |
| a_scale64k50_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,797,677 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,807,283 |
| a_scale64k65_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,802,526 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,392,174 |
| a_scale64k90_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,399,972 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,069,077 |
| a_scale64khotset | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,222,738 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,829,449 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,414,996 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

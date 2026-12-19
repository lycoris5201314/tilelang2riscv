# aux_codex_hybrid32_tu

角色：性能提升版本。

Codex unified entry: exact old small/scalar/dispatcher, validated TU32 long body and identical helper; do not infer timing from forced32 ELF.

统一分派保持旧小 E/短输入路径，只替换长路径；18 前置+291 回归+5 大规模已完成，256K/1M 未测。不能套用强制 TU32 版的周期。

当前源码哈希对应的有效性能运行：23 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | direct-guards-v5 | 129 / 1 / 1 / 2 | 5,619 |
| a_e1025 | direct-guards-v5 | 129 / 5 / 1025 / 3 | 209,671 |
| a_e15 | direct-guards-v5 | 31 / 3 / 15 / 2 | 16,407 |
| a_e16 | direct-guards-v5 | 33 / 4 / 16 / 3 | 16,315 |
| a_e17 | direct-guards-v5 | 17 / 4 / 17 / 2 | 13,603 |
| a_e2 | direct-guards-v5 | 129 / 2 / 2 / 2 | 9,475 |
| a_e3 | direct-guards-v5 | 129 / 3 / 3 / 2 | 13,074 |
| a_e33 | direct-guards-v5 | 65 / 5 / 33 / 2 | 38,375 |
| a_e5 | direct-guards-v5 | 17 / 5 / 5 / 3 | 12,746 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 83,950 |
| a_policy8191_exact | direct-guards-v5 | 8191 / 1 / 64 / 1 | 695,786 |
| a_policy8192 | direct-guards-v5 | 1024 / 8 / 64 / 8 | 481,881 |
| a_policy8193 | direct-guards-v5 | 2731 / 3 / 5 / 3 | 404,340 |
| a_policy_short | direct-guards-v5 | 4095 / 8 / 256 / 8 | 2,857,640 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,971,553 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,714,023 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 27,988,531 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,413,963 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 14,966,740 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,183,206 |
| a_shortE | direct-guards-v5 | 17 / 3 / 4 / 2 | 4,464 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 332,613 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

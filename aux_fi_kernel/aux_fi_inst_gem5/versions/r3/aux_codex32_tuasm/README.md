# aux_codex32_tuasm

角色：性能提升版本。

Codex-2 controlled asm tu: identical pointer loop/register clobbers/AME wrapper, one fixed vsetvli per helper; compare scalar count vs TU sentinel mask.

固定 VL32、TU 尾部保留 -1 哨兵，删除每批 vcpop 的标量反馈；百万 token 已测。50% 掩码仍略输 compactasm，block 分布输 skip。

当前源码哈希对应的有效性能运行：22 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 873,435 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 192,257 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 18,222 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 15,290 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 15,619 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,752,326 |
| a_scale1m | direct-guards-v5 | 1048576 / 8 / 256 / 8 | 419,805,748 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 105,145,044 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,506,381 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 28,912,260 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 27,850,341 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,595,484 |
| a_scale64k50_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,550,750 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,608,802 |
| a_scale64k65_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,604,029 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 9,671,311 |
| a_scale64k90_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 9,680,286 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 14,350,372 |
| a_scale64khotset | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,097,295 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,848,785 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,310,174 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

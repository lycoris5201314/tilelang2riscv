# aux_codex32_compactasm

角色：对照基线（不计作提升版本）。

Codex-2 controlled asm compact: identical pointer loop/register clobbers/AME wrapper, one fixed vsetvli per helper; compare scalar count vs TU sentinel mask.

实验实现。适用输入、已测形状和未覆盖项以 measurements.json 为准。

当前源码哈希对应的有效性能运行：17 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 918,030 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 192,006 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 18,163 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 16,910 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 17,264 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,752,067 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,821,078 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,480,936 |
| a_scale64k50_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,436,509 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,779,799 |
| a_scale64k65_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,774,448 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,378,366 |
| a_scale64k90_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,389,693 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 14,995,116 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,748,894 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,318,402 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

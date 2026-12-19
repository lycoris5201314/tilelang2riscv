# aux_codex32_tuskipmask

角色：性能提升版本。

Codex-3: TU compaction plus vmv.x.s of low32 v0 mask bits and beqz; fixed VL32/e32, same AME body.

TU 加掩码字判空；连续无效块最有利；普通/随机稀疏略退化，未测百万 token。

当前源码哈希对应的有效性能运行：17 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_codex_maskbit0 | direct-guards-v5 | 64 / 1 / 33 / 1 | 49,032 |
| a_codex_maskbit31 | direct-guards-v5 | 64 / 1 / 33 / 1 | 49,030 |
| a_codex_masktransition | direct-guards-v5 | 257 / 1 / 33 / 1 | 54,722 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 688,180 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 193,565 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 19,885 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 16,706 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 17,264 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,753,309 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,568,704 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,656,970 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,674,161 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 9,772,936 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,203,603 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,914,936 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,338,049 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

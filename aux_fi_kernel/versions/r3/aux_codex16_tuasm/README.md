# aux_codex16_tuasm

角色：性能提升版本。

Codex-4 width16 tuasm, same TU compaction; 16 private counters/expert and existing 16-way AME reduction; mask check discards high16 tail bits.

16 路分支自身有收益，但已测主要大规模场景整体被32路TU压过；不替代32路。

当前源码哈希对应的有效性能运行：20 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_codex_maskbit0 | direct-guards-v5 | 64 / 1 / 33 / 1 | 32,305 |
| a_codex_maskbit31 | direct-guards-v5 | 64 / 1 / 33 / 1 | 32,331 |
| a_codex_masktransition | direct-guards-v5 | 257 / 1 / 33 / 1 | 38,770 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 3,082 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 868,700 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 141,818 |
| a_routes15 | direct-guards-v5 | 15 / 1 / 5 / 2 | 12,121 |
| a_routes16 | direct-guards-v5 | 16 / 1 / 5 / 2 | 10,813 |
| a_routes17 | direct-guards-v5 | 17 / 1 / 5 / 2 | 11,159 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 12,527 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 11,552 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 11,616 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,657,036 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,866,063 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,724,505 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,583,276 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,027,921 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 15,605,632 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,312,072 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,317,934 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

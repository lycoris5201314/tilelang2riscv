# aux_codex16_tuskipmask

角色：性能提升版本。

Codex-4 width16 tuskipmask, same TU compaction; 16 private counters/expert and existing 16-way AME reduction; mask check discards high16 tail bits.

相对16路TU在块状无效输入更快，但明显慢于32路TUskip；保留实验记录。

当前源码哈希对应的有效性能运行：20 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_codex_maskbit0 | direct-guards-v5 | 64 / 1 / 33 / 1 | 32,348 |
| a_codex_maskbit31 | direct-guards-v5 | 64 / 1 / 33 / 1 | 32,364 |
| a_codex_masktransition | direct-guards-v5 | 257 / 1 / 33 / 1 | 39,160 |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 3,082 |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 758,860 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 142,284 |
| a_routes15 | direct-guards-v5 | 15 / 1 / 5 / 2 | 11,341 |
| a_routes16 | direct-guards-v5 | 16 / 1 / 5 / 2 | 9,927 |
| a_routes17 | direct-guards-v5 | 17 / 1 / 5 / 2 | 10,267 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 11,712 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 10,685 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 10,889 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,658,628 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,003,588 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,851,721 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,848,706 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,396,448 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 14,323,959 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,184,130 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,432,216 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

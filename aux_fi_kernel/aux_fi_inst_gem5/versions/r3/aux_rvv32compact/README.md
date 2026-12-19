# aux_rvv32compact

角色：性能提升版本。

在32direct上用vcompress把有效编号在RVV寄存器内压紧，vcpop得到active；索引/gather/add/scatter使用active VL且不再带mask。保持32份私有计数，重复ID仍安全。没有外部压紧缓冲区；额外压紧/VL切换计入周期。

压紧后按有效数量修改 VL；50/65% 掩码有收益，但高掩码和普通分布有退化。

当前源码哈希对应的有效性能运行：10 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 975,144 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 193,329 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,018,721 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,634,641 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,783,302 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 28,821,515 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 20,333,281 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 17,344,966 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,347,623 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,699,316 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

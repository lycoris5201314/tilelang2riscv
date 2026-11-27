# aux_rvv32compactfixed

角色：性能提升版本。

在32路寄存器压紧后保持VL32，用lane<active掩码访存；检验避免每批变更VL是否抵消保留无效微操作的代价。保留32份私有计数和AME归约，未改模拟器。

压紧后固定 VL32，前缀掩码访存；90% 掩码比直接计数更慢。

当前源码哈希对应的有效性能运行：17 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 923,408 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 193,448 |
| a_routes31 | direct-guards-v5 | 31 / 1 / 5 / 2 | 18,310 |
| a_routes32 | direct-guards-v5 | 32 / 1 / 5 / 2 | 15,461 |
| a_routes33 | direct-guards-v5 | 33 / 1 / 5 / 2 | 15,798 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,750,722 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 26,850,681 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 27,949,715 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,544,878 |
| a_scale64k50_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,509,802 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,833,723 |
| a_scale64k65_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,828,947 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,434,118 |
| a_scale64k90_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,445,728 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 15,131,479 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,807,982 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,427,220 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

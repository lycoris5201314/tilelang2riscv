# aux_rvv32stackmasked_vzero

角色：性能提升版本。

在aux_rvv32stackmasked上仅将核内计数表逐项清零改为每16个int32的RVV连续写零。padding计数也完整清零，-1哨兵初始化保留。输入输出、私有计数结构与AME归约不变。

32 份计数表向量清零；实验范围 E<=1025，未声明百万 token 测试。

当前源码哈希对应的有效性能运行：8 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 910,526 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 194,726 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,007,395 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,729,900 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,603,516 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 28,373,232 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,070,031 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,486,192 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

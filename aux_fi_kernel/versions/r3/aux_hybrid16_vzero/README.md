# aux_hybrid16_vzero

角色：性能提升版本。

在aux_hybrid16上仅将核内计数表逐项清零改为每16个int32的RVV连续写零。padding计数也完整清零，-1哨兵初始化保留。输入输出、私有计数结构与AME归约不变。

每批 RVV 连续写零；没有把旧 hybrid16 的百万 token 数字移植到本版本。

当前源码哈希对应的有效性能运行：9 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,187 |
| a_policy8192 | direct-guards-v5 | 1024 / 8 / 64 / 8 | 475,398 |
| a_policy8193 | direct-guards-v5 | 2731 / 3 / 5 / 3 | 392,798 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,898,928 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,202,521 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 29,444,854 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,015,511 |
| a_scaleodd | direct-guards-v5 | 65537 / 3 / 256 / 2 | 10,350,812 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,675,500 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

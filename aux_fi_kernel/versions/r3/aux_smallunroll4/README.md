# aux_smallunroll4

角色：对照基线（不计作提升版本）。

smallscale 小专家数路径每次执行四块16编号散射；保留16编号清理循环与标量尾部。

实验实现。适用输入、已测形状和未覆盖项以 measurements.json 为准。

当前源码哈希对应的有效性能运行：9 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 8,064 |
| a_e2 | volatile-guards-v3 | 129 / 2 / 2 / 2 | 13,281 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 18,828 |
| a_empty | volatile-guards-v3 | 0 / 3 / 4 / 2 | 844 |
| a_odd | volatile-guards-v3 | 127 / 5 / 130 / 2 | 88,991 |
| a_prod | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 2,787,317 |
| a_shortE | volatile-guards-v3 | 17 / 3 / 4 / 2 | 5,626 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 487,534 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 5,292 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

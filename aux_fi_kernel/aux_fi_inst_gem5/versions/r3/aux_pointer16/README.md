# aux_pointer16

角色：对照基线（不计作提升版本）。

指针推进、每批预读 16 个编号；减少循环和寻址开销，避免 32 路展开带来的寄存器溢出。

实验实现。适用输入、已测形状和未覆盖项以 measurements.json 为准。

当前源码哈希对应的有效性能运行：10 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 11,400 |
| a_e2 | volatile-guards-v3 | 129 / 2 / 2 / 2 | 23,627 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 36,714 |
| a_large | volatile-guards-v3 | 16384 / 8 / 256 / 8 | 10,937,718 |
| a_many | volatile-guards-v3 | 4096 / 8 / 1024 / 8 | 3,082,381 |
| a_prod | legacy | 4096 / 8 / 256 / 8 | 2,769,195 |
| a_prod | volatile-guards-v3 | 4096 / 8 / 256 / 8 | 2,786,030 |
| a_smallE | legacy | 4096 / 3 / 4 / 2 | 943,493 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 944,676 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 9,305 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

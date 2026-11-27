# aux_rvv32direct

角色：对照基线（不计作提升版本）。

在aux_rvv32stackmasked_vzero的相同MLIR上，helper把hist-32加(id+1)*32改为hist+id*32，省去每批一次编号向量加1。仅用合法0..E-1编号和负掩码，E<=1025；计数表空间/初始化/归约保持不变。

实验实现。适用输入、已测形状和未覆盖项以 measurements.json 为准。

当前源码哈希对应的有效性能运行：15 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 906,136 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 194,478 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,003,974 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,739,539 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,565,345 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 28,553,150 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 21,710,257 |
| a_scale64k50_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 21,676,718 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 18,595,114 |
| a_scale64k65_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 18,595,585 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,042,435 |
| a_scale64k90_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 12,051,542 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 14,810,273 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,167,794 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,528,563 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

# aux_hybrid16_direct

角色：对照基线（不计作提升版本）。

在aux_hybrid16_vzero的相同MLIR上，helper把hist-16加(id+1)*16改为hist+id*16，省去每批一次编号向量加1。仅用合法0..E-1编号和负掩码，E<=1025；计数表空间/初始化/归约保持不变。

实验实现。适用输入、已测形状和未覆盖项以 measurements.json 为准。

当前源码哈希对应的有效性能运行：6 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_policy8193 | direct-guards-v5 | 2731 / 3 / 5 / 3 | 390,341 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 1,875,463 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,045,914 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 29,195,615 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,043,126 |
| a_scaleodd1025 | direct-guards-v5 | 65537 / 3 / 1025 / 2 | 11,634,390 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

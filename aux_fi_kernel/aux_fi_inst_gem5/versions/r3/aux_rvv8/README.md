# aux_rvv8

角色：性能提升版本。

RVV+AME混合，每8条路由使用8份私有计数；AME通过两个行步长32字节的mls.st加载每4专家的两半计数，逐元素相加后做行归约与归一化。

普通分布更快，但高掩码率存在退化。

当前源码哈希对应的有效性能运行：11 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,439,689 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 226,223 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,502,146 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,081,875 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 137,548,300 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,891,846 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,828,722 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 33,258,370 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,448,265 |
| a_scale64k75 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,188,695 |
| a_scale64k_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,893,104 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

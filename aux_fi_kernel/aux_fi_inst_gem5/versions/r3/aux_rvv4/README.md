# aux_rvv4

角色：性能提升版本。

RVV+AME混合实验：RVV每次4条int64路由，经4份私有计数消除同组索引冲突；AME行归约与归一化。使用当前模拟器已启用的V扩展，单列扩展依赖，复制/初始化/计数/归并均计时。

RVV 计数与 AME 归约混合；后续 RVV8/16 更快。

当前源码哈希对应的有效性能运行：12 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_mask | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,308,835 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 178,875 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,492,591 |
| a_same | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,404,711 |
| a_scale256k | direct-guards-v5 | 262144 / 8 / 256 / 8 | 144,030,502 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 36,191,938 |
| a_scale64k0 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 36,364,443 |
| a_scale64k1024 | direct-guards-v5 | 65536 / 8 / 1024 / 8 | 33,303,071 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 35,228,425 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 34,167,831 |
| a_scale64k_s2 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 36,185,661 |
| a_scale64khot | direct-guards-v5 | 65536 / 8 / 256 / 8 | 35,842,750 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

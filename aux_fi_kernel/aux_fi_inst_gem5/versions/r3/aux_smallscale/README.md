# aux_smallscale

角色：性能提升版本。

hotfirst 布局，小专家数路径只算一次 E/(N*den)，每专家最后乘系数，需复核舍入。

只改小专家缩放；历史证据使用 volatile-guards-v3。

当前源码哈希对应的有效性能运行：2 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 539,337 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 5,261 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

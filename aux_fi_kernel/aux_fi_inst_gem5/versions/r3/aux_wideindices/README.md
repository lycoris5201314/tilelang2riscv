# aux_wideindices

角色：性能提升版本。

小专家数路径直接使用 int64 矩阵作为比较/散射索引，省去每16条路由的 mconv.ew；保留公开 int64 输入和有效性掩码。基于 smallunroll4。

输入仍为 int64；减少 AME 索引转换，历史 v3 驱动。

当前源码哈希对应的有效性能运行：5 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 7,017 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 15,978 |
| a_shortE | volatile-guards-v3 | 17 / 3 / 4 / 2 | 5,459 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 404,932 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 4,924 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

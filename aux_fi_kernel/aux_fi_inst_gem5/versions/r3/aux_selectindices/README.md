# aux_selectindices

角色：性能提升版本。

在 wideindices 上，用 mselge.ew 直接生成 id>=0 ? 1 : 0，替换比较全1掩码再按位与；每16条路由只需矩阵加载、选择、散射三条 AME 操作。

小专家路径中把比较和贡献生成合并；随后纳入 refined。

当前源码哈希对应的有效性能运行：5 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | volatile-guards-v3 | 129 / 1 / 1 / 2 | 6,037 |
| a_e3 | volatile-guards-v3 | 129 / 3 / 3 / 2 | 13,259 |
| a_shortE | volatile-guards-v3 | 17 / 3 / 4 / 2 | 4,857 |
| a_smallE | volatile-guards-v3 | 4096 / 3 / 4 / 2 | 322,409 |
| a_tiny | volatile-guards-v3 | 16 / 3 / 4 / 2 | 4,555 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

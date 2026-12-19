# aux_adaptive8

角色：性能提升版本。

统一入口：E<=4沿用refined AME；路由数不足max(8192,E*128)沿用标量+AME；其余等距分桶抽128条、桶内偏移轮转，负编号>=86用标量+AME，否则RVV8+AME。抽样/分派计入总时间，阈值为待验证启发式。

抽样判断掩码率的早期启发式，抽样和分派均计时；阈值不保证所有分布最佳。

当前源码哈希对应的有效性能运行：9 次；已存完整回归的最多用例数：0（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_empty17 | direct-guards-v5 | 0 / 3 / 17 / 2 | 2,238 |
| a_odd | direct-guards-v5 | 127 / 5 / 130 / 2 | 83,968 |
| a_policy_short | direct-guards-v5 | 4095 / 8 / 256 / 8 | 2,857,109 |
| a_prod | direct-guards-v5 | 4096 / 8 / 256 / 8 | 2,598,752 |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 36,067,278 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 37,297,541 |
| a_scale64k75 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 31,438,158 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,154,730 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 332,466 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

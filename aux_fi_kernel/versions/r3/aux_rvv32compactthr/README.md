# aux_rvv32compactthr

角色：性能提升版本。

按每批有效路由数选择计数方式：先vcpop得到active；active==0跳过整批；active>=6用vcompress把有效编号压到向量前部并按lane<active掩码访存（同compactfixed）；否则按原始掩码直接计数（同direct32）。保留32份私有计数与AME归约，MLIR为aux_rvv32direct的逐字节副本。阈值6取自探针的三个数据点，未做扫描。

active=0 跳过，active>=6 压紧，其余直接计数；高稀疏受益，普通分布退化。

当前源码哈希对应的有效性能运行：6 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_scale64k | direct-guards-v5 | 65536 / 8 / 256 / 8 | 27,855,211 |
| a_scale64k50 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 19,739,406 |
| a_scale64k65 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 16,627,036 |
| a_scale64k90 | direct-guards-v5 | 65536 / 8 / 256 / 8 | 11,271,274 |
| a_scale64kblockmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,476,293 |
| a_scale64kslotmask | direct-guards-v5 | 65536 / 8 / 256 / 8 | 13,334,229 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

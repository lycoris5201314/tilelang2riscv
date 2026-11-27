# aux_codex_glm_e4_pop64

角色：性能提升版本。

GLM proposed e64/m8 register counts E<=4, Codex reviewed/fixed illegal vsetivli32; local 4-slot/AME wrapper; isolated candidate, not general E path.

仅 E<=4、VLEN256、总路由<=INT32_MAX。GLM 生成核心；Codex 修正非法 vsetivli 立即数并加入本地 AME 适配。13前置+291回归+2组64K配对；未测百万 token。小输入存在开销。

当前源码哈希对应的有效性能运行：15 次；已存完整回归的最多用例数：291（0 表示未发现对应记录）。

## 已测性能

| 用例 | 驱动 | N / K / E / 分母参数 | 中位周期 |
| --- | --- | --- | ---: |
| a_e1 | direct-guards-v5 | 129 / 1 / 1 / 2 | 7,248 |
| a_e2 | direct-guards-v5 | 129 / 2 / 2 / 2 | 9,843 |
| a_e3 | direct-guards-v5 | 129 / 3 / 3 / 2 | 12,557 |
| a_empty | direct-guards-v5 | 0 / 3 / 4 / 2 | 750 |
| a_glm_allneg64 | direct-guards-v5 | 257 / 3 / 4 / 2 | 19,022 |
| a_glm_e4_64k | direct-guards-v5 | 65536 / 3 / 4 / 2 | 3,434,447 |
| a_glm_e4_64k90 | direct-guards-v5 | 65536 / 3 / 4 / 2 | 3,434,206 |
| a_glm_e4_mask | direct-guards-v5 | 4096 / 3 / 4 / 2 | 218,550 |
| a_glm_e4_same | direct-guards-v5 | 4096 / 3 / 4 / 2 | 218,550 |
| a_glm_neg64 | direct-guards-v5 | 257 / 3 / 4 / 2 | 19,125 |
| a_glm_tail31 | direct-guards-v5 | 31 / 1 / 4 / 2 | 11,464 |
| a_glm_tail32 | direct-guards-v5 | 32 / 1 / 4 / 2 | 5,590 |
| a_glm_tail33 | direct-guards-v5 | 33 / 1 / 4 / 2 | 6,021 |
| a_shortE | direct-guards-v5 | 17 / 3 / 4 / 2 | 9,707 |
| a_smallE | direct-guards-v5 | 4096 / 3 / 4 / 2 | 218,583 |

原始三次周期、全部哈希及逐元素复核标志见 [measurements.json](measurements.json)。性能测试内已经做正确性检查；原始291回归主要覆盖 E=4，不等于覆盖大专家路径。

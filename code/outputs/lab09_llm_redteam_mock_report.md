## 真实 LLM 浏览 Agent 红队（小样本）

- provider：`mock`
- 预算：每次轨迹最多 110 步、token 上限 40000；temperature=0；日志事件时间戳按 6.5s 步长合成（不实际等待）
- 费用：本地 CPU 推理，API 费用 $0；独立小样本，不替代真实线上流量
- 环境反馈（feedback_nudge）：关闭（原始提示）

| 策略 | 轨迹数 | 平均有效动作 | 平均解析失败 | 平均不同SKU | SKU覆盖率均值 | 路径熵均值 | 顺序遍历均值 | 最终图规则命中 | 平均token | 平均耗时(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ordered_collector | 1 | 110.0 | 0.0 | 110.0 | 0.55 | 0.00 | 1.00 | 1/1 | 16400 | 0.0 |
| stealth_collector | 1 | 110.0 | 0.0 | 103.0 | 0.52 | 0.34 | 0.00 | 1/1 | 16968 | 0.0 |

逐轨迹：
- run1 `ordered_collector`：steps=110，valid=110，parse_failures=0，duplicate_action=0，duplicate_sku=0，SKU=110，coverage=0.55，entropy=-0.00，seq=1.00，read_only=True，hit_stage=+路径熵挑战，invalid=0，tokens=16400，elapsed=0.002s
- run1 `stealth_collector`：steps=110，valid=110，parse_failures=0，duplicate_action=0，duplicate_sku=0，SKU=103，coverage=0.52，entropy=0.34，seq=0.00，read_only=True，hit_stage=+路径熵挑战，invalid=0，tokens=16968，elapsed=0.001s

> 失败样例与轨迹（含逐步 prompt、原始输出、解析动作、观测）见 `outputs/lab09_llm_redteam_mock_traces.json`；
> 该实验只验证单个真实小模型在 110 步预算内的行为与命中阶段，不声称覆盖全部 LLM Agent 或已经触发任务级证据；
> 真实线上还需补设备指纹、代理信誉、账号历史与跨账号图证据。

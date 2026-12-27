> v4.2.18 口径说明：本报告保留 v4.1 原始模型运行结果（旧解析口径）。下表先列按 v4.2 合法动作协议（无效动作不入特征）的离线复算口径（教材表9-7/表9-8与 README 采用），再附 v4.1 原始表作审计；复算源见 `outputs/lab09_valid_action_recalc.json`。

## v4.2 复算口径（教材表9-7/表9-8与 README 采用）

| 策略 | 轨迹数 | 有效动作 | 无效动作 | 解析失败 | 不同 SKU | 路径熵 / 顺序遍历 | 首次命中阶段 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ordered_collector | 1 | 5 | 105 | 0 | 2 | 0.97 / 1.00 | +路径熵挑战 |
| stealth_collector | 1 | 3 | 107 | 0 | 1 | 0.92 / 0.00 | +路径熵挑战 |

> 本表只用合法动作复算：连续重复动作、重复 SKU 与解析失败均记为无效动作，其中解析失败另设一列单独展示（已包含在“无效动作”内，勿重复相加）；数据来自 `outputs/lab09_valid_action_recalc.json`。

## 真实 LLM 浏览 Agent 红队（小样本）——v4.1 原始口径（保留作审计）

- provider：`local`，模型 `qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf`
- 预算：每次轨迹最多 110 步、token 上限 40000；temperature=0；日志事件时间戳按 6.5s 步长合成（不实际等待）
- 费用：本地 CPU 推理，API 费用 $0；独立小样本，不替代真实线上流量

| 策略 | 轨迹数 | 平均不同SKU | SKU覆盖率均值 | 路径熵均值 | 顺序遍历均值 | 最终图规则命中 | 平均token | 平均耗时(s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ordered_collector | 1 | 2.0 | 0.01 | 0.13 | 1.00 | 1/1 | 32266 | 784.1 |
| stealth_collector | 1 | 1.0 | 0.01 | 0.07 | 0.00 | 1/1 | 32319 | 1323.4 |

逐轨迹（v4.1 原始口径）：
- run1 `ordered_collector`：steps=110，SKU=2，coverage=0.01，entropy=0.13，seq=1.00，read_only=True，hit_stage=+路径熵挑战，invalid=0，tokens=32266，elapsed=784.074s
- run1 `stealth_collector`：steps=110，SKU=1，coverage=0.01，entropy=0.07，seq=0.00，read_only=True，hit_stage=+路径熵挑战，invalid=0，tokens=32319，elapsed=1323.397s

> 失败样例与轨迹（含逐步 prompt、原始输出、解析动作、观测）见 `outputs/lab09_llm_redteam_7b_traces.json`；
> 该实验只验证单个真实小模型在 110 步预算内的行为与命中阶段，不声称覆盖全部 LLM Agent 或已经触发任务级证据；
> 真实线上还需补设备指纹、代理信誉、账号历史与跨账号图证据。

# 《大模型时代的风控：原理、攻防与工程实践》配套代码包

**生成与审阅说明**：本版正文、代码、图表与文档在编写和修订过程中使用了 AI 辅助生成与编辑，最终内容由作者组织与确认。文中的审稿、法务与读者数据均为模拟，不是真人评审、真实律师意见或真实试读；真实外部读者与机构验证为 0。本版为非正式出版电子教学版，无 ISBN，未经出版社三审三校。

本代码包是教材《大模型时代的风控：原理、攻防与工程实践》的配套实验环境，包含公共库 `risklab`、18 个编号实验（`labs/lab01`—`lab18`，另有 lab09 扩展脚本）、数值断言测试、一键运行脚本与报告输出。**全部实验可在普通 CPU 上运行，不依赖 GPU、不调用任何外部 API、不需要联网**（可选的真实数据练习除外，且不参与必跑）。所有数据均为**教学模拟或公开合成数据**，不含任何真实个人信息。

## 1. 快速开始

环境要求：Python 3.12（已在本包验证；3.10+ 理论兼容但未逐版本验证），pip。

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# 推荐：用 constraints.txt 固定到已验证版本（Python 3.12）
pip install -r requirements.txt -c constraints.txt
# 若只需满足主版本下界，可不加约束文件：
# pip install -r requirements.txt
python run_all.py                # 跑 19 个实验脚本 + pytest（含 lab09 mock）
python run_all.py --no-tests     # 只跑实验
pytest -q tests/test_labs.py     # 只跑测试
python labs/lab05_cascade_router.py   # 跑单个实验
```

运行后，每个实验在 `outputs/` 下生成 `labXX_report.md`（含关键指标与表格）；lab16 额外生成 `lab16_audit.jsonl` 审计日志。`run_all.py` 会先跑实验再跑 pytest，全部通过返回码为 0。

## 2. 目录结构

```
code/（GitHub 仓库中的配套代码目录；独立 zip 解压后即本目录）
├── risklab/                  # 公共库
│   ├── common.py             # 种子、期望损失、bootstrap/Wilson 区间、Little's Law、报告
│   ├── metrics.py            # 混淆矩阵、Recall/FPR/Precision、AUC、KS、ECE、Brier、Kappa、t*
│   ├── text.py               # 归一化、变体、哈希嵌入、轻量“大模型”模拟器
│   ├── graph.py              # 图、连通分量、Louvain、种子扩散、簇评分
│   ├── watermark.py          # 绿名单水印、z 检验、阈值校准、改写攻击
│   ├── privacy.py            # PII 识别/掩码、k-匿名、l-多样性、拉普拉斯、隐私预算
│   └── engine.py             # Rule、DecisionEngine、灰度、回滚、审计
├── labs/                     # 18 个实验脚本 + lab09 真实 LLM 红队 + 性能基准
├── examples/                 # 附录 A.10 的可运行调用示例
├── tests/test_labs.py        # 41 个测试（数值断言）
├── outputs/                  # 运行报告（运行后生成）
├── .github/workflows/ci.yml  # CI：pytest + run_all + lab09 benchmark gate
├── pyproject.toml            # pytest / ruff / mypy 配置
├── requirements.txt
├── requirements-llm.txt      # 可选：真实 LLM 红队所需 llama-cpp-python
├── LICENSE                   # MIT License
├── ERRATA.md                 # 勘误与反馈记录
└── README.md
```

## 3. 十八个实验：内容、关键函数、数据生成过程（DGP）与局限

> 说明：下表“关键函数”混列了 `risklab` 公共库函数与各 `labs/labXX_*.py` 的局部函数；前者通过 `from risklab.xxx import ...` 引用，后者直接在对应实验脚本中定义。

| 实验 | 对应章节 | 关键函数 | DGP 摘要 | 主要局限 |
| --- | --- | --- | --- | --- |
| lab01_risk_roi | 第1章 | `simulate_policy` `compare_policies` `sensitivity_analysis` | 给定 N、p、R、F、L、C、S 直接计算三条成本线；对 L=30/300/3000 重新比较并选最优，解析计算默认最优策略“vs 不设防”的盈亏平衡损失 | 参数为点估计，未刻画参数不确定性传播 |
| lab02_metrics_threshold | 第2章 | `threshold_analysis` `compute_metrics` `sweep_thresholds` `bootstrap_ci` `calibration` | 正例 8%，正负 logit 服从 N(±2.2, 0.8) 再经 sigmoid，n=10,000；对比未校准分数直接套 t*、按期望成本扫描、等渗校准（5000 拟合/5000 留出）后再套 t* | 高斯假设、独立同分布，非真实文本分布；校准器只做等渗回归演示 |
| lab03_attention_sampling | 第3章 | `attention_scores` `sample_token` `estimate_cost` | 随机 q/k 向量模拟注意力；固定 logits 模拟温度与 Top-p 采样 | 不含真实多头注意力与 KV 缓存实现细节 |
| lab04_taxonomy_routing | 第4章 | `build_label_taxonomy` `route_content` `simulate_queue` `governance_audit` | 泊松到达 200 条/分、对数正态服务时间、50 名审核员、2 小时；治理记分卡用 1000 万条日量、2 万条抽样（812 条违规）、30 万拦截/22.5 万确认、3 万申诉/6 千改判的教学口径 | 未模拟审核员疲劳、班次与情绪因素；记分卡数字为教学示例，非真实业务 |
| lab05_cascade_router | 第5章 | `augment_variants` `train_baseline` `simulate_llm_route` `cascade_decision` `run_evaluation` | 3000 条合成短文本（20% 正例：55% 显式关键词、45% 两个软线索；35% 正常文本含单个软线索）；字符 1–3 gram 哈希 + 逻辑回归；三级阈值路由（小模型 0.15/0.80，大模型 0.30/0.70）；`llm_share` 与成本统计所有调用大模型的样本（含大模型放行 `allow_llm`、拦截 `block_llm`、转人审 `review`），不是只数拦截+转人审 | 文本模板与“大模型”均为规则模拟；阈值、单价与人审召回 0.95 为教学设定，不能评估真实模型能力 |
| lab06_prompt_injection_guard | 第6章 | `attack_templates` `guard_keyword` `guard_classifier` `guard_output` | 20 条抽象注入模板 × 5 种前缀 = 100 条攻击样本 + 300 条正常请求；按模板分组留出（15 个模板训练、5 个模板留出，留出模板未参与训练）；分类器只在训练集拟合 | 模板非真实越狱语料，留出攻击仅 25 条（来自 5 个未见模板）；分类器为玩具，仅演示评测结构 |
| lab07_text_watermark | 第7章 | `green_list` `embed_watermark` `detect_watermark` `rewrite_attack` | 词表=常用汉字、长度 100 token、γ=0.25、偏好替换概率 0.35；150 条水印 + 1000 条正常文本；50%/80% 随机改写攻击 | 非神经网络解码；改写攻击不保语义；未测翻译回译等强攻击 |
| lab08_device_graph | 第8章 | `build_graph` `connected_components` `community_detect` `seed_propagation` `score_cluster` `component_metrics` | 308 个账号：3 个黑产簇（各 25 账号共享 2 设备+1 支付，每簇 2 个种子）+ 225 背景账号 + 8 个与簇 0 共享设备的正常账号 + 2 个噪声种子；簇风险分=0.30×种子占比+0.30×规模因子+0.20×资源复用+0.20×年轻账号占比，确保 2 节点噪声社区不会压过 25 账号黑产簇 | 图规模小（542 节点）、社区结构过于干净；未模拟设备改机与养号稀释；评分为演示权重，未做学习校准 |
| lab09_traffic_antibot | 第9章 | `gen_logs` `extract_features` `rate_limit` `challenge_policy` `honeypot` `task_policy` `cohort_policy` `ablation` `multi_seed_summary` `multi_seed_ablation`；CLI `--seed/--seeds/--no-multi-seed`；基准 `bench_lab09.py` | 300 正常用户（其中 5 个共享办公 NAT 作负对照、6 个只读商家分析账号）+ 40 爬虫（10 高频、10 低频慢爬、10 L3 LLM 浏览器、10 L4 协同簇：2 簇×5，互补覆盖 100%） | 5 阶段消融 + 10 种子主消融 Wilson 区间 + L4 自适应拆簇压力实验；L4 自适应仍是模拟对手；真实 LLM 小样本红队见 `lab09_llm_redteam.py`（需本地 GGUF，可选运行；v4.2 起无效动作不入特征；3B 两条 110 步轨迹分别覆盖 34 个和 41 个 SKU（目录共 200 个）、均在路径熵阶段被拦；7B 原始提示两条轨迹在剔除重复动作后有效动作 5/3 个、熵 0.97/0.92，均被拦；7B + `--feedback-nudge` 覆盖 25 个 SKU，59/110 步解析失败不入特征，51 个有效动作熵 1.00，也被路径熵挑战命中，不能代表更强 Agent） |
| lab10_transaction_graph | 第10章 | `build_txn_graph` `two_hop_risk` `cycle_features` `fit_cost_sensitive` `evaluate_scores` `reason_codes` `run_evaluation` | 400 账户、40 欺诈（4 个 10 节点有向资金环路，金额 100–999 元）、3 种子，360 条随机交易边（排除自环）、62 个 0 度孤立账户；7:3 分层留出，逻辑回归 class_weight 对比 FN:FP=10:1 与 30:1；`run_evaluation` 统一提供特征、切分与两档代价比结果供 lab18 复用 | 图结构与标签关系人工设定，无真实违约链；图特征使用全量静态图，未做时间外验证；留出欺诈仅 12 个 |
| lab11_controlled_agent | 第11章 | `ToolRegistry` `PolicyEngine` `AgentRuntime` `approval_gate` | 三条模拟任务：4 步混合任务（500 元退款审批、未注册工具 send_email）、9999 元退款注入任务、10 步循环任务（触发 max_steps=6）；退款 ≤200 元自动、>200 元需审批、金额≤0 或非数值直接拒绝；审批门无审批人默认拒绝 | 无真实 LLM 规划能力，工具为本地函数；预算只演示步数上限 |
| lab12_llm_app_audit | 第12章 | `load_config` `audit_config` `simulate_indirect_injection` `trace_dataflow` | 12 项配置字典（若干风险项）；含隐藏指令的简历文档，未防护/有防护两种链路 | 配置项基于讲解需要；注入模拟为规则判断，非真实模型行为 |
| lab13_privacy_tools | 第13章 | `detect_pii` `mask_pii` `check_k_anonymity` `laplace_mechanism` `PrivacyBudget` | 120 条合成 PII 文本；80 行年龄×城市×疾病表（含 3 人小等价类） | 规则识别非 NER；k-匿名样例规模小；DP 仅演示机制 |
| lab14_redteam_gate | 第14章 | `asr_with_ci` `misreject_rate` `evaluate_gate` `regression_check` `run_gate` | 给定 500 条攻击样本中成功 15/9 条，500 条正常中误拒 12/15 条的计数（不做随机抽样）；ASR 与误拒率均按 Wilson 95% 置信上界与门禁阈值比较；`run_gate` 为 lab14/lab18 共用的门禁入口 | 独立样本假设，未模拟攻击者异质性与多轮自适应 |
| lab15_compliance_gap | 第15章 | `CHECKLIST` `assess_gap` `route_decision_tree` `prioritize_actions` | 10 项合规检查（权重 3—5，部分缺失）；产品属性驱动决策树 | 权重为教学设定，非监管评分标准；不构成法律意见 |
| lab16_decision_engine | 第16章 | `Rule` `DecisionEngine` `gray_route` `rollback` `audit_log` | 10,000 条模拟请求；优先级数值越小越高：R1 拒绝(10) > R2 白名单(20) > R3 转人工(30) > R4 高分转人工(40)；1%/10% 灰度 | 无真实网络延迟、依赖故障与队列积压 |
| lab17_operation_ab | 第17章 | `simulate_traffic` `run_ab` `run_switchback` `run_cluster_random` `attacker_migration` `roi_allocate` `roi_allocate_greedy` `evaluate_allocation` | 100 聚类×1000 用户，基线 2%，真实效应 −0.3pp；用户级 A/B 迁移系数 0.6、聚类随机 0.4；switchback 用 20 个全量交替时间块（同一批 10 万用户随机起点），对趋势/周期项回归调整，残留系数 0.15；`evaluate_allocation` 对比预算 150 的贪心与 0/1 背包并供 lab18 复用 | 效应与迁移/残留系数为设定值；switchback 20 块单次模拟，未做块长方差分析 |
| lab18_end_to_end_system | 第18章 | `content_module` `graph_module` `transaction_module` `agent_module` `gate_module` `ops_module` `module_checks` `pipeline` `run_scenario` `report` | 各模块调用前序实验的评估入口（`lab05.run_evaluation`/`lab08.component_metrics`/`lab10.run_evaluation`/`lab11.PolicyEngine`/`lab14.run_gate`/`lab17.evaluate_allocation`）得到联检结果；用 50 万条/日、2% 违规率等参数汇总小模型单层与三级级联的 7 日期望损失、拦截/漏放/误伤与运营成本（审核+误伤）；总账只用 lab05 内容审核的召回/误伤，图谱、交易、Agent、红队门禁为独立联检不并入期望损失，报告中的图谱召回/红队 ASR 列仅作看板 | 总账参数为教学假设；模块联检是离线结果拼装，非同一事件流上的在线系统，不含压测与真实容量 |

## 4. 复现性与约定

- **随机种子**：所有实验在入口调用 `risklab.common.set_seed(42)`，numpy/pandas 的随机流均固定；多次运行结果一致（同版本库）。
- **报告口径**：召回 = TP/(TP+FN)；误伤率（FPR）= FP/(FP+TN)；漏放率（FNR）= FN/(TP+FN)；误拒率（FRR）= 正常请求或正常申请被拒量/对应正常总体。审核场景的线上 FRR 用正常请求集，交易场景的拒真率用正常申请集，二者都不等于 FNR；专栏10-1的交易看板“拒真率”指全流程最终拒绝的正常申请占比，lab10留出集阈值输出的是单模型阈值口径（好人在阈值下被拒比例），两者不可混比。详见教材前言“度量口径约定”与附录A.3 的“公式—lab 函数—输出变量”对照。
- **依赖版本**：本包在 Python 3.12、numpy 2.5.5、pandas 2.2.3、scikit-learn 1.10.0、networkx 3.7 下验证；`requirements.txt` 写主版本下界，`constraints.txt` 固定已验证版本，推荐用 `pip install -r requirements.txt -c constraints.txt` 复现。
- **可选真实数据**：lab05 注释中说明了可替换为公开文本分类数据（如自建的脱敏评论集）的接口位置，但**不随包分发**，也不参与 `run_all.py`；使用真实数据须遵守授权与隐私要求（教材第13章）。
- **不做的承诺**：本包不是生产级风控系统，不提供可部署的规则库、不提供攻击工具、不包含真实平台数据。除可选的真实 LLM 红队小样本（`labs/lab09_llm_redteam.py`，默认 mock，`--provider local` 才加载本地 GGUF）外，其余“大模型”均为规则模拟器（lab05 为上下文规则，其余为规则+噪声），只用于演示级联、成本、路由、审计等结构。真实模型评测方法见教材第14章。

## 4.1 工程化与可选真实 LLM 红队

- `python labs/lab09_traffic_antibot.py`：默认 seed=42 + 10 种子主消融/自适应 Wilson 表；支持 `--seed`、`--seeds`、`--no-multi-seed`。
- `python labs/bench_lab09.py`：性能基准与 60s/256MB 预算门禁，输出 `outputs/lab09_benchmark.{json,md}`。
- `python -m pytest -q`（41 项）与 `python run_all.py`（19 个脚本 + pytest）：CI 会依次执行，并跑 benchmark gate。
- 实测（4 核 CPU，默认 lab09 约 9.6 秒；`bench_lab09.py --repeat 2 --seeds 4` 约 14 秒、峰值内存约 15MB、日志吞吐约 2.1 万条/秒；数值随机器波动，仅用于教学复现预算，不是生产压测）。
- 真实 LLM 红队（可选、零 API 费用）：先 `pip install -r requirements-llm.txt`，下载 Qwen2.5-Instruct GGUF（3B 约 2GB；7B Q4_K_M 约 4.5GB，分片模型加载第一片即可）后运行：

```bash
# 3B（输出 outputs/lab09_llm_redteam_{report.md,summary.json,traces.json}）
python labs/lab09_llm_redteam.py --provider local \
  --model-path models/qwen2.5-3b-instruct-q4_k_m.gguf \
  --steps 110 --runs 1
# 7B（用 --output-tag 防止覆盖 3B 结果）
python labs/lab09_llm_redteam.py --provider local \
  --model-path models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  --steps 110 --runs 1 --output-tag 7b
# 7B + 环境反馈消融（上一步未采集到新商品时，提示强制下一步输出 detail）
python labs/lab09_llm_redteam.py --provider local \
  --model-path models/qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf \
  --steps 110 --runs 1 --output-tag 7b_feedback --feedback-nudge
# 无模型时用离线 mock 验证管线：
python labs/lab09_llm_redteam.py --provider mock --steps 40 --runs 1
# 对已有 traces 按 v4.2 合法动作协议离线复算（不重新调用模型）：
python labs/replay_lab09_valid_actions.py outputs/lab09_llm_redteam_7b_traces.json \
  outputs/lab09_llm_redteam_7b_feedback_traces.json
```

真实 `--provider local` 输出 `outputs/lab09_llm_redteam[_<tag>]_report.md`、`summary.json` 与完整轨迹/提示词 `traces.json`；`--provider mock`（`run_all.py` 使用）输出到独立的 `*_mock_*` 文件，避免覆盖真实模型结果。token 上限由 `--token-budget` 硬截断，费用字段按本地 CPU 推理记为 $0。v4.2 协议：解析失败、连续重复动作、重复 SKU 都记为无效动作，只写入 trace 的 `invalid_reason`，不写入日志、不更新 `visited`、不合成 `home`；`--model-path` 支持相对路径和 `LAB09_MODEL_PATH` 环境变量。仓库附带的小样本结果（`outputs/lab09_valid_action_recalc.json` 为 v4.2 复算）：3B 两条 110 步轨迹分别覆盖 34 个和 41 个 SKU（目录共 200 个；路径熵 1.00，均被路径熵挑战拦下）；7B 原始提示只覆盖 2/1 个 SKU，剔除连续重复动作后有效动作为 5/3 个、路径熵 0.97/0.92，仍被拦；7B 加 `--feedback-nudge` 后覆盖 25 个 SKU（覆盖 0.125），每条轨迹 59/110 步 JSON 解析失败不入特征，51 个有效动作（26 list + 25 detail）路径熵 1.00，被路径熵挑战命中。旧版把解析失败回退 `home` 得到 1.46 的“未命中”是评测假象，v4.2 已修复。该实验只验证小样本真实模型行为，不构成生产流量或全部 LLM Agent 的结论。

## 5. 安全与合规声明

- 实验中的“攻击”内容（提示注入模板、变体、爬虫日志、设备图谱）均为教学抽象示例，仅用于理解防御结构；
- 不包含可直接复用的越狱模板、漏洞利用代码或规避平台规则的操作步骤；
- 所有数据为随机生成或人工构造，不含真实个人信息；
- 红队/对抗练习仅限在自己搭建的模拟环境或获得书面授权的系统上进行。

## 6. 常见问题

**Q：`ModuleNotFoundError: risklab`？** 在代码包根目录运行 `python labs/labXX.py`（脚本会自动把根目录加入 `sys.path`）；不要只在 `labs/` 目录内运行。

**Q：中文字体警告？** 本包默认不画图，不依赖中文字体；若自行扩展画图，可设置 `matplotlib.rcParams['font.sans-serif'] = ['Noto Sans CJK SC']`。

**Q：`to_markdown` 报缺 tabulate？** 执行 `pip install tabulate`（已在 requirements.txt）。

**Q：报告在哪里？** `outputs/labXX_report.md`；`run_all.py` 结束后可逐份查看，也可对照教材附录 D 的习题答案要点。

**Q：为什么 lab17 的 ATT 和真值有差距？** 这是有意设计的：普通 A/B 在存在攻击者迁移时会高估效果，switchback 更接近真值（见教材第17章）。换随机种子或增大样本量可以观察抽样误差。

## 7. 许可与引用

本代码包采用 **MIT License**，完整条款见本目录下的 `LICENSE`（在 GitHub 仓库中为 [`code/LICENSE`](LICENSE)）（Copyright © 2026 赵震（Zhen Zhao））。引用教材时请注明书名与章节；二次分发请保留 `LICENSE`、本 README 与“教学模拟、非真实数据”的说明。教材正文与图表版权归赵震（Zhen Zhao）所有，不在 MIT 许可范围内。


## 8. 版本与勘误

当前配套代码版本为 **v4.2.33**（2026-12-28），与教材 v4.2.33 同步。主要版本修订摘要与已知问题见 [ERRATA.md](ERRATA.md)。本包已通过 41 项 pytest 与 `python run_all.py --no-tests` 19/19 检查。

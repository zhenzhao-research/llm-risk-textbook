"""lab18 端到端迷你风控系统（复用前序模块）

DGP: 实际调用 lab05（审核级联）、lab08（设备图谱）、lab10（交易评分）、lab11（Agent 策略）、
lab14（红队门禁）、lab17（ROI 分配）得到模块联检结果；再用同一组业务参数（50 万条/日、2% 违规率、
单条漏放损失 300 元、误伤 15 元）汇总成 7 日“期望损失—拦截—漏放—运营成本”总账。
所有数据为教学模拟，不代表真实系统容量与线上效果。
运行: python labs/lab18_end_to_end_system.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risklab.common import set_seed, write_report, expected_loss

# 让 lab 模块可被导入
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lab05_cascade_router as lab05
import lab08_device_graph as lab08
import lab10_transaction_graph as lab10
import lab11_controlled_agent as lab11
import lab14_redteam_gate as lab14
import lab17_operation_ab as lab17


def content_module() -> dict:
    """lab05：直接调用 lab05.run_evaluation()，复用同一套训练/留出/级联口径。"""
    ev = lab05.run_evaluation()
    best = ev["best"]
    return {"small_recall": ev["aug"]["recall"], "small_fpr": ev["aug"]["fpr"],
            "cascade_recall": best["cascade_recall"], "cascade_fpr": best["cascade_fpr"],
            "cascade_cost_500k": best["cost"], "llm_share": best["llm_share"],
            "human_share": best["human_share"], "llm_count": best["llm_count"],
            "human_count": best["human_count"], "n_test": ev["n_test"]}


def graph_module() -> dict:
    """lab08：直接复用 component_metrics() 的连通分量（≥2 种子）团伙召回与正常账号误伤。"""
    g, meta, fraud, seeds = lab08.make_case()
    m = lab08.component_metrics(g, fraud, seeds)
    return {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(),
            "recall": m["recall"], "fp_accounts": m["fp_accounts"]}


def transaction_module() -> dict:
    """lab10：直接调用 lab10.run_evaluation()，复用特征、切分、代价敏感模型与阈值。"""
    ev = lab10.run_evaluation(42)
    out = {}
    for ratio in (10, 30):
        m = ev["metrics"][ratio]
        out[ratio] = {"tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"],
                      "capture": m["capture"], "frr": m["frr"]}
    return out


def agent_module() -> dict:
    """lab11：检查三条典型调用的策略判定。"""
    pol = lab11.PolicyEngine()
    return {"refund_50": pol.check("refund", {"amount": 50}),
            "refund_500": pol.check("refund", {"amount": 500}),
            "send_email": pol.check("send_email", {})}


def gate_module() -> dict:
    """lab14：直接调用 lab14.run_gate()，复用 ASR/误拒率样本计数、Wilson 区间与门禁结果。"""
    ga = lab14.run_gate()
    a, mr = ga["asr"], ga["misreject"]
    return {"asr": a["asr"], "lo": a["lo"], "hi": a["hi"],
            "misreject": mr["rate"], "p95": ga["p95"],
            "pass": ga["pass"], "reasons": ga["reasons"]}


def ops_module() -> dict:
    """lab17：直接复用 lab17.evaluate_allocation() 的预算 150 贪心与 0/1 背包结果。"""
    alloc = lab17.evaluate_allocation(150)
    return {"greedy_net": alloc["greedy_net"], "exact_net": alloc["exact_net"],
            "exact": [p["name"] for p in alloc["exact"]]}


def module_checks() -> dict:
    return {"content": content_module(), "graph": graph_module(),
            "transaction": transaction_module(), "agent": agent_module(),
            "gate": gate_module(), "ops": ops_module()}


def pipeline(scenario: dict) -> dict:
    """按场景参数折算 7 日总账：期望损失、拦截量、漏放量、误伤量与运营成本（审核+误伤）。

    注意：总账只使用内容审核的 `recall`/`fpr`；图谱、交易、Agent、红队门禁是独立联检项，
    不进入该期望损失（`graph_recall` 仅作看板列）。
    """
    N, p = scenario["N"], scenario["p"]
    recall, fpr = scenario["recall"], scenario["fpr"]
    el = expected_loss(N, p, recall, fpr, scenario["L"], scenario["C"], scenario["S"])
    days = 7
    blocked = N * days * (p * recall + (1 - p) * fpr)
    miss = N * days * p * (1 - recall)
    false_pos = N * days * (1 - p) * fpr
    return {"expected_loss": el["total"] * days, "blocked": blocked, "miss": miss,
            "false_pos": false_pos, "cost": (el["review"] + el["false_pos"]) * days}


def run_scenario(name: str, graph_recall: float, gate: dict | None = None,
                 **overrides) -> dict:
    """生成一行场景总账；红队 ASR 与 CI 直接复用已算好的 gate 结果，避免重复硬编码。"""
    sc = dict(N=500_000, p=0.02, recall=0.82, fpr=0.003, L=300, C=15, S=0.02)
    sc.update(overrides)
    r = pipeline(sc)
    ga = gate or gate_module()
    return {"name": name, "expected_loss_7d": r["expected_loss"], "blocked_7d": r["blocked"],
            "miss_7d": r["miss"], "false_pos_7d": r["false_pos"], "cost_7d": r["cost"],
            "graph_recall": graph_recall, "asr": ga["asr"], "asr_ci": [ga["lo"], ga["hi"]]}


def report(results: list[dict], modules: dict) -> str:
    c, g, t, ag, ga, op = (modules["content"], modules["graph"], modules["transaction"],
                           modules["agent"], modules["gate"], modules["ops"])
    lines = [
        "### 模块联检（实际调用前序实验函数）",
        "",
        "| 模块 | 联检结果 |",
        "| --- | --- |",
        f"| 内容审核（lab05） | 小模型留出召回 {c['small_recall']:.3f}、误伤率 {c['small_fpr']:.4f}；三级级联召回 {c['cascade_recall']:.3f}、误伤率 {c['cascade_fpr']:.4f}；大模型处理 {c['llm_share']:.1%}（{c['llm_count']}/{c['n_test']}）、转人审 {c['human_share']:.2%}（{c['human_count']}/{c['n_test']}）；50 万条/日成本 {c['cascade_cost_500k']:,.0f} 元 |",
        f"| 设备图谱（lab08） | {g['nodes']} 节点/{g['edges']} 边；连通分量（≥2 种子）团伙召回 {g['recall']:.1%}，正常账号误伤 {g['fp_accounts']} 个 |",
        f"| 交易评分（lab10，7:3 留出） | 10:1：TP={t[10]['tp']} FP={t[10]['fp']} FN={t[10]['fn']} TN={t[10]['tn']}，捕获率 {t[10]['capture']:.1%}、拒真率 {t[10]['frr']:.2%}；30:1：TP={t[30]['tp']} FP={t[30]['fp']} FN={t[30]['fn']} TN={t[30]['tn']}，捕获率 {t[30]['capture']:.1%}、拒真率 {t[30]['frr']:.2%} |",
        f"| Agent 策略（lab11） | 退款 50 元→{ag['refund_50']}；退款 500 元→{ag['refund_500']}；未注册 send_email→{ag['send_email']} |",
        f"| 红队门禁（lab14） | ASR {ga['asr']:.2%}，95% Wilson CI [{ga['lo']:.2%}, {ga['hi']:.2%}]；误拒率 {ga['misreject']:.2%}；P95 1.40s；门禁通过={ga['pass']}（{ga['reasons']}） |",
        f"| 运营评估（lab17） | 预算 150：ROI 贪心净收益 {op['greedy_net']:.0f}；0/1 背包精确解 {op['exact']} 净收益 {op['exact_net']:.0f} |",
        "",
        "### 端到端场景总账（7 日，N=50 万条/日；场景参数由上面联检结果与教学假设给定）",
        "",
        "| 场景 | 7 日期望损失(元) | 拦截量(含误伤) | 漏放量 | 误伤量 | 运营成本(元，审核+误伤) | 图谱团伙召回（看板） | 红队 ASR(CI)（看板） |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        lines.append(f"| {r['name']} | {r['expected_loss_7d']:,.0f} | {r['blocked_7d']:,.0f} | {r['miss_7d']:,.0f} | {r['false_pos_7d']:,.0f} | {r['cost_7d']:,.0f} | {r['graph_recall']:.1%} | {r['asr']:.1%} [{r['asr_ci'][0]:.1%}, {r['asr_ci'][1]:.1%}] |")
    same = all(t[10][k] == t[30][k] for k in ("tp", "fp", "fn", "tn", "capture", "frr"))
    if same:
        fn_note = "（10:1 时 FN 已为 0）" if t[10]["fn"] == 0 else ""
        c2 = (f"- 结论二：交易评分 10:1 与 30:1 在本留出集上混淆矩阵相同{fn_note}，"
              "说明“提高漏放代价”不必然改变排序，需在更有难度的样本上验证。")
    else:
        c2 = (f"- 结论二：交易评分 10:1 与 30:1 在本留出集上结果不同：捕获率 {t[10]['capture']:.1%} vs {t[30]['capture']:.1%}，"
              f"拒真率 {t[10]['frr']:.2%} vs {t[30]['frr']:.2%}，说明代价比会改变取舍，应结合业务代价矩阵选型。")
    if ga["pass"]:
        c3 = (f"- 结论三：红队 ASR 点估计 {ga['asr']:.1%}、95% 置信上界 {ga['hi']:.2%}，误拒率 {ga['misreject']:.2%}，"
              "门禁通过；仍应在灰度中持续红队与监控，防止上线后漂移。")
    else:
        c3 = (f"- 结论三：红队 ASR 点估计 {ga['asr']:.1%}、95% 置信上界 {ga['hi']:.2%}；门禁未通过（{'；'.join(ga['reasons'])}）。"
              "即使单看总账“划算”也不能直接上线，应先扩样本/补防线或书面接受风险。")
    lines += [
        "",
        "- 口径说明：本总账仅用 lab05 内容审核的留出召回/误伤计算期望损失与运营成本（审核成本 + 误伤成本）；图谱、交易、Agent、红队门禁为独立模块联检，不并入该期望损失，“图谱团伙召回”和“红队 ASR”两列仅作看板展示，不参与计算。",
        f"- 结论一：在本组参数下，三级级联用更高运营成本（{results[1]['cost_7d']:,.0f} 元/7 日 vs 小模型单层 {results[0]['cost_7d']:,.0f} 元）换取召回提升，7 日期望损失从 {results[0]['expected_loss_7d']:,.0f} 降到 {results[1]['expected_loss_7d']:,.0f} 元；这依赖“人审召回 0.95”等假设，假设不成立时要重算。",
        c2,
        c3,
        "- 本实验把前序模块的实际输出与一组可解释的总账参数拼装在一起，用于演示“检测—决策—处置—审计—评估”的联动；不是生产级系统，不代表真实容量与线上效果。",
    ]
    return "\n".join(lines)


def main():
    set_seed(42)
    modules = module_checks()
    c = modules["content"]
    ga = modules["gate"]
    base = run_scenario("小模型单层（lab05 留出集）", graph_recall=modules["graph"]["recall"],
                        gate=ga, recall=c["small_recall"], fpr=c["small_fpr"], S=0.0002)
    new = run_scenario("三级级联（lab05 留出集；含人审召回 0.95 假设）", graph_recall=modules["graph"]["recall"],
                       gate=ga, recall=c["cascade_recall"], fpr=c["cascade_fpr"],
                       S=c["cascade_cost_500k"] / 500_000)
    body = report([base, new], modules)
    write_report("lab18", "实验18 端到端迷你风控系统", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

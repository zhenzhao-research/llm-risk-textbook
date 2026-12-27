"""lab04 标签体系、路由与人审队列

DGP: 泊松到达（λ=200/分钟）与对数正态服务时间（中位 40 秒），50 名审核员，模拟 2 小时。
运行: python labs/lab04_taxonomy_routing.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import set_seed, write_report, wilson_ci
from risklab.metrics import cohen_kappa


def build_label_taxonomy() -> dict:
    return {
        "L1_soft_redirect": {"name": "软性引流", "level1": "营销导流", "level2": "软性引流",
                             "boundary": ["分享个人经验", "测评推荐", "私下交易暗示"],
                             "handling": "限流/转人审"},
        "L1_hard_ad": {"name": "硬广", "level1": "营销导流", "level2": "硬广",
                       "boundary": ["品牌官方活动", "明示广告"],
                       "handling": "拒发/标注"},
        "L1_fraud": {"name": "兼职刷单诈骗", "level1": "欺诈", "level2": "刷单返现",
                     "boundary": ["正常兼职招聘", "商户促销"],
                     "handling": "拦截/账号处置"},
    }


def route_content(score: float, conf: float, high=0.85, low=0.45) -> str:
    if score >= high and conf >= 0.7:
        return "block"
    if score >= low:
        return "review"
    return "pass"


def simulate_queue(arrival_rate_per_min=200, workers=50, minutes=120, seed=42) -> dict:
    """泊松到达过程：到达间隔服从 Exp(rate)，在 2 小时窗口内累计到达时刻。"""
    rng = np.random.default_rng(seed)
    horizon = minutes * 60
    arrivals = []
    t = 0.0
    while True:
        t += rng.exponential(60.0 / arrival_rate_per_min)
        if t > horizon:
            break
        arrivals.append(t)
    arrivals = np.asarray(arrivals)
    n = len(arrivals)
    service = np.clip(rng.lognormal(mean=np.log(40), sigma=0.5, size=n), 8, 400)
    import heapq
    free = [0.0] * workers
    heapq.heapify(free)
    waits = []
    for t in arrivals:
        f = heapq.heappop(free)
        start = max(t, f)
        waits.append(start - t)
        heapq.heappush(free, start + service[len(waits) - 1])
    # 需求/产能比 = 观察窗内到达工作的总服务时长 / 观察窗内总可用工时；>1 表示过载。
    # 过载时真实利用率接近 1，不能用需求/产能比冒名“利用率”。
    return {"n": n, "avg_wait_s": float(np.mean(waits)), "p95_wait_s": float(np.percentile(waits, 95)),
            "offered_load": float(service.sum() / (workers * minutes * 60))}


def governance_audit(total_items: int = 10_000_000, sample_n: int = 20_000,
                     sample_violations: int = 812, enforced: int = 300_000,
                     confirmed: int = 225_000, appeals: int = 30_000,
                     reversals: int = 6_000, machine_cost: float = 0.003,
                     human_cost: float = 1.5, appeal_cost: float = 3.0) -> dict:
    """内容治理的量化审计：从“拦截量”回到流行度、净召回与单位成本。

    参数为教学示例口径：抽样估计全量违规流行度，enforced 为机器拦截/限流并转人审的量，
    confirmed 为复核确认违规量，appeals/reversals 为申诉量与改判量。
    """
    if not (0 < sample_violations <= sample_n and 0 < confirmed <= enforced
            and 0 <= reversals <= appeals <= enforced and total_items > 0):
        raise ValueError("输入计数不满足 0<confirmed<=enforced、0<=reversals<=appeals 等约束")
    prevalence = sample_violations / sample_n
    lo, hi = wilson_ci(sample_violations, sample_n)
    estimated_violations = total_items * prevalence
    precision_enforced = confirmed / enforced
    active_discovery = confirmed / estimated_violations
    reversal_rate = reversals / appeals if appeals else 0.0
    net_upheld = confirmed - reversals
    net_discovery = net_upheld / estimated_violations
    # 单位成本分三项：机器处理全量、人审处理 enforced、申诉处理 appeals
    cost_total = total_items * machine_cost + enforced * human_cost + appeals * appeal_cost
    return {
        "prevalence": prevalence,
        "prevalence_ci": [lo, hi],
        "estimated_violations": estimated_violations,
        "precision_enforced": precision_enforced,
        "active_discovery": active_discovery,
        "appeal_reversal_rate": reversal_rate,
        "net_upheld": net_upheld,
        "net_discovery": net_discovery,
        "cost_total": cost_total,
        "cost_per_item": cost_total / total_items,
    }


def main():
    rng = set_seed(42)
    tax = build_label_taxonomy()
    # 路由分布
    scores = rng.beta(1.5, 6, 50_000)
    confs = rng.uniform(0.3, 1.0, 50_000)
    routes = [route_content(s, c) for s, c in zip(scores, confs)]
    counts = {k: routes.count(k) for k in ("pass", "review", "block")}
    share = {k: counts[k] / len(routes) for k in ("pass", "review", "block")}
    # 标注一致性（模拟双标）
    a = rng.choice(["软性引流", "正常分享"], size=200, p=[0.3, 0.7])
    b = np.where(rng.random(200) < 0.8, a, rng.choice(["软性引流", "正常分享"], size=200))
    kappa = cohen_kappa(a, b)
    q = simulate_queue()
    ga = governance_audit()
    body = f"""- 标签数：{len(tax)}；示例：{list(tax)}
- 路由分布（模拟 5 万条）：pass {share['pass']:.1%}（{counts['pass']} 条），review {share['review']:.1%}（{counts['review']} 条），block {share['block']:.3%}（{counts['block']} 条）
- 模拟双标一致性 Cohen's κ = {kappa:.3f}（κ<0.4 提示定义需细化）
- 人审队列（200 条/分钟、50 人、2 小时）：到达 {q['n']} 条，平均等待 {q['avg_wait_s']:.0f} 秒，P95 等待 {q['p95_wait_s']:.0f} 秒，需求/产能比 {q['offered_load']:.2f}（>1 表示过载；等待按积压队列模拟，可超过 2 小时观察窗）

### 治理审计记分卡（教学示例口径，非真实业务）

- 抽样：{ga['estimated_violations']:,.0f} 条估计违规（全量 {10_000_000:,} 条、样本 20,000 条中 812 条违规）→ 流行度 **{ga['prevalence']:.2%}**，Wilson 95% CI [{ga['prevalence_ci'][0]:.2%}, {ga['prevalence_ci'][1]:.2%}]
- 处置：拦截 300,000 条、复核确认 225,000 条 → 拦截精确率 **{ga['precision_enforced']:.1%}**，主动发现率 **{ga['active_discovery']:.1%}**（225,000 / 估计违规总量）
- 申诉：30,000 条申诉、6,000 条改判 → 申诉改判率 **{ga['appeal_reversal_rate']:.1%}**；净维持 {ga['net_upheld']:,} 条，净发现率 **{ga['net_discovery']:.1%}**
- 成本：机器处理全量 0.003 元/条 + 人审 1.5 元/条 + 申诉 3 元/条 → 日成本 **{ga['cost_total']:,.0f} 元**，折合 **{ga['cost_per_item']:.3f} 元/条**
"""
    write_report("lab04", "实验4 标签体系、路由与人审队列", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

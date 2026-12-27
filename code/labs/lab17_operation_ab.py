"""lab17 策略实验：A/B、switchback、聚类随机、攻击者迁移与 ROI 分配

DGP: 100 个聚类（每类 1000 用户，共 100,000 人），基线案发率 2%；策略真实效应 −0.3 个百分点。
普通 A/B（用户级随机）与聚类随机（按簇 50/50）在同一期流量上模拟，攻击者迁移系数分别 0.6 与 0.4；
switchback 使用 20 个全量交替时间块（同一批 10 万用户同时在处理或对照，随机起点），对时间趋势与周期项做回归调整，
残留迁移系数 0.15，用来演示“同一批用户分时轮换”而非同一时刻两组互相污染。
运行: python labs/lab17_operation_ab.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from risklab.common import set_seed, write_report


def simulate_traffic(seed=42, n_clusters=100, per=1000, base=0.02) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_clusters):
        for u in range(per):
            rows.append({"cluster": c, "user": f"u{c}_{u}", "y0": int(rng.random() < base)})
    return pd.DataFrame(rows)


def attacker_migration(df: pd.DataFrame, rng, effect=-0.003, contam=0.6, base=0.02) -> np.ndarray:
    """实验组：基线为 1 的用户以 |effect|/base 的概率“被拦住”转为 0；
    对照组：基线为 0 的用户以 contam×|effect|/(1-base) 的概率“被迁移作案”转为 1。"""
    n = len(df)
    y = df["y0"].to_numpy().astype(float).copy()
    treated = df["treated"].to_numpy()
    u1, u2 = rng.random(n), rng.random(n)
    drop = treated & (y == 1) & (u1 < abs(effect) / base)
    add = (~treated) & (y == 0) & (u2 < contam * abs(effect) / (1.0 - base))
    y[drop] = 0.0
    y[add] = 1.0
    return y


def _att(df: pd.DataFrame, y: np.ndarray) -> dict:
    t = df["treated"].to_numpy()
    return {"att": float(y[t].mean() - y[~t].mean()), "treated": float(y[t].mean()),
            "control": float(y[~t].mean())}


def run_ab(df: pd.DataFrame, rng) -> dict:
    """普通 A/B：用户级随机分流（同一聚类内可能同时有实验组与对照组，迁移更容易发生）。"""
    d = df.copy()
    d["treated"] = rng.random(len(d)) < 0.5
    return _att(d, attacker_migration(d, rng, contam=0.6))


def run_switchback(rng=None, blocks: int = 20, n_users: int = 100_000,
                   base: float = 0.02, effect: float = -0.003, carry: float = 0.15) -> dict:
    """真实时间块 switchback：同一批用户在 20 个时间块上全量交替“开/关”。

    生成块级案发率（二项分布除以 n_users），叠加一个共同的时间趋势与 8 块周期项；
    处理块施加 effect，处理块之后的对照块叠加 carry×|effect| 的残留/迁移。
    估计量用 OLS 对处理指示、时间趋势、sin/cos 周期项回归，得到调整后的 ATT。
    与普通 A/B 相比，同一时刻所有用户同处一组，避免了两组用户同时被迁移污染；
    但切换期的残留（carry）仍可能造成偏差，块长需在“适应”和“趋势”之间权衡。
    """
    rng = rng or np.random.default_rng(42)
    t = np.arange(blocks, dtype=float)
    start = int(rng.integers(0, 2))
    treated = ((t.astype(int) + start) % 2 == 0).astype(float)  # 交替，起始块随机
    trend = 0.00005 * (t - t.mean())
    season = 0.0004 * np.sin(2 * np.pi * t / 8)
    probs = base + trend + season + effect * treated
    for b in range(1, blocks):
        if treated[b - 1] == 1 and treated[b] == 0:
            probs[b] += abs(effect) * carry  # 上一块被拦后，部分攻击者在对照块回流
    probs = np.clip(probs, 0.0, 1.0)
    y = rng.binomial(n_users, probs) / n_users
    x = np.column_stack([np.ones(blocks), treated, t,
                         np.sin(2 * np.pi * t / 8), np.cos(2 * np.pi * t / 8)])
    coef = np.linalg.lstsq(x, y, rcond=None)[0]
    return {"att": float(coef[1]),
            "att_raw": float(y[treated == 1].mean() - y[treated == 0].mean()),
            "treated": float(y[treated == 1].mean()),
            "control": float(y[treated == 0].mean()),
            "blocks": blocks, "start_treated": bool(start)}


def run_cluster_random(df: pd.DataFrame, rng) -> dict:
    """按聚类整群随机（处理一半聚类，固定分组种子 7 保证分组可复现）。"""
    d = df.copy()
    rng2 = np.random.default_rng(7)
    clusters = np.sort(d["cluster"].unique())
    treat_clusters = set(rng2.choice(clusters, size=len(clusters) // 2, replace=False).tolist())
    d["treated"] = d["cluster"].isin(treat_clusters)
    return _att(d, attacker_migration(d, rng, contam=0.4))


def _net_benefit(policies: list[dict]) -> float:
    total = 0.0
    for p in policies:
        benefit = p["benefit"] if "benefit" in p else p["cost"] * (1 + p["roi"])
        total += benefit - p["cost"]
    return total


def roi_allocate_greedy(policies: list[dict], budget: float) -> list[dict]:
    """按 ROI 降序贪心（快，但因不可分割性不一定最优）。"""
    chosen, remaining = [], budget
    for p in sorted(policies, key=lambda x: -x["roi"]):
        if p["cost"] <= remaining:
            chosen.append(p); remaining -= p["cost"]
    return chosen


def roi_allocate(policies: list[dict], budget: float) -> list[dict]:
    """小规模 0/1 背包精确枚举：在预算内最大化净收益 benefit−cost（教学用，n 很小）。"""
    best, best_net = [], 0.0
    n = len(policies)
    for mask in range(1 << n):
        chosen = [policies[i] for i in range(n) if (mask >> i) & 1]
        if sum(p["cost"] for p in chosen) <= budget:
            net = _net_benefit(chosen)
            if net > best_net:
                best, best_net = chosen, net
    return best


POLICIES = [
    {"name": "大模型复核", "cost": 120, "benefit": 260, "roi": (260 - 120) / 120},
    {"name": "设备图谱扩线", "cost": 60, "benefit": 150, "roi": (150 - 60) / 60},
    {"name": "限速挑战", "cost": 30, "benefit": 60, "roi": (60 - 30) / 30},
    {"name": "人工抽检加固", "cost": 50, "benefit": 70, "roi": (70 - 50) / 50},
]


def evaluate_allocation(budget: float = 150.0, policies: list[dict] | None = None) -> dict:
    """同一预算下比较 ROI 贪心与 0/1 背包精确解；lab17 与 lab18 共用。"""
    policies = POLICIES if policies is None else policies
    greedy = roi_allocate_greedy(policies, budget)
    exact = roi_allocate(policies, budget)
    return {"greedy": greedy, "exact": exact,
            "greedy_net": _net_benefit(greedy), "exact_net": _net_benefit(exact)}


def main():
    set_seed(42)
    rng = np.random.default_rng(12345)  # 与流量生成器的随机流独立
    df = simulate_traffic()
    ab = run_ab(df, rng)
    sb = run_switchback()
    cr = run_cluster_random(df, rng)
    alloc = evaluate_allocation(150)
    greedy, exact = alloc["greedy"], alloc["exact"]
    body = f"""- 真实效应：−0.30 个百分点（−0.003）；“高估效果”指估计的负向效应绝对值大于真实值 0.30 个百分点
- 普通 A/B（用户级随机，迁移系数 0.6）：估计 ATT = {ab['att']*100:.2f} 个百分点（幅值大于真值）
- switchback（20 个全量交替时间块、同一批 10 万用户；对时间趋势与周期项回归调整；残留系数 0.15）：估计 ATT = {sb['att']*100:.2f} 个百分点（未调整差值 {sb['att_raw']*100:.2f}；更接近真值）
- 聚类随机（50 个聚类处理，迁移系数 0.4）：估计 ATT = {cr['att']*100:.2f} 个百分点
- ROI 分配（预算 150）：
  - 按 ROI 降序贪心：{[(p['name'], round(p['roi'], 2)) for p in greedy]}，成本 {sum(p['cost'] for p in greedy)}，净收益 {alloc['greedy_net']:.0f}
  - 0/1 背包精确解：{[(p['name'], round(p['roi'], 2)) for p in exact]}，成本 {sum(p['cost'] for p in exact)}，净收益 {alloc['exact_net']:.0f}
  - 差额来自不可分割性：贪心先拿 ROI 最高的“设备图谱扩线”后，剩余预算无法再装下 ROI 1.17 的“大模型复核”；精确解舍弃设备扩线，改用“大模型复核+限速挑战”，净收益更高。
- 结论：有干扰时普通 A/B 会高估效果（估计的负向效应幅值大于真值）；switchback 用“同一批用户分时轮换”减少同一时刻的组间污染，但要付时间与方差代价，块长还要兼顾残留效应；聚类随机按整簇隔离，但簇内相关会放大方差。预算分配不能只按 ROI 排序贪心，小规模应做 0/1 背包，规模大时用整数规划或近似算法。
"""
    write_report("lab17", "实验17 运营实验、干扰偏差与 ROI 分配", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

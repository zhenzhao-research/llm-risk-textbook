"""图工具：构建、连通分量、社区发现、种子扩散、簇评分。"""
from __future__ import annotations

import networkx as nx


def build_graph(edges: list[tuple], nodes: list | None = None) -> nx.Graph:
    g = nx.Graph()
    if nodes:
        g.add_nodes_from(nodes)
    g.add_edges_from(edges)
    return g


def connected_components(g: nx.Graph) -> list[set]:
    return [set(c) for c in nx.connected_components(g)]


def community_detect(g: nx.Graph, seed: int = 42) -> list[set]:
    """Louvain 社区发现（networkx 内置实现），失败时退回贪心模块度。"""
    if g.number_of_edges() == 0:
        return [{n} for n in g.nodes]
    try:
        comms = nx.community.louvain_communities(g, seed=seed)
    except Exception:
        comms = nx.community.greedy_modularity_communities(g)
    return [set(c) for c in comms]


def seed_propagation(g: nx.Graph, seeds: set, steps: int = 2, decay: float = 0.5) -> dict:
    """从种子节点沿边扩散风险分：每跳衰减 decay，多路径取最大。"""
    scores = {n: 1.0 for n in seeds if n in g}
    frontier = dict(scores)
    for _ in range(steps):
        nxt: dict = {}
        for n, s in frontier.items():
            for m in g.neighbors(n):
                if m in seeds:
                    continue
                cand = s * decay
                if cand > nxt.get(m, 0.0):
                    nxt[m] = cand
        for k, v in nxt.items():
            scores[k] = max(scores.get(k, 0.0), v)
        frontier = nxt
        if not frontier:
            break
    return scores


def score_cluster(g: nx.Graph, cluster: set, seeds: set, account_meta: dict | None = None) -> float:
    """簇风险评分（演示性综合分，0–1）。

    评分 = 0.30×种子占比 + 0.30×规模因子 + 0.20×资源复用 + 0.20×年轻账号占比。
    - 只把带 account_meta 的账号节点计入规模/资源/年龄；设备和支付节点不充当账号；
    - 资源复用按“每设备账号数/5”和“每支付账号数/5”封顶后各占一半；
    - 年轻账号指 age_days ≤ 7。这样既奖励“有种子、规模大、资源高度复用、账号新”，
      又可避免只有 1 个噪声种子的 2 节点小簇靠种子占比排到真实黑产簇之前。
    """
    cluster = set(cluster)
    if not cluster:
        return 0.0
    meta = account_meta or {}
    accounts = [n for n in cluster if n in meta]
    # 若调用方没有提供账号元数据，退化为按全部节点计数（保持函数可用）
    if not accounts:
        accounts = list(cluster)
    n = len(accounts)
    seed_ratio = len(cluster & set(seeds)) / max(1, len(cluster))
    size_factor = min(1.0, n / 30.0)

    devices = {meta.get(a, {}).get("device") for a in accounts} - {None}
    pays = {meta.get(a, {}).get("pay") for a in accounts} - {None}
    reuse = 0.0
    if devices:
        reuse += 0.5 * min(1.0, n / (len(devices) * 5.0))
    if pays:
        reuse += 0.5 * min(1.0, n / (len(pays) * 5.0))

    ages = [meta.get(a, {}).get("age_days") for a in accounts]
    ages = [a for a in ages if a is not None]
    young_share = (sum(1 for a in ages if a <= 7) / len(ages)) if ages else 0.0
    score = 0.30 * seed_ratio + 0.30 * size_factor + 0.20 * reuse + 0.20 * young_share
    return round(score, 4)

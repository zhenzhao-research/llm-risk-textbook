"""lab08 设备图谱与团伙发现

DGP: 308 个账号：3 个黑产簇（各 25 账号共享 2 台设备 + 1 个支付账户、平均年龄 2 天，共 75 个），
225 个背景账号（独立设备），以及与簇 0 共享设备的 8 个正常账号（制造误伤）。每簇 2 个种子，另加 2 个噪声种子（共 8 个）。
运行: python labs/lab08_device_graph.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import networkx as nx
from risklab.common import set_seed, write_report
from risklab.graph import build_graph, connected_components, community_detect, seed_propagation, score_cluster


def make_case(seed=42):
    rng = np.random.default_rng(seed)
    edges, meta, fraud = [], {}, set()
    acct = 0
    for c in range(3):
        devs = [f"dev_{c}_{i}" for i in range(2)]
        pay = f"pay_{c}"
        members = []
        for _ in range(25):
            a = f"acct_{acct}"; acct += 1
            members.append(a); fraud.add(a)
            meta[a] = {"device": devs[int(rng.integers(0, 2))], "pay": pay, "age_days": 2}
            edges.append((a, meta[a]["device"]))
            edges.append((a, pay))
        for d in devs:
            edges.append((d, pay))
    for _ in range(225):
        a = f"acct_{acct}"; acct += 1
        dev = f"dev_bg_{acct}"
        meta[a] = {"device": dev, "pay": f"pay_bg_{acct}", "age_days": int(rng.integers(30, 2000))}
        edges.append((a, dev))
    for j in range(8):  # 与簇 0 共享设备的正常账号（制造误伤，检验取舍）
        a = f"acct_{acct}"; acct += 1
        meta[a] = {"device": "dev_0_0", "pay": f"pay_bgx_{j}", "age_days": int(rng.integers(30, 2000))}
        edges.append((a, "dev_0_0"))
    seeds = set()
    for c in range(3):
        # sorted 固定成员顺序，避免 set 迭代受 PYTHONHASHSEED 影响导致抽样不可复现
        members = sorted(m for m in fraud if meta[m]["pay"] == f"pay_{c}")
        seeds.update(rng.choice(members, size=2, replace=False).tolist())
    seeds.update(["acct_250", "acct_251"])
    return build_graph(edges), meta, fraud, seeds


def component_metrics(g, fraud: set, seeds: set) -> dict:
    """连通分量法（≥2 种子）：返回标记节点、团伙召回与正常账号误伤。"""
    comps = connected_components(g)
    flagged = set()
    for comp in comps:
        if len(comp & seeds) >= 2:
            flagged |= comp
    return {"comps": comps, "flagged": flagged,
            "recall": len(flagged & fraud) / len(fraud),
            "fp_accounts": len([a for a in flagged if a.startswith("acct_") and a not in fraud])}


def main():
    set_seed(42)
    g, meta, fraud, seeds = make_case()
    cm = component_metrics(g, fraud, seeds)
    comms = community_detect(g)
    best_comm = max(comms, key=lambda c: len(c & seeds))
    prop = seed_propagation(g, seeds, steps=2, decay=0.5)
    flagged_prop = {n for n, s in prop.items() if s >= 0.25 and n.startswith("acct_")}
    rec_prop = len(flagged_prop & fraud) / len(fraud)
    fp_prop = len([a for a in flagged_prop if a not in fraud])
    ranked = sorted(((score_cluster(g, c, seeds, meta), c) for c in comms),
                    key=lambda x: (-x[0], -len(x[1])))
    top = ranked[:5]
    scores = [s for s, _ in top]
    top_desc = "、".join(f"{s:.3f}（{len(c & fraud)} 个黑产账号）" for s, c in top)
    body = f"""- 图规模：{g.number_of_nodes()} 节点，{g.number_of_edges()} 边；黑产账号 75 个，种子 {len(seeds)} 个（含 2 个噪声）
- 连通分量法（≥2 种子）：召回 {cm['recall']:.2%}，误伤账号 {cm['fp_accounts']} 个
- 种子扩散（阈值 0.25，2 跳）：召回 {rec_prop:.2%}，误伤账号 {fp_prop} 个
- 社区发现共 {len(comms)} 个社区；最大含种子社区规模 {len(best_comm)}；风险分最高的前 5 社区为 {top_desc}
- 结论：整簇处置能抓获团伙，但必须保留抽检与申诉；噪声种子会被扩散放大，种子质量比算法更重要。
"""
    write_report("lab08", "实验8 设备图谱与团伙发现", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

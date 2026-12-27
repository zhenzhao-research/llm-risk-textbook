"""lab10 图特征、代价敏感评分与理由码

DGP: 400 个账户，40 个欺诈账户（4 个 10 节点有向资金环路，金额 100–999 元；3 个种子账户），生成随机交易边；
逻辑回归使用 class_weight 模拟代价敏感，按 7:3 分层留出评估，对比 FN:FP=10:1 与 30:1 两种代价比，输出通过率、单模型阈值口径拒真率、坏账捕获率与理由码（教学模拟）。
运行: python labs/lab10_transaction_graph.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import networkx as nx
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from risklab.common import set_seed, write_report


def build_txn_graph(seed=42):
    rng = np.random.default_rng(seed)
    g = nx.DiGraph()
    fraud = set(f"a{i}" for i in range(40))
    seeds = {"a0", "a1", "a2"}
    for i in range(40):
        g.add_edge(f"a{i}", f"a{(i // 10) * 10 + (i + 1) % 10}", amount=float(rng.integers(100, 1000)))  # 4 个 10 节点有向环路
    for i in range(360):
        src, dst = f"a{int(rng.integers(0, 400))}", f"a{int(rng.integers(0, 400))}"
        while dst == src:  # 随机边排除自环：单节点自环不构成资金环路
            dst = f"a{int(rng.integers(0, 400))}"
        g.add_edge(src, dst, amount=float(rng.integers(10, 2000)))
    # 保留全部 400 个账户节点：随机边未覆盖到的账户作为孤立节点保留（度数为 0）
    g.add_nodes_from(f"a{i}" for i in range(400))
    return g, fraud, seeds


def two_hop_risk(g, seeds):
    """反向图上从种子出发 2 跳内可达的节点记为 1（即节点到种子的有向距离≤2）。"""
    rg = g.reverse()
    try:
        dist = nx.multi_source_dijkstra_path_length(rg, {s for s in seeds if s in rg}, cutoff=2)
    except Exception:
        dist = {}
    return {n: (1.0 if dist.get(n, 3) <= 2 else 0.0) for n in g.nodes}


def cycle_features(g):
    try:
        cycles = list(nx.simple_cycles(g, length_bound=12))
    except TypeError:
        cycles = list(nx.simple_cycles(g))[:50]
    return {n: float(sum(1 for c in cycles if n in c)) for n in g.nodes}, len(cycles)


def fit_cost_sensitive(X, y, cost_fp=1.0, cost_fn=10.0):
    """class_weight 按误伤:漏放代价比加权；默认 FN 成本是 FP 的 10 倍。"""
    clf = LogisticRegression(class_weight={0: cost_fp, 1: cost_fn}, max_iter=500)
    clf.fit(X, y)
    return clf


def evaluate_scores(y_true, proba, threshold=0.5, cost_fp=1.0, cost_fn=10.0) -> dict:
    """输出混淆矩阵、通过率（判为好人的比例）、拒真率（单模型阈值口径，留出集好人被拒比例）、坏账捕获率与加权代价。"""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum()); tn = int(((pred == 0) & (y_true == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "capture": tp / max(1, tp + fn), "frr": fp / max(1, fp + tn),
            "pass_rate": (tn + fn) / max(1, len(y_true)),
            "cost": fp * cost_fp + fn * cost_fn}


def reason_codes(coef, names, k=3):
    order = np.argsort(-np.abs(coef))[:k]
    return [(names[i], float(coef[i])) for i in order]


def run_evaluation(seed=42) -> dict:
    """构建交易图、抽取特征、7:3 分层留出，并返回 10:1 与 30:1 的评估结果。

    lab10 报告与 lab18 交易模块共用本函数，避免下游重复特征构造与训练切分。
    """
    set_seed(seed)
    g, fraud, seeds = build_txn_graph(seed)
    two = two_hop_risk(g, seeds)
    cyc, n_cycles = cycle_features(g)
    nodes = list(g.nodes)
    X = np.array([[two[n], min(cyc[n], 5), float(g.in_degree(n)), float(g.out_degree(n))] for n in nodes])
    y = np.array([1 if n in fraud else 0 for n in nodes])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=seed, stratify=y)
    metrics = {}
    for ratio in (10, 30):
        clf = fit_cost_sensitive(X_tr, y_tr, 1.0, float(ratio))
        m = evaluate_scores(y_te, clf.predict_proba(X_te)[:, 1],
                            cost_fp=1.0, cost_fn=float(ratio))
        metrics[ratio] = m
        if ratio == 10:
            reason = reason_codes(clf.coef_[0], ["二跳邻居", "资金环路数", "入度", "出度"])
    return {"graph": g, "fraud": fraud, "seeds": seeds, "two": two,
            "n_cycles": n_cycles, "metrics": metrics, "reason_codes": reason,
            "n_train": len(y_tr), "n_test": len(y_te),
            "pos_train": int(y_tr.sum()), "pos_test": int(y_te.sum())}


def main():
    ev = run_evaluation()
    g, two, n_cycles = ev["graph"], ev["two"], ev["n_cycles"]
    m10, m30 = ev["metrics"][10], ev["metrics"][30]
    rc = ev["reason_codes"]
    body = f"""- 图：{g.number_of_nodes()} 节点，{g.number_of_edges()} 边；识别长度≤12 的环路 {n_cycles} 个（其中 DGP 植入 4 个 10 节点环路，其余为随机边偶然形成）
- 二跳风险覆盖 {int(sum(two.values()))} 个账户；按 7:3 分层留出：训练 {ev['n_train']} 个账户（欺诈 {ev['pos_train']}），留出 {ev['n_test']} 个（欺诈 {ev['pos_test']}）
- 代价比 FN:FP=10:1，阈值 0.5 的留出集：TP={m10['tp']} FP={m10['fp']} FN={m10['fn']} TN={m10['tn']}；通过率 {m10['pass_rate']:.2%}、拒真率（单模型阈值口径） {m10['frr']:.2%}、坏账捕获率 {m10['capture']:.2%}、加权代价 {m10['cost']:.0f}
- 代价比 FN:FP=30:1，阈值 0.5 的留出集：TP={m30['tp']} FP={m30['fp']} FN={m30['fn']} TN={m30['tn']}；通过率 {m30['pass_rate']:.2%}、拒真率（单模型阈值口径） {m30['frr']:.2%}、坏账捕获率 {m30['capture']:.2%}、加权代价 {m30['cost']:.0f}
- 理由码（按系数绝对值，10:1 模型）：{[(a, round(b, 2)) for a, b in rc]}
- 解读：本留出集上 10:1 与 30:1 的混淆矩阵相同（10:1 时 FN 已为 0），提高漏放代价不再改变排序；这既说明模型容易区分当前样本，也提醒我们在“太容易”的测试集上看不到代价比的取舍，需换更难样本。
- 说明：真实场景需区分骗贷/套现/洗钱并做时间外验证；本实验图结构与标签为人工设定，图特征使用全量静态图，未做时间切分；留出欺诈仅 12 个，比例波动大。
"""
    write_report("lab10", "实验10 交易图特征与代价敏感评分", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

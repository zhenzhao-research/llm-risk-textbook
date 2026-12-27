"""lab05 审核分类器、变体增强与三级级联路由

DGP: 3000 条合成短文本（20% 违规）。违规样本中 55% 含显式关键词、45% 只含两个“软性线索”；
正常样本中 35% 含一个软性线索（制造混淆），其余为中性词。小模型为字符 1–3 gram 哈希 + 逻辑回归；
大模型用可解释规则模拟器（显式关键词→0.9；两个软线索→0.55；单个软线索→0.2；否则 0.05）。
路由为三级：小模型高分拦截、低分通过、中间带转大模型；大模型再按阈值拦截、转人审或通过。
所有阈值、单价与 recall 假设均为教学设定，不代表真实模型能力。
运行: python labs/lab05_cascade_router.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import LogisticRegression
from risklab.common import set_seed, write_report
from risklab.text import variants, normalize

KW = ["刷单", "返现", "代购", "加v", "私信", "导流", "兼职", "日结"]
SOFT = ["主页", "头像", "简介", "私下", "惊喜", "扣1", "老地方", "手慢无"]
NEU = ["今天", "分享", "生活", "记录", "推荐", "学习", "工作", "天气", "美食", "旅行",
       "电影", "音乐", "运动", "读书", "摄影", "朋友", "周末", "开心", "日常", "大家"]


def _make_data(n: int = 3000, seed: int = 42):
    """生成合成短文本；如需换用公开脱敏评论集，可替换本函数并保持返回 (X, y) 的接口不变。"""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n):
        if rng.random() < 0.20:
            y.append(1)
            if rng.random() < 0.55:
                txt = "".join(rng.choice(NEU, 2)) + str(rng.choice(KW)) + str(rng.choice(NEU)) + str(rng.choice(["", "加我", "速度"]))
            else:
                a, b = rng.choice(SOFT, 2, replace=False)
                txt = "".join(rng.choice(NEU, 2)) + str(a) + str(b) + str(rng.choice(["", "懂的都懂", "来"]))
        else:
            y.append(0)
            if rng.random() < 0.35:
                txt = "".join(rng.choice(NEU, 3)) + str(rng.choice(SOFT)) + str(rng.choice(NEU))
            else:
                txt = "".join(rng.choice(NEU, 5))
        X.append(txt)
    return X, np.array(y)


def augment_variants(texts: list[str], labels) -> tuple[list[str], np.ndarray]:
    """对每条文本生成原句 + 谐音/插空格/全角符号等简化变体（不含真正拆字），标签保持不变。"""
    out_x, out_y = [], []
    for t, lab in zip(texts, labels):
        for v in variants(t):
            out_x.append(v)
            out_y.append(int(lab))
    return out_x, np.array(out_y)


def train_baseline(X, y):
    vec = HashingVectorizer(n_features=512, analyzer="char", ngram_range=(1, 3),
                            alternate_sign=False, norm="l2")
    clf = LogisticRegression(max_iter=500, class_weight="balanced")
    clf.fit(vec.transform(X), y)
    return vec, clf


def simulate_llm_route(text: str) -> float:
    """可解释的大模型模拟器：显式关键词 0.9；两个软线索 0.55；单个软线索 0.2；否则 0.05。"""
    s = normalize(text)
    kw = sum(k in s for k in KW)
    soft = sum(k in s for k in SOFT)
    if kw >= 1:
        return 0.9
    if soft >= 2:
        return 0.55
    if soft == 1:
        return 0.2
    return 0.05


def cascade_decision(prob: float, llm_score: float, low: float = 0.15, high: float = 0.80,
                     llm_block: float = 0.70, llm_review: float = 0.30) -> str:
    """三级路由：小模型拦截/通过/转大模型；大模型拦截/转人审/通过。"""
    if prob >= high:
        return "block_small"
    if prob < low:
        return "allow"
    if llm_score >= llm_block:
        return "block_llm"
    if llm_score >= llm_review:
        return "review"
    return "allow_llm"


def _metrics(y_true, y_pred) -> tuple[float, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    pos = max(1, int((y_true == 1).sum()))
    neg = max(1, int((y_true == 0).sum()))
    return float(((y_pred == 1) & (y_true == 1)).sum() / pos), float(((y_pred == 1) & (y_true == 0)).sum() / neg)


def _variant_stress(texts: list[str]) -> list[str]:
    out = []
    for t in texts:
        vs = [v for v in variants(t) if v != t]
        out.append(vs[0] if vs else t)
    return out


def _evaluate(proba, y_true, low: float = 0.15, block_thr: float = 0.80) -> dict:
    pred = (proba >= block_thr).astype(int)
    rec, fpr = _metrics(y_true, pred)
    # 转派率 = 落在小模型不确定带 [low, block_thr) 的比例（不含低分直接通过的样本）
    return {"recall": rec, "fpr": fpr,
            "route_share": float(((proba >= low) & (proba < block_thr)).mean())}


def _cascade_table(texts, y_true, proba, N: int = 500_000, low: float = 0.15,
                   highs=(0.70, 0.75, 0.80, 0.85), human_recall: float = 0.95) -> list[dict]:
    """计算不同小模型高阈值下的级联账本。

    关键口径：`llm_share` / 大模型成本统计“所有真正调用了大模型的样本”，
    即 allow_llm（大模型放行）+ block_llm（大模型拦截）+ review（大模型转人审）；
    不能只数 block_llm + review，否则会漏掉大模型放行的调用成本。
    """
    rows = []
    n = len(texts)
    if n == 0:
        raise ValueError("texts must be non-empty")
    y_true = np.asarray(y_true).astype(int)
    pos = y_true == 1
    for high in highs:
        actions = np.array([cascade_decision(p, simulate_llm_route(t), low=low, high=high)
                            for p, t in zip(proba, texts)])
        # 三类动作都进入过大模型：allow_llm、block_llm、review
        llm_n = int(np.isin(actions, ["allow_llm", "block_llm", "review"]).sum())
        human_n = int((actions == "review").sum())
        caught = (actions == "block_small") | (actions == "block_llm")
        recall = float((caught & pos).sum() + human_recall * ((actions == "review") & pos).sum()) / max(1, int(pos.sum()))
        llm_share = llm_n / n
        human_share = human_n / n
        cost = N * 0.0002 + N * llm_share * 0.005 + N * human_share * 1.2
        rows.append({"high": high,
                     "small_recall": float(((actions == "block_small") & pos).sum()) / max(1, int(pos.sum())),
                     "cascade_recall": recall, "llm_share": llm_share, "human_share": human_share,
                     "llm_count": llm_n, "human_count": human_n,
                     "cascade_fpr": float((np.isin(actions, ["block_small", "block_llm"]) & ~pos).sum()) / max(1, int((~pos).sum())),
                     "cost": cost})
    return rows


def run_evaluation() -> dict:
    """训练并评估原始/变体增强小模型与三级级联，返回可供报告与 lab18 复用的全部结果。

    说明：本函数只做一次训练/留出评估，lab05 报告与 lab18 内容审核模块均调用它，
    避免下游复制训练、切分与阈值逻辑导致口径漂移。
    """
    set_seed(42)
    X, y = _make_data()
    idx = np.arange(len(X))
    np.random.default_rng(42).shuffle(idx)
    tr, te = idx[:2400], idx[2400:]
    texts_tr, y_tr = [X[i] for i in tr], y[tr]
    texts_te, y_te = [X[i] for i in te], y[te]
    stress = _variant_stress(texts_te)

    raw_vec, raw_clf = train_baseline(texts_tr, y_tr)
    aug_x, aug_y = augment_variants(texts_tr, y_tr)
    aug_vec, aug_clf = train_baseline(aug_x, aug_y)
    p_raw = raw_clf.predict_proba(raw_vec.transform(texts_te))[:, 1]
    p_raw_v = raw_clf.predict_proba(raw_vec.transform(stress))[:, 1]
    p_aug = aug_clf.predict_proba(aug_vec.transform(texts_te))[:, 1]
    p_aug_v = aug_clf.predict_proba(aug_vec.transform(stress))[:, 1]

    raw, raw_v = _evaluate(p_raw, y_te), _evaluate(p_raw_v, y_te)
    aug, aug_v = _evaluate(p_aug, y_te), _evaluate(p_aug_v, y_te)
    rows = _cascade_table(texts_te, y_te, p_aug)
    best = next(r for r in rows if abs(r["high"] - 0.80) < 1e-12)  # 默认小模型高阈值 0.80
    return {"raw": raw, "raw_v": raw_v, "aug": aug, "aug_v": aug_v,
            "rows": rows, "best": best, "n_train": len(tr), "n_aug": len(aug_x),
            "n_test": len(te), "pos_test": int(y_te.sum())}


def main():
    ev = run_evaluation()
    raw, raw_v, aug, aug_v = ev["raw"], ev["raw_v"], ev["aug"], ev["aug_v"]
    rows, best = ev["rows"], ev["best"]
    n_train, n_aug, n_test, pos_test = ev["n_train"], ev["n_aug"], ev["n_test"], ev["pos_test"]
    llm_count, human_count = best["llm_count"], best["human_count"]

    body = f"""- 数据：训练 {n_train} 条（增强后 {n_aug} 条），留出测试 {n_test} 条（正例 {pos_test} 条）；特征为字符 1–3 gram 哈希，模型为逻辑回归
- 小模型阈值 0.80（只看拦截/未拦截，未含大模型）：
  - 原始训练：留出召回 {raw['recall']:.3f}、误伤率 {raw['fpr']:.3f}、转派率 {raw['route_share']:.1%}；变体压力集召回 {raw_v['recall']:.3f}、误伤率 {raw_v['fpr']:.3f}
  - 变体增强：留出召回 {aug['recall']:.3f}、误伤率 {aug['fpr']:.3f}、转派率 {aug['route_share']:.1%}；变体压力集召回 {aug_v['recall']:.3f}、误伤率 {aug_v['fpr']:.3f}
- 在变体增强模型上接三级路由（小模型低阈值 0.15、高阈值 0.80；大模型阈值 0.30/0.70；人审召回按 0.95 计）：
  - 小模型单独召回 {best['small_recall']:.3f}；级联整体召回 {best['cascade_recall']:.3f}、误伤率 {best['cascade_fpr']:.4f}
  - 大模型（含转人审）处理 {llm_count}/{n_test} 条 = {best['llm_share']:.1%}（其中转人审 {human_count}/{n_test} 条 = {best['human_share']:.2%}；其余为大模型直接放行/拦截）；该比例与“小模型转派率”一致
- 按 50 万条/日、用留出集比例外推成本：小模型 100 元 + 大模型 {500000*llm_count/n_test*0.005:,.0f} 元 + 人审 {500000*human_count/n_test*1.2:,.0f} 元 = {best['cost']:,.0f} 元/日

| 小模型高阈值 | 小模型单独召回 | 级联召回 | 转派率（调用大模型比例） | 转人审率 | 日成本(元) |
| --- | --- | --- | --- | --- | --- |
"""
    for r in rows:
        body += f"| {r['high']:.2f} | {r['small_recall']:.3f} | {r['cascade_recall']:.3f} | {r['llm_share']:.1%} | {r['human_share']:.2%} | {r['cost']:,.0f} |\n"
    body += """\n- 说明：本实验大模型与召回增益为规则模拟，只用于理解“低分通过—中间转大模型—不确定转人审”的级联结构，不可当作真实模型评估；人审召回 0.95 为假设值。转派率统计所有调用大模型的样本（大模型放行、拦截与转人审），不是仅统计被大模型拦截的比例。
"""
    write_report("lab05", "实验5 分类器、变体增强与三级级联路由", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()
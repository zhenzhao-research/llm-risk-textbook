"""lab02 指标、阈值与置信区间

DGP: 生成两类高斯分数（正例 8%，logit 均值 2.2/−2.2，标准差 0.8）再经 sigmoid，固定种子 42。
要点：式(2-7)的代价最优阈值只对“校准概率”成立。本实验同时报告：
① 原始分数直接套 t*=0.1 的实测代价；② 代价曲线扫出的经验最优阈值；
③ 用等渗回归（isotonic）在独立校准集上校准后，再套 t* 与扫描经验最优的对比。
运行: python labs/lab02_metrics_threshold.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.isotonic import IsotonicRegression
from risklab.common import bootstrap_ci, set_seed, write_report
from risklab.metrics import (compute_metrics, sweep_thresholds, ece, brier,
                             threshold_cost_sensitive, roc_auc, ks_stat)


def calibration(y_true, y_score, n_bins=10):
    return {"ece": ece(y_true, y_score, n_bins), "brier": brier(y_true, y_score)}


def threshold_analysis(y_true, y_score, cost_fp: float = 10.0, cost_fn: float = 90.0) -> dict:
    """按“期望成本 = cost_fp*FP + cost_fn*FN”比较理论阈值与经验最优阈值。"""
    t_star = threshold_cost_sensitive(cost_fp=cost_fp, cost_fn=cost_fn)
    m_star = compute_metrics(y_true, y_score, t_star)
    cost_star = m_star["fp"] * cost_fp + m_star["fn"] * cost_fn
    rows = sweep_thresholds(y_true, y_score)
    for r in rows:
        r["cost"] = r["fp"] * cost_fp + r["fn"] * cost_fn
    best = min(rows, key=lambda r: r["cost"])
    return {"t_star": t_star, "m_star": m_star, "cost_star": cost_star,
            "best": best, "rows": rows}


def main():
    rng = set_seed(42)
    n = 10_000
    y = (rng.random(n) < 0.08).astype(int)
    score = np.where(y == 1, rng.normal(2.2, 0.8, n), rng.normal(-2.2, 0.8, n))
    score = 1 / (1 + np.exp(-score))  # 转成概率，便于校准指标

    cost_fp, cost_fn = 10, 90
    m = compute_metrics(y, score, 0.5)
    raw = threshold_analysis(y, score, cost_fp, cost_fn)
    raw_star = raw["m_star"]
    best = raw["best"]
    cal_raw = calibration(y, score)

    # 等渗校准：一半样本拟合校准器，另一半做留出评估
    split_rng = np.random.default_rng(7)
    idx = split_rng.permutation(n)
    cal_idx, test_idx = idx[: n // 2], idx[n // 2:]
    iso = IsotonicRegression(out_of_bounds="clip").fit(score[cal_idx], y[cal_idx])
    p_cal = iso.predict(score[test_idx])
    cal_test = threshold_analysis(y[test_idx], p_cal, cost_fp, cost_fn)
    cal_after = calibration(y[test_idx], p_cal)
    cal_before = calibration(y[test_idx], score[test_idx])

    point, lo, hi = bootstrap_ci([1 if s >= 0.5 else 0 for yt, s in zip(y, score) if yt == 1])
    body = f"""- 样本量 n={n}，正例率 {y.mean():.3f}；代价参数 C_FP={cost_fp} 元、C_FN={cost_fn} 元
- 阈值 0.5：召回 {m['recall']:.3f}，误伤率 {m['fpr']:.4f}，精确率 {m['precision']:.3f}，F1 {m['f1']:.3f}；AUC {roc_auc(y, score):.5f}，KS {ks_stat(y, score):.3f}
- 原始分数（未校准）：ECE {cal_raw['ece']:.4f}，Brier {cal_raw['brier']:.4f}
- 原始分数直接套理论阈值 t*={raw['t_star']:.3f}：TP {raw_star['tp']}、FP {raw_star['fp']}、FN {raw_star['fn']}，召回 {raw_star['recall']:.3f}、误伤率 {raw_star['fpr']:.4f}、期望成本 {raw['cost_star']:,.0f} 元
- 原始分数按代价曲线扫描：经验最优阈值 {best['threshold']:.2f}，TP {best['tp']}、FP {best['fp']}、FN {best['fn']}，召回 {best['recall']:.3f}、误伤率 {best['fpr']:.4f}、期望成本 {best['cost']:,.0f} 元
- 结论一：分数未校准时，t*=0.100 的期望成本是经验最优的 {raw['cost_star']/max(best['cost'],1e-9):.0f} 倍；式(2-7)不能直接套在未校准分数上
- 等渗校准（5000 条拟合 / 5000 条留出评估）：留出集 ECE {cal_before['ece']:.4f} → {cal_after['ece']:.4f}，Brier {cal_before['brier']:.4f} → {cal_after['brier']:.4f}
- 校准后套 t*=0.100：召回 {cal_test['m_star']['recall']:.3f}、误伤率 {cal_test['m_star']['fpr']:.4f}、期望成本 {cal_test['cost_star']:,.0f} 元；校准后经验最优阈值 {cal_test['best']['threshold']:.2f}、成本 {cal_test['best']['cost']:,.0f} 元（理论阈值与经验最优已基本一致）
- 召回（原始分数、阈值 0.5）bootstrap 95% CI：[{lo:.3f}, {hi:.3f}]（点估计 {point:.3f}）
- 口径说明：成本为留出/全量样本上的“总成本”（FP·C_FP + FN·C_FN），不是比率；经验最优在 0.05—0.95 网格上按成本最小选出
"""
    write_report("lab02", "实验2 指标、代价敏感阈值与置信区间", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()
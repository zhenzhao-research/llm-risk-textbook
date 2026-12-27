"""lab01 风险损失与 ROI 计算器

DGP: 给定 N、p、R、F、L、C、S 直接计算三条成本线，并解析计算当前策略相对不设防的盈亏平衡损失（教学模拟）。
运行: python labs/lab01_risk_roi.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import expected_loss, set_seed, write_report

BASE = dict(N=5_000_000, p=0.002, loss=300.0, cost_fp=15.0, cost_review=0.01)


def simulate_policy(N, p, recall, fpr, loss, cost_fp, cost_review):
    return expected_loss(N, p, recall, fpr, loss, cost_fp, cost_review)


def compare_policies(policies: list[dict], base: dict) -> list[dict]:
    rows = []
    for pol in policies:
        r = simulate_policy(base["N"], base["p"], pol["recall"], pol["fpr"],
                            base["loss"], base["cost_fp"], base["cost_review"])
        rows.append({"name": pol["name"], "recall": pol["recall"], "fpr": pol["fpr"],
                     "total": r["total"], "miss": r["miss"], "false_pos": r["false_pos"],
                     "review": r["review"]})
    return rows


def sensitivity_analysis(policies: list[dict], base: dict,
                         losses=(30, 300, 3000)) -> list[dict]:
    """对每个候选 L 重新比较全部策略，返回每个 L 下重新选出的最优策略。"""
    out = []
    for L in losses:
        rows = compare_policies(policies, {**base, "loss": L})
        best = min(rows, key=lambda x: x["total"])
        out.append({"loss": L, "best": best})
    return out


def main():
    set_seed(42)
    policies = [
        {"name": "A 低召回低误伤", "recall": 0.80, "fpr": 0.0001},
        {"name": "B 均衡", "recall": 0.90, "fpr": 0.0003},
        {"name": "C 高召回高误伤", "recall": 0.98, "fpr": 0.0020},
    ]
    rows = compare_policies(policies, BASE)
    best = min(rows, key=lambda x: x["total"])
    sens = sensitivity_analysis(policies, BASE)
    lines = ["| 策略 | 召回 | 误伤率 | 漏放损失(元) | 误伤成本(元) | 审核成本(元) | 日总损失(元) |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {r['name']} | {r['recall']:.2f} | {r['fpr']:.4f} | {r['miss']:,.0f} | {r['false_pos']:,.0f} | {r['review']:,.0f} | {r['total']:,.0f} |")
    body = "\n".join(lines) + f"\n\n默认参数下最优策略：**{best['name']}**，日总损失 {best['total']:,.0f} 元。\n\n"
    base_breakeven = simulate_policy(BASE["N"], BASE["p"], best["recall"], best["fpr"],
                                     BASE["loss"], BASE["cost_fp"], BASE["cost_review"])["breakeven_L"]
    body += "单条漏放损失 L 在 30 / 300 / 3000 元时重新比较三条策略：\n" + "\n".join(
        f"- L={s['loss']} 元：最优为 **{s['best']['name']}**（召回 {s['best']['recall']:.2f}、误伤率 {s['best']['fpr']:.4f}），日总损失 {s['best']['total']:,.0f} 元"
        for s in sens)
    body += f"\n\n默认最优策略 **{best['name']}** 相对完全不设防的临界 L≈{base_breakeven:,.2f} 元：L 低于该值时，该策略的节省覆盖不了审核与误伤成本。\n"
    write_report("lab01", "实验1 风险损失与 ROI 计算器", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

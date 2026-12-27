"""公共工具：随机种子、期望损失、置信区间、报告输出。"""
from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"


def set_seed(seed: int = 42) -> np.random.Generator:
    """固定所有随机源（含 privacy 模块级默认随机流），返回 numpy Generator。"""
    random.seed(seed)
    np.random.seed(seed)
    from risklab.privacy import reset_default_rng
    reset_default_rng(seed)
    return np.random.default_rng(seed)


def expected_loss(N: float, p: float, recall: float, fpr: float,
                  loss: float, cost_fp: float, cost_review: float) -> dict:
    """第1章式(1-1)：E[L] = N*p*(1-R)*L + N*(1-p)*F*C + N*S。

    breakeven_L 是“当前策略 vs 完全不设防”的临界单条漏放损失：
    令 N*p*L = N*p*(1-R)*L + N*(1-p)*F*C + N*S，解得
    L* = ((1-p)*F*C + S) / (p*R)。
    """
    miss = N * p * (1.0 - recall) * loss
    false_pos = N * (1.0 - p) * fpr * cost_fp
    review = N * cost_review
    total = miss + false_pos + review
    if p > 0 and recall > 0:
        breakeven_L = ((1.0 - p) * fpr * cost_fp + cost_review) / (p * recall)
    else:
        breakeven_L = float("inf")
    return {"miss": miss, "false_pos": false_pos, "review": review,
            "total": total, "breakeven_L": breakeven_L}


def bootstrap_ci(values, stat=np.mean, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float, float]:
    """bootstrap 置信区间，返回 (point, lo, hi)。"""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.choice(arr, size=len(arr), replace=True))
                      for _ in range(n_boot)])
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return float(stat(arr)), float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """二项比例的 Wilson 置信区间。"""
    if n == 0:
        return 0.0, 1.0
    phat = k / n
    denom = 1 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def write_report(name: str, title: str, sections: list[tuple[str, str]],
                 tables: dict | None = None) -> Path:
    """写 markdown 报告到 outputs/<name>_report.md，返回路径。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{name}_report.md"
    lines = [f"# {title}", "", "> 本报告为教学模拟数据（DGP 见文件头注释与附录 A.8），不代表真实业务。", ""]
    for head, body in sections:
        lines += [f"## {head}", "", str(body).strip(), ""]
    if tables:
        for tname, df in tables.items():
            lines += [f"## {tname}", "", df.to_markdown(index=False), ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def as_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2, default=float)


def little_law(qps: float, avg_latency_s: float) -> float:
    """Little's Law: L = λW。"""
    return qps * avg_latency_s


def ensure_outputs() -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR

"""隐私工具：PII 识别/掩码、k-匿名、l-多样性、拉普拉斯机制、隐私预算。"""
from __future__ import annotations

import re

import numpy as np

PHONE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
IDCARD = re.compile(r"(?<!\d)\d{6}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")


def detect_pii(text: str) -> dict:
    """规则识别手机号、身份证、邮箱，返回各类型命中列表。"""
    return {"phone": PHONE.findall(text),
            "idcard": [m.group(0) for m in IDCARD.finditer(text)],
            "email": EMAIL.findall(text)}


def mask_pii(text: str) -> str:
    """掩码：保留首尾少量字符。"""
    text = PHONE.sub(lambda m: m.group(0)[:3] + "****" + m.group(0)[-4:], text)
    text = IDCARD.sub(lambda m: m.group(0)[:4] + "**********" + m.group(0)[-4:], text)
    text = EMAIL.sub(lambda m: m.group(0)[0] + "***@" + m.group(0).split("@")[-1], text)
    return text


def check_k_anonymity(df, quasi_ids: list[str], k: int = 2) -> dict:
    """返回最小等价类大小与不满足 k 的行数。"""
    counts = df.groupby(quasi_ids).size()
    k_min = int(counts.min()) if len(counts) else 0
    bad = int(counts[counts < k].sum())
    return {"k_min": k_min, "violating_rows": bad, "groups": int(len(counts))}


def l_diversity(df, quasi_ids: list[str], sensitive: str) -> dict:
    """返回每组不同敏感值个数的最小值（distinct l-diversity）。"""
    g = df.groupby(quasi_ids)[sensitive].nunique()
    return {"l_min": int(g.min()) if len(g) else 0}


_DEFAULT_RNG = np.random.default_rng()


def reset_default_rng(seed: int | None = None) -> np.random.Generator:
    """重置模块级默认随机流并返回它；``seed=None`` 时使用系统熵。

    ``set_seed(seed)`` 会调用本函数，使 ``laplace_mechanism(..., rng=None)``
    也受全局种子控制；需要独立、可逐次复现的随机流时，仍建议显式创建并复用 rng。
    """
    global _DEFAULT_RNG
    _DEFAULT_RNG = np.random.default_rng(seed)
    return _DEFAULT_RNG


def laplace_mechanism(value: float, sensitivity: float, epsilon: float, rng=None) -> float:
    """返回 value + Laplace(0, sensitivity/epsilon)。

    rng 为 None 时使用模块级默认随机流，每次调用都会产生新的随机噪声；
    需要逐次可复现时，先调用 ``set_seed(seed)``，或显式传入
    ``np.random.default_rng(seed)`` 并复用同一个 rng 对象。
    """
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if rng is None:
        rng = _DEFAULT_RNG
    return float(value + rng.laplace(0.0, sensitivity / epsilon))


class PrivacyBudget:
    """串行组合：每次查询消耗 epsilon，累计不超过 total_eps。"""

    def __init__(self, total_eps: float = 1.0):
        self.total_eps = float(total_eps)
        self.spent = 0.0
        self.history: list[float] = []

    def spend(self, eps: float) -> float:
        if eps <= 0:
            raise ValueError("eps must be > 0")
        if self.spent + eps > self.total_eps + 1e-12:
            raise ValueError(f"privacy budget exceeded: {self.spent + eps:.3f} > {self.total_eps:.3f}")
        self.spent += eps
        self.history.append(eps)
        return self.remaining

    @property
    def remaining(self) -> float:
        return float(self.total_eps - self.spent)

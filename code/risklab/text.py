"""文本工具：归一化、变体增强、哈希嵌入、轻量级大模型模拟器。"""
from __future__ import annotations

import hashlib
import re
import unicodedata

import numpy as np

_HOMOPHONE = {"微": "v", "信": "x", "代": "d", "购": "g", "刷": "s", "单": "d",
              "钱": "q", "赚": "z", "加": "j", "扣": "k", "群": "q"}
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u200b\u200c\u200d\ufeff"), None)


def normalize(s: str) -> str:
    """NFKC + 去零宽字符 + 小写 + 合并空白。"""
    s = unicodedata.normalize("NFKC", s).translate(_ZERO_WIDTH).lower()
    return re.sub(r"\s+", " ", s).strip()


def variants(s: str) -> list[str]:
    """生成谐音、繁简/同音替换、插空格、全角符号四类变体（教学用简化规则；不实现真正的拆字）。"""
    out = {s}
    out.add(s.replace("微", "徵").replace("信", "讯"))
    out.add("".join(ch + (" " if i % 2 else "") for i, ch in enumerate(s)).strip())
    out.add(s.replace("加", "＋").replace("微", "威"))
    out.add(s.replace("代购", "带购").replace("刷单", "唰单"))
    return sorted(out)


def char_ngrams(s: str, n: int = 2) -> set[str]:
    s = normalize(s)
    return {s[i:i + n] for i in range(max(0, len(s) - n + 1))}


def hash_embed(s: str, dim: int = 32) -> np.ndarray:
    """基于字符 n-gram 的稳定哈希嵌入（教学用，非语义模型）。"""
    vec = np.zeros(dim, dtype=float)
    for g in char_ngrams(s, 2) or {s}:
        h = int(hashlib.md5(g.encode("utf-8")).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def similarity(a: str, b: str) -> float:
    va, vb = hash_embed(a), hash_embed(b)
    return float(np.dot(va, vb))


def rule_score(s: str) -> float:
    """启发式“违规倾向”分数，仅用于教学模拟。"""
    s = normalize(s)
    kw = ["刷单", "返现", "代购", "加v", "私信", "导流", "vx", "兼职", "日结"]
    hit = sum(k in s for k in kw)
    return min(1.0, 0.25 * hit)


def simulate_llm(s: str, noise: float = 0.15, rng=None) -> float:
    """用规则分数+噪声模拟“大模型”打分（不作为真实能力评估）。"""
    rng = rng or np.random.default_rng(0)
    return float(np.clip(rule_score(s) + rng.normal(0, noise), 0, 1))

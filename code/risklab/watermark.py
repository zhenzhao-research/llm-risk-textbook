"""绿名单文本水印与检测（教学简化版，不对应任何商业水印方案）。"""
from __future__ import annotations

import hashlib
import math
import re

import numpy as np


def _tokens(text: str) -> list[str]:
    return re.findall(r"[\u4e00-\u9fff]|[A-Za-z]+", text)


def _in_green(token: str, prev: str, key: str, gamma: float) -> bool:
    h = int(hashlib.sha256(f"{key}|{prev}|{token}".encode("utf-8")).hexdigest(), 16)
    return (h % 10_000) / 10_000 < gamma


DEFAULT_VOCAB = list("的一是了我不人在他有这个上们来到时大地为子中你说生国年着就那和要她出也得里后自以会家可下而过天去能对小多然于心学么之都好看起发当没成只如事把还用第样道想作种开美总从无情己面最女但现前些所同日手又行意动方期它头经长儿回位分爱老因很给名法间斯知世什两次使身者被高已亲其进此话常与活正感")


def green_list(prev: str, key: str, gamma: float = 0.25,
               vocab: list[str] | None = None) -> list[str]:
    """返回上下文 prev 与前缀 key 下被划入绿名单的 token 列表（默认用内置常用字表）。"""
    vocab = DEFAULT_VOCAB if vocab is None else vocab
    return [tok for tok in vocab if _in_green(tok, prev, key, gamma)]


def embed_watermark(text: str, key: str = "secret", gamma: float = 0.25,
                    rng=None, vocab: list[str] | None = None, bias: float = 0.35) -> dict:
    """按绿名单偏好采样：若当前 token 不在绿名单，以概率 bias 换成候选绿词。

    为保持可复现，使用确定性替换表（vocab 轮换），不调用真实语言模型。
    """
    rng = rng or np.random.default_rng(42)
    vocab = vocab or DEFAULT_VOCAB
    toks = _tokens(text)
    out = []
    prev = "<s>"
    for i, tok in enumerate(toks):
        chosen = tok
        if (not _in_green(tok, prev, key, gamma)) and rng.random() < bias:
            # 在候选词中找绿词（最多尝试 8 个）
            for _ in range(8):
                cand = vocab[int(rng.integers(0, len(vocab)))]
                if _in_green(cand, prev, key, gamma):
                    chosen = cand
                    break
        out.append(chosen)
        prev = chosen
    wm_text = "".join(out)
    return {"text": wm_text, "tokens": len(out)}


def detect_watermark(text: str, key: str = "secret", gamma: float = 0.25) -> dict:
    toks = _tokens(text)
    green = 0
    prev = "<s>"
    for tok in toks:
        if _in_green(tok, prev, key, gamma):
            green += 1
        prev = tok
    n = len(toks)
    z = (green - n * gamma) / math.sqrt(n * gamma * (1 - gamma)) if n > 0 else 0.0
    return {"green": green, "n": n, "z": float(z)}


def watermark_z(text: str, key: str = "secret", gamma: float = 0.25) -> float:
    return detect_watermark(text, key, gamma)["z"]


def calibrate_threshold(z_null, fpr: float = 0.01) -> float:
    """用无 watermark 文本的 z 分布校准阈值，控制 FPR。"""
    return float(np.quantile(np.asarray(z_null, dtype=float), 1 - fpr))


def rewrite_attack(text: str, rng=None, change_rate: float = 0.3) -> str:
    """模拟改写攻击：随机替换/删除部分 token（不保语义，仅测水印衰减）。"""
    rng = rng or np.random.default_rng(0)
    toks = _tokens(text)
    out = []
    for tok in toks:
        u = rng.random()
        if u < change_rate / 2:
            out.append("的")  # 删除式替换
        elif u < change_rate:
            continue
        else:
            out.append(tok)
    return "".join(out)

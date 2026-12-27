"""lab03 注意力、采样与成本

DGP: 随机 query/key 向量模拟注意力权重；固定 logits [2.0, 1.0, 0.1] 模拟温度采样（sample_token 同时支持 Top-p；教学模拟）。
运行: python labs/lab03_attention_sampling.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import set_seed, write_report


def attention_scores(q: np.ndarray, k: np.ndarray) -> np.ndarray:
    """q: (d,), k: (n,d) -> 权重 (n,)。"""
    d = q.shape[0]
    logits = k @ q / np.sqrt(d)
    logits = logits - logits.max()
    e = np.exp(logits)
    return e / e.sum()


def sample_token(logits, temperature=1.0, top_p=1.0, rng=None) -> int:
    rng = rng or np.random.default_rng(0)
    z = np.asarray(logits, dtype=float) / max(temperature, 1e-8)
    z = z - z.max()
    p = np.exp(z); p /= p.sum()
    if top_p < 1.0:
        order = np.argsort(-p)
        cum = np.cumsum(p[order])
        k = int(np.searchsorted(cum, top_p) + 1)
        keep = order[:k]
        mask = np.zeros_like(p, dtype=bool); mask[keep] = True
        p = np.where(mask, p, 0.0); p /= p.sum()
    return int(rng.choice(len(p), p=p))


def estimate_cost(in_tokens: int, out_tokens: int, in_price=0.003, out_price=0.012) -> float:
    """单价单位：元/千 token。"""
    return in_tokens / 1000 * in_price + out_tokens / 1000 * out_price


def main():
    rng = set_seed(42)
    q = rng.normal(size=8); k = rng.normal(size=(6, 8))
    attn = attention_scores(q, k)
    logits = np.array([2.0, 1.0, 0.1])
    out = {}
    for T in (0.5, 1.0, 2.0):
        z = logits / T; e = np.exp(z - z.max()); p = e / e.sum()
        out[T] = p
        draws = [sample_token(logits, T, 1.0, rng) for _ in range(1000)]
        out[f"freq{T}"] = [draws.count(i) / 1000 for i in range(3)]
    c1 = estimate_cost(800, 100)
    body = f"""- 注意力权重（6 个 token）：{np.round(attn, 3).tolist()}
- logits [2.0, 1.0, 0.1] 的 softmax 概率：
  - T=0.5：{np.round(out[0.5], 3).tolist()}，采样频率 {np.round(out['freq0.5'], 2).tolist()}
  - T=1.0：{np.round(out[1.0], 3).tolist()}，采样频率 {np.round(out['freq1.0'], 2).tolist()}
  - T=2.0：{np.round(out[2.0], 3).tolist()}，采样频率 {np.round(out['freq2.0'], 2).tolist()}
- 单次审核（输入 800 token，输出 100 token）成本 {c1:.4f} 元；日 200 万次 = {c1*2_000_000:,.0f} 元，月约 {c1*2_000_000*30:,.0f} 元
"""
    write_report("lab03", "实验3 注意力、采样与成本", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

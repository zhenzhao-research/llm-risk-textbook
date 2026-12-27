"""lab13 PII 脱敏、k-匿名、差分隐私

DGP: 120 条含手机号/身份证/邮箱的合成文本；一张 80 行的准标识符表（年龄组×城市×疾病），若干组规模<4。
运行: python labs/lab13_privacy_tools.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from risklab.common import set_seed, write_report
from risklab.privacy import (detect_pii, mask_pii, check_k_anonymity, l_diversity,
                             laplace_mechanism, PrivacyBudget)


def make_texts(n=120, seed=42):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        phone = "1" + str(rng.integers(3, 10)) + "".join(str(x) for x in rng.integers(0, 10, 9))
        idc = str(rng.integers(110000, 650000)) + str(rng.integers(1960, 2005)) + "0101" + "".join(str(x) for x in rng.integers(0, 10, 4))
        out.append(f"用户{i} 手机 {phone}，身份证 {idc}，邮箱 user{i}@example.com")
    return out


def make_table(seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(80):
        rows.append({"age": str(rng.choice(["20-29", "30-39", "40-49"])),
                     "city": rng.choice(["A", "B", "C"]),
                     "disease": rng.choice(["健康", "糖尿病", "高血压"], p=[0.6, 0.2, 0.2])})
    # 人为制造一个 3 人小等价类
    rows[:3] = [{"age": "50-59", "city": "C", "disease": "糖尿病"}] * 3
    return pd.DataFrame(rows)


def main():
    set_seed(42)
    texts = make_texts()
    all_det = [detect_pii(t) for t in texts]
    n_phone = sum(len(d["phone"]) for d in all_det)
    n_id = sum(len(d["idcard"]) for d in all_det)
    n_email = sum(len(d["email"]) for d in all_det)
    masked = [mask_pii(t) for t in texts]
    leak = sum(1 for m in masked if detect_pii(m)["phone"] or detect_pii(m)["idcard"] or detect_pii(m)["email"])
    df = make_table()
    k = check_k_anonymity(df, ["age", "city"], k=4)
    l = l_diversity(df, ["age", "city"], "disease")
    rng = np.random.default_rng(42)
    vals = [round(laplace_mechanism(100.0, 1.0, 0.1, rng), 2) for _ in range(5)]
    budget = PrivacyBudget(total_eps=0.5)
    used = []
    for _ in range(5):
        used.append(budget.spend(0.1))
    try:
        budget.spend(0.1)
        exceeded = "未触发"
    except ValueError as e:
        exceeded = str(e)
    body = f"""- 120 条合成文本：识别手机号 {n_phone}、身份证 {n_id}、邮箱 {n_email}；掩码后仍可识别 {leak} 条
- 示例脱敏：{masked[0]}
- k-匿名（age×city，k=4）：最小等价类 {k['k_min']}，不达标行数 {k['violating_rows']}，组数 {k['groups']}；l-多样性最小 {l['l_min']}
- 拉普拉斯机制（真实值 100，敏感度 1，ε=0.1，5 次）：{vals}
- 隐私预算 ε_total=0.5，每次 0.1：5 次后剩余 {used[-1]:.2f}；第 6 次：{exceeded}
- 结论：串行组合下 ε 相加，预算必须做账本；k-匿名只防身份重识别，不防同质性推断，需 l-多样性/DP 补充。
"""
    write_report("lab13", "实验13 PII 脱敏、k-匿名与差分隐私预算", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

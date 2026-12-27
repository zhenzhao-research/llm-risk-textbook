import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from risklab.common import set_seed, expected_loss, bootstrap_ci
from risklab.metrics import compute_metrics, threshold_cost_sensitive
from risklab.privacy import PrivacyBudget, laplace_mechanism

set_seed(42)
# 1) 期望损失
el = expected_loss(N=5_000_000, p=0.002, recall=0.90,
                   fpr=0.0003, loss=300, cost_fp=15, cost_review=0.01)
print(el["total"])
# 2) 指标与代价敏感阈值
m = compute_metrics(y_true=[1, 0, 1, 1, 0], y_score=[0.9, 0.1, 0.4, 0.8, 0.2], threshold=0.5)
print(m["recall"], m["fpr"], m["precision"])
print(threshold_cost_sensitive(cost_fp=10, cost_fn=90))  # 0.1
# 3) 隐私预算：固定 seed 只为可复现；复用同一个 rng 对象，连续调用每次都会产生新噪声
import numpy as np
budget = PrivacyBudget(total_eps=0.5)
rng = np.random.default_rng(42)
for _ in range(5):
    print(laplace_mechanism(100.0, sensitivity=1.0, epsilon=0.1, rng=rng), budget.spend(0.1))

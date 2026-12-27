"""lab16 迷你决策引擎、灰度与回滚

DGP: 10,000 条模拟请求（设备风险、分数、当日尝试次数），规则优先级（数值越小越高）：拒绝 R1=10 > 白名单 R2=20 > 转人工 R3=30 > 高分转人工 R4=40；
10% 灰度新版本；模拟新版本故障后回滚。输出 outputs/lab16_audit.jsonl 审计日志。
运行: python labs/lab16_decision_engine.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import set_seed, write_report, OUTPUT_DIR
from risklab.engine import Rule, DecisionEngine, gray_route, rollback, audit_log


def main():
    set_seed(42)
    rng = np.random.default_rng(42)
    eng = DecisionEngine()
    eng.add(Rule("R1", "device_risk and score >= 0.5", "block", 10, "高风险设备拒绝"))
    eng.add(Rule("R2", "whitelist", "allow", 20, "白名单放行（需严格准入）"))
    eng.add(Rule("R3", "attempts > 5", "review", 30, "单日尝试超过 5 次转人工"))
    eng.add(Rule("R4", "score >= 0.8", "review", 40, "高分转人工"))
    n = 10_000
    reqs = [{"score": float(rng.random()), "device_risk": bool(rng.random() < 0.1),
             "whitelist": bool(rng.random() < 0.02), "attempts": int(rng.integers(0, 9))} for _ in range(n)]
    actions = {"allow": 0, "review": 0, "block": 0}
    for r in reqs:
        a, _, _ = eng.decide(r)
        actions[a] += 1
    # 冲突消解示例：同时命中 R1 与 R2 的请求，按优先级判 block
    conflict = {"score": 0.9, "device_risk": True, "whitelist": True, "attempts": 9}
    ca, crid, creason = eng.decide(conflict)
    # 灰度：10% 新版本，按 key 稳定分桶
    version = "v1"
    hist = ["v1"]
    gray_keys = [f"u{i}" for i in range(n)]
    gray_ratio = 0.1
    in_gray = sum(gray_route(k, gray_ratio) for k in gray_keys)
    in_gray_1pct = sum(gray_route(k, 0.01) for k in gray_keys)
    hist.append("v2-gap")  # 模拟新版本故障后回滚
    new_version = rollback(hist)
    audit_path = OUTPUT_DIR / "lab16_audit.jsonl"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cnt = audit_log(audit_path, eng.audit[-200:])
    body = f"""- 请求 {n} 条，决策分布：{actions}
- 冲突消解（数值越小优先级越高）：同时命中 R1（block, 优先级 10）与 R2（allow, 20）→ {ca}（规则 {crid}，{creason}）
- 灰度 1%：稳定分桶命中 {in_gray_1pct} 个 key（约 {in_gray_1pct/n:.1%}）；灰度 10%：命中 {in_gray} 个 key（约 {in_gray/n:.1%}）；版本历史 {hist} → 回滚至 {new_version}
- 审计日志写入 {audit_path.name}（{cnt} 条）
- 结论：优先级必须在规则登记时显式声明并写理由码；灰度按 key 稳定分桶，回滚要能在 1 分钟内完成。
"""
    write_report("lab16", "实验16 决策引擎、灰度与回滚", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

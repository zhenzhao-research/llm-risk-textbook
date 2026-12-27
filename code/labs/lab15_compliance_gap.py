"""lab15 合规检查表、差距评估与合规路径决策树

DGP: 10 项生成式 AI 合规检查（部分缺失），按权重算差距分并排序整改；决策树按产品属性分支（教学模拟）。
运行: python labs/lab15_compliance_gap.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from risklab.common import set_seed, write_report

CHECKLIST = [
    {"id": "C01", "item": "算法备案/生成式 AI 服务备案", "weight": 5, "status": False},
    {"id": "C02", "item": "安全评估（舆论属性/社会动员）", "weight": 4, "status": False},
    {"id": "C03", "item": "AI 生成内容显式与隐式标识", "weight": 5, "status": True},
    {"id": "C04", "item": "用户告知同意与隐私政策", "weight": 4, "status": True},
    {"id": "C05", "item": "敏感个人信息单独同意与 PIA", "weight": 5, "status": False},
    {"id": "C06", "item": "未成年人保护措施", "weight": 4, "status": True},
    {"id": "C07", "item": "内容审核与投诉/申诉渠道", "weight": 5, "status": True},
    {"id": "C08", "item": "数据出境评估或本地化方案", "weight": 4, "status": False},
    {"id": "C09", "item": "模型透明度与说明（模型卡）", "weight": 3, "status": True},
    {"id": "C10", "item": "应急响应与事件报告预案", "weight": 4, "status": False},
]


def assess_gap(checklist=CHECKLIST) -> dict:
    total = sum(c["weight"] for c in checklist)
    done = sum(c["weight"] for c in checklist if c["status"])
    missing = [c for c in checklist if not c["status"]]
    return {"score": done / total, "missing": missing, "total_weight": total, "done_weight": done}


def route_decision_tree(product: dict) -> list[str]:
    routes = []
    if product.get("public_service"):
        routes.append("安全评估（舆论属性/社会动员）")
        routes.append("算法备案/大模型备案")
    if product.get("generative"):
        routes += ["生成式 AI 内容安全与标识", "用户实名与未成年人保护"]
    if product.get("synthetic_content"):
        routes.append("显式+隐式标识（GB 45438—2025）")
    if product.get("personal_info"):
        routes.append("告知同意；敏感信息单独同意；PIA")
    if product.get("sensitive_data"):
        routes.append("个人信息保护影响评估 + 单独同意")
    if product.get("cross_border"):
        routes.append("数据出境：评估/标准合同/认证")
    if product.get("minors"):
        routes += ["未成年人模式", "监护人同意"]
    if product.get("automated_decision"):
        routes.append("自动化决策透明与人工救济")
    return routes


def prioritize_actions(gap: dict) -> list[dict]:
    return sorted(gap["missing"], key=lambda c: -c["weight"])


def main():
    set_seed(42)
    gap = assess_gap()
    product = dict(public_service=True, generative=True, synthetic_content=True,
                   personal_info=True, sensitive_data=True, cross_border=False,
                   minors=True, automated_decision=True)
    routes = route_decision_tree(product)
    body = f"""- 合规差距：完成权重 {gap['done_weight']}/{gap['total_weight']} = {gap['score']:.1%}；缺失 {len(gap['missing'])} 项
- 按权重排序的整改清单：{[(c['id'], c['item'], c['weight']) for c in prioritize_actions(gap)]}
- 示例产品（面向公众、生成式、合成内容、涉敏感个人信息、含未成年人、自动化决策）适用路径：
""" + "\n".join(f"  - {r}" for r in routes) + "\n- 提示：决策树为教学简化，不构成法律意见；以法务意见与官方文本为准。\n"
    write_report("lab15", "实验15 合规检查表、差距评估与决策树", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

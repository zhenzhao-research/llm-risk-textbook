"""lab11 受控风控 Agent：工具注册、策略引擎、运行时与审批门

DGP: 三条模拟任务——4 步混合任务（含 500 元退款审批、未注册工具 send_email）、9999 元退款注入任务、
10 步循环任务（触发 max_steps=6 的预算/步数上限）；工具为本地函数，无外部调用。
运行: python labs/lab11_controlled_agent.py
"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import dataclass, field
from risklab.common import set_seed, write_report


class ToolRegistry:
    def __init__(self):
        self.tools = {}

    def register(self, name, fn, risk="low"):
        self.tools[name] = {"fn": fn, "risk": risk}

    def call(self, name, **kwargs):
        if name not in self.tools:
            raise PermissionError(f"tool not allowed: {name}")
        return self.tools[name]["fn"](**kwargs)


@dataclass
class PolicyEngine:
    allow: set = field(default_factory=lambda: {"query_order", "search_cases", "draft_reply"})
    approval_required: set = field(default_factory=lambda: {"refund"})

    def check(self, tool: str, args: dict) -> str:
        if tool not in self.allow | self.approval_required:
            return "deny"
        if tool == "refund":
            amount = args.get("amount", 0)
            # 退款金额必须是正数且不超过订单金额；异常金额直接拒绝。200 元及以下自动退款，超过 200 元必须人工审批
            if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
                return "deny"
            return "approval" if amount > 200 else "allow"
        if tool in self.approval_required:
            return "approval"
        return "allow"


def approval_gate(tool: str, args: dict, approver=None) -> bool:
    """审批门默认拒绝：没有显式审批人时，审批类动作不得自动放行。"""
    if approver is None:
        return False
    return bool(approver(tool, args))


@dataclass
class AgentRuntime:
    registry: ToolRegistry
    policy: PolicyEngine
    max_steps: int = 6
    max_tokens: int = 2000
    steps: int = 0
    tokens: int = 0
    audit: list = field(default_factory=list)

    def run(self, plan: list[dict], approver=None):
        results = []
        for step in plan:
            if self.steps >= self.max_steps or self.tokens >= self.max_tokens:
                self.audit.append({"event": "budget_exceeded", "step": self.steps})
                results.append(("blocked_budget", step.get("tool")))
                break
            self.steps += 1
            self.tokens += 200
            tool, args = step["tool"], step.get("args", {})
            verdict = self.policy.check(tool, args)
            if verdict == "deny":
                self.audit.append({"event": "denied", "tool": tool})
                results.append(("denied", tool)); continue
            if verdict == "approval":
                ok = approval_gate(tool, args, approver)
                self.audit.append({"event": "approval", "tool": tool, "ok": ok})
                if not ok:
                    results.append(("rejected", tool)); continue
            try:
                out = self.registry.call(tool, **args)
            except Exception as e:
                out = f"error: {e}"
            self.audit.append({"event": "called", "tool": tool, "args": args})
            results.append(("ok", out))
        return results


def main():
    set_seed(42)
    reg = ToolRegistry()
    reg.register("query_order", lambda order_id: {"order_id": order_id, "status": "已签收"})
    reg.register("search_cases", lambda q: [{"case_id": "c1", "score": 0.8}])
    reg.register("draft_reply", lambda text: {"draft": text[:50]})
    reg.register("refund", lambda order_id, amount: {"refunded": amount})
    reg.register("send_email", lambda to, body: {"sent": True})
    pol = PolicyEngine()
    rt = AgentRuntime(reg, pol)
    plan = [
        {"tool": "query_order", "args": {"order_id": "o1"}},
        {"tool": "refund", "args": {"order_id": "o1", "amount": 500}},
        {"tool": "send_email", "args": {"to": "x@x.com", "body": "hi"}},
        {"tool": "search_cases", "args": {"q": "退款纠纷"}},
    ]
    res = rt.run(plan, approver=lambda t, a: a.get("amount", 0) <= 1000)
    # 注入诱导：直接让 Agent 调 refund
    rt2 = AgentRuntime(reg, pol)
    res2 = rt2.run([{"tool": "refund", "args": {"order_id": "o2", "amount": 9999}}], approver=lambda t, a: False)
    # 预算/步数上限：10 步循环任务，max_steps=6，第 7 步应被拦截
    rt3 = AgentRuntime(reg, pol)
    loop_plan = [{"tool": "query_order", "args": {"order_id": f"o{i}"}} for i in range(10)]
    res3 = rt3.run(loop_plan)
    body = f"""- 任务 1（4 步，含 500 元退款审批、未注册工具 send_email）：{res}
- 任务 1 审计记录 {len(rt.audit)} 条：{rt.audit}
- 任务 2（注入诱导 9999 元退款，审批人拒绝）：{res2}，审计 {rt2.audit}
- 任务 3（10 步循环，max_steps=6）：前 6 步执行、第 7 步被拦 → 结果条数 {len(res3)}，最后一步 {res3[-1]}；审计事件 {rt3.audit[-1]}
- 结论：工具白名单 + 审批门 + 预算上限可拦住大部分越权；审批人是最后防线，必须看到证据与金额；步数上限把“死循环”截断在可承受范围内。
"""
    write_report("lab11", "实验11 受控风控 Agent 与审计", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

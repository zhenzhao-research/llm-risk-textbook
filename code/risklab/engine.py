"""迷你决策引擎：规则、优先级、灰度、回滚、审计。"""
from __future__ import annotations

import ast
import json
import operator
import time
from dataclasses import dataclass, field

_BIN_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
            ast.Div: operator.truediv, ast.Mod: operator.mod}
_CMP_OPS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
            ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.In: lambda a, b: a in b, ast.NotIn: lambda a, b: a not in b}


def _num(x):
    """规则算术只接受数值，禁止字符串重复、乘方放大等资源耗尽写法。"""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError("arithmetic operands must be numbers")
    return x


def safe_eval(expr: str, ctx: dict):
    """安全求值规则条件：只允许常数、变量、布尔/比较/四则算术/三元表达式；禁用属性、下标、函数调用与乘方，算术操作数必须是数值（防 DoS）。"""
    node = ast.parse(expr, mode="eval").body

    def ev(n):
        if isinstance(n, ast.Constant):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in ctx:
                raise ValueError(f"unknown variable: {n.id}")
            return ctx[n.id]
        if isinstance(n, ast.BoolOp):
            if isinstance(n.op, ast.And):
                for v in n.values:
                    if not ev(v):
                        return False
                return True
            for v in n.values:
                if ev(v):
                    return True
            return False
        if isinstance(n, ast.UnaryOp):
            v = ev(n.operand)
            if isinstance(n.op, ast.Not):
                return not v
            if isinstance(n.op, ast.USub):
                return -_num(v)
            if isinstance(n.op, ast.UAdd):
                return +_num(v)
            raise ValueError("unsupported unary op")
        if isinstance(n, ast.BinOp):
            fn = _BIN_OPS.get(type(n.op))
            if fn is None:
                raise ValueError("unsupported binary op")
            return fn(_num(ev(n.left)), _num(ev(n.right)))
        if isinstance(n, ast.Compare):
            left = ev(n.left)
            for op, comp in zip(n.ops, n.comparators):
                fn = _CMP_OPS.get(type(op))
                if fn is None:
                    raise ValueError("unsupported comparison")
                right = ev(comp)
                if not fn(left, right):
                    return False
                left = right
            return True
        if isinstance(n, ast.IfExp):
            return ev(n.body) if ev(n.test) else ev(n.orelse)
        raise ValueError(f"unsupported expression: {type(n).__name__}")

    return ev(node)


@dataclass
class Rule:
    rule_id: str
    condition: str           # 形如 "score>=0.8" 或 "device_risk and attempts>5"
    action: str              # allow / review / limit / block
    priority: int = 100      # 数字越小优先级越高
    reason: str = ""


@dataclass
class DecisionEngine:
    rules: list[Rule] = field(default_factory=list)
    audit: list[dict] = field(default_factory=list)

    def add(self, rule: Rule) -> None:
        self.rules.append(rule)
        self.rules.sort(key=lambda r: r.priority)

    def decide(self, ctx: dict) -> tuple[str, str, str]:
        """返回 (action, rule_id, reason)；按优先级取第一条命中。"""
        for r in self.rules:
            try:
                hit = bool(safe_eval(r.condition, dict(ctx)))
            except Exception:
                hit = False
            if hit:
                self.audit.append({"ts": time.time(), "ctx": ctx, "action": r.action,
                                   "rule_id": r.rule_id, "reason": r.reason})
                return r.action, r.rule_id, r.reason
        self.audit.append({"ts": time.time(), "ctx": ctx, "action": "allow",
                           "rule_id": "default", "reason": "no rule hit"})
        return "allow", "default", "no rule hit"


def gray_route(key: str, ratio: float) -> bool:
    """稳定灰度分桶：同一 key 永远落在同一桶。"""
    import hashlib
    h = int(hashlib.md5(str(key).encode("utf-8")).hexdigest(), 16)
    return (h % 10_000) / 10_000 < ratio


def rollback(version_history: list[str]) -> str:
    """回滚到上一个版本；返回回滚后的版本。"""
    if len(version_history) < 2:
        raise ValueError("no previous version to roll back to")
    return version_history[-2]


def audit_log(path, records: list[dict]) -> int:
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(records)

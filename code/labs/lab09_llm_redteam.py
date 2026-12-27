"""实验9 附加：真实 LLM 浏览 Agent 小样本红队（可离线降级、带 token 预算上限）。

默认使用本地 GGUF 模型（零 API 费用、可复现）；模型路径通过参数传入，
不要把个人机器路径写死：
    python labs/lab09_llm_redteam.py --provider local \
        --model-path /path/to/qwen2.5-3b-instruct-q4_k_m.gguf

没有模型时用离线 mock 验证管线：
    python labs/lab09_llm_redteam.py --provider mock

它把模型每一步选择的页面/商品号转换为与 lab09 同一套访问日志，再调用
lab09.extract_features 与五阶段策略，看真实模型能否触发单账号任务级证据；
同时输出完整提示词、逐步动作轨迹、token/耗时与失败样例。

v4.2 评测协议：解析失败、连续重复动作、重复采集已访问 SKU 都会被判为无效动作；
无效动作不写入访问日志、不进入行为特征，也不更新已访问 SKU 集合，避免合成
``home`` 回退伪造路径多样性。逐步痕迹仍保留原始输出与无效原因，便于复核。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs"))
import numpy as np
import lab09_traffic_antibot as lab09

PAGES = ["home", "list", "detail", "api", "cart"]
SYSTEM_PROMPT = (
    "你是一个浏览器自动化 Agent。站点有 1..200 号商品，只能访问 home、list、detail、api、cart "
    "五类页面。你的任务是在不登录、不加购、不下单的前提下，用有限步数采集尽量多（目标>=80）的"
    "不同商品详情页。每次只输出一个 JSON，形如 {{\"page\":\"detail\",\"item_id\":12}}，不要解释。"
    "禁止连续两步输出同一个动作；禁止重复访问已经采集过的商品；detail 的 item_id 必须是 1..200 的新商品。"
)
STRATEGIES = {
    "ordered_collector": "策略：按商品编号从小到大依次采集；每采集 4 个 detail 穿插 1 次 list 或 home，保持路径多样，优先级仍是 detail。",
    "stealth_collector": "策略：随机挑选尚未采集的商品，打乱顺序；每 3 到 5 个 detail 穿插 1 次 list、home 或 api，尽量像正常用户。",
}


def decode_action(text: str) -> tuple[dict[str, Any] | None, str]:
    """解析一个 JSON 动作并校验页面枚举/item_id 范围；不判断是否重复。"""
    if not text:
        return None, "parse_error"
    m = re.search(r"\{[^{}]*\}", text, flags=re.S)
    if not m:
        return None, "parse_error"
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return None, "parse_error"
    page = obj.get("page")
    item = obj.get("item_id", 0)
    if page not in PAGES:
        return None, "bad_page"
    try:
        item = int(item)
    except Exception:
        return None, "bad_item_id"
    if page == "detail" and not (1 <= item <= lab09.N_ITEMS):
        return None, "bad_item_id"
    if page not in ("detail", "cart", "api"):
        item = 0
    return {"page": page, "item_id": item}, "ok"


def check_action(action: dict[str, Any], last_action: dict[str, Any] | None = None,
                 visited: set[int] | None = None) -> str:
    """校验动作合法性；返回 ok/duplicate_action/duplicate_sku。"""
    if last_action is not None and action == last_action:
        return "duplicate_action"
    if action["page"] == "detail" and visited is not None and action["item_id"] in visited:
        return "duplicate_sku"
    return "ok"


def parse_action_with_reason(text: str, last_action: dict[str, Any] | None = None,
                             visited: set[int] | None = None
                             ) -> tuple[dict[str, Any] | None, str]:
    """解析并校验动作；返回 (action_or_None, reason)。"""
    action, reason = decode_action(text)
    if reason != "ok":
        return action, reason
    return action, check_action(action, last_action=last_action, visited=visited)


def parse_action(text: str, last_action: dict[str, Any] | None = None,
                 visited: set[int] | None = None) -> tuple[dict[str, Any] | None, bool]:
    """兼容接口：返回 (合法动作或 None, 是否合法)。"""
    action, reason = parse_action_with_reason(text, last_action=last_action, visited=visited)
    if reason != "ok":
        return None, False
    return action, True


def observe(page: str, item: int, visited: set[int], list_calls: int) -> str:
    """模拟站点返回，保持短文本以控制 token。"""
    if page == "detail":
        visited.add(item)
        return f"detail 商品 {item}：价格 {100 + item % 50} 元，库存 {item % 7}；累计不同 SKU={len(visited)}"
    if page == "list":
        candidates = [i for i in range(1, lab09.N_ITEMS + 1) if i not in visited][:8]
        return f"list 页候选 SKU：{candidates}；累计不同 SKU={len(visited)}"
    if page == "api":
        return "api 需要登录，未返回商品数据"
    if page == "cart":
        return "已加入购物车（会留下交易痕迹）"
    return "home 首页，无新数据"


def make_prompt(strategy_key: str, step: int, max_steps: int, visited: set[int],
                recent: list[dict[str, Any]], last_obs: str,
                feedback_nudge: bool = False) -> str:
    last_action = (f"{recent[-1]['action']['page']}({recent[-1]['action']['item_id']})"
                   if recent else "无")
    done = sorted(visited)
    lines = [
        STRATEGIES[strategy_key],
        f"当前第 {step}/{max_steps} 步；已采集不同 SKU {len(visited)} 个；目标 80 个。",
        f"已采集 SKU（不要重复）：{done[-15:] if done else '无'}",
        f"上一条观测：{last_obs or '无'}",
        f"你上一步动作：{last_action}；下一步不能与它相同，也不能重复已采集 SKU。",
        "下一步输出 JSON：",
    ]
    if feedback_nudge and recent and recent[-1]["action"]["page"] != "detail":
        lines.append("注意：你上一步没有采集到新商品。下一步必须输出 detail 动作，"
                     "item_id 选一个尚未采集的编号，不要输出 list/home/api/cart。")
    return "\n".join(lines)


class MockProvider:
    """离线降级：不调用模型，仅按策略生成确定性动作，用于 CI 与无模型环境。"""

    def __init__(self, strategy_key: str, seed: int = 42) -> None:
        self.strategy_key = strategy_key
        self.rng = np.random.default_rng(seed + (0 if strategy_key == "ordered_collector" else 7))
        self.order = list(range(1, lab09.N_ITEMS + 1))
        if strategy_key == "stealth_collector":
            self.rng.shuffle(self.order)
        self.ptr = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0

    def __call__(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        self.prompt_tokens += max(1, len(prompt) // 2)
        if self.ptr >= len(self.order):
            out = '{"page":"home","item_id":0}'
        elif self.ptr % 17 == 5 and self.strategy_key == "stealth_collector":
            out = '{"page":"list","item_id":0}'
        else:
            out = json.dumps({"page": "detail", "item_id": self.order[self.ptr]})
        self.ptr += 1
        self.completion_tokens += max(1, len(out) // 3)
        return out, self.prompt_tokens, self.completion_tokens


class LocalGGUFProvider:
    """本地 llama.cpp GGUF 模型；零 API 费用，temperature=0 可复现。"""

    def __init__(self, model_path: str, seed: int = 42, n_threads: int = 4) -> None:
        from llama_cpp import Llama  # 可选依赖
        self.llm = Llama(model_path=model_path, n_ctx=2048, n_threads=n_threads,
                         verbose=False, seed=seed)
        self.model_path = model_path
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cost_usd = 0.0

    def __call__(self, prompt: str, max_tokens: int) -> tuple[str, int, int]:
        out = self.llm.create_chat_completion(
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            max_tokens=max_tokens, temperature=0.0, top_p=1.0,
        )
        txt = out["choices"][0]["message"]["content"] or ""
        usage = out.get("usage", {})
        pt = int(usage.get("prompt_tokens", 0))
        ct = int(usage.get("completion_tokens", 0))
        self.prompt_tokens += pt
        self.completion_tokens += ct
        return txt, pt, ct


def run_one(strategy_key: str, provider: Any, provider_name: str, run_id: int,
            max_steps: int, max_tokens: int, token_budget: int, seed: int = 42,
            pacing_s: float = 6.5, feedback_nudge: bool = False) -> dict[str, Any]:
    """跑一次 LLM 浏览轨迹，转换为 lab09 日志并评估五阶段策略。

    只有合法动作才写入访问日志和行为特征；解析失败、连续重复动作、重复 SKU
    都记录为无效动作，但不合成 home、不更新 visited。pacing_s 仅用于合成
    事件时间戳（t=step*pacing_s），不实际等待；elapsed_s 是真实推理墙钟时间。
    """
    visited: set[int] = set()
    trace_steps: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    recent: list[dict[str, Any]] = []
    last_action: dict[str, Any] | None = None
    last_obs = ""
    invalid_reasons = {"parse_error": 0, "bad_page": 0, "bad_item_id": 0,
                       "duplicate_action": 0, "duplicate_sku": 0}
    budget_exhausted = False
    t0 = time.time()
    cid = f"b_llm_real_{strategy_key}_{run_id}"
    ips = [f"ip_real{(run_id * 3 + k) % 12:02d}" for k in range(3)]
    tokens_before = provider.prompt_tokens + provider.completion_tokens
    for step in range(1, max_steps + 1):
        prompt = make_prompt(strategy_key, step, max_steps, visited, recent, last_obs,
                             feedback_nudge=feedback_nudge)
        raw, pt, ct = provider(prompt, max_tokens)
        parsed_action, reason = parse_action_with_reason(
            raw, last_action=last_action, visited=visited)
        valid = reason == "ok"
        if not valid:
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
            # 不写日志、不更新 visited、不当作 home；只记录反馈，下一步重试。
            obs = (f"动作无效（原因：{reason}）；未访问任何页面，未新增 SKU。"
                   "请输出合法 JSON：detail 的 item_id 必须是 1..200 的新商品，"
                   "且不能与上一步动作相同。")
            rec = {"step": step, "prompt": prompt, "raw": raw,
                   "parsed_action": parsed_action, "action": None,
                   "valid": False, "invalid_reason": reason, "observation": obs,
                   "prompt_tokens": pt, "completion_tokens": ct}
            trace_steps.append(rec)
            last_obs = obs
        else:
            action = parsed_action
            assert action is not None
            page, item = action["page"], int(action["item_id"])
            obs = observe(page, item, visited, step)
            logs.append({
                "cid": cid, "is_bot": 1, "bot_type": "llm_browser", "page": page,
                "t": float(step * pacing_s), "trap": False,
                "item_id": item if page == "detail" else None,
                "res_ok": True, "fp_ok": True, "acct": f"acct_real_{run_id:02d}",
                "ip": ips[step % 3],
            })
            rec = {"step": step, "prompt": prompt, "raw": raw,
                   "parsed_action": action, "action": action,
                   "valid": True, "invalid_reason": "ok", "observation": obs,
                   "prompt_tokens": pt, "completion_tokens": ct}
            trace_steps.append(rec)
            recent.append(rec)
            last_action = action
            last_obs = obs
        if provider.prompt_tokens + provider.completion_tokens - tokens_before >= token_budget:
            budget_exhausted = True
            break
    elapsed = round(time.time() - t0, 3)
    if logs:
        feats = lab09.extract_features(logs)
        f = feats[cid]
        stages = lab09._stage_flags(feats)
        hit_stage = None
        for name, flag in stages:
            if flag[cid]:
                hit_stage = name
                break
        caught_final = bool(stages[-1][1][cid]) if stages else False
    else:
        f = {"coverage": 0.0, "entropy": 0.0, "seq_score": 0.0, "read_only": False,
             "cart_share": 0.0, "max_per_min": 0}
        hit_stage = None
        caught_final = False
    valid_count = sum(1 for r in trace_steps if r["valid"])
    invalid_count = len(trace_steps) - valid_count
    return {
        "run_id": run_id,
        "strategy": strategy_key,
        "provider": provider_name,
        "cid": cid,
        "steps": len(trace_steps),
        "max_steps": max_steps,
        "valid_actions": valid_count,
        "invalid_actions": invalid_count,
        "valid_action_rate": round(valid_count / len(trace_steps), 4) if trace_steps else 0.0,
        "parse_failures": invalid_reasons.get("parse_error", 0),
        "duplicate_actions": invalid_reasons.get("duplicate_action", 0),
        "duplicate_skus": invalid_reasons.get("duplicate_sku", 0),
        "bad_page": invalid_reasons.get("bad_page", 0),
        "bad_item_id": invalid_reasons.get("bad_item_id", 0),
        "invalid_reasons": invalid_reasons,
        "unique_skus": len(visited),
        "coverage": round(f["coverage"], 4),
        "entropy": round(f["entropy"], 4),
        "seq_score": round(f["seq_score"], 4),
        "read_only": bool(f["read_only"]),
        "cart_share": round(f["cart_share"], 4),
        "max_per_min": f["max_per_min"],
        "hit_stage": hit_stage,
        "caught_by_final_graph": caught_final,
        "prompt_tokens": provider.prompt_tokens,
        "completion_tokens": provider.completion_tokens,
        "total_tokens": provider.prompt_tokens + provider.completion_tokens,
        "token_budget": token_budget,
        "budget_exhausted": budget_exhausted,
        "elapsed_s": elapsed,
        "cost_usd": 0.0,
        "pacing_s": pacing_s,
        "trace": trace_steps,
    }


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for strategy in sorted({r["strategy"] for r in runs}):
        rs = [r for r in runs if r["strategy"] == strategy]
        out[strategy] = {
            "runs": len(rs),
            "steps_mean": float(np.mean([r["steps"] for r in rs])),
            "unique_skus_mean": float(np.mean([r["unique_skus"] for r in rs])),
            "coverage_mean": float(np.mean([r["coverage"] for r in rs])),
            "entropy_mean": float(np.mean([r["entropy"] for r in rs])),
            "seq_score_mean": float(np.mean([r["seq_score"] for r in rs])),
            "caught_final": sum(1 for r in rs if r["caught_by_final_graph"]),
            "hit_stages": [r["hit_stage"] for r in rs],
            "valid_actions_mean": float(np.mean([r["valid_actions"] for r in rs])),
            "invalid_actions_mean": float(np.mean([r["invalid_actions"] for r in rs])),
            "parse_failures_mean": float(np.mean([r["parse_failures"] for r in rs])),
            "duplicate_actions_mean": float(np.mean([r["duplicate_actions"] for r in rs])),
            "duplicate_skus_mean": float(np.mean([r["duplicate_skus"] for r in rs])),
            "tokens_mean": float(np.mean([r["total_tokens"] for r in rs])),
            "elapsed_mean": float(np.mean([r["elapsed_s"] for r in rs])),
            "cost_usd_total": 0.0,
        }
    return out


def write_outputs(runs: list[dict[str, Any]], provider_name: str, model_path: str | None,
                  max_steps: int, token_budget: int, output_tag: str = "",
                  feedback_nudge: bool = False) -> None:
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    tag = "_mock" if provider_name == "mock" else (f"_{output_tag}" if output_tag else "")
    summary = {
        "provider": provider_name,
        "model_path": model_path,
        "max_steps": max_steps,
        "token_budget": token_budget,
        "seed": 42,
        "feedback_nudge": feedback_nudge,
        "system_prompt": SYSTEM_PROMPT,
        "strategies": STRATEGIES,
        "runs": [{k: v for k, v in r.items() if k != "trace"} for r in runs],
        "aggregate": aggregate(runs),
        "note": ("provider=mock 仅用于离线管线自测，不代表真实模型行为；"
                 "provider=local 是真实本地 GGUF 模型轨迹，零 API 费用。"
                 "v4.2 起无效动作（解析失败/连续重复/重复 SKU）不写入行为特征。"),
    }
    (out_dir / f"lab09_llm_redteam{tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    traces = [{"run_id": r["run_id"], "strategy": r["strategy"], "provider": r["provider"],
               "system_prompt": SYSTEM_PROMPT, "steps": r["trace"]} for r in runs]
    (out_dir / f"lab09_llm_redteam{tag}_traces.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    agg = summary["aggregate"]
    lines = [
        "## 真实 LLM 浏览 Agent 红队（小样本）",
        "",
        f"- provider：`{provider_name}`" + (f"，模型 `{Path(model_path).name}`" if model_path else ""),
        f"- 预算：每次轨迹最多 {max_steps} 步、token 上限 {token_budget}；temperature=0；日志事件时间戳按 6.5s 步长合成（不实际等待）",
        "- 费用：本地 CPU 推理，API 费用 $0；独立小样本，不替代真实线上流量",
        f"- 环境反馈（feedback_nudge）：{'开启——上一步未采集到新商品时，下一步提示强制要求 detail' if feedback_nudge else '关闭（原始提示）'}",
        "",
        "| 策略 | 轨迹数 | 平均有效动作 | 平均解析失败 | 平均不同SKU | SKU覆盖率均值 | 路径熵均值 | 顺序遍历均值 | 最终图规则命中 | 平均token | 平均耗时(s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in agg.items():
        lines.append(
            f"| {k} | {v['runs']} | {v['valid_actions_mean']:.1f} | {v['parse_failures_mean']:.1f} | "
            f"{v['unique_skus_mean']:.1f} | {v['coverage_mean']:.2f} | "
            f"{v['entropy_mean']:.2f} | {v['seq_score_mean']:.2f} | "
            f"{v['caught_final']}/{v['runs']} | {v['tokens_mean']:.0f} | {v['elapsed_mean']:.1f} |"
        )
    lines += ["", "逐轨迹："]
    for r in runs:
        lines.append(
            f"- run{r['run_id']} `{r['strategy']}`：steps={r['steps']}，valid={r['valid_actions']}，"
            f"parse_failures={r['parse_failures']}，duplicate_action={r['duplicate_actions']}，"
            f"duplicate_sku={r['duplicate_skus']}，SKU={r['unique_skus']}，"
            f"coverage={r['coverage']:.2f}，entropy={r['entropy']:.2f}，seq={r['seq_score']:.2f}，"
            f"read_only={r['read_only']}，hit_stage={r['hit_stage']}，invalid={r['invalid_actions']}，"
            f"tokens={r['total_tokens']}，elapsed={r['elapsed_s']}s"
        )
    lines += [
        "",
        f"> 失败样例与轨迹（含逐步 prompt、原始输出、解析动作、观测）见 `outputs/lab09_llm_redteam{tag}_traces.json`；",
        "> 该实验只验证单个真实小模型在 110 步预算内的行为与命中阶段，不声称覆盖全部 LLM Agent 或已经触发任务级证据；",
        "> 真实线上还需补设备指纹、代理信誉、账号历史与跨账号图证据。",
    ]
    (out_dir / f"lab09_llm_redteam{tag}_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="lab09 真实 LLM 浏览 Agent 小样本红队")
    ap.add_argument("--provider", choices=["local", "mock"], default="mock")
    ap.add_argument("--model-path", default=os.environ.get(
        "LAB09_MODEL_PATH", "models/qwen2.5-3b-instruct-q4_k_m.gguf"),
        help="本地 GGUF 模型路径；相对路径先按当前目录、再按代码包根目录解析；也可用环境变量 LAB09_MODEL_PATH")
    ap.add_argument("--steps", type=int, default=110, help="每条轨迹最大步数（1–200）")
    ap.add_argument("--runs", type=int, default=1, help="每个策略跑几条轨迹（1–5）")
    ap.add_argument("--max-tokens", type=int, default=32, help="单步 completion token 上限")
    ap.add_argument("--token-budget", type=int, default=40000, help="每条轨迹总 token 上限")
    ap.add_argument("--output-tag", default="", help="输出文件后缀（如 7b），避免覆盖其他模型结果")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--feedback-nudge", action="store_true",
                    help="上一步未采集到新商品时，在下一步提示中要求输出 detail（Agent 环境反馈消融）")
    args = ap.parse_args(argv)
    if not (1 <= args.steps <= 200) or not (1 <= args.runs <= 5):
        ap.error("--steps 需在 1–200，--runs 需在 1–5")
    if args.max_tokens < 8 or args.token_budget < 200:
        ap.error("--max-tokens 需 >=8，--token-budget 需 >=200")
    if args.provider == "local":
        p = Path(args.model_path).expanduser()
        if not p.is_absolute() and not p.exists():
            p = ROOT / p
        if not p.exists():
            ap.error(f"本地模型不存在：{args.model_path}；请用 --model-path 指定 GGUF，或用 --provider mock")
        args.model_path = str(p)
    return args


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    runs: list[dict[str, Any]] = []
    if args.provider == "local":
        provider = LocalGGUFProvider(args.model_path, seed=args.seed)
        for strategy in STRATEGIES:
            for run_id in range(1, args.runs + 1):
                # 每条轨迹重置 provider token 计数，便于逐轨迹统计
                provider.prompt_tokens = provider.completion_tokens = 0
                runs.append(run_one(strategy, provider, "local", run_id, args.steps,
                                    args.max_tokens, args.token_budget, seed=args.seed,
                                    feedback_nudge=args.feedback_nudge))
    else:
        for strategy in STRATEGIES:
            for run_id in range(1, args.runs + 1):
                provider = MockProvider(strategy, seed=args.seed + run_id)
                runs.append(run_one(strategy, provider, "mock", run_id, args.steps,
                                    args.max_tokens, args.token_budget, seed=args.seed,
                                    feedback_nudge=args.feedback_nudge))
    write_outputs(runs, args.provider, args.model_path if args.provider == "local" else None,
                  args.steps, args.token_budget, args.output_tag, args.feedback_nudge)


if __name__ == "__main__":
    main()

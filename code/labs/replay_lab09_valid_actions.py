#!/usr/bin/env python3
"""离线复算已有 lab09_llm_redteam traces：按 v4.2 合法动作协议重算特征。

不重新调用模型，只把 traces 里的 raw 输出重新解析一遍：
- 解析失败、连续重复动作、重复 detail SKU 记无效；
- 无效动作不进日志、不合成 home、不更新 visited；
- 用与 lab09.extract_features 相同的口径重算 SKU、熵、顺序遍历与命中阶段。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs"))
import lab09_traffic_antibot as lab09
import lab09_llm_redteam as rt


def replay(trace: dict, pacing_s: float = 6.5) -> dict:
    visited: set[int] = set()
    last_action = None
    logs: list[dict] = []
    reasons: dict[str, int] = {}
    steps = trace.get("steps", [])
    for s in steps:
        action, reason = rt.parse_action_with_reason(
            s.get("raw", ""), last_action=last_action, visited=visited)
        reasons[reason] = reasons.get(reason, 0) + 1
        if reason != "ok":
            continue
        page, item = action["page"], int(action["item_id"])
        if page == "detail":
            visited.add(item)
        logs.append({
            "cid": "replay", "is_bot": 1, "bot_type": "llm_browser", "page": page,
            "t": float(s.get("step", len(logs) + 1) * pacing_s), "trap": False,
            "item_id": item if page == "detail" else None,
            "res_ok": True, "fp_ok": True, "acct": "replay", "ip": "replay",
        })
        last_action = action
    if logs:
        f = lab09.extract_features(logs)["replay"]
        stages = lab09._stage_flags({"replay": f})
        hit = next((name for name, flag in stages if flag["replay"]), None)
        final_hit = bool(stages[-1][1]["replay"]) if stages else False
    else:
        f = {"coverage": 0.0, "entropy": 0.0, "seq_score": 0.0,
             "read_only": False, "cart_share": 0.0, "max_per_min": 0}
        hit, final_hit = None, False
    valid = sum(v for k, v in reasons.items() if k == "ok")
    return {
        "strategy": trace.get("strategy"),
        "run_id": trace.get("run_id"),
        "steps": len(steps),
        "valid_actions": valid,
        "invalid_actions": len(steps) - valid,
        "parse_failures": reasons.get("parse_error", 0),
        "duplicate_actions": reasons.get("duplicate_action", 0),
        "duplicate_skus": reasons.get("duplicate_sku", 0),
        "unique_skus": len(visited),
        "coverage": round(f["coverage"], 4),
        "entropy": round(f["entropy"], 4),
        "seq_score": round(f["seq_score"], 4),
        "read_only": bool(f["read_only"]),
        "hit_stage": hit,
        "caught_by_final_graph": final_hit,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+", help="lab09_llm_redteam_*_traces.json")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "lab09_valid_action_recalc.json"))
    args = ap.parse_args(argv)
    result = {}
    for p in args.traces:
        path = Path(p)
        rows = [replay(t) for t in json.loads(path.read_text(encoding="utf-8"))]
        result[path.name] = rows
        print(f"\n{path.name}")
        for r in rows:
            print(f"  {r['strategy']}: steps={r['steps']} valid={r['valid_actions']} "
                  f"parse={r['parse_failures']} dup_action={r['duplicate_actions']} "
                  f"dup_sku={r['duplicate_skus']} SKU={r['unique_skus']} "
                  f"entropy={r['entropy']:.2f} seq={r['seq_score']:.2f} hit={r['hit_stage']}")
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
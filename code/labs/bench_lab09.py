"""实验9性能基准：CPU 上单次消融与多种子汇总的耗时、吞吐与内存。

运行: python labs/bench_lab09.py [--repeat 3] [--seeds 4]
输出: outputs/lab09_benchmark.json 与 outputs/lab09_benchmark.md
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labs"))
import numpy as np
import lab09_traffic_antibot as lab09


def _measure(fn: Callable[[], Any], repeat: int) -> tuple[list[float], float]:
    times: list[float] = []
    peak = 0
    for _ in range(repeat):
        tracemalloc.start()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
        _, p = tracemalloc.get_traced_memory()
        peak = max(peak, p)
        tracemalloc.stop()
    return times, peak / 1e6


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="lab09 性能基准")
    ap.add_argument("--repeat", type=int, default=3, help="重复次数（>=1）")
    ap.add_argument("--seeds", type=int, default=4, help="多种子基准使用的前 N 个种子（1–10）")
    args = ap.parse_args(argv)
    if args.repeat < 1 or not (1 <= args.seeds <= len(lab09.SEED_LIST)):
        ap.error("--repeat 必须 >=1，--seeds 必须在 1–10 之间")
    seeds = lab09.SEED_LIST[: args.seeds]

    logs = lab09.gen_logs(42)
    feats = lab09.extract_features(logs)
    case = {
        "gen_logs_and_features": (lambda: lab09.extract_features(lab09.gen_logs(42)), 1),
        "ablation": (lambda: lab09.ablation(feats), 1),
        "multi_seed_summary": (lambda: lab09.multi_seed_summary(seeds), 1),
        "multi_seed_ablation": (lambda: lab09.multi_seed_ablation(seeds), 1),
    }
    results: dict[str, Any] = {}
    for name, (fn, _) in case.items():
        times, peak = _measure(fn, args.repeat)
        results[name] = {
            "median_s": round(statistics.median(times), 4),
            "min_s": round(min(times), 4),
            "max_s": round(max(times), 4),
            "peak_mb": round(peak, 2),
            "repeat": args.repeat,
        }
    n_logs = len(logs)
    total_median = sum(v["median_s"] for v in results.values())
    summary = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": __import__("os").cpu_count(),
        "numpy": np.__version__,
        "n_logs": n_logs,
        "n_clients": len(feats),
        "n_bots": sum(1 for f in feats.values() if f["bot"]),
        "seed": 42,
        "bench_seeds": seeds,
        "cases": results,
        "total_median_s": round(total_median, 4),
        "logs_per_s": round(n_logs / results["gen_logs_and_features"]["median_s"], 1),
        "budget_gate": {
            "single_run_under_60s": total_median < 60.0,
            "peak_under_256mb": all(v["peak_mb"] < 256 for v in results.values()),
        },
    }
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "lab09_benchmark.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# 实验9 性能基准",
        "",
        f"- 环境：Python {summary['python']}，{summary['cpu_count']} 核，{summary['platform']}",
        f"- 数据：{n_logs} 条日志 / {summary['n_clients']} 客户端 / {summary['n_bots']} 爬虫，seed=42",
        f"- 指标：{args.repeat} 次重复的中位数；多种子基准用 seeds={seeds}",
        "",
        "| 用例 | 中位数(s) | 最小(s) | 最大(s) | 峰值内存(MB) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name, v in results.items():
        lines.append(
            f"| {name} | {v['median_s']:.4f} | {v['min_s']:.4f} | {v['max_s']:.4f} | {v['peak_mb']:.2f} |"
        )
    lines += [
        "",
        f"- 全流程中位数合计：{summary['total_median_s']:.3f}s；日志吞吐 {summary['logs_per_s']:.1f} 条/s",
        f"- 预算门禁：单次<60s={summary['budget_gate']['single_run_under_60s']}，峰值内存<256MB={summary['budget_gate']['peak_under_256mb']}",
        "",
        "> 说明：基准用于教学可复现与小样本红队；不是生产压测。生产环境需另测并发、在线特征计算与图存储。",
    ]
    (out_dir / "lab09_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

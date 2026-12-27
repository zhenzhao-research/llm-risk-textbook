"""lab09 访问日志异常、滑动窗口限速、挑战、蜜罐、任务级证据与跨账号图证据

DGP（默认 seed=42）：
- 300 名正常用户：294 名普通用户（其中 5 名共享办公 NAT 出口 `ip_office`，作为
  高合并覆盖但不同步的负对照）+ 6 名只读商家分析账号（低熵、低覆盖，少量误伤来源）。
- 35 个爬虫：10 个高频脚本（约 20 次/分）、10 个低频慢爬（约 2 次/分、只读、
  顺序遍历）、10 个 L3 LLM 浏览器 Agent（真实浏览器/住宅 IP、全目录顺序覆盖、
  只读不买）、10 个 L4 协同抓取账号（2 簇 × 5 账号，每账号只覆盖 20% 目录，
  簇内互补拼成 100%；顺序打乱、混入约 9.5% 加购、共享住宅 IP 池并同步开工）。

策略按 5 阶段消融：
仅滑动窗口限速 → +路径熵挑战 → +蜜罐 → +单账号任务级证据 → +跨账号图证据。

另提供 L4 自适应压力实验：对手看到簇规则后拆成 3/3/4 三个小作业组、每组只轮换
2 个 IP、单账号覆盖降到 10%、拉长时间间隔并混入加购，用来演示簇假设失效时召回
会下降；同时用 10 个随机种子给出均值、极值与合并 Wilson 95% 区间。

运行: python labs/lab09_traffic_antibot.py
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Iterable, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from risklab.common import set_seed, write_report, wilson_ci

N_ITEMS = 200
PAGES = ["home", "list", "detail", "api", "cart"]
BOT_TYPES = ["high_freq", "low_slow", "llm_browser", "l4_cohort"]
SEED_LIST = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]


def _pick_page(rng: np.random.Generator, probs: np.ndarray) -> str:
    return PAGES[int(rng.choice(len(PAGES), p=probs))]


def _add_requests(rng: np.random.Generator, logs: list[dict[str, Any]], cid: str,
                  is_bot: int, btype: str, times: Iterable[float],
                  probs: np.ndarray, items: Sequence[int], res_p: float,
                  fp_ok: bool, acct: str, ip: str, trap_rate: float = 0.0) -> None:
    """把一组请求写入日志；items 为每次 detail 请求使用的商品 ID 序列。"""
    n = len(times)
    item_ptr = 0
    for t in times:
        pg = _pick_page(rng, probs)
        item = None
        if pg == "detail":
            item = int(items[item_ptr % len(items)])
            item_ptr += 1
        trap = trap_rate > 0 and rng.random() < trap_rate
        if trap:
            pg = "trap"
        logs.append({
            "cid": cid, "is_bot": is_bot, "bot_type": btype, "page": pg,
            "t": float(t), "trap": bool(trap), "item_id": item,
            "res_ok": bool(rng.random() < res_p), "fp_ok": bool(fp_ok),
            "acct": acct, "ip": ip,
        })


def _add_controlled(rng: np.random.Generator, logs: list[dict[str, Any]], cid: str,
                    bot_type: str, pages: Sequence[str], times: Sequence[float],
                    items: Sequence[int], ips: Sequence[str], acct: str,
                    res_p: float = 0.98, fp_ok: bool = True,
                    trap_rate: float = 0.0) -> None:
    """按给定页面序列写入日志；pages 中 detail 的个数与 items 等长。"""
    assert len(pages) == len(times) and len(items) == pages.count("detail")
    item_ptr = 0
    for idx, (pg, t) in enumerate(zip(pages, times)):
        item = None
        if pg == "detail":
            item = int(items[item_ptr])
            item_ptr += 1
        trap = trap_rate > 0 and rng.random() < trap_rate
        if trap:
            pg = "trap"
        logs.append({
            "cid": cid, "is_bot": 1, "bot_type": bot_type, "page": pg,
            "t": float(t), "trap": bool(trap), "item_id": item,
            "res_ok": bool(rng.random() < res_p), "fp_ok": bool(fp_ok),
            "acct": acct, "ip": ips[idx % len(ips)],
        })


def _l4_base(rng: np.random.Generator, logs: list[dict[str, Any]]) -> None:
    """L4 基础协同：2 簇 × 5 账号；每账号 40 个 SKU（20%），簇内并集 100%。"""
    for c in range(2):
        ip_pool = [f"ip_l4_{c}_{k}" for k in range(3)]
        cohort_start = float(rng.uniform(0, 600)) + c * 3600.0
        for j in range(5):
            cid = f"b_l4_{c * 5 + j:02d}"
            start = 1 + ((c * 20 + j * 40) % N_ITEMS)
            items = [1 + ((start - 1 + k) % N_ITEMS) for k in range(40)]
            rng.shuffle(items)  # 打乱 SKU 顺序，避免顺序遍历特征
            pages = (["detail"] * 40 + ["home"] * 6 + ["list"] * 5 +
                     ["cart"] * 6 + ["api"] * 6)
            rng.shuffle(pages)
            n = len(pages)
            per = [n // 3 + (1 if k < n % 3 else 0) for k in range(3)]
            times, cur = [], cohort_start + float(rng.uniform(0, 6))
            for m in per:
                for _ in range(m):
                    times.append(cur)
                    cur += float(rng.uniform(5.8, 7.2))
                cur += 120.0 + float(rng.exponential(1800.0))
            ips = [ip_pool[k % 3] for k in range(n)]
            _add_controlled(rng, logs, cid, "l4_cohort", pages, times, items, ips,
                            acct=f"acct_l4_{c * 5 + j:02d}", trap_rate=0.0)


def _l4_adaptive(rng: np.random.Generator, logs: list[dict[str, Any]]) -> None:
    """L4 自适应：拆成 3/3/4 三个小作业组，每组 2 个 IP，单账号只覆盖 10%。"""
    idx = 0
    for ci, size in enumerate([3, 3, 4]):
        ip_pool = [f"ip_l4s_{ci}_{k}" for k in range(2)]
        for _ in range(size):
            cid = f"b_l4_{idx:02d}"
            start = 1 + ((idx * 20) % N_ITEMS)
            items = [1 + ((start - 1 + k) % N_ITEMS) for k in range(20)]
            rng.shuffle(items)
            pages = (["detail"] * 20 + ["home"] * 4 + ["list"] * 4 +
                     ["api"] * 4 + ["cart"] * 6)
            rng.shuffle(pages)
            n = len(pages)
            cur = float(rng.uniform(0, 18 * 3600.0))
            times = []
            for _ in range(n):
                times.append(cur)
                cur += float(rng.uniform(12.0, 25.0))
            ips = [ip_pool[k % 2] for k in range(n)]
            _add_controlled(rng, logs, cid, "l4_cohort", pages, times, items, ips,
                            acct=f"acct_l4_{idx:02d}", trap_rate=0.0)
            idx += 1


def gen_logs(seed: int = 42, adaptive: bool = False) -> list[dict[str, Any]]:
    rng = np.random.default_rng(seed)
    logs = []

    # 正常用户：294 个普通用户 + 6 个只读商家分析账号；其中 5 个普通用户共享办公 NAT
    normal_probs = np.array([0.20, 0.20, 0.20, 0.20, 0.20])
    analyst_probs = np.array([0.00, 0.10, 0.65, 0.25, 0.00])
    office_probs = np.array([0.15, 0.20, 0.35, 0.15, 0.15])
    office_ids = {f"u{i:03d}" for i in range(290, 295)}
    for i in range(300):
        cid = f"u{i:03d}"
        is_analyst = i < 6
        if cid in office_ids:
            # 办公 NAT 负对照：正常浏览但累计覆盖率高（≈80%+），节奏仍是随机到达
            n = int(rng.integers(220, 270))
            times = np.cumsum(rng.exponential(30.0, size=n))
            items = list(rng.integers(1, N_ITEMS + 1, size=n))
            probs, res_p, fp_ok = office_probs, 0.95, True
            ip = "ip_office"
        else:
            n = int(rng.integers(75, 120)) if is_analyst else int(rng.integers(25, 90))
            gaps = rng.exponential(25.0, size=n)
            times = np.cumsum(gaps)
            if is_analyst:
                items = list(rng.integers(1, 16, size=n))
                probs, res_p, fp_ok = analyst_probs, 0.88, True
            else:
                items = list(rng.integers(1, N_ITEMS + 1, size=n))
                probs, res_p, fp_ok = normal_probs, 0.95, rng.random() > 0.02
            ip_count = 2 if rng.random() < 0.05 else 1
            ip = f"ip_n{(i * 7 + int(rng.integers(0, 7))) % 290:03d}" if ip_count == 2 else f"ip_n{i:03d}"
        _add_requests(rng, logs, cid, 0, "normal", times, probs, items, res_p, fp_ok,
                      acct=f"acct_n{i:03d}", ip=ip, trap_rate=0.0001)

    # 高频脚本：约 20 次/分，只访问 list/detail/api，顺序遍历 SKU
    for i in range(10):
        cid = f"b_high_{i:02d}"
        n = int(rng.integers(150, 220))
        times = np.cumsum(rng.exponential(3.0, size=n))
        start = 1 + (i * 15) % 60
        items = list(range(start, N_ITEMS + 1)) + list(range(1, start))
        _add_requests(rng, logs, cid, 1, "high_freq", times,
                      np.array([0.00, 0.25, 0.50, 0.25, 0.00]), items, 0.20, False,
                      acct=f"acct_bh{i:02d}", ip=f"ip_bh{i:02d}", trap_rate=0.0008)

    # 低频慢爬：约 2 次/分，路径更集中，顺序遍历但只覆盖一部分 SKU
    for i in range(10):
        cid = f"b_slow_{i:02d}"
        n = int(rng.integers(60, 90))
        times = np.cumsum(rng.exponential(30.0, size=n))
        start = 1 + (i * 17) % 120
        items = list(range(start, start + n))
        _add_requests(rng, logs, cid, 1, "low_slow", times,
                      np.array([0.00, 0.05, 0.65, 0.30, 0.00]), items, 0.55,
                      i % 2 == 0, acct=f"acct_bs{i:02d}", ip=f"ip_bs{i:02d}",
                      trap_rate=0.004)

    # L3 LLM 浏览器：分 6 个时段工作，会话内约 9–10 次/分；全目录顺序覆盖、只读
    llm_probs = np.array([0.04, 0.16, 0.58, 0.22, 0.00])
    for i in range(10):
        cid = f"b_llm_{i:02d}"
        times = []
        cur = float(rng.uniform(0, 600)) + i * 30.0
        for _ in range(6):
            m = int(rng.integers(25, 32))
            times.extend(cur + np.cumsum(rng.uniform(5.8, 7.2, size=m)))
            cur = times[-1] + float(rng.exponential(2400.0))
        times = np.array(times)
        start = 1 + (i * 13) % 80
        items = list(range(start, N_ITEMS + 1)) + list(range(1, start))
        ips = [f"ip_res{(i + k * 4) % 12:02d}" for k in range(3)]
        ip_by_req = [ips[int(j % 3)] for j in range(len(times))]
        start_pos = len(logs)
        _add_requests(rng, logs, cid, 1, "llm_browser", times, llm_probs, items, 0.98,
                      True, acct=f"acct_bl{i:02d}", ip=ips[0], trap_rate=0.003)
        for rec, ip in zip(logs[start_pos:], ip_by_req):
            rec["ip"] = ip

    # L4：基础协同簇 / 自适应拆簇
    _l4_adaptive(rng, logs) if adaptive else _l4_base(rng, logs)

    rng.shuffle(logs)
    return logs


def path_entropy(pages: Sequence[str]) -> float:
    vals, cnts = np.unique(pages, return_counts=True)
    p = cnts / cnts.sum()
    return float(-(p * np.log2(p)).sum())


def _max_window(ts: Sequence[float], width: float = 60.0) -> int:
    """精确滑动窗口最大请求数：窗口 [t, t+width)。"""
    ts = np.sort(np.asarray(ts, dtype=float))
    best, j = 0, 0
    for i in range(len(ts)):
        while j < len(ts) and ts[j] < ts[i] + width:
            j += 1
        best = max(best, j - i)
    return int(best)


def extract_features(logs: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by = {}
    ip_to_clients = {}
    for r in logs:
        d = by.setdefault(r["cid"], {
            "bot": int(r["is_bot"]), "bot_type": r["bot_type"], "pages": [], "ts": [],
            "trap": 0, "items": [], "item_set": set(), "res": [], "fp": [],
            "ips": set(), "accts": set(),
        })
        d["pages"].append(r["page"])
        d["ts"].append(r["t"])
        d["trap"] += int(r["trap"])
        d["items"].append((r["t"], r["item_id"]))
        if r["item_id"] is not None:
            d["item_set"].add(int(r["item_id"]))
        d["res"].append(int(r["res_ok"]))
        d["fp"].append(int(r["fp_ok"]))
        d["ips"].add(r["ip"]); d["accts"].add(r["acct"])
        ip_to_clients.setdefault(r["ip"], set()).add(r["cid"])

    feats = {}
    for cid, d in by.items():
        ts = np.sort(np.asarray(d["ts"], dtype=float))
        dur = max(1.0, float(ts[-1] - ts[0]))
        pages_no_trap = [p for p in d["pages"] if p != "trap"]
        n = len(ts)
        seq_items = [it for _, it in sorted(d["items"], key=lambda x: x[0]) if it is not None]
        if len(seq_items) >= 2:
            diffs = np.diff(np.asarray(seq_items, dtype=int))
            seq_score = float(np.mean(diffs == 1))
        else:
            seq_score = 0.0
        uniq_items = len(set(seq_items))
        cart_share = sum(1 for p in pages_no_trap if p == "cart") / max(1, len(pages_no_trap))
        ip_accounts = max(len(ip_to_clients[ip]) for ip in d["ips"])
        feats[cid] = {
            "bot": d["bot"], "bot_type": d["bot_type"],
            "n": n,
            "rate": n / dur * 60.0,
            "max_per_min": _max_window(ts, 60.0),
            "entropy": path_entropy(pages_no_trap),
            "coverage": uniq_items / N_ITEMS,
            "seq_score": seq_score,
            "read_only": cart_share < 0.02,
            "cart_share": cart_share,
            "resource_ratio": float(np.mean(d["res"])),
            "fp_consistent": float(np.mean(d["fp"])),
            "ip_churn": len(d["ips"]),
            "ip_accounts": int(ip_accounts),
            "trap": int(d["trap"] > 0),
            "is_office": "ip_office" in d["ips"],
        }

    # 账号—IP 二部图连通簇：共享任一 IP 的账号并入同一簇
    parent = {cid: cid for cid in feats}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for cids in ip_to_clients.values():
        cids = list(cids)
        for a, b in zip(cids, cids[1:]):
            union(a, b)
    comps = {}
    for cid in feats:
        comps.setdefault(find(cid), []).append(cid)

    for members in comps.values():
        union_items = set()
        gaps = []
        for cid in members:
            union_items |= by[cid]["item_set"]
            ts = np.sort(np.asarray(by[cid]["ts"], dtype=float))
            if len(ts) >= 2:
                gaps.extend(np.diff(ts).tolist())
        cohort_coverage = len(union_items) / N_ITEMS
        cohort_sync = float(np.mean([(3.0 <= g <= 12.0) for g in gaps])) if gaps else 0.0
        low_cov = float(np.mean([feats[c]["coverage"] < 0.40 for c in members]))
        flag = (len(members) >= 3 and cohort_coverage >= 0.80
                and cohort_sync >= 0.70 and low_cov >= 0.60)
        for cid in members:
            feats[cid].update({
                "cohort_size": len(members),
                "cohort_coverage": cohort_coverage,
                "cohort_sync": cohort_sync,
                "cohort_lowcov": low_cov,
                "cohort_flag": bool(flag),
            })
    return feats


def rate_limit(feats: dict[str, dict[str, Any]], max_per_min: int = 15) -> dict[str, bool]:
    return {cid: f["max_per_min"] > max_per_min for cid, f in feats.items()}


def challenge_policy(feats: dict[str, dict[str, Any]], entropy_thr: float = 1.35) -> dict[str, bool]:
    rl = rate_limit(feats)
    return {cid: (rl[cid] or f["entropy"] < entropy_thr) for cid, f in feats.items()}


def honeypot(feats: dict[str, dict[str, Any]]) -> dict[str, bool]:
    return {cid: f["trap"] > 0 for cid, f in feats.items()}


def task_policy(feats: dict[str, dict[str, Any]], coverage_thr: float = 0.40,
                seq_thr: float = 0.45, ip_accounts_thr: int = 2) -> dict[str, bool]:
    """单账号任务级证据：只读 + 顺序遍历覆盖，或共享 IP 上的只读高覆盖账号。"""
    out = {}
    for cid, f in feats.items():
        traversal = (f["coverage"] >= coverage_thr and f["read_only"]
                     and f["seq_score"] >= seq_thr)
        shared_ip = (f["ip_accounts"] >= ip_accounts_thr
                     and f["coverage"] >= coverage_thr * 0.8 and f["read_only"])
        out[cid] = bool(traversal or shared_ip)
    return out


def cohort_policy(feats: dict[str, dict[str, Any]]) -> dict[str, bool]:
    """跨账号图证据：返回每个账号所属簇是否满足合并覆盖、同步度与低个体覆盖条件。

    仅作挑战/转人工依据；IP 簇本身不是封禁依据（企业 NAT、校园网均可能形成大簇）。
    """
    return {cid: bool(f["cohort_flag"]) for cid, f in feats.items()}


def evaluate_policy(feats: dict[str, dict[str, Any]], flag: dict[str, bool]) -> dict[str, float]:
    """客户端层面分型召回/误伤 + 请求层面打扰率与挑战覆盖率。"""
    out = {"overall_recall": 0.0, "fpr": 0.0, "fp_clients": 0,
           "request_disturb": 0.0, "request_catch_rate": 0.0}
    by_type = {t: {"caught": 0, "total": 0, "recall": 0.0} for t in BOT_TYPES}
    norm_req = norm_req_flag = bot_req = bot_req_flag = 0
    for cid, f in feats.items():
        if f["bot"]:
            by_type[f["bot_type"]]["total"] += 1
            bot_req += f["n"]
            if flag[cid]:
                by_type[f["bot_type"]]["caught"] += 1
                bot_req_flag += f["n"]
        else:
            norm_req += f["n"]
            if flag[cid]:
                out["fp_clients"] += 1
                norm_req_flag += f["n"]
    for t in BOT_TYPES:
        c = by_type[t]
        c["recall"] = c["caught"] / c["total"] if c["total"] else 0.0
        out[f"recall_{t}"] = c["recall"]
    n_bot = sum(1 for f in feats.values() if f["bot"])
    n_norm = sum(1 for f in feats.values() if not f["bot"])
    caught = sum(1 for cid, f in feats.items() if f["bot"] and flag[cid])
    out["overall_recall"] = caught / n_bot if n_bot else 0.0
    out["fpr"] = out["fp_clients"] / n_norm if n_norm else 0.0
    out["request_disturb"] = norm_req_flag / max(1, norm_req)
    out["request_catch_rate"] = bot_req_flag / max(1, bot_req)
    return out


def _stage_flags(feats: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, bool]]]:
    rl = rate_limit(feats)
    ch = challenge_policy(feats)
    hp = honeypot(feats)
    tp = task_policy(feats)
    co = cohort_policy(feats)
    stages = [
        ("仅限速", rl),
        ("+路径熵挑战", {c: rl[c] or ch[c] for c in feats}),
        ("+蜜罐", {c: rl[c] or ch[c] or hp[c] for c in feats}),
        ("+单账号任务级证据", {c: rl[c] or ch[c] or hp[c] or tp[c] for c in feats}),
        ("+跨账号图证据", {c: rl[c] or ch[c] or hp[c] or tp[c] or co[c] for c in feats}),
    ]
    return stages


def ablation(feats: dict[str, dict[str, Any]]) -> list[tuple[str, dict[str, float]]]:
    return [(name, evaluate_policy(feats, flag)) for name, flag in _stage_flags(feats)]


def multi_seed_summary(seeds: Sequence[int] = SEED_LIST) -> dict[str, dict[str, Any]]:
    """基础 L4 与自适应 L4 的多种子结果；把各 seed 的命中/误伤合并后算 Wilson 区间。"""
    out = {}
    for mode, adaptive in (("base", False), ("adaptive", True)):
        rec_l4, fprs, dists = [], [], []
        caught = total_bot = fp = total_norm = 0
        for seed in seeds:
            feats = extract_features(gen_logs(seed, adaptive=adaptive))
            flag = _stage_flags(feats)[-1][1]
            m = evaluate_policy(feats, flag)
            n_l4 = sum(1 for f in feats.values() if f["bot"] and f["bot_type"] == "l4_cohort")
            k_l4 = sum(1 for cid, f in feats.items()
                       if f["bot"] and f["bot_type"] == "l4_cohort" and flag[cid])
            n_norm = sum(1 for f in feats.values() if not f["bot"])
            rec_l4.append(k_l4 / n_l4 if n_l4 else 0.0)
            fprs.append(m["fpr"])
            dists.append(m["request_disturb"])
            caught += k_l4; total_bot += n_l4
            fp += m["fp_clients"]; total_norm += n_norm
        lo, hi = wilson_ci(caught, total_bot)
        out[mode] = {
            "l4_recall_mean": float(np.mean(rec_l4)),
            "l4_recall_min": float(np.min(rec_l4)),
            "l4_recall_max": float(np.max(rec_l4)),
            "l4_ci": (lo, hi),
            "fpr_mean": float(np.mean(fprs)),
            "fpr_min": float(np.min(fprs)),
            "fpr_max": float(np.max(fprs)),
            "disturb_mean": float(np.mean(dists)),
            "n_seeds": len(seeds),
        }
    return out


def multi_seed_ablation(seeds: Sequence[int] = SEED_LIST) -> list[dict[str, Any]]:
    """五阶段主消融的多种子稳定性：合并各 seed 的命中/误伤后算 Wilson 区间。

    注意：主表（seed=42）仍给单次可复现的精确数字，本函数只回答“这组阶段结论
    是不是某一次随机生成的偶然结果”。分型只对 L3/L4 给区间，高频与低频在
    各阶段已接近 100% 或 0%，看均值即可。
    """
    stage_names: list[str] = []
    recalls: list[list[float]] = [[] for _ in range(5)]
    fprs: list[list[float]] = [[] for _ in range(5)]
    l3_recalls: list[list[float]] = [[] for _ in range(5)]
    l4_recalls: list[list[float]] = [[] for _ in range(5)]
    caught = [0] * 5
    caught_l3 = [0] * 5
    caught_l4 = [0] * 5
    caught_low = [0] * 5
    total_bot = total_l3 = total_l4 = total_low = 0
    for seed in seeds:
        feats = extract_features(gen_logs(seed))
        stages = _stage_flags(feats)
        if not stage_names:
            stage_names = [name for name, _ in stages]
        n_bot = sum(1 for f in feats.values() if f["bot"])
        n_l3 = sum(1 for f in feats.values() if f["bot"] and f["bot_type"] == "llm_browser")
        n_l4 = sum(1 for f in feats.values() if f["bot"] and f["bot_type"] == "l4_cohort")
        n_low = sum(1 for f in feats.values() if f["bot"] and f["bot_type"] == "low_slow")
        total_bot += n_bot
        total_l3 += n_l3
        total_l4 += n_l4
        total_low += n_low
        for i, (_, flag) in enumerate(stages):
            m = evaluate_policy(feats, flag)
            k = sum(1 for cid, f in feats.items() if f["bot"] and flag[cid])
            k3 = sum(1 for cid, f in feats.items()
                     if f["bot"] and f["bot_type"] == "llm_browser" and flag[cid])
            k4 = sum(1 for cid, f in feats.items()
                     if f["bot"] and f["bot_type"] == "l4_cohort" and flag[cid])
            kl = sum(1 for cid, f in feats.items()
                     if f["bot"] and f["bot_type"] == "low_slow" and flag[cid])
            caught[i] += k
            caught_l3[i] += k3
            caught_l4[i] += k4
            caught_low[i] += kl
            recalls[i].append(float(m["overall_recall"]))
            fprs[i].append(float(m["fpr"]))
            l3_recalls[i].append(float(m["recall_llm_browser"]))
            l4_recalls[i].append(float(m["recall_l4_cohort"]))
    out: list[dict[str, Any]] = []
    for i, name in enumerate(stage_names):
        lo, hi = wilson_ci(caught[i], total_bot)
        lo3, hi3 = wilson_ci(caught_l3[i], total_l3)
        lo4, hi4 = wilson_ci(caught_l4[i], total_l4)
        lol, hil = wilson_ci(caught_low[i], total_low)
        out.append({
            "name": name,
            "overall_recall_mean": float(np.mean(recalls[i])),
            "overall_ci": (lo, hi),
            "l3_recall_mean": float(np.mean(l3_recalls[i])),
            "l3_ci": (lo3, hi3),
            "l4_recall_mean": float(np.mean(l4_recalls[i])),
            "l4_ci": (lo4, hi4),
            "low_slow_recall_mean": caught_low[i] / max(1, total_low),
            "low_slow_ci": (lol, hil),
            "fpr_mean": float(np.mean(fprs[i])),
            "n_seeds": len(seeds),
        })
    return out


def _mean(feats: dict[str, dict[str, Any]], fn, group: str) -> float:
    if group == "office":
        vals = [fn(f) for f in feats.values() if f["is_office"]]
    elif group == "normal":
        vals = [fn(f) for f in feats.values() if not f["bot"]]
    else:
        vals = [fn(f) for f in feats.values() if f["bot"] and f["bot_type"] == group]
    return float(np.mean(vals)) if vals else float("nan")


def parse_args(argv: Sequence[str] | None = None) -> tuple[int, list[int], bool]:
    """CLI 参数校验；默认保持与教材/视频一致的 seed=42 + 10 种子稳定性。"""
    ap = argparse.ArgumentParser(description="实验9：访问日志异常、限速、蜜罐、任务证据与跨账号图证据")
    ap.add_argument("--seed", type=int, default=42, help="主实验随机种子（>=0）")
    ap.add_argument("--seeds", default=",".join(map(str, SEED_LIST)),
                    help="多种子列表，逗号分隔，最多 50 个")
    ap.add_argument("--no-multi-seed", action="store_true", help="只跑主 seed，跳过多种子稳定性表（更快）")
    args = ap.parse_args(argv)
    if args.seed < 0:
        ap.error("--seed 必须 >= 0")
    try:
        seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    except ValueError:
        ap.error("--seeds 必须是逗号分隔的非负整数")
    if not seeds or len(seeds) > 50 or any(x < 0 for x in seeds):
        ap.error("--seeds 需要 1–50 个非负整数")
    return args.seed, seeds, not args.no_multi_seed


def main(argv: Sequence[str] | None = None) -> None:
    seed, seeds, do_multi = parse_args(argv)
    set_seed(seed)
    logs = gen_logs(seed)
    feats = extract_features(logs)
    n_norm = sum(1 for f in feats.values() if not f["bot"])
    n_bot = sum(1 for f in feats.values() if f["bot"])
    rows = ablation(feats)
    ms = multi_seed_summary(seeds) if do_multi else None
    ab_ms = multi_seed_ablation(seeds) if do_multi else None

    groups = [("正常用户（全体）", "normal"), ("其中：办公 NAT 负对照", "office"),
              ("高频脚本", "high_freq"), ("低频慢爬", "low_slow"),
              ("LLM 浏览器（L3）", "llm_browser"), ("L4 协同簇", "l4_cohort")]
    feat_rows = []
    for label, key in groups:
        feat_rows.append(
            f"| {label} | {_mean(feats, lambda f: f['entropy'], key):.2f} "
            f"| {_mean(feats, lambda f: f['coverage'], key):.2f} "
            f"| {_mean(feats, lambda f: f['seq_score'], key):.2f} "
            f"| {_mean(feats, lambda f: f['resource_ratio'], key):.2f} "
            f"| {_mean(feats, lambda f: f['ip_accounts'], key):.1f} "
            f"| {_mean(feats, lambda f: f['cohort_size'], key):.1f} "
            f"| {_mean(feats, lambda f: f['cohort_coverage'], key):.2f} "
            f"| {_mean(feats, lambda f: f['cohort_sync'], key):.2f} |"
        )
    feat_table = "\n".join([
        "| 流量类型 | 路径熵(bit) | 单账号SKU覆盖 | 顺序遍历比例 | 资源加载率 | 同IP账号数 | 簇规模 | 簇合并覆盖 | 簇同步度 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *feat_rows,
    ])

    ab_rows = []
    for name, m in rows:
        ab_rows.append(
            f"| {name} | {m['recall_high_freq']:.0%} | {m['recall_low_slow']:.0%} "
            f"| {m['recall_llm_browser']:.0%} | {m['recall_l4_cohort']:.0%} "
            f"| {m['overall_recall']:.1%} | {m['fpr']:.2%} | {m['request_disturb']:.2%} "
            f"| {m['request_catch_rate']:.0%} |"
        )
    ab_table = "\n".join([
        "| 策略 | 高频脚本 | 低频慢爬 | LLM浏览器(L3) | L4协同簇 | 总体召回 | 正常客户端误伤率 | 正常请求打扰率 | 爬虫请求挑战率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *ab_rows,
    ])

    stress_table = ""
    ablation_ms_table = ""
    ablation_ms_sentence = ""
    if ms is not None and ab_ms is not None:
        base_ms, adap_ms = ms["base"], ms["adaptive"]
        stress_table = "\n".join([
            f"| 情景（{len(seeds)} 个随机种子） | L4 最终召回均值 | 合并 Wilson 95% CI | 正常客户端误伤均值 | 正常请求打扰均值 |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| 基础 L4 协同簇 | {base_ms['l4_recall_mean']:.0%} | "
            f"{base_ms['l4_ci'][0]:.1%} – {base_ms['l4_ci'][1]:.1%} | {base_ms['fpr_mean']:.2%} | {base_ms['disturb_mean']:.2%} |",
            f"| 自适应 L4（拆小簇/轮换IP/降覆盖/拉长间隔） | {adap_ms['l4_recall_mean']:.0%} | "
            f"{adap_ms['l4_ci'][0]:.1%} – {adap_ms['l4_ci'][1]:.1%} | {adap_ms['fpr_mean']:.2%} | {adap_ms['disturb_mean']:.2%} |",
        ])
        ab_ms_rows = []
        for r in ab_ms:
            ab_ms_rows.append(
                f"| {r['name']} | {r['overall_recall_mean']:.1%} | "
                f"{r['overall_ci'][0]:.1%} – {r['overall_ci'][1]:.1%} | "
                f"{r['l3_recall_mean']:.1%} | {r['l3_ci'][0]:.1%} – {r['l3_ci'][1]:.1%} | "
                f"{r['l4_recall_mean']:.1%} | {r['l4_ci'][0]:.1%} – {r['l4_ci'][1]:.1%} | "
                f"{r['fpr_mean']:.2%} |"
            )
        ablation_ms_table = "\n".join([
            f"| 策略（{len(seeds)} 个随机种子） | 总体召回均值 | 总体 Wilson 95% CI | L3 召回均值 | L3 Wilson 95% CI | L4 召回均值 | L4 Wilson 95% CI | 误伤均值 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            *ab_ms_rows,
        ])
        ablation_ms_sentence = (
            f"- 多种子消融（seeds={seeds[0]}–{seeds[-1]}，共 {len(seeds)} 个）：五阶段总体召回均值依次为 "
            + " / ".join(f"{r['overall_recall_mean']:.1%}" for r in ab_ms)
            + "；合并 Wilson 95% CI 依次为 "
            + "、".join(f"{r['overall_ci'][0]:.1%}–{r['overall_ci'][1]:.1%}" for r in ab_ms)
            + "，说明阶段排序不是单次随机生成的偶然结果。"
            + (f" 其中最后阶段低频慢爬合并召回 {ab_ms[-1]['low_slow_recall_mean']:.1%}"
               f"（Wilson {ab_ms[-1]['low_slow_ci'][0]:.1%}–{ab_ms[-1]['low_slow_ci'][1]:.1%}），"
               "个别种子有低频慢爬的路径熵略高于 1.35 而漏过——单 seed 的 100% 不能当成稳定承诺。"
               if ab_ms[-1]["low_slow_recall_mean"] < 1.0 else "")
        )
        adaptive_sentence = (
            f"- 自适应压力：L4 看到规则后拆成 3/3/4 三个小作业组、每组只轮换 2 个 IP、单账号覆盖降到 10%、"
            f"间隔拉长到 12–25 秒并混入加购；{len(seeds)} 个种子下最终召回从 {base_ms['l4_recall_mean']:.0%} "
            f"降到 {adap_ms['l4_recall_mean']:.0%}（合并 Wilson 95% CI {adap_ms['l4_ci'][0]:.1%}–{adap_ms['l4_ci'][1]:.1%}），"
            "说明图簇证据依赖“可形成大簇”的假设，对手拆簇后必须靠设备、支付、令牌或水印补位"
        )
        multi_section = f"""### 五阶段消融的多种子稳定性

{ablation_ms_table}

### L4 自适应压力与多种子稳定性

{stress_table}

> 说明：多种子结果来自 seeds={seeds}；Wilson 区间按各 seed 命中数合并计算，而不是对均值再取区间。主表（seed={seed}）为单次可复现的精确数字，多种子表用于确认阶段结论的稳定性。自适应 L4 是教学模拟的“看到规则后拆簇”对手，不是真实 LLM/Agent 实测。"""
    else:
        adaptive_sentence = "- 已指定 --no-multi-seed：跳过多种子稳定性表。"
        multi_section = "> 已指定 --no-multi-seed：未运行多种子稳定性表。"

    last_name, last = rows[-1]
    st4 = rows[3][1]
    st2 = rows[1][1]
    body = f"""- 客户端 {len(feats)} 个（正常 {n_norm}，其中 5 个普通用户共享办公 NAT 出口；爬虫 {n_bot}：高频 10、低频慢爬 10、L3 LLM 浏览器 10、L4 协同簇 10），日志 {len(logs)} 条
- 仅滑动窗口限速（60 秒内 >15 次）：总体召回 {rows[0][1]['overall_recall']:.2%}，只有高频脚本被抓
- 加路径熵挑战（<1.35）：低频慢爬召回 {st2['recall_low_slow']:.0%}，L3 与 L4 仍为 0，正常客户端误伤率 {st2['fpr']:.2%}
- 到“+单账号任务级证据”阶段：L3 LLM 浏览器召回 {st4['recall_llm_browser']:.0%}，但 L4 协同簇召回仍为 {st4['recall_l4_cohort']:.0%}（单账号只覆盖 20%，顺序被打乱，且混入约 9.5% 加购）
- 再加“+跨账号图证据”（共享 IP 图簇 + 合并覆盖 {0.80:.2f} 阈值 + 簇内同步度 + 成员低覆盖占比）：L4 召回 {last['recall_l4_cohort']:.0%}，总体召回 {last['overall_recall']:.0%}，正常客户端误伤率 {last['fpr']:.2%}，正常请求打扰率 {last['request_disturb']:.2%}
- 办公 NAT 负对照（5 个正常用户共享 IP，簇合并覆盖 {_mean(feats, lambda f: f['cohort_coverage'], 'office'):.0%}，已超过 0.80 阈值）没有被图规则误伤：其簇同步度仅 {_mean(feats, lambda f: f['cohort_sync'], 'office'):.2f}，低于 0.70，说明图规则要求“合并覆盖 + 节奏同步 + 成员低覆盖”同时成立，不是见同 IP 高覆盖就抓；所有动作停在挑战/限速/转人工，不直接封禁
{ablation_ms_sentence}
{adaptive_sentence}
- 结论：合成数据上，5 阶段策略把 L3 与基础 L4 都抓到 100%，但 100% 只说明规则在当前 DGP 可分；自适应实验已经给出召回下降的反例，上线承诺应按下降后的结果写，并保留季度红队复测。

### 分型特征对比（seed={seed}）

{feat_table}

### 策略消融（5 阶段；均为客户端级挑战/限速/转人工，非直接封禁；seed={seed}）

{ab_table}

{multi_section}
"""
    write_report("lab09", "实验9 访问日志异常与反爬组合策略", [("结果", body)])
    print(body)


if __name__ == "__main__":
    main()

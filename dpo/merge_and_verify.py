#!/usr/bin/env python3
"""DPO 阶段一：合并赛道 1 + 赛道 2 人工盲审结果、逐字防篡改断言、分层 90/10 切分与统计报告。"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_DPO = ROOT / ".work" / "dpo"
JUDGE_DIR = WORK_DPO / "judge_batches"

T1_RAW_PATH = WORK_DPO / "track1_raw_rollouts.jsonl"
T1_PAIRS_PATH = WORK_DPO / "track1_antiloop.jsonl"
T2_RAW_PATH = WORK_DPO / "track2_raw_candidates.jsonl"
T2_BLIND_MAP_PATH = WORK_DPO / "track2_blind_map.json"
ROLLOUT_STATS_PATH = WORK_DPO / "rollout_stats.json"

TRAIN_OUT = WORK_DPO / "dpo_train.jsonl"
VAL_OUT = WORK_DPO / "dpo_val.jsonl"
REPORT_OUT = WORK_DPO / "dataset_report.json"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = (len(s) - 1) * p
    f = int(k)
    c = min(f + 1, len(s) - 1)
    if f == c:
        return s[f]
    return s[f] + (s[c] - s[f]) * (k - f)


def main() -> int:
    t1_raw_list = load_jsonl(T1_RAW_PATH)
    t1_raw = {r["prompt_id"]: r for r in t1_raw_list}
    t1_pairs_in = load_jsonl(T1_PAIRS_PATH)

    t2_raw_list = load_jsonl(T2_RAW_PATH)
    t2_raw = {r["prompt_id"]: r for r in t2_raw_list}
    blind_map = json.loads(T2_BLIND_MAP_PATH.read_text(encoding="utf-8"))

    verbatim_mismatch = 0
    merged: list[dict] = []

    # 1. 核验并收录赛道 1
    for p in t1_pairs_in:
        pid = p["prompt_id"]
        raw = t1_raw.get(pid)
        assert raw is not None, f"Missing raw rollout for {pid}"
        by_cfg = {r["cfg_name"]: r for r in raw["rollouts"]}
        c_raw = by_cfg.get(p["chosen_cfg"])
        r_raw = by_cfg.get(p["rejected_cfg"])
        if c_raw is None or r_raw is None or p["chosen"] != c_raw["text"] or p["rejected"] != r_raw["text"]:
            verbatim_mismatch += 1
            print(f"[MISMATCH] Track 1 {pid}", flush=True)
            continue

        ratio = c_raw["n_tokens"] / max(1, r_raw["n_tokens"])
        merged.append({
            "prompt_id": pid,
            "track": "track1",
            "genre": p["genre"],
            "author": p["author"],
            "form": p["form"],
            "category": p["category"],
            "tags": p["tags"],
            "prompt_body": p["prompt_body"],
            "prompt": p["prompt"],
            "chosen": c_raw["text"],
            "chosen_tokens": c_raw["n_tokens"],
            "chosen_source": c_raw["cfg_name"],
            "rejected": r_raw["text"],
            "rejected_tokens": r_raw["n_tokens"],
            "rejected_source": r_raw["cfg_name"],
            "len_ratio": round(ratio, 3),
            "reason": f"反局部复读配对 (bad_gap={p.get('bad_gap')}, rep={c_raw['rep']} vs {r_raw['rep']})",
        })

    # 2. 核验并收录赛道 2（6 批人工盲审结果）
    t2_judged_total = 0
    t2_kept = 0
    t2_skipped = 0
    t2_seen_pids = set()

    for b_idx in range(1, 7):
        j_path = JUDGE_DIR / f"judged_{b_idx:02d}.json"
        assert j_path.exists(), f"Missing judged batch file: {j_path}"
        data = json.loads(j_path.read_text(encoding="utf-8"))
        judgements = data.get("judgements", data if isinstance(data, list) else [])
        assert len(judgements) == 20, f"Expected 20 judgements in {j_path.name}, got {len(judgements)}"

        for j in judgements:
            t2_judged_total += 1
            pid = j["prompt_id"]
            assert pid not in t2_seen_pids, f"Duplicate judged prompt_id: {pid}"
            t2_seen_pids.add(pid)
            assert pid in t2_raw and pid in blind_map, f"Unknown prompt_id in judged file: {pid}"

            if j.get("skip", False):
                t2_skipped += 1
                continue

            c_bidx = int(j["chosen_idx"])
            r_bidx = int(j["rejected_idx"])
            reason = str(j.get("reason", "")).strip()
            assert 0 <= c_bidx <= 3 and 0 <= r_bidx <= 3 and c_bidx != r_bidx, f"Invalid indices for {pid}: {j}"
            assert len(reason) >= 10, f"Reason too short for {pid}: {reason!r}"

            order = blind_map[pid]  # blind_idx -> orig_idx
            c_orig = order[c_bidx]
            r_orig = order[r_bidx]
            raw = t2_raw[pid]
            c_raw = raw["candidates"][c_orig]
            r_raw = raw["candidates"][r_orig]

            # 若 judged 文件中携带了原文片段，额外做逐字校验；否则直接从 raw_candidates 提取并二次断言
            if "chosen_text" in j and j["chosen_text"] != c_raw["text"]:
                verbatim_mismatch += 1
                continue
            if "rejected_text" in j and j["rejected_text"] != r_raw["text"]:
                verbatim_mismatch += 1
                continue

            ratio = c_raw["n_tokens"] / max(1, r_raw["n_tokens"])
            merged.append({
                "prompt_id": pid,
                "track": "track2",
                "genre": raw["genre"],
                "author": raw["author"],
                "form": raw["form"],
                "category": raw["category"],
                "tags": raw["tags"],
                "prompt_body": raw["prompt_body"],
                "prompt": raw["prompt"],
                "chosen": c_raw["text"],
                "chosen_tokens": c_raw["n_tokens"],
                "chosen_source": f"{c_raw['cfg_name']}(blind={c_bidx})",
                "rejected": r_raw["text"],
                "rejected_tokens": r_raw["n_tokens"],
                "rejected_source": f"{r_raw['cfg_name']}(blind={r_bidx})",
                "len_ratio": round(ratio, 3),
                "reason": reason,
            })
            t2_kept += 1

    # 二次全局逐字一致性断言
    for item in merged:
        pid = item["prompt_id"]
        if item["track"] == "track1":
            valid_texts = {r["text"] for r in t1_raw[pid]["rollouts"]}
        else:
            valid_texts = {r["text"] for r in t2_raw[pid]["candidates"]}
        if item["chosen"] not in valid_texts or item["rejected"] not in valid_texts:
            verbatim_mismatch += 1

    assert verbatim_mismatch == 0, f"FATAL: verbatim_mismatch={verbatim_mismatch}"

    # 3. 按 (track, genre) 分层随机 90/10 切分
    rng = random.Random(20261224)
    strata: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for item in merged:
        strata[(item["track"], item["genre"])].append(item)

    train_set: list[dict] = []
    val_set: list[dict] = []
    for key in sorted(strata.keys()):
        bucket = list(strata[key])
        rng.shuffle(bucket)
        # 每层约 10%（至少在较大层留 1 条，总体接近 10%）
        n_val = max(1, round(len(bucket) * 0.10)) if len(bucket) >= 5 else 0
        val_set.extend(bucket[:n_val])
        train_set.extend(bucket[n_val:])

    # 打乱 train/val 顺序
    rng.shuffle(train_set)
    rng.shuffle(val_set)

    train_ids = {x["prompt_id"] for x in train_set}
    val_ids = {x["prompt_id"] for x in val_set}
    overlap = len(train_ids & val_ids)
    assert overlap == 0, f"FATAL: train/val overlap={overlap}"

    with TRAIN_OUT.open("w", encoding="utf-8") as f:
        for x in train_set:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with VAL_OUT.open("w", encoding="utf-8") as f:
        for x in val_set:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")

    # 4. 汇总统计指标
    c_lens = [x["chosen_tokens"] for x in merged]
    r_lens = [x["rejected_tokens"] for x in merged]
    ratios = [x["len_ratio"] for x in merged]
    in_band = sum(1 for r in ratios if 0.75 <= r <= 1.35)
    c_mean = sum(c_lens) / max(1, len(c_lens))
    r_mean = sum(r_lens) / max(1, len(r_lens))
    len_diff_pct = (c_mean - r_mean) / max(1e-6, r_mean) * 100.0

    # 赛道 2 温度来源分布（核验是否无意间偏向单一温度）
    t2_chosen_src = Counter(x["chosen_source"].split("(")[0] for x in merged if x["track"] == "track2")
    t2_rejected_src = Counter(x["rejected_source"].split("(")[0] for x in merged if x["track"] == "track2")

    rollout_stats = json.loads(ROLLOUT_STATS_PATH.read_text(encoding="utf-8")) if ROLLOUT_STATS_PATH.exists() else {}

    report = {
        "rollout_stats": rollout_stats,
        "counts": {
            "track1_pairs": sum(1 for x in merged if x["track"] == "track1"),
            "track2_judged_total": t2_judged_total,
            "track2_kept": t2_kept,
            "track2_skipped": t2_skipped,
            "merged_total": len(merged),
            "dpo_train": len(train_set),
            "dpo_val": len(val_set),
            "train_val_ratio": f"{len(train_set)}:{len(val_set)} ({len(train_set)/max(1,len(merged))*100:.1f}%/{len(val_set)/max(1,len(merged))*100:.1f}%)",
        },
        "integrity": {
            "verbatim_mismatch": verbatim_mismatch,
            "train_val_overlap": overlap,
        },
        "length_stats": {
            "chosen_mean_tokens": round(c_mean, 2),
            "rejected_mean_tokens": round(r_mean, 2),
            "len_diff_pct": round(len_diff_pct, 2),
            "ratio_min": round(min(ratios), 3) if ratios else 0.0,
            "ratio_p10": round(percentile(ratios, 0.10), 3),
            "ratio_median": round(percentile(ratios, 0.50), 3),
            "ratio_p90": round(percentile(ratios, 0.90), 3),
            "ratio_max": round(max(ratios), 3) if ratios else 0.0,
            "pairs_in_075_135": in_band,
            "pairs_in_075_135_pct": round(in_band / max(1, len(ratios)) * 100.0, 2),
        },
        "genre_counts_all": dict(Counter(x["genre"] for x in merged)),
        "genre_counts_train": dict(Counter(x["genre"] for x in train_set)),
        "genre_counts_val": dict(Counter(x["genre"] for x in val_set)),
        "category_counts_all": dict(Counter(x["category"] for x in merged)),
        "track2_temp_bias_check": {
            "chosen": dict(t2_chosen_src),
            "rejected": dict(t2_rejected_src),
        },
    }
    REPORT_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

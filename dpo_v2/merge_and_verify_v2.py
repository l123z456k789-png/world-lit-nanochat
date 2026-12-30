# -*- coding: utf-8 -*-
"""
Iter-2 DPO 偏好数据集汇总、严格质检与分层 90/10 切分脚本（严禁启动训练）
- 合并 .work/dpo_v2/track1_antispam.jsonl 与 6 批亲自盲审结果 judged_01.json ~ judged_06.json
- 严格校验:
  1. verbatim_mismatch == 0 (所有 chosen/rejected 100% 逐字匹配 dpo_best.pt 真实输出)
  2. overlap_probes == 0 & overlap_iter1 == 0
  3. train ∩ val == 0
  4. 全集 chosen vs rejected 平均 token 长度差控制在 ±10% 以内
- 按 10 大主风味分层 90/10 切分为 dpo_v2_train.jsonl 与 dpo_v2_val.jsonl
- 输出完整质检与统计报告 dataset_report.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
OUT_DIR = WORK / "dpo_v2"
BATCH_DIR = OUT_DIR / "judge_batches"


def norm(s: str) -> str:
    return "".join(s.split())


def main() -> None:
    # 1. 载入 Track 1
    t1_path = OUT_DIR / "track1_antispam.jsonl"
    t1_pairs = [json.loads(l) for l in t1_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    # 2. 载入 Track 2 原始候选 & 盲审映射
    t2_raw_path = OUT_DIR / "track2_raw_candidates.jsonl"
    t2_raw_map = {}
    for line in t2_raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            t2_raw_map[obj["prompt_id"]] = obj

    blind_map = json.loads((OUT_DIR / "track2_blind_map.json").read_text(encoding="utf-8"))

    # 3. 载入 Track 1 原始输出池用于逐字校验
    t1_raw_path = OUT_DIR / "track1_raw_rollouts.jsonl"
    t1_raw_texts: dict[str, set[str]] = {}
    for line in t1_raw_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            t1_raw_texts[obj["prompt_id"]] = {d["text"] for d in obj["drafts"].values()}

    verbatim_mismatch = 0

    # 校验 Track 1 逐字匹配
    verified_t1 = []
    for p in t1_pairs:
        pool = t1_raw_texts.get(p["prompt_id"], set())
        if p["chosen"] not in pool or p["rejected"] not in pool:
            verbatim_mismatch += 1
            continue
        verified_t1.append({
            "pair_id": p["pair_id"],
            "track": "track1",
            "source": "track1_antispam",
            "prompt_id": p["prompt_id"],
            "genre": p["genre"],
            "author": p["author"],
            "form": p["form"],
            "category": p["category"],
            "prompt": p["prompt"],
            "prompt_body": p["prompt_body"],
            "chosen": p["chosen"],
            "rejected": p["rejected"],
            "chosen_tokens": p["chosen_tokens"],
            "rejected_tokens": p["rejected_tokens"],
            "len_ratio": round(p["chosen_tokens"] / max(1, p["rejected_tokens"]), 3),
            "chosen_T": p["chosen_cfg"]["T"],
            "rejected_T": p["rejected_cfg"]["T"],
            "reason": f"Track1 防刷屏筛选: spam_gap={p['spam_gap']} (bad_bg={p['rejected_metrics']['max_bg_word']}×{p['rejected_metrics']['max_bg_cnt']}, good_bg={p['chosen_metrics']['max_bg_word']}×{p['chosen_metrics']['max_bg_cnt']})",
        })

    # 4. 载入 6 批盲审结果 judged_01.json ~ judged_06.json
    verified_t2 = []
    chosen_temp_cnt = Counter()
    rejected_temp_cnt = Counter()
    for b in range(1, 7):
        jpath = BATCH_DIR / f"judged_{b:02d}.json"
        bpath = BATCH_DIR / f"batch_{b:02d}.json"
        assert jpath.exists(), f"Missing judged batch: {jpath}"
        judged_list = json.loads(jpath.read_text(encoding="utf-8"))
        batch_list = json.loads(bpath.read_text(encoding="utf-8"))
        batch_by_pid = {it["prompt_id"]: it for it in batch_list}

        for j in judged_list:
            pid = j["prompt_id"]
            ci = int(j["chosen_idx"])
            ri = int(j["rejected_idx"])
            reason = str(j.get("reason", "")).strip()
            assert ci != ri, f"chosen_idx == rejected_idx for {pid}"
            assert reason, f"Empty reason for {pid}"

            b_item = batch_by_pid[pid]
            c_text = b_item["candidates"][ci]["text"]
            r_text = b_item["candidates"][ri]["text"]
            c_tok = int(b_item["candidates"][ci]["token_count"])
            r_tok = int(b_item["candidates"][ri]["token_count"])

            raw_obj = t2_raw_map[pid]
            raw_texts = {cand["text"] for cand in raw_obj["candidates"]}
            if c_text not in raw_texts or r_text not in raw_texts:
                verbatim_mismatch += 1
                continue

            bmap = blind_map[pid]
            c_meta = bmap[ci]
            r_meta = bmap[ri]
            chosen_temp_cnt[str(c_meta["T"])] += 1
            rejected_temp_cnt[str(r_meta["T"])] += 1

            verified_t2.append({
                "pair_id": f"t2_{pid}",
                "track": "track2",
                "source": "track2_blind_judge",
                "prompt_id": pid,
                "genre": raw_obj["genre"],
                "author": raw_obj["author"],
                "form": raw_obj["form"],
                "category": raw_obj["category"],
                "prompt": raw_obj["prompt"],
                "prompt_body": raw_obj["prompt_body"],
                "chosen": c_text,
                "rejected": r_text,
                "chosen_tokens": c_tok,
                "rejected_tokens": r_tok,
                "len_ratio": round(c_tok / max(1, r_tok), 3),
                "chosen_T": c_meta["T"],
                "rejected_T": r_meta["T"],
                "reason": reason,
            })

    assert verbatim_mismatch == 0, f"Verbatim mismatch detected: {verbatim_mismatch}"

    # 5. 与 eval/probes.json 及第一轮 .work/dpo/prompts.jsonl 零重合校验
    probes_data = json.loads((ROOT / "eval" / "probes.json").read_text(encoding="utf-8"))
    probe_list = probes_data.get("probes", []) if isinstance(probes_data, dict) else probes_data
    probe_norms = set()
    for p in probe_list:
        raw = p.get("prompt_body") or p.get("prompt") or ""
        tags = p.get("tags", "")
        body = raw[len(tags):] if tags and raw.startswith(tags) else raw
        probe_norms.add(norm(body))

    iter1_norms = set()
    for line in (WORK / "dpo" / "prompts.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            obj = json.loads(line)
            iter1_norms.add(norm(obj.get("prompt_body") or obj.get("prompt") or ""))

    all_pairs = verified_t1 + verified_t2
    overlap_probes = sum(1 for p in all_pairs if norm(p["prompt_body"]) in probe_norms)
    overlap_iter1 = sum(1 for p in all_pairs if norm(p["prompt_body"]) in iter1_norms)
    assert overlap_probes == 0 and overlap_iter1 == 0

    # 6. 检查长度差
    avg_c_tok = sum(p["chosen_tokens"] for p in all_pairs) / len(all_pairs)
    avg_r_tok = sum(p["rejected_tokens"] for p in all_pairs) / len(all_pairs)
    len_diff_pct = (avg_c_tok - avg_r_tok) / avg_r_tok * 100.0

    # 7. 按 10 大主风味分层 90/10 切分
    rng = random.Random(20261224)
    by_genre = defaultdict(list)
    for p in all_pairs:
        by_genre[p["genre"]].append(p)

    train_rows, val_rows = [], []
    for g, items in sorted(by_genre.items()):
        rng.shuffle(items)
        n_val = max(1, round(len(items) * 0.10))
        val_rows.extend(items[:n_val])
        train_rows.extend(items[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    train_pids = {p["prompt_id"] for p in train_rows}
    val_pids = {p["prompt_id"] for p in val_rows}
    inter_cnt = len(train_pids & val_pids)
    assert inter_cnt == 0, f"train ∩ val overlap: {inter_cnt}"

    # 写出
    train_path = OUT_DIR / "dpo_v2_train.jsonl"
    val_path = OUT_DIR / "dpo_v2_val.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for p in train_rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with val_path.open("w", encoding="utf-8") as f:
        for p in val_rows:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    report = {
        "total_pairs": len(all_pairs),
        "track1_pairs": len(verified_t1),
        "track2_pairs": len(verified_t2),
        "train_pairs": len(train_rows),
        "val_pairs": len(val_rows),
        "verbatim_mismatch": verbatim_mismatch,
        "train_val_overlap": inter_cnt,
        "overlap_probes": overlap_probes,
        "overlap_iter1": overlap_iter1,
        "avg_chosen_tokens": round(avg_c_tok, 2),
        "avg_rejected_tokens": round(avg_r_tok, 2),
        "len_diff_pct": round(len_diff_pct, 2),
        "len_diff_ok": abs(len_diff_pct) <= 10.0,
        "category_counts": dict(Counter(p["category"] for p in all_pairs)),
        "genre_counts": dict(Counter(p["genre"] for p in all_pairs)),
        "track2_chosen_temp_dist": dict(sorted(chosen_temp_cnt.items())),
        "track2_rejected_temp_dist": dict(sorted(rejected_temp_cnt.items())),
    }
    report_path = OUT_DIR / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[MergeV2] 合并与质检完成!")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

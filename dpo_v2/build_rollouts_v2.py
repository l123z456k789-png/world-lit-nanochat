# -*- coding: utf-8 -*-
"""
Iter-2 DPO On-Policy 采样脚本（严格只读 dpo_best.pt）
- Track 1 (120 题): 2 份无词频惩罚诱捕草稿 + 2 份高质量干净草稿 -> 筛选 110~120 对抗刷屏/防循环偏好对
- Track 2 (120 题): 4 路不同温度草稿 (T=0.72/0.80/0.88/0.96, rep=1.22, freq=0.28, ngram=4) -> 匿名打乱切分 6 批盲审包
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
OUT_DIR = WORK / "dpo_v2"
BATCH_DIR = OUT_DIR / "judge_batches"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BATCH_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(WORK / "tmp"))
os.environ.setdefault("TEMP", str(WORK / "tmp"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from app.inference_engine import GenerateParams, InferenceEngine

STOP_CHARS = set("的了是我他她你在不这那有说大道个就都也来去到和着过里中上下得地之其以于而与及为对向把被给让从")
PUNCT_SPLIT_RE = re.compile(r"[\s，。！？、“”‘’：；……—（）《》【】『』「」·,\.!?;:'\"()\[\]{}<>\-_=+*/\\|~`^]+")
ARTIFACT_RE = re.compile(r"(?:\ufffd|http://|https://|www\.|\.com|\.cn|公众号|QQ群|书友群|盗版|求月票|求收藏|求推荐|未完待续|章节报错|手机阅读)", re.I)


def build_stop_token_ids(engine: InferenceEngine) -> set[int]:
    stop_ids = set(engine.freq_skip_ids)
    for tid in range(engine.tokenizer.get_vocab_size()):
        if tid in stop_ids:
            continue
        s = engine.tokenizer.decode([tid], skip_special_tokens=False).strip()
        if not s:
            stop_ids.add(tid)
            continue
        if all(ch in STOP_CHARS for ch in s):
            stop_ids.add(tid)
    return stop_ids


def compute_spam_metrics(text: str, token_ids: List[int], stop_token_ids: set[int]) -> dict:
    # 1. token 级非标点非虚词频次
    content_tids = [t for t in token_ids if t not in stop_token_ids]
    tid_counts = Counter(content_tids)
    max_tok_cnt = max(tid_counts.values()) if tid_counts else 0
    top3_tok_sum = sum(c for _, c in tid_counts.most_common(3))
    top3_ratio = (top3_tok_sum / len(content_tids)) if content_tids else 0.0

    # 2. 字符级 2-gram 实词频次与 4-gram 重复率
    chunks = [c for c in PUNCT_SPLIT_RE.split(text) if c]
    bg_counts = Counter()
    for seg in chunks:
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if bg[0] in STOP_CHARS and bg[1] in STOP_CHARS:
                continue
            bg_counts[bg] += 1
    top_bg_word, max_bg_cnt = bg_counts.most_common(1)[0] if bg_counts else ("", 0)
    top3_bg_sum = sum(c for _, c in bg_counts.most_common(3))
    total_bg = sum(bg_counts.values())
    top3_bg_ratio = (top3_bg_sum / total_bg) if total_bg > 0 else 0.0

    compact = "".join(chunks)
    if len(compact) >= 4:
        ng4 = [compact[i : i + 4] for i in range(len(compact) - 3)]
        unique_ng4 = len(set(ng4))
        ngram4_rep = 1.0 - unique_ng4 / len(ng4)
    else:
        ngram4_rep = 0.0

    # 连续相同字检测
    has_char_loop = bool(re.search(r"(.)\1{3,}", text))
    # 标点缺失检测（超长无标点）
    max_no_punct_len = max((len(c) for c in chunks), default=0)
    has_artifact = bool(ARTIFACT_RE.search(text))

    # 综合刷屏/复读惩罚分（越高越差）
    spam_score = (
        max(0, max_tok_cnt - 2) * 0.35
        + max(0, max_bg_cnt - 2) * 0.40
        + top3_ratio * 2.5
        + top3_bg_ratio * 1.8
        + ngram4_rep * 6.0
        + (1.5 if has_char_loop else 0.0)
        + (2.5 if has_artifact else 0.0)
        + (1.0 if max_no_punct_len >= 60 else 0.0)
    )

    return {
        "max_tok_cnt": int(max_tok_cnt),
        "top3_ratio": round(top3_ratio, 4),
        "max_bg_word": top_bg_word,
        "max_bg_cnt": int(max_bg_cnt),
        "top3_bg_ratio": round(top3_bg_ratio, 4),
        "ngram4_rep": round(ngram4_rep, 4),
        "has_char_loop": has_char_loop,
        "max_no_punct_len": int(max_no_punct_len),
        "has_artifact": has_artifact,
        "spam_score": round(spam_score, 4),
    }


def generate_batch_exact(
    engine: InferenceEngine,
    items: List[dict],
) -> List[dict]:
    """
    对一批【相同 prompt_ids 长度】的采样任务做零 padding 并行前向传播（100% 精确因果语义，与单条推理等价）。
    每项 item 含: prompt_ids, T, rep, freq, ngram, max_new_tokens, seed
    """
    model = engine.model
    assert model is not None
    device = engine.device
    seq_len = model.config.sequence_len
    eos_id = engine.eos_id
    special_ids = engine.special_ids
    freq_skip_ids = engine.freq_skip_ids

    bsz = len(items)
    max_steps = max(it["max_new_tokens"] for it in items)
    idx = torch.tensor([it["prompt_ids"] for it in items], dtype=torch.long, device=device)

    all_ids: List[List[int]] = [list(it["prompt_ids"]) for it in items]
    gen_ids: List[List[int]] = [[] for _ in items]
    finished = [False] * bsz
    reasons = ["length"] * bsz
    generators = []
    for it in items:
        g = torch.Generator(device=device)
        g.manual_seed(int(it["seed"]))
        generators.append(g)

    # 向量化前向 + 逐样本施加与推理引擎完全一致的 freq / rep / ngram / top_k / top_p 采样
    from app.inference_engine import (
        _apply_frequency_penalty,
        _apply_no_repeat_ngram,
        _apply_repetition_penalty,
        _sample_next_token,
    )

    with torch.inference_mode():
        for step in range(max_steps):
            if all(finished):
                break
            idx_cond = idx[:, -seq_len:]
            batch_logits = model(idx_cond)[:, -1, :].float()  # [B, V]
            next_toks = [eos_id] * bsz

            for bi, it in enumerate(items):
                if finished[bi] or step >= it["max_new_tokens"]:
                    finished[bi] = True
                    continue
                logits = batch_logits[bi]
                if it["freq"] > 0.0:
                    logits = _apply_frequency_penalty(
                        logits, gen_ids[bi], it["freq"], freq_skip_ids, window=160
                    )
                if it["rep"] > 1.0:
                    logits = _apply_repetition_penalty(
                        logits, all_ids[bi], it["rep"], special_ids, window=256
                    )
                if it["ngram"] >= 2:
                    logits = _apply_no_repeat_ngram(
                        logits, all_ids[bi], it["ngram"], special_ids, window=512
                    )
                nt = _sample_next_token(
                    logits,
                    temperature=it["T"],
                    top_k=40,
                    top_p=0.90,
                    generator=generators[bi],
                )
                if nt == eos_id:
                    finished[bi] = True
                    reasons[bi] = "eos"
                else:
                    gen_ids[bi].append(nt)
                    all_ids[bi].append(nt)
                    next_toks[bi] = nt

            next_col = torch.tensor(next_toks, dtype=torch.long, device=device).unsqueeze(1)
            idx = torch.cat([idx, next_col], dim=1)
            if idx.size(1) > seq_len:
                idx = idx[:, -seq_len:]

    out = []
    for bi, it in enumerate(items):
        tids = gen_ids[bi]
        text = engine.tokenizer.decode(tids, skip_special_tokens=False) if tids else ""
        out.append({
            "text": text,
            "token_count": len(tids),
            "token_ids": tids,
            "stopped_reason": reasons[bi],
            "cfg": {
                "T": it["T"],
                "rep": it["rep"],
                "freq": it["freq"],
                "ngram": it["ngram"],
                "seed": it["seed"],
                "max_new_tokens": it["max_new_tokens"],
            },
        })
    return out


def main() -> None:
    t0 = time.perf_counter()
    prompts_path = OUT_DIR / "prompts.jsonl"
    rows = [json.loads(l) for l in prompts_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t1_rows = [r for r in rows if r["track"] == "track1"]
    t2_rows = [r for r in rows if r["track"] == "track2"]
    print(f"[RolloutsV2] 载入题库: track1={len(t1_rows)}, track2={len(t2_rows)}")

    engine = InferenceEngine(default_ckpt="dpo_best.pt")
    assert engine.current_ckpt_id == "dpo_best.pt", f"Expected dpo_best.pt, got {engine.current_ckpt_id}"
    stop_tids = build_stop_token_ids(engine)
    print(f"[RolloutsV2] 模型就绪: {engine.current_ckpt_id} | stop_tids={len(stop_tids)}")

    # ==================== Track 1 ====================
    print("[RolloutsV2] 开始采样 Track 1 (120 题 x 4 草稿 = 480 条)...")
    t1_raw_path = OUT_DIR / "track1_raw_rollouts.jsonl"
    t1_pairs_path = OUT_DIR / "track1_antispam.jsonl"
    t1_pairs: List[dict] = []
    t1_raw_all: List[dict] = []

    t1_cfgs = [
        ("bad_a", 0.80, 1.08, 0.00, 0),
        ("bad_b", 0.82, 1.20, 0.00, 4),
        ("good_a", 0.78, 1.24, 0.35, 4),
        ("good_b", 0.78, 1.24, 0.35, 4),
    ]

    for i, row in enumerate(t1_rows):
        base_seed = 20000 + i * 17
        prompt_ids = list(engine.tokenizer.encode(row["prompt"]).ids)
        batch_items = [
            {
                "prompt_ids": prompt_ids,
                "T": temp,
                "rep": rep,
                "freq": freq,
                "ngram": ng,
                "max_new_tokens": 160,
                "seed": base_seed + k,
            }
            for k, (tag, temp, rep, freq, ng) in enumerate(t1_cfgs)
        ]
        batch_res = generate_batch_exact(engine, batch_items)
        drafts = {}
        for k, (tag, temp, rep, freq, ng) in enumerate(t1_cfgs):
            res = batch_res[k]
            m = compute_spam_metrics(res["text"], res["token_ids"], stop_tids)
            drafts[tag] = {
                "text": res["text"],
                "token_count": res["token_count"],
                "stopped_reason": res["stopped_reason"],
                "cfg": res["cfg"],
                "metrics": m,
            }

        t1_raw_all.append({
            "prompt_id": row["prompt_id"],
            "genre": row["genre"],
            "author": row["author"],
            "form": row["form"],
            "category": row["category"],
            "prompt": row["prompt"],
            "prompt_body": row["prompt_body"],
            "drafts": drafts,
        })

        # 选择最干净 good 与最刷屏/循环 bad
        good_cands = [drafts["good_a"], drafts["good_b"]]
        bad_cands = [drafts["bad_a"], drafts["bad_b"]]

        # 过滤过短或空文本
        valid_good = [c for c in good_cands if c["token_count"] >= 60 and not c["metrics"]["has_artifact"]]
        valid_bad = [c for c in bad_cands if c["token_count"] >= 60]
        if not valid_good or not valid_bad:
            continue

        # 按长度比 [0.75, 1.35] 找最优 (chosen, rejected) 组合，最大化 (bad_score - good_score)
        best_combo = None
        best_gap = -1e9
        for g in valid_good:
            for b in valid_bad:
                ratio = g["token_count"] / max(1, b["token_count"])
                if not (0.75 <= ratio <= 1.35):
                    continue
                if g["text"] == b["text"]:
                    continue
                gap = b["metrics"]["spam_score"] - g["metrics"]["spam_score"]
                if gap > best_gap:
                    best_gap = gap
                    best_combo = (g, b, ratio)

        if best_combo is None:
            continue
        g, b, ratio = best_combo
        bm, gm = b["metrics"], g["metrics"]

        # 确保 rejected 确实存在更明显的刷屏/复读/语病劣势，且 chosen 相对干净
        has_clear_bad = (
            bm["max_tok_cnt"] >= gm["max_tok_cnt"] + 1
            or bm["max_bg_cnt"] >= gm["max_bg_cnt"] + 1
            or bm["ngram4_rep"] > gm["ngram4_rep"] + 0.02
            or bm["has_char_loop"]
            or bm["has_artifact"]
            or (bm["spam_score"] - gm["spam_score"]) >= 0.25
        )
        if has_clear_bad and (bm["spam_score"] - gm["spam_score"]) > 0.05:
            t1_pairs.append({
                "pair_id": f"t1_{row['prompt_id']}",
                "track": "track1",
                "source": "track1_antispam",
                "prompt_id": row["prompt_id"],
                "genre": row["genre"],
                "author": row["author"],
                "form": row["form"],
                "category": row["category"],
                "prompt": row["prompt"],
                "prompt_body": row["prompt_body"],
                "chosen": g["text"],
                "rejected": b["text"],
                "chosen_tokens": g["token_count"],
                "rejected_tokens": b["token_count"],
                "len_ratio": round(ratio, 3),
                "chosen_cfg": g["cfg"],
                "rejected_cfg": b["cfg"],
                "chosen_metrics": gm,
                "rejected_metrics": bm,
                "spam_gap": round(bm["spam_score"] - gm["spam_score"], 4),
            })

        if (i + 1) % 20 == 0 or (i + 1) == len(t1_rows):
            print(f"  [Track1] {i + 1}/{len(t1_rows)} 完成 | 当前保留 {len(t1_pairs)} 对 | 耗时 {time.perf_counter()-t0:.1f}s")

    with t1_raw_path.open("w", encoding="utf-8") as f:
        for item in t1_raw_all:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    with t1_pairs_path.open("w", encoding="utf-8") as f:
        for item in t1_pairs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[RolloutsV2] Track 1 保存完毕: {len(t1_pairs)} 对 -> {t1_pairs_path}")

    # ==================== Track 2 ====================
    print("[RolloutsV2] 开始采样 Track 2 (120 题 x 4 路温度 = 480 条)...")
    temps = [0.72, 0.80, 0.88, 0.96]
    t2_raw_path = OUT_DIR / "track2_raw_candidates.jsonl"
    t2_map_path = OUT_DIR / "track2_blind_map.json"
    rng = random.Random(20261224)

    t2_raw_all: List[dict] = []
    blind_map: Dict[str, List[dict]] = {}
    judge_items: List[dict] = []

    for i, row in enumerate(t2_rows):
        base_seed = 40000 + i * 29
        prompt_ids = list(engine.tokenizer.encode(row["prompt"]).ids)
        batch_items = [
            {
                "prompt_ids": prompt_ids,
                "T": temp,
                "rep": 1.22,
                "freq": 0.28,
                "ngram": 4,
                "max_new_tokens": 160,
                "seed": base_seed + k,
            }
            for k, temp in enumerate(temps)
        ]
        batch_res = generate_batch_exact(engine, batch_items)
        cands = []
        for k, temp in enumerate(temps):
            res = batch_res[k]
            m = compute_spam_metrics(res["text"], res["token_ids"], stop_tids)
            cands.append({
                "orig_idx": k,
                "T": temp,
                "cfg": res["cfg"],
                "text": res["text"],
                "token_count": res["token_count"],
                "stopped_reason": res["stopped_reason"],
                "metrics": m,
            })

        # 匿名打乱顺序
        order = list(range(len(cands)))
        rng.shuffle(order)
        shuffled = []
        mapping = []
        for anon_idx, orig_i in enumerate(order):
            c = cands[orig_i]
            shuffled.append({
                "idx": anon_idx,
                "text": c["text"],
                "token_count": c["token_count"],
            })
            mapping.append({
                "anon_idx": anon_idx,
                "orig_idx": orig_i,
                "T": c["T"],
                "cfg": c["cfg"],
                "token_count": c["token_count"],
                "metrics": c["metrics"],
            })

        t2_raw_all.append({
            "prompt_id": row["prompt_id"],
            "genre": row["genre"],
            "author": row["author"],
            "form": row["form"],
            "category": row["category"],
            "prompt": row["prompt"],
            "prompt_body": row["prompt_body"],
            "candidates": cands,
        })
        blind_map[row["prompt_id"]] = mapping
        judge_items.append({
            "prompt_id": row["prompt_id"],
            "genre": row["genre"],
            "author": row["author"],
            "form": row["form"],
            "category": row["category"],
            "prompt_body": row["prompt_body"],
            "candidates": shuffled,
        })

        if (i + 1) % 20 == 0 or (i + 1) == len(t2_rows):
            print(f"  [Track2] {i + 1}/{len(t2_rows)} 完成 | 耗时 {time.perf_counter()-t0:.1f}s")

    with t2_raw_path.open("w", encoding="utf-8") as f:
        for item in t2_raw_all:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    t2_map_path.write_text(json.dumps(blind_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # 切分为 6 批，每批 20 题
    for b in range(6):
        chunk = judge_items[b * 20 : (b + 1) * 20]
        batch_path = BATCH_DIR / f"batch_{b + 1:02d}.json"
        batch_path.write_text(json.dumps(chunk, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "ckpt": engine.current_ckpt_id,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "track1_prompts": len(t1_rows),
        "track1_pairs_kept": len(t1_pairs),
        "track2_prompts": len(t2_rows),
        "track2_batches": 6,
    }
    (OUT_DIR / "rollout_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[RolloutsV2] 全部完成! 统计: {json.dumps(stats, ensure_ascii=False)}")


if __name__ == "__main__":
    main()

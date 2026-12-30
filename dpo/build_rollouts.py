#!/usr/bin/env python3
"""DPO 阶段一：为赛道 1（反复读）和赛道 2（文学审美盲审）生成 100% On-Policy 推理草稿。

严格约束：
- 只读加载 best_val.pt（bfloat16 + torch.inference_mode()）；
- 所有临时/缓存目录指向 D:\\My GPT\\world-lit-nanochat\\.work\\，C 盘零写入；
- 同 prompt 多条采样走等长无 padding [B, T] 并行 forward，精确等价于单路推理；
- 原始推理输出完整存档，绝不做任何文本修改或润色；
- 赛道 1 仅基于客观复读指标 + 长度比 (0.75~1.35) 自动配对；
- 赛道 2 仅存档 4 路原始草稿并随机打乱匿名切分为 batch_01..06.json，严禁任何启发式自动打分。
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_DPO = ROOT / ".work" / "dpo"
TMP_DIR = ROOT / ".work" / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
WORK_DPO.mkdir(parents=True, exist_ok=True)

# 确保 C 盘零写入
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".work" / "torch_cache"))
os.environ.setdefault("HF_HOME", str(ROOT / ".work" / "hf_home"))

sys.path.insert(0, str(ROOT))

import torch
from app.inference_engine import (
    InferenceEngine,
    _apply_no_repeat_ngram,
    _apply_repetition_penalty,
    _sample_next_token,
)

PROMPTS_PATH = WORK_DPO / "prompts.jsonl"
T1_RAW_PATH = WORK_DPO / "track1_raw_rollouts.jsonl"
T1_PAIRS_PATH = WORK_DPO / "track1_antiloop.jsonl"
T2_RAW_PATH = WORK_DPO / "track2_raw_candidates.jsonl"
T2_BLIND_MAP_PATH = WORK_DPO / "track2_blind_map.json"
JUDGE_DIR = WORK_DPO / "judge_batches"
STATS_PATH = WORK_DPO / "rollout_stats.json"


def batched_generate(
    engine: InferenceEngine,
    prompt_str: str,
    configs: list[dict],
    max_new_tokens: int = 160,
    stop_on_eos: bool = True,
    repetition_window: int = 256,
) -> list[dict]:
    """对同一个 prompt 并行运行多组采样配置（等长前缀无 padding mask）。"""
    model = engine.model
    assert model is not None
    tokenizer = engine.tokenizer
    eos_id = engine.eos_id
    special_ids = engine.special_ids
    seq_len = int(getattr(model, "seq_len", 1024))
    device = engine.device

    prompt_ids = tokenizer.encode(prompt_str).ids
    B = len(configs)
    idx = torch.tensor([prompt_ids for _ in range(B)], dtype=torch.long, device=device)

    all_ids = [list(prompt_ids) for _ in range(B)]
    gen_ids: list[list[int]] = [[] for _ in range(B)]
    finished = [False] * B
    stop_reasons = ["length"] * B

    generators = []
    for cfg in configs:
        g = torch.Generator(device=device)
        g.manual_seed(int(cfg["seed"]))
        generators.append(g)

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            if all(finished):
                break

            idx_cond = idx[:, -seq_len:]
            logits_batch = model(idx_cond)[:, -1, :].float()  # [B, V]

            next_tokens = []
            for i, cfg in enumerate(configs):
                if finished[i]:
                    next_tokens.append(eos_id)
                    continue

                logits = logits_batch[i]
                if not stop_on_eos:
                    logits = logits.clone()
                    logits[eos_id] = -float("inf")

                rep = float(cfg["rep"])
                if rep > 1.0:
                    logits = _apply_repetition_penalty(
                        logits,
                        all_ids[i],
                        rep,
                        special_ids,
                        window=repetition_window,
                    )

                ng = int(cfg["ngram"])
                if ng >= 2:
                    logits = _apply_no_repeat_ngram(
                        logits,
                        all_ids[i],
                        ng,
                        special_ids,
                        window=512,
                    )

                nt = _sample_next_token(
                    logits,
                    temperature=float(cfg["temperature"]),
                    top_k=int(cfg.get("top_k", 40)),
                    top_p=float(cfg.get("top_p", 0.90)),
                    generator=generators[i],
                )
                next_tokens.append(nt)

                if nt == eos_id and stop_on_eos:
                    finished[i] = True
                    stop_reasons[i] = "eos"
                else:
                    gen_ids[i].append(nt)
                    all_ids[i].append(nt)

            next_col = torch.tensor(next_tokens, dtype=torch.long, device=device).unsqueeze(1)
            idx = torch.cat([idx, next_col], dim=1)

    results = []
    for i, cfg in enumerate(configs):
        text = tokenizer.decode(gen_ids[i], skip_special_tokens=True)
        results.append({
            "cfg_name": cfg["name"],
            "temperature": cfg["temperature"],
            "rep": cfg["rep"],
            "ngram": cfg["ngram"],
            "top_p": cfg.get("top_p", 0.90),
            "top_k": cfg.get("top_k", 40),
            "seed": cfg["seed"],
            "n_tokens": len(gen_ids[i]),
            "stop_reason": stop_reasons[i],
            "text": text,
        })
    return results


def repetition_metrics(text: str, n_tokens: int) -> dict:
    """赛道 1 专用客观复读指标：计算字符级 n-gram 重复率与连续循环次数。"""
    t = text.strip()
    if len(t) < 20:
        return {
            "char_len": len(t),
            "ngram4_dup_rate": 0.0,
            "ngram6_dup_rate": 0.0,
            "ngram10_dup_rate": 0.0,
            "max_phrase_count": 0,
            "max_consec_repeat": 0,
            "bad_score": 1.0 if len(t) < 20 else 0.0,
            "is_loopy": False,
        }

    def dup_rate(n: int) -> tuple[float, int]:
        if len(t) < n:
            return 0.0, 0
        gs = [t[i : i + n] for i in range(len(t) - n + 1)]
        c = Counter(gs)
        dups = sum(v - 1 for v in c.values() if v > 1)
        return dups / max(1, len(gs)), max(c.values())

    r4, m4 = dup_rate(4)
    r6, m6 = dup_rate(6)
    r10, m10 = dup_rate(10)

    # 检查连续重复子串（长度 2..20 连续出现 >=2 次）
    max_consec = 0
    for span in range(2, min(22, len(t) // 2 + 1)):
        for i in range(0, len(t) - 2 * span + 1):
            pat = t[i : i + span]
            if pat.strip() == "":
                continue
            cnt = 1
            j = i + span
            while j + span <= len(t) and t[j : j + span] == pat:
                cnt += 1
                j += span
            if cnt >= 2 and span * cnt > max_consec:
                max_consec = span * cnt

    # 检查是否有明显复读/车轱辘
    is_loopy = (
        r6 >= 0.08
        or r10 >= 0.04
        or m6 >= 3
        or max_consec >= 8
        or (n_tokens < 45 and len(t) < 60)
    )
    bad_score = 3.0 * r6 + 4.0 * r10 + 1.5 * r4 + 0.05 * max(0, m6 - 1) + 0.03 * max_consec
    return {
        "char_len": len(t),
        "ngram4_dup_rate": round(r4, 4),
        "ngram6_dup_rate": round(r6, 4),
        "ngram10_dup_rate": round(r10, 4),
        "max_phrase_count": m6,
        "max_consec_repeat": max_consec,
        "bad_score": round(bad_score, 4),
        "is_loopy": is_loopy,
    }


def main() -> int:
    t0 = time.perf_counter()
    prompts = [json.loads(line) for line in PROMPTS_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    t1_prompts = [p for p in prompts if p["track"] == "track1"]
    t2_prompts = [p for p in prompts if p["track"] == "track2"]
    print(f"Loaded {len(prompts)} prompts (track1={len(t1_prompts)}, track2={len(t2_prompts)})", flush=True)

    engine = InferenceEngine()
    meta = engine.load_checkpoint("best_val.pt")
    print(f"Loaded best_val.pt: step={meta.get('step')}, val_bpb={meta.get('val_bpb')}", flush=True)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    total_tokens = 0
    t1_start = time.perf_counter()

    # ==================== TRACK 1: 反复读 / 反车轱辘 ====================
    t1_raw_records = []
    t1_pairs = []
    t1_skipped = 0
    t1_resampled = 0

    for idx_p, p in enumerate(t1_prompts, 1):
        base_seed = 100000 + idx_p * 17
        cfgs = [
            {"name": "bare_0", "temperature": 0.80, "rep": 1.00, "ngram": 0, "top_k": 40, "top_p": 0.92, "seed": base_seed + 1},
            {"name": "bare_1", "temperature": 0.80, "rep": 1.00, "ngram": 0, "top_k": 40, "top_p": 0.92, "seed": base_seed + 2},
            {"name": "clean_0", "temperature": 0.78, "rep": 1.24, "ngram": 4, "top_k": 40, "top_p": 0.90, "seed": base_seed + 3},
            {"name": "clean_1", "temperature": 0.78, "rep": 1.24, "ngram": 4, "top_k": 40, "top_p": 0.90, "seed": base_seed + 4},
        ]
        outs = batched_generate(engine, p["prompt"], cfgs, max_new_tokens=160, stop_on_eos=True)
        for o in outs:
            o["metrics"] = repetition_metrics(o["text"], o["n_tokens"])
            total_tokens += o["n_tokens"]

        bares = [o for o in outs if o["cfg_name"].startswith("bare_")]
        cleans = [o for o in outs if o["cfg_name"].startswith("clean_")]

        # 若两份裸采样都没有明显复读毛病，按规则补采 1 次 (T=0.75, rep=1.00, ngram=0)
        if not any(b["metrics"]["is_loopy"] for b in bares):
            t1_resampled += 1
            extra_cfgs = [
                {"name": "bare_2", "temperature": 0.75, "rep": 1.00, "ngram": 0, "top_k": 40, "top_p": 0.90, "seed": base_seed + 5},
            ]
            extra = batched_generate(engine, p["prompt"], extra_cfgs, max_new_tokens=160, stop_on_eos=True)
            extra[0]["metrics"] = repetition_metrics(extra[0]["text"], extra[0]["n_tokens"])
            total_tokens += extra[0]["n_tokens"]
            outs.append(extra[0])
            bares.append(extra[0])

        t1_raw_records.append({
            "prompt_id": p["prompt_id"],
            "genre": p["genre"],
            "author": p["author"],
            "form": p["form"],
            "category": p["category"],
            "tags": p["tags"],
            "prompt_body": p["prompt_body"],
            "prompt": p["prompt"],
            "rollouts": outs,
        })

        # 选出满足清晰质量差 + 长度比 0.75~1.35 的最佳配对
        best_pair = None
        best_gap = -1.0
        for c in cleans:
            if c["n_tokens"] < 90 or c["metrics"]["is_loopy"]:
                continue
            for b in bares:
                if not b["metrics"]["is_loopy"]:
                    continue
                if b["n_tokens"] < 70:
                    continue
                ratio = c["n_tokens"] / max(1, b["n_tokens"])
                if not (0.75 <= ratio <= 1.35):
                    continue
                gap = b["metrics"]["bad_score"] - c["metrics"]["bad_score"]
                if gap >= 0.12 and gap > best_gap:
                    best_gap = gap
                    best_pair = (c, b, ratio, gap)

        if best_pair is not None:
            c, b, ratio, gap = best_pair
            t1_pairs.append({
                "prompt_id": p["prompt_id"],
                "track": "track1",
                "genre": p["genre"],
                "author": p["author"],
                "form": p["form"],
                "category": p["category"],
                "tags": p["tags"],
                "prompt_body": p["prompt_body"],
                "prompt": p["prompt"],
                "chosen": c["text"],
                "chosen_tokens": c["n_tokens"],
                "chosen_cfg": c["cfg_name"],
                "chosen_metrics": c["metrics"],
                "rejected": b["text"],
                "rejected_tokens": b["n_tokens"],
                "rejected_cfg": b["cfg_name"],
                "rejected_metrics": b["metrics"],
                "len_ratio": round(ratio, 3),
                "bad_gap": round(gap, 4),
            })
        else:
            t1_skipped += 1

        if idx_p % 20 == 0 or idx_p == len(t1_prompts):
            elapsed = time.perf_counter() - t1_start
            print(f"[Track 1] {idx_p}/{len(t1_prompts)} done | pairs={len(t1_pairs)} skipped={t1_skipped} resampled={t1_resampled} | {elapsed:.1f}s", flush=True)

    with T1_RAW_PATH.open("w", encoding="utf-8") as f:
        for r in t1_raw_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with T1_PAIRS_PATH.open("w", encoding="utf-8") as f:
        for r in t1_pairs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    t1_elapsed = time.perf_counter() - t1_start

    # ==================== TRACK 2: 4 路多样化候选草稿 ====================
    t2_start = time.perf_counter()
    t2_raw_records = []
    blind_items = []
    blind_map = {}
    rng = random.Random(20261224)

    for idx_p, p in enumerate(t2_prompts, 1):
        base_seed = 200000 + idx_p * 19
        cfgs = [
            {"name": "cand_t68", "temperature": 0.68, "rep": 1.18, "ngram": 4, "top_k": 40, "top_p": 0.90, "seed": base_seed + 1},
            {"name": "cand_t78", "temperature": 0.78, "rep": 1.20, "ngram": 4, "top_k": 40, "top_p": 0.90, "seed": base_seed + 2},
            {"name": "cand_t88", "temperature": 0.88, "rep": 1.20, "ngram": 4, "top_k": 45, "top_p": 0.92, "seed": base_seed + 3},
            {"name": "cand_t96", "temperature": 0.96, "rep": 1.22, "ngram": 4, "top_k": 50, "top_p": 0.94, "seed": base_seed + 4},
        ]
        outs = batched_generate(engine, p["prompt"], cfgs, max_new_tokens=160, stop_on_eos=True)
        for o in outs:
            total_tokens += o["n_tokens"]

        t2_raw_records.append({
            "prompt_id": p["prompt_id"],
            "genre": p["genre"],
            "author": p["author"],
            "form": p["form"],
            "category": p["category"],
            "tags": p["tags"],
            "prompt_body": p["prompt_body"],
            "prompt": p["prompt"],
            "candidates": outs,
        })

        # 随机打乱顺序形成真正的盲审视图（隐藏温度/cfg_name）
        order = [0, 1, 2, 3]
        rng.shuffle(order)
        blind_map[p["prompt_id"]] = order  # blind_idx -> orig_idx
        blind_cands = []
        for blind_idx, orig_idx in enumerate(order):
            o = outs[orig_idx]
            blind_cands.append({
                "idx": blind_idx,
                "n_tokens": o["n_tokens"],
                "text": o["text"],
            })

        blind_items.append({
            "prompt_id": p["prompt_id"],
            "genre": p["genre"],
            "author": p["author"],
            "form": p["form"],
            "category": p["category"],
            "prompt_body": p["prompt_body"],
            "candidates": blind_cands,
        })

        if idx_p % 20 == 0 or idx_p == len(t2_prompts):
            elapsed = time.perf_counter() - t2_start
            print(f"[Track 2] {idx_p}/{len(t2_prompts)} done | {elapsed:.1f}s", flush=True)

    with T2_RAW_PATH.open("w", encoding="utf-8") as f:
        for r in t2_raw_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    T2_BLIND_MAP_PATH.write_text(json.dumps(blind_map, ensure_ascii=False, indent=2), encoding="utf-8")

    # 切分为 6 个匿名盲审批次 (每批 20 题)
    JUDGE_DIR.mkdir(parents=True, exist_ok=True)
    for b_idx in range(6):
        chunk = blind_items[b_idx * 20 : (b_idx + 1) * 20]
        b_path = JUDGE_DIR / f"batch_{b_idx + 1:02d}.json"
        b_path.write_text(json.dumps({"batch": b_idx + 1, "count": len(chunk), "items": chunk}, ensure_ascii=False, indent=2), encoding="utf-8")

    t2_elapsed = time.perf_counter() - t2_start
    total_elapsed = time.perf_counter() - t0
    peak_mib = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    # 统计 Track 1 长度比
    if t1_pairs:
        c_lens = [x["chosen_tokens"] for x in t1_pairs]
        r_lens = [x["rejected_tokens"] for x in t1_pairs]
        c_mean = sum(c_lens) / len(c_lens)
        r_mean = sum(r_lens) / len(r_lens)
    else:
        c_mean = r_mean = 0.0

    stats = {
        "ckpt_id": "best_val.pt",
        "ckpt_step": meta.get("step"),
        "ckpt_val_bpb": meta.get("val_bpb"),
        "total_tokens": total_tokens,
        "total_elapsed_s": round(total_elapsed, 2),
        "avg_tok_per_s": round(total_tokens / max(0.01, t1_elapsed + t2_elapsed), 1),
        "peak_vram_mib": round(peak_mib, 1),
        "track1": {
            "prompts": len(t1_prompts),
            "pairs": len(t1_pairs),
            "skipped": t1_skipped,
            "resampled": t1_resampled,
            "elapsed_s": round(t1_elapsed, 2),
            "chosen_mean_tokens": round(c_mean, 2),
            "rejected_mean_tokens": round(r_mean, 2),
            "len_diff_pct": round((c_mean - r_mean) / max(1e-6, r_mean) * 100.0, 2) if r_mean else 0.0,
        },
        "track2": {
            "prompts": len(t2_prompts),
            "candidates_total": len(t2_prompts) * 4,
            "batches": 6,
            "elapsed_s": round(t2_elapsed, 2),
        },
    }
    STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("DONE!", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

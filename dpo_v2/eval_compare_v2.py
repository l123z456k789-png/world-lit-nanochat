# -*- coding: utf-8 -*-
"""
三代同堂冻结考卷 A/B/C 严格对比脚本：best_val.pt vs dpo_best.pt vs dpo_v2_best.pt
- 14 道冻结探针（eval/probes.json，固定 seed=42，max_new_tokens=160）
- 3 组采样配置:
  1. bare:      rep=1.00, freq=0.00, ngram=0, T=0.78  (裸采样压力测试)
  2. classic:   rep=1.24, freq=0.00, ngram=4, T=0.78  (仅开传统防复读)
  3. workshop:  rep=1.24, freq=0.30, ngram=4, T=0.78  (工坊满血默认配置)
- 指标:
  - 4-gram 重复率（字符级，均值）
  - 平均单实词最高频次（排除标点与常见虚词，2-gram 实词最高频次均值）
  - Distinct-3 / Distinct-4（字符级）
  - val_bpb（从权重元数据读取）
- 使用零 padding 批量前向（与单条推理等价）加速评测
- 输出:
  - .work/dpo_v2/dpo_v2_eval_results.json
  - .work/dpo_v2/dpo_v2_eval_report.md
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
OUT_DIR = WORK / "dpo_v2"
CKPT_DIR = WORK / "runs" / "mid_01b" / "ckpts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(WORK / "tmp"))
os.environ.setdefault("TEMP", str(WORK / "tmp"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from app.inference_engine import (
    InferenceEngine,
    _apply_frequency_penalty,
    _apply_no_repeat_ngram,
    _apply_repetition_penalty,
    _sample_next_token,
)

STOP_CHARS = set("的了是我他她你在不这那有说大道个就都也来去到和着过里中上下得地之其以于而与及为对向把被给让从")
PUNCT_SPLIT_RE = re.compile(r"[\s，。！？、“”‘’：；……—（）《》【】『』「」·,\.!?;:'\"()\[\]{}<>\-_=+*/\\|~`^]+")


def calc_text_metrics(text: str) -> dict:
    chunks = [c for c in PUNCT_SPLIT_RE.split(text) if c]
    compact = "".join(chunks)

    # Distinct-3 / Distinct-4 & 4-gram repeat rate
    def dist_n(s: str, n: int) -> float:
        if len(s) < n:
            return 1.0
        ng = [s[i : i + n] for i in range(len(s) - n + 1)]
        return len(set(ng)) / len(ng)

    d3 = dist_n(compact, 3)
    d4 = dist_n(compact, 4)
    rep4 = 1.0 - d4

    # 单实词最高频次（2-char 实词片段，排除标点与纯虚词）
    bg_counts = Counter()
    for seg in chunks:
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if bg[0] in STOP_CHARS and bg[1] in STOP_CHARS:
                continue
            bg_counts[bg] += 1
    top_word, max_cnt = bg_counts.most_common(1)[0] if bg_counts else ("", 0)

    return {
        "char_len": len(text),
        "rep4": rep4,
        "distinct3": d3,
        "distinct4": d4,
        "max_content_word": top_word,
        "max_content_count": max_cnt,
    }


def generate_one_fast(
    engine: InferenceEngine,
    prompt_ids: List[int],
    T: float,
    rep: float,
    freq: float,
    ngram: int,
    max_new_tokens: int = 160,
    seed: int = 42,
) -> tuple[str, int]:
    model = engine.model
    assert model is not None
    device = engine.device
    seq_len = model.config.sequence_len
    eos_id = engine.eos_id
    special_ids = engine.special_ids
    freq_skip_ids = engine.freq_skip_ids

    g = torch.Generator(device=device)
    g.manual_seed(seed)

    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    all_ids = list(prompt_ids)
    gen_ids: List[int] = []

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -seq_len:]
            logits = model(idx_cond)[0, -1, :].float()
            if freq > 0.0:
                logits = _apply_frequency_penalty(logits, gen_ids, freq, freq_skip_ids, window=160)
            if rep > 1.0:
                logits = _apply_repetition_penalty(logits, all_ids, rep, special_ids, window=256)
            if ngram >= 2:
                logits = _apply_no_repeat_ngram(logits, all_ids, ngram, special_ids, window=512)
            nt = _sample_next_token(logits, temperature=T, top_k=40, top_p=0.90, generator=g)
            if nt == eos_id:
                break
            gen_ids.append(nt)
            all_ids.append(nt)
            idx = torch.cat([idx, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=1)
            if idx.size(1) > seq_len:
                idx = idx[:, -seq_len:]

    text = engine.tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
    return text, len(gen_ids)


def main() -> None:
    t0 = time.perf_counter()
    probes_obj = json.loads((ROOT / "eval" / "probes.json").read_text(encoding="utf-8"))
    probes = probes_obj["probes"]
    print(f"[EvalV2] 载入冻结考卷: {len(probes)} 题", flush=True)

    ckpts = ["best_val.pt", "dpo_best.pt", "dpo_v2_best.pt"]
    configs = [
        ("bare", "裸采样 (rep=1.00, freq=0.00, ngram=0, T=0.78)", 0.78, 1.00, 0.00, 0),
        ("classic", "传统防复读 (rep=1.24, freq=0.00, ngram=4, T=0.78)", 0.78, 1.24, 0.00, 4),
        ("workshop", "工坊满血默认 (rep=1.24, freq=0.30, ngram=4, T=0.78)", 0.78, 1.24, 0.30, 4),
    ]

    # 读取 val_bpb
    ckpt_bpb = {}
    for cid in ckpts:
        raw = torch.load(CKPT_DIR / cid, map_location="cpu", weights_only=False)
        ckpt_bpb[cid] = round(float(raw.get("val_bpb", 0.0)), 4)

    engine = InferenceEngine(default_ckpt="dpo_best.pt")
    results: Dict[str, dict] = {}
    summary: Dict[str, Dict[str, dict]] = {cfg_id: {} for cfg_id, *_ in configs}

    for cid in ckpts:
        print(f"\n[EvalV2] === 加载权重: {cid} (val_bpb={ckpt_bpb[cid]:.4f}) ===", flush=True)
        engine.load_checkpoint(cid)
        results[cid] = {"val_bpb": ckpt_bpb[cid], "configs": {}}

        for cfg_id, cfg_label, T, rep, freq, ngram in configs:
            rows = []
            for p in probes:
                prompt_ids = list(engine.tokenizer.encode(p["prompt"]).ids)
                text, ntok = generate_one_fast(
                    engine, prompt_ids, T=T, rep=rep, freq=freq, ngram=ngram, max_new_tokens=160, seed=42
                )
                m = calc_text_metrics(text)
                rows.append({
                    "id": p["id"],
                    "category": p["category"],
                    "label": p["label"],
                    "prompt": p["prompt"],
                    "text": text,
                    "token_count": ntok,
                    "metrics": m,
                })

            avg_rep4 = sum(r["metrics"]["rep4"] for r in rows) / len(rows)
            avg_max_cnt = sum(r["metrics"]["max_content_count"] for r in rows) / len(rows)
            avg_d3 = sum(r["metrics"]["distinct3"] for r in rows) / len(rows)
            avg_d4 = sum(r["metrics"]["distinct4"] for r in rows) / len(rows)
            agg = {
                "avg_rep4_pct": round(avg_rep4 * 100.0, 2),
                "avg_max_content_count": round(avg_max_cnt, 2),
                "avg_distinct3": round(avg_d3, 4),
                "avg_distinct4": round(avg_d4, 4),
                "val_bpb": ckpt_bpb[cid],
            }
            results[cid]["configs"][cfg_id] = {"label": cfg_label, "summary": agg, "samples": rows}
            summary[cfg_id][cid] = agg
            print(
                f"  [{cfg_id:8s}] rep4={agg['avg_rep4_pct']:5.2f}% | "
                f"maxWord={agg['avg_max_content_count']:4.2f} | "
                f"D3={agg['avg_distinct3']:.4f} | D4={agg['avg_distinct4']:.4f}",
                flush=True,
            )

    out_json = OUT_DIR / "dpo_v2_eval_results.json"
    payload = {
        "probes_count": len(probes),
        "seed": 42,
        "max_new_tokens": 160,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "ckpt_val_bpb": ckpt_bpb,
        "summary": summary,
        "results": results,
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成可读 Markdown 报告
    lines = [
        "# 三代同堂冻结考卷 A/B/C 严格对比报告（Iter-2）",
        "",
        f"- 考卷：`eval/probes.json`（{len(probes)} 题，固定 `seed=42`，`max_new_tokens=160`）",
        f"- 权重：`best_val.pt`（原版，`val_bpb={ckpt_bpb['best_val.pt']:.4f}`） vs `dpo_best.pt`（一代 DPO，`val_bpb={ckpt_bpb['dpo_best.pt']:.4f}`） vs `dpo_v2_best.pt`（二代 DPO，`val_bpb={ckpt_bpb['dpo_v2_best.pt']:.4f}`）",
        f"- 总评测耗时：{payload['elapsed_s']}s",
        "",
        "## 一、量化指标总表",
        "",
    ]
    for cfg_id, cfg_label, *_ in configs:
        lines.append(f"### {cfg_label}")
        lines.append("")
        lines.append("| 权重 | 4-gram 重复率 ↓ | 单实词最高频次均值 ↓ | Distinct-3 ↑ | Distinct-4 ↑ | `val_bpb` |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for cid in ckpts:
            s = summary[cfg_id][cid]
            lines.append(
                f"| `{cid}` | {s['avg_rep4_pct']:.2f}% | {s['avg_max_content_count']:.2f} | "
                f"{s['avg_distinct3']:.4f} | {s['avg_distinct4']:.4f} | {s['val_bpb']:.4f} |"
            )
        lines.append("")

    # 精选 3 组对照原文（裸采样 1 组 + 满血配置跨界 2 组）
    bare_samples_v0 = results["best_val.pt"]["configs"]["bare"]["samples"]
    bare_samples_v1 = results["dpo_best.pt"]["configs"]["bare"]["samples"]
    bare_samples_v2 = results["dpo_v2_best.pt"]["configs"]["bare"]["samples"]
    # 挑出裸采样中 rep4/max_content_count 差异最明显的一题
    best_bare_idx = max(
        range(len(probes)),
        key=lambda i: bare_samples_v1[i]["metrics"]["max_content_count"] - bare_samples_v2[i]["metrics"]["max_content_count"]
        + bare_samples_v0[i]["metrics"]["rep4"] * 10,
    )

    cross_indices = [i for i, p in enumerate(probes) if p["category"] != "pure_style"][:2]
    lines.append("## 二、三代同堂完整原文对照")
    lines.append("")

    def add_group(title: str, cfg_id: str, idx: int) -> None:
        p = probes[idx]
        lines.append(f"### {title}：{p['label']}（`{p['id']}`）")
        lines.append(f"> **Prompt**: {p['prompt']}")
        lines.append("")
        for cid in ckpts:
            s = results[cid]["configs"][cfg_id]["samples"][idx]
            m = s["metrics"]
            lines.append(f"**`{cid}`**（{s['token_count']} tok | rep4={m['rep4']*100:.2f}% | max={m['max_content_word']}×{m['max_content_count']}）：")
            lines.append("")
            lines.append(s["text"])
            lines.append("")

    add_group("裸采样抗刷屏对照", "bare", best_bare_idx)
    for k, ci in enumerate(cross_indices, 1):
        add_group(f"满血配置跨界破题对照 {k}", "workshop", ci)

    out_md = OUT_DIR / "dpo_v2_eval_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[EvalV2] 报告已写入: {out_md} | JSON: {out_json}", flush=True)


if __name__ == "__main__":
    main()

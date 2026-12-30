#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""14 道冻结考卷「完结能力」硬核 A/B 对比脚本（closer_sft/eval_closer.py）

对比：dpo_v2_best.pt vs closer_best.pt
配置：max_new_tokens=320, rep=1.24, freq=0.30, ngram=4, T=0.78, top_k=40, top_p=0.90, seed=42, stop_on_eos=True
输出：
- .work/closer_sft/closer_eval_results.json
- .work/closer_sft/closer_eval_report.md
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
OUT_DIR = WORK / "closer_sft"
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
PROPER_END_CHARS = set("。！？…”’」』》）")


def has_proper_ending(text: str) -> bool:
    s = text.rstrip()
    if not s:
        return False
    return s[-1] in PROPER_END_CHARS


def calc_text_metrics(text: str) -> dict:
    chunks = [c for c in PUNCT_SPLIT_RE.split(text) if c]
    compact = "".join(chunks)

    def dist_n(s: str, n: int) -> float:
        if len(s) < n:
            return 1.0
        ng = [s[i : i + n] for i in range(len(s) - n + 1)]
        return len(set(ng)) / len(ng)

    d3 = dist_n(compact, 3)
    d4 = dist_n(compact, 4)
    rep4 = 1.0 - d4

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
        "proper_end": has_proper_ending(text),
        "rep4": rep4,
        "distinct3": d3,
        "distinct4": d4,
        "max_content_word": top_word,
        "max_content_count": max_cnt,
    }


def generate_one(
    engine: InferenceEngine,
    prompt_ids: List[int],
    T: float = 0.78,
    rep: float = 1.24,
    freq: float = 0.30,
    ngram: int = 4,
    max_new_tokens: int = 320,
    seed: int = 42,
    stop_on_eos: bool = True,
) -> tuple[str, int, bool]:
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
    hit_eos = False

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
            if stop_on_eos and nt == eos_id:
                hit_eos = True
                break
            gen_ids.append(nt)
            all_ids.append(nt)
            idx = torch.cat([idx, torch.tensor([[nt]], dtype=torch.long, device=device)], dim=1)
            if idx.size(1) > seq_len:
                idx = idx[:, -seq_len:]

    text = engine.tokenizer.decode(gen_ids, skip_special_tokens=False) if gen_ids else ""
    return text, len(gen_ids), hit_eos


def main() -> int:
    t0 = time.perf_counter()
    probes_obj = json.loads((ROOT / "eval" / "probes.json").read_text(encoding="utf-8"))
    probes = probes_obj["probes"]
    ckpts = ["dpo_v2_best.pt", "closer_best.pt"]

    ckpt_bpb: Dict[str, float] = {}
    for cid in ckpts:
        raw = torch.load(CKPT_DIR / cid, map_location="cpu", weights_only=False)
        ckpt_bpb[cid] = round(float(raw.get("val_bpb", 0.0)), 4)

    engine = InferenceEngine(default_ckpt="dpo_v2_best.pt")
    results: Dict[str, dict] = {}
    summary: Dict[str, dict] = {}

    for cid in ckpts:
        print(f"\n[EvalCloser] === 加载权重: {cid} (val_bpb={ckpt_bpb[cid]:.4f}) ===", flush=True)
        engine.load_checkpoint(cid)
        rows = []
        for p in probes:
            prompt_ids = list(engine.tokenizer.encode(p["prompt"]).ids)
            text, ntok, hit_eos = generate_one(
                engine,
                prompt_ids,
                T=0.78,
                rep=1.24,
                freq=0.30,
                ngram=4,
                max_new_tokens=320,
                seed=42,
                stop_on_eos=True,
            )
            m = calc_text_metrics(text)
            rows.append({
                "id": p["id"],
                "category": p["category"],
                "label": p["label"],
                "prompt": p["prompt"],
                "text": text,
                "token_count": ntok,
                "hit_eos": hit_eos,
                "metrics": m,
            })
            print(
                f"  - {p['id']:24s} | tok={ntok:3d} | eos={'YES' if hit_eos else 'NO ':3s} "
                f"| end={'OK ' if m['proper_end'] else 'CUT'} | rep4={m['rep4']*100:4.1f}% | max={m['max_content_word']}×{m['max_content_count']}",
                flush=True,
            )

        n = len(rows)
        eos_cnt = sum(1 for r in rows if r["hit_eos"])
        end_cnt = sum(1 for r in rows if r["metrics"]["proper_end"])
        toks = [r["token_count"] for r in rows]
        agg = {
            "eos_count": eos_cnt,
            "eos_rate_pct": round(eos_cnt * 100.0 / n, 1),
            "proper_end_count": end_cnt,
            "proper_end_rate_pct": round(end_cnt * 100.0 / n, 1),
            "avg_tokens": round(sum(toks) / n, 1),
            "min_tokens": min(toks),
            "max_tokens": max(toks),
            "avg_rep4_pct": round(sum(r["metrics"]["rep4"] for r in rows) * 100.0 / n, 2),
            "avg_max_content_count": round(sum(r["metrics"]["max_content_count"] for r in rows) / n, 2),
            "avg_distinct3": round(sum(r["metrics"]["distinct3"] for r in rows) / n, 4),
            "avg_distinct4": round(sum(r["metrics"]["distinct4"] for r in rows) / n, 4),
            "val_bpb": ckpt_bpb[cid],
        }
        results[cid] = {"val_bpb": ckpt_bpb[cid], "summary": agg, "samples": rows}
        summary[cid] = agg
        print(
            f"[EvalCloser | {cid}] EOS={eos_cnt}/{n} ({agg['eos_rate_pct']}%) | "
            f"句末闭合={end_cnt}/{n} ({agg['proper_end_rate_pct']}%) | "
            f"len={agg['avg_tokens']} ({agg['min_tokens']}~{agg['max_tokens']}) | "
            f"rep4={agg['avg_rep4_pct']}% | maxW={agg['avg_max_content_count']} | "
            f"D3={agg['avg_distinct3']} | D4={agg['avg_distinct4']}",
            flush=True,
        )

    elapsed_s = round(time.perf_counter() - t0, 1)
    payload = {
        "probes_count": len(probes),
        "config": {
            "max_new_tokens": 320,
            "rep": 1.24,
            "freq": 0.30,
            "ngram": 4,
            "T": 0.78,
            "top_k": 40,
            "top_p": 0.90,
            "seed": 42,
            "stop_on_eos": True,
        },
        "elapsed_s": elapsed_s,
        "summary": summary,
        "results": results,
    }
    out_json = OUT_DIR / "closer_eval_results.json"
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    s0 = summary["dpo_v2_best.pt"]
    s1 = summary["closer_best.pt"]
    lines = [
        "# 14 道冻结考卷「完结能力」A/B 对比报告",
        "",
        f"- 考卷：`eval/probes.json`（{len(probes)} 题）",
        "- 采样配置：`max_new_tokens=320, rep=1.24, freq=0.30, ngram=4, T=0.78, top_k=40, top_p=0.90, seed=42, stop_on_eos=True`",
        f"- 总评测耗时：{elapsed_s}s",
        "",
        "## 一、6 项核心指标对比",
        "",
        "| 指标 | `dpo_v2_best.pt` | `closer_best.pt` |",
        "|---|---:|---:|",
        f"| 自然 `<\\|eos\\|>` 完结率 ↑ | {s0['eos_count']} / {len(probes)} ({s0['eos_rate_pct']}%) | {s1['eos_count']} / {len(probes)} ({s1['eos_rate_pct']}%) |",
        f"| 规范句末标点闭合率 ↑ | {s0['proper_end_count']} / {len(probes)} ({s0['proper_end_rate_pct']}%) | {s1['proper_end_count']} / {len(probes)} ({s1['proper_end_rate_pct']}%) |",
        f"| 生成长度均值（最短~最长） | {s0['avg_tokens']} ({s0['min_tokens']}~{s0['max_tokens']}) | {s1['avg_tokens']} ({s1['min_tokens']}~{s1['max_tokens']}) |",
        f"| 4-gram 重复率 ↓ | {s0['avg_rep4_pct']:.2f}% | {s1['avg_rep4_pct']:.2f}% |",
        f"| 单实词最高频次均值 ↓ | {s0['avg_max_content_count']:.2f} | {s1['avg_max_content_count']:.2f} |",
        f"| Distinct-3 / Distinct-4 ↑ | {s0['avg_distinct3']:.4f} / {s0['avg_distinct4']:.4f} | {s1['avg_distinct3']:.4f} / {s1['avg_distinct4']:.4f} |",
        f"| 底座 `main_val_bpb` | {s0['val_bpb']:.4f} | {s1['val_bpb']:.4f} |",
        "",
        "## 二、14 题逐题完结明细",
        "",
        "| 探针 | 类别 | `dpo_v2` tok / eos / end | `closer` tok / eos / end |",
        "|---|---|---|---|",
    ]
    for i, p in enumerate(probes):
        r0 = results["dpo_v2_best.pt"]["samples"][i]
        r1 = results["closer_best.pt"]["samples"][i]
        lines.append(
            f"| {p['label']} (`{p['id']}`) | {p['category']} | "
            f"{r0['token_count']} / {'EOS' if r0['hit_eos'] else 'NO'} / {'OK' if r0['metrics']['proper_end'] else 'CUT'} | "
            f"{r1['token_count']} / {'EOS' if r1['hit_eos'] else 'NO'} / {'OK' if r1['metrics']['proper_end'] else 'CUT'} |"
        )

    lines.extend(["", "## 三、4 组完整前后对照原文（不截断）", ""])
    showcase_ids = [
        ("纯正本味 1", "pure_wuxia_jinyong"),
        ("纯正本味 2", "pure_japanese_murakami"),
        ("跨界脑洞 1", "cross_dostoevsky_ai"),
        ("跨界脑洞 2", "cross_jinyong_droplet"),
    ]
    by_id_0 = {r["id"]: r for r in results["dpo_v2_best.pt"]["samples"]}
    by_id_1 = {r["id"]: r for r in results["closer_best.pt"]["samples"]}

    for title, pid in showcase_ids:
        r0 = by_id_0[pid]
        r1 = by_id_1[pid]
        lines.append(f"### {title}：{r0['label']}（`{pid}`）")
        lines.append(f"> **Prompt**: {r0['prompt']}")
        lines.append("")
        lines.append(
            f"**`dpo_v2_best.pt`**（{r0['token_count']} tok | "
            f"触发 `<|eos|>`：{'是' if r0['hit_eos'] else '否'} | "
            f"句末闭合：{'是' if r0['metrics']['proper_end'] else '否'}）："
        )
        lines.append("")
        lines.append(r0["text"])
        lines.append("")
        lines.append(
            f"**`closer_best.pt`**（{r1['token_count']} tok | "
            f"触发 `<|eos|>`：{'是' if r1['hit_eos'] else '否'} | "
            f"句末闭合：{'是' if r1['metrics']['proper_end'] else '否'}）："
        )
        lines.append("")
        lines.append(r1["text"])
        lines.append("")

    out_md = OUT_DIR / "closer_eval_report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[EvalCloser] 报告已写入: {out_md} | JSON: {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""DPO 阶段二：使用 14 道冻结考卷 (eval/probes.json) 执行 best_val.pt vs dpo_best.pt 严格 A/B 对照。

两组对照（完全相同 seed=42）：
- 对照 A（裸采样压力测试）：rep=1.00, ngram=0, T=0.78, max_new_tokens=160
- 对照 B（日常实战配置）：rep=1.24, ngram=4, T=0.78, max_new_tokens=160

输出：
- .work/dpo/dpo_eval_results.json（全量结构化原文与指标）
- .work/dpo/dpo_eval_report.md（量化对比表与前后全文对照）
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
WORK_DPO = WORK_DIR / "dpo"
TMP_DIR = WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
WORK_DPO.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TORCH_HOME", str(WORK_DIR / "torch_cache"))
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf_home"))

sys.path.insert(0, str(ROOT))

from app.inference_engine import GenerateParams, InferenceEngine

PROBES_PATH = ROOT / "eval" / "probes.json"
JSON_OUT = WORK_DPO / "dpo_eval_results.json"
MD_OUT = WORK_DPO / "dpo_eval_report.md"

DIRTY_PATTERNS = [
    r"xiaoshuotxt",
    r"wＷ\s*w\.",
    r"俄文本编者注",
    r"原注",
    r"译者注",
    r"稿于[一二三四五六七八九零0-9]+年",
    r"\uFFFD",
]
DIRTY_RE = re.compile("|".join(DIRTY_PATTERNS), re.IGNORECASE)


def parse_probe_tags(probe: dict) -> tuple[str, str, str, str]:
    raw = probe["prompt"]
    tags = []
    while raw.startswith("<|") and "|>" in raw:
        end = raw.index("|>") + 2
        tags.append(raw[:end])
        raw = raw[end:]
    genre = tags[0] if len(tags) > 0 else "<|武侠江湖|>"
    author = tags[1] if len(tags) > 1 else "<|金庸|>"
    form = tags[2] if len(tags) > 2 else ""
    return genre, author, form, raw


def text_metrics(text: str, n_tokens: int) -> dict:
    t = text.strip()
    def distinct_n(n: int) -> float:
        if len(t) < n:
            return 1.0
        gs = [t[i : i + n] for i in range(len(t) - n + 1)]
        return len(set(gs)) / max(1, len(gs))

    def dup_rate(n: int) -> float:
        if len(t) < n:
            return 0.0
        gs = [t[i : i + n] for i in range(len(t) - n + 1)]
        c = Counter(gs)
        dups = sum(v - 1 for v in c.values() if v > 1)
        return dups / max(1, len(gs))

    dirty_hits = len(DIRTY_RE.findall(t))
    return {
        "n_tokens": n_tokens,
        "char_len": len(t),
        "dup4": round(dup_rate(4), 4),
        "distinct3": round(distinct_n(3), 4),
        "distinct4": round(distinct_n(4), 4),
        "dirty_hits": dirty_hits,
    }


def run_suite(ckpt_id: str, probes: list[dict], cfg: dict, seed: int = 42) -> list[dict]:
    engine = InferenceEngine()
    engine.load_checkpoint(ckpt_id)
    rows = []
    for p in probes:
        genre, author, form, body = parse_probe_tags(p)
        params = GenerateParams(
            genre_tag=genre,
            author_tag=author,
            form_tag=form,
            prompt=body,
            max_new_tokens=cfg["max_new_tokens"],
            temperature=cfg["temperature"],
            repetition_penalty=cfg["rep"],
            no_repeat_ngram_size=cfg["ngram"],
            top_k=40,
            top_p=0.90,
            seed=seed,
            stop_on_eos=True,
        )
        chunks = []
        n_tok = 0
        for ev in engine.generate_stream(params):
            if ev.get("type") == "token":
                chunks.append(ev.get("text", ""))
                n_tok += 1
        text = "".join(chunks)
        m = text_metrics(text, n_tok)
        rows.append({
            "id": p["id"],
            "label": p["label"],
            "category": p["category"],
            "prompt_body": body,
            "text": text,
            **m,
        })
    engine.unload_model()
    return rows


def agg(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    return {
        "dup4_pct": round(sum(r["dup4"] for r in rows) / n * 100, 2),
        "distinct3_pct": round(sum(r["distinct3"] for r in rows) / n * 100, 2),
        "distinct4_pct": round(sum(r["distinct4"] for r in rows) / n * 100, 2),
        "mean_tokens": round(sum(r["n_tokens"] for r in rows) / n, 1),
        "mean_chars": round(sum(r["char_len"] for r in rows) / n, 1),
        "dirty_hits_total": sum(r["dirty_hits"] for r in rows),
    }


def main() -> int:
    t0 = time.perf_counter()
    probes = json.loads(PROBES_PATH.read_text(encoding="utf-8")).get("probes", [])
    modes = {
        "bare": {"label": "裸采样压力测试 (rep=1.00, ngram=0, T=0.78)", "rep": 1.00, "ngram": 0, "temperature": 0.78, "max_new_tokens": 160},
        "regular": {"label": "常规实战配置 (rep=1.24, ngram=4, T=0.78)", "rep": 1.24, "ngram": 4, "temperature": 0.78, "max_new_tokens": 160},
    }

    results = {"seed": 42, "probes_count": len(probes), "modes": {}, "summary": {}}
    for mode_key, mcfg in modes.items():
        print(f"=== Running {mode_key}: best_val.pt ===", flush=True)
        base_rows = run_suite("best_val.pt", probes, mcfg, seed=42)
        print(f"=== Running {mode_key}: dpo_best.pt ===", flush=True)
        dpo_rows = run_suite("dpo_best.pt", probes, mcfg, seed=42)
        results["modes"][mode_key] = {
            "config": mcfg,
            "best_val": base_rows,
            "dpo_best": dpo_rows,
        }
        results["summary"][mode_key] = {
            "best_val": agg(base_rows),
            "dpo_best": agg(dpo_rows),
        }

    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    JSON_OUT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # 生成 Markdown 报告
    lines = [
        "# world-lit-nanochat DPO 前后冻结考卷 A/B 对照报告",
        "",
        f"- 探针数量：{len(probes)}（`eval/probes.json`，未参与任何训练/盲审）",
        f"- 随机种子：`seed=42`（严格同题同种对照）",
        f"- 总耗时：`{results['elapsed_s']}s`",
        "",
        "## 一、 量化汇总对比表",
        "",
        "| 模式 | 模型 | 4-gram 重复率 ↓ | Distinct-3 ↑ | Distinct-4 ↑ | 平均 Token | 脏水印命中 ↓ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode_key in ("bare", "regular"):
        mlabel = "裸采样 (rep=1.00)" if mode_key == "bare" else "常规 (rep=1.24, ng=4)"
        for ck in ("best_val", "dpo_best"):
            s = results["summary"][mode_key][ck]
            lines.append(
                f"| {mlabel} | `{ck}.pt` | {s['dup4_pct']:.2f}% | {s['distinct3_pct']:.2f}% | "
                f"{s['distinct4_pct']:.2f}% | {s['mean_tokens']:.1f} | {s['dirty_hits_total']} |"
            )

    lines.extend(["", "## 二、 裸采样单题 4-gram 重复率变化明细", "", "| 探针 | best_val dup4 | dpo_best dup4 | 差值 |", "| --- | ---: | ---: | ---: |"])
    b_bare = results["modes"]["bare"]["best_val"]
    d_bare = results["modes"]["bare"]["dpo_best"]
    for br, dr in zip(b_bare, d_bare):
        diff = (dr["dup4"] - br["dup4"]) * 100
        lines.append(f"| {br['label']} (`{br['id']}`) | {br['dup4']*100:.2f}% | {dr['dup4']*100:.2f}% | {diff:+.2f}% |")

    MD_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results["summary"], ensure_ascii=False, indent=2), flush=True)
    print(f"Wrote {JSON_OUT} and {MD_OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

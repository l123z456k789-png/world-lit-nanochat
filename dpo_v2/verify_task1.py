# -*- coding: utf-8 -*-
"""
任务 1 实机疗效验证与 4 接口 HTTP 200 冒烟回归脚本。
- 严格只读加载 .work/runs/mid_01b/ckpts/dpo_best.pt
- 对比 frequency_penalty=0.00 vs 0.30（rep=1.24, ngram=4, T=0.80, max_new_tokens=160）
- 校验词频累罚是否误伤常见标点 token
- 本地起服务探测 4 个流式接口返回 HTTP 200 并检查 ckpt_name
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
OUT_DIR = WORK / "dpo_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TMP", str(WORK / "tmp"))
os.environ.setdefault("TEMP", str(WORK / "tmp"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference_engine import GenerateParams, InferenceEngine
from app.server import AtelierHandler, AtelierServer, _find_free_port

STOP_CHARS = set("的了是我他她你在不这那有说大道个就都也来去到和着过里中上下得地之其以于而与及为对向把被给让从")
PUNCT_RE = re.compile(r"[\s，。！？、“”‘’：；……—（）《》【】『』「」·,\.!?;:'\"()\[\]{}<>\-_=+*/\\|~`^]+")


def analyze_word_spam(text: str) -> dict:
    # 粗粒度实词 2-gram / 词频统计（排除标点、空白、常见虚词）
    chunks = [c for c in PUNCT_RE.split(text) if c]
    cleaned = "".join(c for c in chunks)
    # 统计 2-char 与 3-char 实词片段（至少不含纯虚词）
    bigram_counts = Counter()
    for seg in chunks:
        for i in range(len(seg) - 1):
            bg = seg[i : i + 2]
            if bg[0] in STOP_CHARS and bg[1] in STOP_CHARS:
                continue
            bigram_counts[bg] += 1
    top_bigrams = bigram_counts.most_common(5)
    max_bg_word, max_bg_cnt = top_bigrams[0] if top_bigrams else ("", 0)
    punct_cnt = sum(1 for ch in text if ch in "，。！？、“”‘’：；")
    return {
        "char_len": len(text),
        "punct_count": punct_cnt,
        "max_content_2gram": max_bg_word,
        "max_content_2gram_count": max_bg_cnt,
        "top_content_2grams": top_bigrams,
    }


def main() -> None:
    print("[Verify] 初始化 InferenceEngine (默认权重)...")
    engine = InferenceEngine(default_ckpt="dpo_best.pt")
    print(f"[Verify] 当前加载权重: {engine.current_ckpt_id} | punct_token_ids 数量: {len(engine.punct_token_ids)}")

    # 检查几个代表性标点是否在 punct_token_ids 中
    sample_puncts = ["，", "。", "！", "？", "“", "”", "：", "；", "、", "\n"]
    punct_check = {}
    for ch in sample_puncts:
        ids = engine.tokenizer.encode(ch).ids
        punct_check[ch] = {
            "ids": ids,
            "all_skipped": all(i in engine.punct_token_ids for i in ids),
        }
    print("[Verify] 标点豁免抽查:", json.dumps(punct_check, ensure_ascii=False))

    # 3 组易刷屏探针（含金庸×三体水滴）
    probes = [
        {
            "name": "金庸×三体水滴",
            "genre_tag": "<|武侠江湖|>",
            "author_tag": "<|金庸|>",
            "form_tag": "<|叙事|>",
            "prompt": "那枚银白色的水滴悬在华山绝顶之上，表面光滑如镜，映出令狐冲满是剑痕的青衫。风骤然停了，长剑刚拔出半寸，便传来一声极轻的嗡鸣。",
            "seed": 42,
        },
        {
            "name": "张爱玲×赛博霓虹",
            "genre_tag": "<|现当代文学|>",
            "author_tag": "<|张爱玲|>",
            "form_tag": "<|叙事|>",
            "prompt": "暴雨夜的霓虹招牌在玻璃窗上洇出一片暗红，她的义眼芯片微微发烫，像极了旧时梳妆台上那只掉漆的胭脂盒。窗外传来飞行车低沉的喘息。",
            "seed": 108,
        },
        {
            "name": "海明威×修仙丹炉",
            "genre_tag": "<|欧美文学|>",
            "author_tag": "<|海明威|>",
            "form_tag": "<|叙事|>",
            "prompt": "老人守着那口青铜丹炉坐了一整夜。炭火只剩最后一点红，炉盖上的符文裂了一道口子。他喝了一口冷酒，知道天亮前必有一场死劫。",
            "seed": 77,
        },
    ]

    ab_results = []
    for p in probes:
        pair = {"name": p["name"], "prompt": p["prompt"], "seed": p["seed"]}
        for freq in (0.00, 0.30):
            params = GenerateParams(
                genre_tag=p["genre_tag"],
                author_tag=p["author_tag"],
                form_tag=p["form_tag"],
                prompt=p["prompt"],
                max_new_tokens=160,
                temperature=0.80,
                repetition_penalty=1.24,
                frequency_penalty=freq,
                no_repeat_ngram_size=4,
                top_p=0.90,
                top_k=40,
                seed=p["seed"],
                stop_on_eos=True,
            )
            done_ev = None
            for ev in engine.generate_stream(params):
                if ev["type"] == "done":
                    done_ev = ev
            text = done_ev["text"] if done_ev else ""
            stats = analyze_word_spam(text)
            key = f"freq_{freq:.2f}"
            pair[key] = {
                "text": text,
                "token_count": done_ev.get("token_count") if done_ev else 0,
                "ckpt_name": done_ev.get("ckpt_name") if done_ev else "",
                "stats": stats,
            }
            print(
                f"  [{p['name']}] freq={freq:.2f} | tok={pair[key]['token_count']} "
                f"| ckpt_name={pair[key]['ckpt_name']} | punct={stats['punct_count']} "
                f"| top2={stats['max_content_2gram']}({stats['max_content_2gram_count']})"
            )
        ab_results.append(pair)

    # HTTP 200 冒烟测试 4 个流式接口
    port = _find_free_port("127.0.0.1", 18765)
    server = AtelierServer(("127.0.0.1", port), AtelierHandler, engine)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    time.sleep(0.3)

    http_checks = {}
    endpoints = [
        (
            "/api/generate/stream",
            {
                "genre_tag": "<|武侠江湖|>",
                "author_tag": "<|金庸|>",
                "form_tag": "<|叙事|>",
                "prompt": "那夜风雪满楼，剑声忽然止住。",
                "max_new_tokens": 24,
                "temperature": 0.80,
                "repetition_penalty": 1.24,
                "frequency_penalty": 0.30,
                "no_repeat_ngram_size": 4,
            },
        ),
        (
            "/api/arena/stream",
            {
                "prompt": "雨夜里，灯笼灭了。",
                "lineup": [
                    {"genre_tag": "<|武侠江湖|>", "author_tag": "<|古龙|>"},
                    {"genre_tag": "<|欧美文学|>", "author_tag": "<|海明威|>"},
                ],
                "max_new_tokens": 20,
                "frequency_penalty": 0.30,
            },
        ),
        (
            "/api/timeline/stream",
            {
                "prompt": "月光照在铁剑上。",
                "genre_tag": "<|武侠江湖|>",
                "author_tag": "<|金庸|>",
                "form_tag": "<|叙事|>",
                "ckpt_ids": ["dpo_best.pt"],
                "max_new_tokens": 20,
                "frequency_penalty": 0.30,
            },
        ),
        (
            "/api/cocktail/stream",
            {
                "prompt": "雾起时，港口只剩下一盏红灯。",
                "ingredients": [
                    {"genre": "欧美文学", "author": "海明威", "weight": 60},
                    {"genre": "现当代文学", "author": "张爱玲", "weight": 40},
                ],
                "blend_mode": "poe",
                "max_new_tokens": 24,
                "frequency_penalty": 0.30,
            },
        ),
    ]

    try:
        for path, payload in endpoints:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                events = []
                for line in body.splitlines():
                    if line.startswith("data: "):
                        try:
                            events.append(json.loads(line[6:]))
                        except Exception:
                            pass
                has_done = any("done" in str(ev.get("type", "")) for ev in events)
                ckpt_names = [ev.get("ckpt_name") for ev in events if ev.get("ckpt_name")]
                http_checks[path] = {
                    "status": resp.status,
                    "event_count": len(events),
                    "has_done": has_done,
                    "ckpt_name": ckpt_names[0] if ckpt_names else "",
                }
                print(f"[HTTP] {path} -> {resp.status} | events={len(events)} | has_done={has_done} | ckpt_name={http_checks[path]['ckpt_name']}")
    finally:
        server.shutdown()
        server.server_close()

    report = {
        "default_ckpt_loaded": engine.current_ckpt_id,
        "punct_token_count": len(engine.punct_token_ids),
        "punct_check": punct_check,
        "ab_results": ab_results,
        "http_checks": http_checks,
    }
    report_path = OUT_DIR / "task1_verify_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Verify] 报告已写入: {report_path}")


if __name__ == "__main__":
    main()

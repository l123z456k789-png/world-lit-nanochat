#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""工坊 HTTP 冒烟验证：dpo_v2_best.pt <-> closer_best.pt 切换加载 + 生成均返回 200 且显存无泄漏 + 既有权重完好核验。"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
CKPT_DIR = WORK / "runs" / "mid_01b" / "ckpts"
os.environ.setdefault("TMP", str(WORK / "tmp"))
os.environ.setdefault("TEMP", str(WORK / "tmp"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference_engine import InferenceEngine
from app.server import AtelierHandler, AtelierServer, _find_free_port


def post_json(url: str, payload: dict) -> tuple[int, str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.status, resp.read().decode("utf-8", errors="replace")


def main() -> int:
    engine = InferenceEngine()
    print(f"[Smoke] 默认启动权重: {engine.current_ckpt_id}")
    print("[Smoke] 可见权重列表:", [(c["id"], c["label"]) for c in engine.list_checkpoints()])

    port = _find_free_port("127.0.0.1", 18777)
    server = AtelierServer(("127.0.0.1", port), AtelierHandler, engine)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    time.sleep(0.3)

    base = f"http://127.0.0.1:{port}"
    try:
        for cid in ("dpo_v2_best.pt", "closer_best.pt", "dpo_v2_best.pt", "closer_best.pt"):
            st, body = post_json(f"{base}/api/checkpoint/load", {"ckpt_id": cid})
            info = json.loads(body)
            vram_mb = info.get("vram", {}).get("vram_allocated_mb")
            st2, sse = post_json(
                f"{base}/api/generate/stream",
                {
                    "genre_tag": "<|武侠江湖|>",
                    "author_tag": "<|金庸|>",
                    "form_tag": "<|叙事|>",
                    "prompt": "那年深秋，江南连绵细雨，少年独自踏入破败的山神庙，",
                    "max_new_tokens": 32,
                    "frequency_penalty": 0.30,
                },
            )
            ckpt_name = ""
            tok_cnt = 0
            for line in sse.splitlines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev.get("type") == "done":
                        ckpt_name = ev.get("ckpt_name", "")
                        tok_cnt = ev.get("token_count", 0)
            print(f"[Smoke] load {cid:15s} -> HTTP {st} | gen HTTP {st2} | ckpt_name={ckpt_name:15s} | tok={tok_cnt:2d} | vram={vram_mb} MiB")
    finally:
        server.shutdown()
        server.server_close()

    print("\n[Integrity] .work/runs/mid_01b/ckpts/ 文件核验:")
    for p in sorted(CKPT_DIR.iterdir()):
        if p.is_file():
            sz_mb = p.stat().st_size / (1024 * 1024)
            mt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
            print(f"  {p.name:20s} | {sz_mb:6.1f} MiB | mtime={mt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

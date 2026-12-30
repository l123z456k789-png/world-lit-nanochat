# -*- coding: utf-8 -*-
"""
文豪活字工坊 · 纯离线本地 Web 服务（Python 标准库 ThreadingHTTPServer + SSE）
- 零第三方 Web 依赖，只读加载 .work/runs/mid_01b/ckpts/ 下的白名单权重
- 所有临时与收藏文件均落在 .work/ 下，确保 C 盘零写入
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# 兜底确保 C 盘零写入（即使不经 .bat 直接启动）
_env_dirs = {
    "TMP": WORK_DIR / "tmp",
    "TEMP": WORK_DIR / "tmp",
    "TORCH_HOME": WORK_DIR / "torch_cache",
    "TORCHINDUCTOR_CACHE_DIR": WORK_DIR / "cache" / "torchinductor",
    "HF_HOME": WORK_DIR / "hf_home",
}
for _k, _d in _env_dirs.items():
    os.environ.setdefault(_k, str(_d))
    try:
        _d.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.inference_engine import (
    GenerateParams,
    InferenceEngine,
    delete_work,
    load_saved_works,
    save_work,
)


def _find_free_port(host: str, preferred: int) -> int:
    for p in [preferred] + list(range(preferred + 1, preferred + 20)):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    return preferred


class AtelierServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, engine: InferenceEngine):
        super().__init__(server_address, RequestHandlerClass)
        self.engine = engine
        self.shutting_down = False


class AtelierHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        # 安静克制的终端日志（跳过高频 health 轮询刷屏）
        if args and isinstance(args[0], str) and "/api/health" in args[0]:
            return
        msg = format % args
        print(f"[Atelier] {self.address_string()} - {msg}", flush=True)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists() or not path.is_file():
            self._send_json({"ok": False, "error": "Not found"}, status=404)
            return
        data = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _stream_sse(self, event_iter) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        engine: InferenceEngine = self.server.engine  # type: ignore[attr-defined]
        try:
            for event in event_iter:
                data = json.dumps(event, ensure_ascii=False)
                chunk = f"data: {data}\n\n".encode("utf-8")
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            engine.request_stop()
        except Exception as exc:
            try:
                err_data = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
                self.wfile.write(f"data: {err_data}\n\n".encode("utf-8"))
                self.wfile.flush()
            except OSError:
                pass

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        engine: InferenceEngine = self.server.engine  # type: ignore[attr-defined]

        if path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return

        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path == "/api/health":
            vram = engine.get_vram_info()
            self._send_json({
                "ok": True,
                "status": "ready" if engine.model is not None else "no_model",
                "current_ckpt": engine.current_ckpt_id,
                "current_meta": engine.current_ckpt_meta,
                **vram,
            })
            return

        if path == "/api/meta":
            self._send_json({"ok": True, **engine.get_public_meta()})
            return

        if path == "/api/works":
            self._send_json({"ok": True, "works": load_saved_works()})
            return

        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        engine: InferenceEngine = self.server.engine  # type: ignore[attr-defined]

        try:
            body = self._read_json_body()
        except Exception as exc:
            self._send_json({"ok": False, "error": f"JSON 解析失败: {exc}"}, status=400)
            return

        if path == "/api/checkpoint/load":
            ckpt_id = str(body.get("ckpt_id", "")).strip()
            try:
                meta = engine.load_checkpoint(ckpt_id)
                self._send_json({"ok": True, "current_ckpt": meta, "vram": engine.get_vram_info()})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/stop":
            engine.request_stop()
            self._send_json({"ok": True, "stopped": True})
            return

        if path == "/api/generate/stream":
            p = GenerateParams(
                genre_tag=str(body.get("genre_tag", "")),
                author_tag=str(body.get("author_tag", "")),
                form_tag=str(body.get("form_tag", "")),
                prompt=str(body.get("prompt", "")),
                raw_full_context=str(body.get("raw_full_context", "")),
                max_new_tokens=body.get("max_new_tokens", 180),
                temperature=body.get("temperature", 0.78),
                repetition_penalty=body.get("repetition_penalty", 1.24),
                frequency_penalty=body.get("frequency_penalty", 0.30),
                no_repeat_ngram_size=body.get("no_repeat_ngram_size", 4),
                top_p=body.get("top_p", 0.90),
                top_k=body.get("top_k", 40),
                seed=body.get("seed"),
                stop_on_eos=bool(body.get("stop_on_eos", True)),
            )
            self._stream_sse(engine.generate_stream(p))
            return

        if path == "/api/arena/stream":
            prompt = str(body.get("prompt", ""))
            lineup = body.get("lineup", [])
            if not isinstance(lineup, list) or len(lineup) < 1:
                self._send_json({"ok": False, "error": "请至少选择 1 位作家"}, status=400)
                return
            shared = {
                "form_tag": str(body.get("form_tag", "<|叙事|>")),
                "max_new_tokens": body.get("max_new_tokens", 160),
                "temperature": body.get("temperature", 0.78),
                "repetition_penalty": body.get("repetition_penalty", 1.24),
                "frequency_penalty": body.get("frequency_penalty", 0.30),
                "no_repeat_ngram_size": body.get("no_repeat_ngram_size", 4),
                "top_p": body.get("top_p", 0.90),
                "top_k": body.get("top_k", 40),
                "seed": body.get("seed"),
                "stop_on_eos": bool(body.get("stop_on_eos", True)),
            }
            self._stream_sse(engine.generate_arena_stream(prompt, lineup, shared))
            return

        if path == "/api/timeline/stream":
            prompt = str(body.get("prompt", ""))
            genre_tag = str(body.get("genre_tag", ""))
            author_tag = str(body.get("author_tag", ""))
            form_tag = str(body.get("form_tag", "<|叙事|>"))
            ckpt_ids = body.get("ckpt_ids", [])
            if not isinstance(ckpt_ids, list) or len(ckpt_ids) < 1:
                self._send_json({"ok": False, "error": "请至少勾选 1 个里程碑权重"}, status=400)
                return
            shared = {
                "max_new_tokens": body.get("max_new_tokens", 140),
                "temperature": body.get("temperature", 0.78),
                "repetition_penalty": body.get("repetition_penalty", 1.24),
                "frequency_penalty": body.get("frequency_penalty", 0.30),
                "no_repeat_ngram_size": body.get("no_repeat_ngram_size", 4),
                "top_p": body.get("top_p", 0.90),
                "top_k": body.get("top_k", 40),
                "seed": body.get("seed"),
                "stop_on_eos": bool(body.get("stop_on_eos", True)),
            }
            self._stream_sse(engine.generate_timeline_stream(prompt, genre_tag, author_tag, form_tag, ckpt_ids, shared))
            return

        if path == "/api/cocktail/stream":
            prompt = str(body.get("prompt", ""))
            ingredients = body.get("ingredients", [])
            if not isinstance(ingredients, list) or len(ingredients) < 2 or len(ingredients) > 5:
                self._send_json({"ok": False, "error": "文风鸡尾酒需要 2 ~ 5 味配料"}, status=400)
                return
            negative_ingredient = body.get("negative_ingredient")
            if negative_ingredient is not None and not isinstance(negative_ingredient, dict):
                negative_ingredient = None
            blend_mode = str(body.get("blend_mode", "poe")).strip().lower()
            if blend_mode not in ("poe", "moe"):
                blend_mode = "poe"
            self._stream_sse(engine.stream_cocktail_generate(
                prompt=prompt,
                ingredients=ingredients,
                negative_ingredient=negative_ingredient,
                blend_mode=blend_mode,
                max_new_tokens=body.get("max_new_tokens", 180),
                temperature=body.get("temperature", 0.78),
                repetition_penalty=body.get("repetition_penalty", 1.24),
                frequency_penalty=body.get("frequency_penalty", 0.30),
                no_repeat_ngram_size=body.get("no_repeat_ngram_size", 4),
                top_p=body.get("top_p", 0.90),
                top_k=body.get("top_k", 40),
                seed=body.get("seed"),
                stop_on_eos=bool(body.get("stop_on_eos", True)),
            ))
            return

        if path == "/api/works":
            try:
                record = save_work(body)
                self._send_json({"ok": True, "work": record})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if path == "/api/shutdown":
            engine.request_stop()
            self._send_json({"ok": True, "message": "正在安全释放显存并退出服务..."})
            self.server.shutting_down = True  # type: ignore[attr-defined]

            def _do_shutdown():
                time.sleep(0.25)
                engine.unload_model()
                self.server.shutdown()

            threading.Thread(target=_do_shutdown, daemon=True).start()
            return

        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path.startswith("/api/works/"):
            work_id = path.removeprefix("/api/works/").strip()
            removed = delete_work(work_id)
            if removed:
                self._send_json({"ok": True, "id": work_id})
            else:
                self._send_json({"ok": False, "error": "未找到该收藏记录"}, status=404)
            return
        self._send_json({"ok": False, "error": f"Unknown endpoint: {path}"}, status=404)


def main() -> None:
    parser = argparse.ArgumentParser(description="文豪活字工坊 · 纯离线 Web 服务")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ckpt-dir", default=None, help="权重目录（支持 .safetensors 与 .pt）")
    parser.add_argument("--tokenizer-json", default=None, help="tokenizer.json 路径")
    parser.add_argument("--default-ckpt", default=None, help="默认权重文件名")
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()

    print("=" * 56, flush=True)
    print("  文豪活字工坊 · world-lit-nanochat (mid_01b · 110.1M)", flush=True)
    print("  100% 纯离线 · 只读权重 · C 盘零写入", flush=True)
    print("=" * 56, flush=True)

    print("[Atelier] 正在只读加载分词器与默认权重...", flush=True)
    t0 = time.perf_counter()
    engine = InferenceEngine(
        ckpt_dir=Path(args.ckpt_dir) if args.ckpt_dir else None,
        default_ckpt=args.default_ckpt,
        tokenizer_json=Path(args.tokenizer_json) if args.tokenizer_json else None,
    )
    vram = engine.get_vram_info()
    print(
        f"[Atelier] 就绪 ({(time.perf_counter() - t0):.2f}s) | "
        f"权重: {engine.current_ckpt_id} | "
        f"设备: {vram['device_name']} | "
        f"显存: {vram['vram_allocated_mb']} / {vram['vram_total_mb']} MiB",
        flush=True,
    )

    port = _find_free_port(args.host, args.port)
    url = f"http://{args.host}:{port}"
    server = AtelierServer((args.host, port), AtelierHandler, engine)
    print(f"[Atelier] 本地服务已启动: {url}", flush=True)
    print("[Atelier] 提示：关闭浏览器后也可在页面右上角点击「安全退出」或在此窗口按 Ctrl+C。", flush=True)

    if args.open_browser:
        def _open():
            time.sleep(0.4)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Atelier] 收到中断信号，正在释放显存...", flush=True)
    finally:
        engine.unload_model()
        server.server_close()
        print("[Atelier] 已安全退出。", flush=True)


if __name__ == "__main__":
    main()

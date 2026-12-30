#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
使用 .work/pydeps 中的纯 Python mobi 库解包《阿加莎·克里斯蒂侦探小说大全集（全85册）.mobi》，
提取全部正文 HTML 并清洗为干净 UTF-8 简体 .txt，校验无损后归档原 .mobi 并清空临时目录。
"""

from __future__ import annotations

import html
import os
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
TMP_ROOT = WORK / "tmp"
PYDEPS = WORK / "pydeps"
ARCHIVE = WORK / "archived_bundles"
DEST = ROOT / "raw" / "03_怪谈推理" / "阿加莎克里斯蒂" / "阿加莎克里斯蒂_侦探小说全集85册.txt"

TMP_ROOT.mkdir(parents=True, exist_ok=True)
ARCHIVE.mkdir(parents=True, exist_ok=True)
DEST.parent.mkdir(parents=True, exist_ok=True)

# 强制 C 盘零写入
os.environ["TMP"] = str(TMP_ROOT)
os.environ["TEMP"] = str(TMP_ROOT)

sys.path.insert(0, str(PYDEPS))
import mobi
import opencc
from bs4 import BeautifulSoup

RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_GARBLED = re.compile(r"[\ufffd\ue000-\uf8ff]")


def main():
    mobis = list(ROOT.glob("*阿加莎*.mobi"))
    if not mobis:
        print("[ERROR] 未找到阿加莎 .mobi 文件", flush=True)
        raise SystemExit(1)
    src = mobis[0]
    print(f"Extracting: {src.name} ({src.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)

    extract_dir = TMP_ROOT / "agatha_extract"
    if extract_dir.exists():
        shutil.rmtree(extract_dir, ignore_errors=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    tempdir, filepath = mobi.extract(str(src))
    print(f"Extracted tempdir={tempdir}", flush=True)
    print(f"Primary file={filepath}", flush=True)

    # 寻找全部 HTML/XHTML 正文
    tpath = Path(tempdir)
    fp = Path(filepath)
    html_files = []
    if fp.suffix.lower() in (".html", ".htm", ".xhtml"):
        html_files = [fp]
    else:
        # 可能是 epub 或文件夹
        if fp.suffix.lower() == ".epub":
            import zipfile
            with zipfile.ZipFile(fp, "r") as zf:
                zf.extractall(extract_dir)
            html_files = sorted(extract_dir.rglob("*.xhtml")) + sorted(extract_dir.rglob("*.html")) + sorted(extract_dir.rglob("*.htm"))
        else:
            html_files = sorted(tpath.rglob("*.html")) + sorted(tpath.rglob("*.xhtml")) + sorted(tpath.rglob("*.htm"))

    # 去重 & 过滤目录/元数据
    seen = set()
    clean_files = []
    for f in html_files:
        k = str(f.resolve())
        if k in seen:
            continue
        seen.add(k)
        low = f.name.lower()
        if any(s in low for s in ("toc.", "nav.", "ncx", "content.opf")):
            continue
        clean_files.append(f)

    print(f"Found {len(clean_files)} HTML file(s) to parse", flush=True)

    # 解析正文
    chunks = []
    RE_SCRIPT = re.compile(r"<(script|style|head|title|svg)[^>]*>.*?</\1>", re.S | re.I)
    RE_TAG = re.compile(r"<[^>]+>")
    RE_BLOCK = re.compile(r"</?(p|div|br|h[1-6]|li|tr|blockquote)[^>]*>", re.I)

    for i, f in enumerate(clean_files, 1):
        raw = f.read_bytes()
        txt = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "big5"):
            try:
                txt = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if txt is None:
            txt = raw.decode("utf-8", errors="replace")
        txt = RE_SCRIPT.sub(" ", txt)
        txt = RE_BLOCK.sub("\n", txt)
        txt = RE_TAG.sub("", txt)
        txt = html.unescape(txt)
        lines = [re.sub(r"[ \t\u3000]+", " ", ln).strip() for ln in txt.splitlines()]
        lines = [ln for ln in lines if ln]
        if lines:
            chunks.append("\n".join(lines))
        if i % 200 == 0:
            print(f"  parsed {i}/{len(clean_files)}...", flush=True)

    full_text = "\n\n".join(chunks)
    # 繁简检测
    cc = opencc.OpenCC("t2s")
    sample_han = "".join(RE_HAN.findall(full_text[:100_000]))
    conv_sample = cc.convert(sample_han)
    t2s_diff = sum(1 for a, b in zip(sample_han, conv_sample) if a != b) / (len(sample_han) or 1)
    converted = False
    if t2s_diff > 0.01:
        print(f"Detected Traditional Chinese (t2s_diff={t2s_diff:.2%}), converting...", flush=True)
        full_text = cc.convert(full_text)
        converted = True
    else:
        print(f"Already Simplified Chinese (t2s_diff={t2s_diff:.2%})", flush=True)

    full_text = re.sub(r"\n{3,}", "\n\n", full_text).strip() + "\n"
    non_ws = len(re.sub(r"\s+", "", full_text)) or 1
    han = len(RE_HAN.findall(full_text))
    han_ratio = han / non_ws
    garbled = len(RE_GARBLED.findall(full_text)) / non_ws

    print(f"Agatha stats: han={han:,} ({han/10000:.1f}万) | han_ratio={han_ratio:.2%} | garbled={garbled:.4%} | converted_t2s={converted}", flush=True)

    if han > 1_000_000 and han_ratio > 0.70 and garbled < 0.005:
        DEST.write_text(full_text, encoding="utf-8")
        print(f"[OK] Saved: {DEST} ({DEST.stat().st_size / 1024 / 1024:.2f} MB)", flush=True)
        arc = ARCHIVE / src.name
        shutil.move(str(src), str(arc))
        print(f"[ARCHIVED] {arc}", flush=True)
    else:
        print("[WARN] Quality check failed! Keeping original .mobi.", flush=True)

    # 清理临时解压残渣
    for p in (extract_dir, Path(tempdir)):
        if p.exists() and str(p).startswith(str(TMP_ROOT)):
            shutil.rmtree(p, ignore_errors=True)
            print(f"[CLEANED] {p}", flush=True)


if __name__ == "__main__":
    main()

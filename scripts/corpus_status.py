#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
world-lit-nanochat 语料进度与质检看板脚本（只读）
扫描 raw/ 下所有 .epub / .txt / .md 文件，统计文件数与有效汉字数，
同时展示三档不设上限的阶梯里程碑进度，并检测疑似问题文件。
"""

from __future__ import annotations

import argparse
import hashlib
import html
import os
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"

# 三档不设上限的阶梯里程碑（总有效汉字）
MILESTONES: List[Tuple[str, int, str, str]] = [
    ("Tier 1 · 黄金甜点首发", 120_000_000, "sweetspot_75m", "首发推荐，可立即开训"),
    ("Tier 2 · 0.1B 进阶档", 200_000_000, "mid_01b", "更厚语料支撑 100M+ 主干"),
    ("Tier 3 · 终极完全体", 400_000_000, "full_150m", "远期参考，不做硬上限截断"),
]

# 10 大风味远期参考配比（合计 4 亿汉字，仅作结构均衡参考，不设硬上限）
GENRE_TARGETS: Dict[str, int] = {
    "01_武侠江湖": 56_000_000,      # 14%
    "02_科幻未来": 56_000_000,      # 14%
    "03_怪谈推理": 48_000_000,      # 12%
    "04_奇幻神话": 44_000_000,      # 11%
    "05_古典白话": 32_000_000,      # 8%
    "06_中国现当代": 40_000_000,    # 10%
    "07_魔幻荒诞": 24_000_000,      # 6%
    "08_欧美俄苏经典": 52_000_000,  # 13%
    "09_日式审美": 28_000_000,      # 7%
    "10_史传戏剧随笔": 20_000_000,  # 5%
}

SUPPORTED_EXTS = {".txt", ".md", ".epub"}
OTHER_EBOOK_EXTS = {".azw3", ".mobi", ".pdf", ".azw", ".fb2"}

RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_SCRIPT_STYLE = re.compile(r"<(script|style|head|title|svg)[^>]*>.*?</\1>", re.S | re.I)
RE_TAG = re.compile(r"<[^>]+>")
RE_GARBLED = re.compile(r"[\ufffd\u0000-\u0008\u000b\u000c\u000e-\u001f\ue000-\uf8ff]")
RE_LATIN_NOISE = re.compile(r"[A-Za-z0-9_]")


def decode_bytes(data: bytes) -> Tuple[str, str]:
    """尝试常见中文编码解码文本"""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5", "utf-16"):
        try:
            text = data.decode(enc)
            return text, enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def extract_epub_text(path: Path) -> Tuple[str, str]:
    """轻量级 EPUB 正文纯文本提取（忽略图片/样式/脚本/标签）"""
    chunks: List[str] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = [
                n for n in zf.namelist()
                if n.lower().endswith((".xhtml", ".html", ".htm", ".xml"))
                and not any(
                    skip in n.lower()
                    for skip in ("toc.", "nav.", "content.opf", "container.xml", "meta-inf/", "ncx")
                )
            ]
            names.sort()
            for name in names:
                try:
                    raw = zf.read(name)
                except Exception:
                    continue
                txt, _ = decode_bytes(raw)
                txt = RE_SCRIPT_STYLE.sub(" ", txt)
                txt = RE_TAG.sub(" ", txt)
                txt = html.unescape(txt)
                if txt.strip():
                    chunks.append(txt)
    except zipfile.BadZipFile:
        return "", "bad-zip"
    except Exception as e:
        return "", f"error:{e}"
    return "\n".join(chunks), "epub"


def analyze_text(text: str) -> Dict[str, float]:
    total_chars = len(text)
    if total_chars == 0:
        return {"han": 0, "total": 0, "han_ratio": 0.0, "garbled_ratio": 0.0, "latin_ratio": 0.0}
    han_count = len(RE_HAN.findall(text))
    garbled_count = len(RE_GARBLED.findall(text))
    # 检查非空白字符中的乱码率与汉字率
    non_ws = len(re.sub(r"\s+", "", text)) or 1
    latin_count = len(RE_LATIN_NOISE.findall(text))
    return {
        "han": han_count,
        "total": total_chars,
        "han_ratio": han_count / non_ws,
        "garbled_ratio": garbled_count / non_ws,
        "latin_ratio": latin_count / non_ws,
    }


def normalize_book_title(filename: str) -> str:
    """归一化书名，用于检测同目录内疑似重复版本/译本"""
    stem = Path(filename).stem.lower()
    # 去掉常见来源后缀、括号注释、版本词
    stem = re.sub(r"\([^)]*(?:lib|library)[^)]*\)", "", stem)
    stem = re.sub(r"（[^）]*）|\([^)]*\)|【[^】]*】|\[[^\]]*\]", "", stem)
    for kw in [
        "新修版", "修订版", "三联版", "世纪新修版", "精校版", "全本精校版",
        "全集", "作品集", "套装", "译本", "全译本", "珍藏版", "插图版",
        "txt", "epub", "mobi", "azw3", "pdf",
    ]:
        stem = stem.replace(kw, "")
    stem = re.sub(r"[\s_\-—·.,，。！!？?：:]+", "", stem)
    return stem.strip()


def fmt_wan(n: int) -> str:
    """格式化为万字"""
    return f"{n / 10_000:,.1f}万"


def scan_corpus(raw_dir: Path) -> Tuple[dict, list, list]:
    stats = {}
    issues = []
    other_ebooks = []

    if not raw_dir.exists():
        print(f"[ERROR] 目录不存在: {raw_dir}", file=sys.stderr)
        sys.exit(1)

    genres = sorted(
        [d.name for d in raw_dir.iterdir() if d.is_dir()],
        key=lambda x: x
    )

    for genre in genres:
        gdir = raw_dir / genre
        stats[genre] = {"target": GENRE_TARGETS.get(genre, 0), "authors": {}}
        authors = sorted([d.name for d in gdir.iterdir() if d.is_dir()], key=lambda x: (x == "_群星", x))

        for author in authors:
            adir = gdir / author
            files = sorted([f for f in adir.rglob("*") if f.is_file()])
            supported = []
            seen_titles: Dict[str, List[str]] = defaultdict(list)

            a_han = 0
            a_bytes = 0
            a_count = 0

            for f in files:
                ext = f.suffix.lower()
                rel = f"{genre}/{author}/{f.name}"
                size = f.stat().st_size

                if ext in OTHER_EBOOK_EXTS:
                    other_ebooks.append((rel, size, ext))
                    norm = normalize_book_title(f.name)
                    if norm:
                        seen_titles[norm].append(f.name)
                    continue

                if ext not in SUPPORTED_EXTS:
                    continue

                supported.append(f)
                a_count += 1
                a_bytes += size

                if size < 10 * 1024:
                    issues.append(("过小文件(<10KB)", rel, f"{size:,} B"))

                if ext == ".epub":
                    text, note = extract_epub_text(f)
                    if note == "bad-zip" or note.startswith("error:"):
                        issues.append(("EPUB解析失败", rel, note))
                        continue
                else:
                    try:
                        data = f.read_bytes()
                        text, note = decode_bytes(data)
                    except Exception as e:
                        issues.append(("读取失败", rel, str(e)))
                        continue

                metrics = analyze_text(text)
                a_han += int(metrics["han"])

                if metrics["garbled_ratio"] > 0.005:
                    issues.append((
                        "高乱码率(>0.5%)",
                        rel,
                        f"乱码率={metrics['garbled_ratio']*100:.2f}%, 汉字占比={metrics['han_ratio']*100:.1f}%"
                    ))
                elif metrics["total"] > 2000 and metrics["han_ratio"] < 0.35:
                    issues.append((
                        "疑似非中文/扫描OCR脏文本",
                        rel,
                        f"汉字占比={metrics['han_ratio']*100:.1f}%, 字母数字占比={metrics['latin_ratio']*100:.1f}%"
                    ))

                norm = normalize_book_title(f.name)
                if norm:
                    seen_titles[norm].append(f.name)

            # 检查同目录疑似重复
            for norm, names in seen_titles.items():
                if len(names) > 1 and len(norm) >= 2:
                    issues.append((
                        "疑似重复书名/译本",
                        f"{genre}/{author}/",
                        " | ".join(names)
                    ))

            stats[genre]["authors"][author] = {
                "files": a_count,
                "han": a_han,
                "bytes": a_bytes,
            }

    return stats, issues, other_ebooks


def render_progress_bar(pct: float, width: int = 20) -> str:
    """渲染紧凑字符进度条（超 100% 时满格显示）"""
    filled = max(0, min(width, int(round(min(pct, 100.0) / 100.0 * width))))
    return "█" * filled + "░" * (width - filled)


def render_markdown(stats: dict, issues: list, other_ebooks: list) -> str:
    lines: List[str] = []
    lines.append("# `world-lit-nanochat` 语料进度与质检看板")
    lines.append("")

    total_han = 0
    total_target = 0
    total_files = 0
    for gdata in stats.values():
        total_files += sum(a["files"] for a in gdata["authors"].values())
        total_han += sum(a["han"] for a in gdata["authors"].values())
        total_target += gdata["target"]

    # 1. 不设上限的阶梯里程碑看板
    lines.append("## 1. 阶梯里程碑进度（不设硬上限）")
    lines.append("")
    lines.append(f"- 当前有效汉字总计：**{fmt_wan(total_han)}**（{total_files} 个受支持文件）")
    lines.append("")
    lines.append("| 里程碑 | 适配模型档位 | 参考阈值 | 当前进度 | 距阈值缺口 | 完成度 | 状态 |")
    lines.append("| :--- | :--- | ---: | :--- | ---: | ---: | :--- |")
    for label, threshold, tier_key, note in MILESTONES:
        pct = (total_han / threshold * 100.0) if threshold > 0 else 0.0
        gap = threshold - total_han
        gap_str = fmt_wan(gap) if gap > 0 else f"已超 +{fmt_wan(-gap)}"
        status = "✅ 已达标" if total_han >= threshold else f"⏳ 进行中（{note}）"
        bar = render_progress_bar(pct, width=16)
        lines.append(
            f"| {label} | `{tier_key}` | {fmt_wan(threshold)} | `{bar}` | {gap_str} | {pct:.1f}% | {status} |"
        )
    lines.append("")

    # 2. 大类结构分布（对照 Tier 3 远期参考配比，不作硬截断）
    lines.append("## 2. 大类结构分布（Tier 3 · 4 亿字远期参考）")
    lines.append("")
    lines.append("| 主风味 | 文件数 | 已到位汉字 | 占比 | 远期参考 | 距参考差额 | 参考完成度 |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

    for genre, gdata in stats.items():
        g_files = sum(a["files"] for a in gdata["authors"].values())
        g_han = sum(a["han"] for a in gdata["authors"].values())
        g_target = gdata["target"]
        share = (g_han / total_han * 100.0) if total_han > 0 else 0.0
        diff = g_han - g_target
        diff_str = f"+{fmt_wan(diff)}" if diff >= 0 else fmt_wan(-diff)
        pct = (g_han / g_target * 100) if g_target > 0 else 0.0
        lines.append(
            f"| `{genre}` | {g_files} | {fmt_wan(g_han)} | {share:.1f}% | {fmt_wan(g_target)} | {diff_str} | {pct:.1f}% |"
        )

    total_diff = total_han - total_target
    total_diff_str = f"+{fmt_wan(total_diff)}" if total_diff >= 0 else fmt_wan(-total_diff)
    total_pct = (total_han / total_target * 100) if total_target > 0 else 0.0
    lines.append(
        f"| **总计** | **{total_files}** | **{fmt_wan(total_han)}** | **100.0%** | **{fmt_wan(total_target)}** | **{total_diff_str}** | **{total_pct:.2f}%** |"
    )
    lines.append("")

    lines.append("## 3. 分作家明细")
    lines.append("")
    lines.append("| 主风味 | 作家 | 文件数 | 有效汉字 | 状态 |")
    lines.append("| :--- | :--- | ---: | ---: | :--- |")

    for genre, gdata in stats.items():
        for author, adata in gdata["authors"].items():
            status = "✅ 有货" if adata["han"] > 0 else "⬜ 空"
            lines.append(
                f"| `{genre}` | `{author}` | {adata['files']} | {fmt_wan(adata['han'])} | {status} |"
            )
    lines.append("")

    lines.append("## 4. 疑似问题文件质检")
    lines.append("")
    if not issues:
        lines.append("- 未检测到异常文件。")
    else:
        lines.append("| 问题类型 | 路径 | 详情 |")
        lines.append("| :--- | :--- | :--- |")
        for kind, rel, detail in issues:
            lines.append(f"| {kind} | `{rel}` | {detail} |")
    lines.append("")

    if other_ebooks:
        lines.append("## 5. 其他未计入字数的电子书格式（需转换或去重）")
        lines.append("")
        lines.append("| 路径 | 格式 | 大小 |")
        lines.append("| :--- | :--- | ---: |")
        for rel, size, ext in other_ebooks:
            lines.append(f"| `{rel}` | `{ext}` | {size / (1024*1024):.2f} MB |")
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="world-lit-nanochat corpus status & QC dashboard")
    parser.add_argument("--raw", type=Path, default=RAW_DIR, help="raw directory path")
    parser.add_argument("--save", type=Path, default=None, help="optional markdown output path")
    args = parser.parse_args()

    stats, issues, other_ebooks = scan_corpus(args.raw)
    md = render_markdown(stats, issues, other_ebooks)
    print(md)
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(md, encoding="utf-8")
        print(f"\n[Saved] {args.save}", file=sys.stderr)


if __name__ == "__main__":
    main()

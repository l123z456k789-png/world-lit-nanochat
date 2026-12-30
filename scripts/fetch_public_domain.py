#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
world-lit-nanochat 公版经典自动拉取脚本
特点：
1. C 盘零写入：TMP/TEMP/HF_HOME/MODELSCOPE_HOME 强制指向 .work/
2. 强制 HF_ENDPOINT=https://hf-mirror.com
3. 支持断点续传（.work/fetch_manifest.json + 原子落盘）
4. 自动编码检测、OpenCC 简繁转换（t2s）、中文占比/乱码率验货门禁
5. 自动输出成功书单与缺口清单 JSON/Markdown
"""

from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

# --- 强制 C 盘零写入环境变量 ---
ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
TMP_DIR = WORK / "tmp"
CACHE_DIR = WORK / "cache"
RAW_DIR = ROOT / "raw"
MANIFEST_PATH = WORK / "fetch_manifest.json"
REPORT_PATH = WORK / "fetch_report.json"

for d in (WORK, TMP_DIR, CACHE_DIR, WORK / "hf_home", WORK / "modelscope_home"):
    d.mkdir(parents=True, exist_ok=True)

os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["HF_HOME"] = str(WORK / "hf_home")
os.environ["MODELSCOPE_HOME"] = str(WORK / "modelscope_home")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import requests
from bs4 import BeautifulSoup
import opencc

CC_T2S = opencc.OpenCC("t2s")

HEADERS = {
    "User-Agent": "world-lit-nanochat-corpus-fetcher/1.0 (personal non-commercial research)"
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)

RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_GARBLED = re.compile(r"[\ufffd\ue000-\uf8ff]")


def load_manifest() -> dict:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"downloaded": {}}


def save_manifest(manifest: dict) -> None:
    tmp = MANIFEST_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)


def decode_best(data: bytes) -> Tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5", "utf-16"):
        try:
            return data.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace"), "utf-8-replace"


def count_han(text: str) -> int:
    return len(RE_HAN.findall(text))


def quality_check(text: str, min_han: int = 1000, min_han_ratio: float = 0.45) -> Tuple[bool, str, int]:
    non_ws = len(re.sub(r"\s+", "", text))
    if non_ws == 0:
        return False, "空文本", 0
    han = count_han(text)
    ratio = han / non_ws
    garbled = len(RE_GARBLED.findall(text)) / non_ws
    if han < min_han:
        return False, f"汉字数过少({han}<{min_han})", han
    if ratio < min_han_ratio:
        return False, f"汉字占比过低({ratio:.2%}<{min_han_ratio:.0%})", han
    if garbled > 0.01:
        return False, f"乱码率过高({garbled:.2%})", han
    return True, f"ok(han={han:,},ratio={ratio:.1%})", han


def write_verified_text(
    rel_dest: str,
    text: str,
    source: str,
    manifest: dict,
    convert_t2s: bool = False,
    min_han: int = 1000,
    min_han_ratio: float = 0.45,
) -> Tuple[bool, str]:
    dest = RAW_DIR / rel_dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    if convert_t2s:
        text = CC_T2S.convert(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    ok, msg, han = quality_check(text, min_han=min_han, min_han_ratio=min_han_ratio)
    if not ok:
        return False, msg
    part = TMP_DIR / (re.sub(r"[^A-Za-z0-9_]", "_", rel_dest)[-60:] + ".part")
    part.write_text(text, encoding="utf-8")
    shutil.move(str(part), str(dest))
    manifest["downloaded"][rel_dest] = {
        "source": source,
        "bytes": dest.stat().st_size,
        "han": han,
    }
    save_manifest(manifest)
    return True, msg


def http_get_bytes(url: str, retries: int = 2, timeout: int = 25) -> Optional[bytes]:
    for i in range(retries):
        try:
            r = SESSION.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code in (404, 410):
                return None
        except Exception as e:
            if i == retries - 1:
                print(f"    [WARN] GET failed: {url} ({e})", flush=True)
        time.sleep(1.0 * (i + 1))
    return None


def download_raw_file(
    url: str,
    rel_dest: str,
    manifest: dict,
    convert_t2s: bool = False,
    min_han: int = 2000,
    min_han_ratio: float = 0.45,
    results: Optional[dict] = None,
) -> bool:
    dest = RAW_DIR / rel_dest
    if rel_dest in manifest["downloaded"] and dest.exists() and dest.stat().st_size > 1000:
        print(f"  [SKIP] 已存在: {rel_dest}")
        if results is not None:
            results["skipped"].append(rel_dest)
        return True

    print(f"  [GET] {rel_dest} <- {url[:90]}...")
    data = http_get_bytes(url, retries=2, timeout=25)
    if not data:
        print(f"  [FAIL] 下载失败: {rel_dest}")
        if results is not None:
            results["failed"].append({"dest": rel_dest, "url": url, "reason": "HTTP失败"})
        return False

    text, enc = decode_best(data)
    ok, msg = write_verified_text(
        rel_dest, text, url, manifest,
        convert_t2s=convert_t2s, min_han=min_han, min_han_ratio=min_han_ratio
    )
    if ok:
        print(f"  [OK] {rel_dest} ({enc}) {msg}")
        if results is not None:
            results["ok"].append({"dest": rel_dest, "han": manifest["downloaded"][rel_dest]["han"], "source": url})
        return True
    else:
        print(f"  [REJECT] {rel_dest}: {msg}")
        if results is not None:
            results["failed"].append({"dest": rel_dest, "url": url, "reason": msg})
        return False


def fetch_direct_books(manifest: dict, results: dict) -> None:
    print("\n=== 1. 四大名著（weiyinfu/SiDaMingZhu 精校版）与鲁迅全集 ===")
    sida_base = "https://raw.githubusercontent.com/weiyinfu/SiDaMingZhu/master/src/"
    targets = [
        (sida_base + quote("红楼梦.txt"), "05_古典白话/曹雪芹/红楼梦.txt", False),
        (sida_base + quote("水浒全传.txt"), "05_古典白话/施耐庵/水浒全传.txt", False),
        (sida_base + quote("西游记.txt"), "05_古典白话/吴承恩/西游记.txt", False),
        (sida_base + quote("三国演义.txt"), "05_古典白话/_群星/三国演义.txt", False),
        (
            "https://raw.githubusercontent.com/hankinghu/literature-books/master/" + quote("鲁迅全集.txt"),
            "06_中国现当代/鲁迅/鲁迅全集.txt",
            False,
        ),
    ]
    for url, rel_dest, t2s in targets:
        download_raw_file(url, rel_dest, manifest, convert_t2s=t2s, min_han=10_000, results=results)


def fetch_verne_and_scifi_pd(manifest: dict, results: dict) -> None:
    print("\n=== 2. 科幻与怪谈公版经典（VeejaLiu/ScienceFictionCollection 中文版） ===")
    base = "https://raw.githubusercontent.com/VeejaLiu/ScienceFictionCollection/master/"
    verne_dir = "004 - Jules Gabriel Verne(儒勒·加布里埃尔·凡尔纳)"
    files = [
        # 凡尔纳三部曲
        (f"{verne_dir}/01-三部曲/[1868]《格兰特船长的儿女》.txt", "02_科幻未来/_群星/凡尔纳_格兰特船长的儿女.txt"),
        (f"{verne_dir}/01-三部曲/[1870]《海底两万里》(Vingt mille lieues sous les mers).txt", "02_科幻未来/_群星/凡尔纳_海底两万里.txt"),
        (f"{verne_dir}/01-三部曲/[1875]《神秘岛》.txt", "02_科幻未来/_群星/凡尔纳_神秘岛.txt"),
        # 大炮俱乐部三部曲
        (f"{verne_dir}/02-大炮俱乐部三部曲/[1865]《从地球到月球》(De la Terre à la Lune).txt", "02_科幻未来/_群星/凡尔纳_从地球到月球.txt"),
        (f"{verne_dir}/02-大炮俱乐部三部曲/[1870]《环绕月球》.txt", "02_科幻未来/_群星/凡尔纳_环绕月球.txt"),
        (f"{verne_dir}/02-大炮俱乐部三部曲/[1889]《北冰洋的幻想》(又名'扭转乾坤').txt", "02_科幻未来/_群星/凡尔纳_北冰洋的幻想.txt"),
        # 其他凡尔纳单本
        (f"{verne_dir}/[1863]《气球上的五星期》.txt", "02_科幻未来/_群星/凡尔纳_气球上的五星期.txt"),
        (f"{verne_dir}/[1864]《地心游记》.txt", "02_科幻未来/_群星/凡尔纳_地心游记.txt"),
        (f"{verne_dir}/[1866]《哈特拉斯船长历险记》.txt", "02_科幻未来/_群星/凡尔纳_哈特拉斯船长历险记.txt"),
        (f"{verne_dir}/[1873]《八十天环游地球》.txt", "02_科幻未来/_群星/凡尔纳_八十天环游地球.txt"),
        (f"{verne_dir}/[1877]《太阳系历险记》.txt", "02_科幻未来/_群星/凡尔纳_太阳系历险记.txt"),
        (f"{verne_dir}/[1881]《大木筏》.txt", "02_科幻未来/_群星/凡尔纳_大木筏.txt"),
        (f"{verne_dir}/[1882]《绿光》.txt", "02_科幻未来/_群星/凡尔纳_绿光.txt"),
        (f"{verne_dir}/[1882]《鲁滨逊学校》.txt", "02_科幻未来/_群星/凡尔纳_鲁滨逊学校.txt"),
        (f"{verne_dir}/[1888]《两年假期》.txt", "02_科幻未来/_群星/凡尔纳_两年假期.txt"),
        (f"{verne_dir}/[1892]《喀尔巴阡古堡》.txt", "02_科幻未来/_群星/凡尔纳_喀尔巴阡古堡.txt"),
        (f"{verne_dir}/[1894]《昂梯菲尔奇遇记》.txt", "02_科幻未来/_群星/凡尔纳_昂梯菲尔奇遇记.txt"),
        (f"{verne_dir}/[1895]《机器岛》.txt", "02_科幻未来/_群星/凡尔纳_机器岛.txt"),
        (f"{verne_dir}/[1897]《冰岛怪兽》.txt", "02_科幻未来/_群星/凡尔纳_冰岛怪兽.txt"),
        (f"{verne_dir}/[1905]《大海入侵》.txt", "02_科幻未来/_群星/凡尔纳_大海入侵.txt"),
        (f"{verne_dir}/[1906]《金火山》.txt", "02_科幻未来/_群星/凡尔纳_金火山.txt"),
        (f"{verne_dir}/[1908]《多瑙河领航员》.txt", "02_科幻未来/_群星/凡尔纳_多瑙河领航员.txt"),
        # 玛丽·雪莱
        ("005 - Mary Shelley(玛丽·雪莱)/[1818]《弗兰肯斯坦》(Frankenstein).txt", "02_科幻未来/_群星/玛丽雪莱_弗兰肯斯坦.txt"),
        # 柯南·道尔
        ("013 - Arthur Conan Doyle(亚瑟·柯南·道尔)/被遗忘的世界.txt", "03_怪谈推理/柯南道尔/被遗忘的世界.txt"),
    ]
    for src_path, rel_dest in files:
        url = base + quote(src_path, safe="/")
        download_raw_file(url, rel_dest, manifest, min_han=5000, results=results)


def parse_html_chapter(path: Path) -> str:
    raw = path.read_bytes()
    txt, _ = decode_best(raw)
    soup = BeautifulSoup(txt, "lxml")
    for tag in soup(["script", "style", "nav", "head"]):
        tag.decompose()
    text = soup.get_text("\n")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines)


def fetch_chinese_classic_novels(manifest: dict, results: dict) -> None:
    print("\n=== 3. 明清白话经典小说（luoxuhai/chinese-novel，shallow git clone） ===")
    repo_dir = CACHE_DIR / "chinese-novel"
    if not (repo_dir / "resources").exists():
        print("  [CLONE] luoxuhai/chinese-novel -> .work/cache/chinese-novel ...")
        cmd = ["git", "clone", "--depth", "1", "https://github.com/luoxuhai/chinese-novel.git", str(repo_dir)]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode != 0:
            print(f"  [FAIL] git clone 失败: {r.stderr[:300]}")
            results["failed"].append({"dest": "05_古典白话/_群星/*", "url": "luoxuhai/chinese-novel", "reason": "git clone 失败"})
            return

    resources = repo_dir / "resources"
    # 精选高质量白话名著，避免晦涩先秦古文和低质艳史
    curated = [
        ("谴责公案", "儒林外史"),
        ("世态人情", "喻世明言"),
        ("世态人情", "警世通言"),
        ("世态人情", "醒世恒言"),
        ("世态人情", "初刻拍案惊奇"),
        ("世态人情", "二刻拍案惊奇"),
        ("谴责公案", "今古奇观"),
        ("鬼怪神魔", "封神演义"),
        ("鬼怪神魔", "镜花缘"),
        ("历史演义", "东周列国志"),
        ("英雄传奇", "三侠五义"),
        ("英雄传奇", "儿女英雄传"),
        ("谴责公案", "官场现形记"),
        ("谴责公案", "二十年目睹之怪现状"),
        ("谴责公案", "孽海花"),
        ("谴责公案", "老残游记"),
        ("世态人情", "醒世姻缘传"),
        ("英雄传奇", "杨家将传"),
        ("鬼怪神魔", "三遂平妖传"),
        ("鬼怪神魔", "东游记"),
    ]
    for cat, name in curated:
        rel_dest = f"05_古典白话/_群星/{name}.txt"
        dest = RAW_DIR / rel_dest
        if rel_dest in manifest["downloaded"] and dest.exists():
            print(f"  [SKIP] 已存在: {rel_dest}")
            results["skipped"].append(rel_dest)
            continue

        book_dir = resources / cat / name
        if not book_dir.exists():
            # 兜底全分类搜索
            matches = list(resources.rglob(name))
            matches = [m for m in matches if m.is_dir()]
            if not matches:
                print(f"  [MISS] 未收录: {name}")
                results["gaps"].append(f"05_古典白话/_群星/{name}（仓库未收录）")
                continue
            book_dir = matches[0]

        files = [f for f in book_dir.iterdir() if f.is_file() and f.suffix.lower() in (".html", ".htm", ".txt")]
        def sort_key(p: Path):
            m = re.match(r"(\d+)", p.stem)
            return (0, int(m.group(1)), p.name) if m else (1, 0, p.name)
        files.sort(key=sort_key)

        if not files:
            continue

        parts = [f"《{name}》\n"]
        for f in files:
            if f.suffix.lower() == ".txt":
                t, _ = decode_best(f.read_bytes())
                parts.append(t.strip())
            else:
                parts.append(parse_html_chapter(f))
        full_text = "\n\n".join(p for p in parts if p)
        ok, msg = write_verified_text(
            rel_dest, full_text, f"luoxuhai/chinese-novel/{book_dir.parent.name}/{name}",
            manifest, min_han=10_000, min_han_ratio=0.55
        )
        if ok:
            print(f"  [OK] {rel_dest} ({len(files)}章) {msg}")
            results["ok"].append({"dest": rel_dest, "han": manifest["downloaded"][rel_dest]["han"], "source": "luoxuhai/chinese-novel"})
        else:
            print(f"  [REJECT] {rel_dest}: {msg}")
            results["failed"].append({"dest": rel_dest, "url": f"luoxuhai/{name}", "reason": msg})


def wikisource_get_pages_by_prefix(prefix: str, limit: int = 50) -> List[str]:
    try:
        r = SESSION.get(
            "https://zh.wikisource.org/w/api.php",
            params={
                "action": "query",
                "list": "allpages",
                "apprefix": prefix,
                "aplimit": limit,
                "format": "json",
            },
            timeout=20,
        )
        if r.status_code == 200:
            return [p["title"] for p in r.json().get("query", {}).get("allpages", [])]
    except Exception as e:
        print(f"  [WARN] Wikisource list failed ({prefix}): {e}")
    return []


def wikisource_get_text(title: str, retries: int = 3) -> str:
    for i in range(retries):
        try:
            r = SESSION.get(
                "https://zh.wikisource.org/w/api.php",
                params={
                    "action": "parse",
                    "page": title,
                    "prop": "text",
                    "format": "json",
                    "disabletoc": 1,
                },
                timeout=25,
            )
            if r.status_code == 200:
                html_str = r.json().get("parse", {}).get("text", {}).get("*", "")
                if not html_str:
                    return ""
                soup = BeautifulSoup(html_str, "lxml")
                for tag in soup(["script", "style", "table", ".mw-editsection", ".ws-noexport"]):
                    tag.decompose()
                lines = [ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip()]
                return "\n".join(lines)
        except Exception:
            time.sleep(1.5 * (i + 1))
    return ""


def fetch_wikisource_sets(manifest: dict, results: dict) -> None:
    print("\n=== 4. 中文维基文库公版名译（朱生豪译莎士比亚、现代日本小说集） ===")

    # 4a. 莎士比亚戏剧全集（朱生豪译）
    sh_pages = wikisource_get_pages_by_prefix("莎士比亞戲劇全集 (朱生豪)/", limit=50)
    print(f"  发现朱生豪译莎士比亚分剧页: {len(sh_pages)}")
    # 只抓顶层剧目页（不含再下一级幕/场），避免重复
    top_plays = [p for p in sh_pages if p.count("/") == 1]
    print(f"  顶层剧目: {len(top_plays)}")
    for title in top_plays:
        short = CC_T2S.convert(title.split("/", 1)[1]).strip()
        safe = re.sub(r'[\\/:*?"<>|]', "_", short)
        rel_dest = f"10_史传戏剧随笔/莎士比亚/朱生豪译_{safe}.txt"
        dest = RAW_DIR / rel_dest
        if rel_dest in manifest["downloaded"] and dest.exists():
            print(f"  [SKIP] 已存在: {rel_dest}")
            results["skipped"].append(rel_dest)
            continue
        txt = wikisource_get_text(title)
        if len(txt) < 1000:
            # 可能是总目录页，尝试跳过
            continue
        ok, msg = write_verified_text(
            rel_dest, txt, f"zh.wikisource:{title}", manifest,
            convert_t2s=True, min_han=2000, min_han_ratio=0.55
        )
        if ok:
            print(f"  [OK] {rel_dest} {msg}")
            results["ok"].append({"dest": rel_dest, "han": manifest["downloaded"][rel_dest]["han"], "source": f"zh.wikisource:{title}"})
        time.sleep(0.5)

    # 4b. 鲁迅译《现代日本小说集》（含芥川龙之介、夏目漱石等）
    jp_pages = wikisource_get_pages_by_prefix("現代日本小說集/", limit=50)
    if jp_pages:
        rel_dest = "09_日式审美/_群星/鲁迅译_现代日本小说集.txt"
        if rel_dest not in manifest["downloaded"] or not (RAW_DIR / rel_dest).exists():
            chunks = ["《现代日本小说集》（鲁迅等译）\n"]
            for p in jp_pages:
                t = wikisource_get_text(p)
                if len(t) > 300:
                    chunks.append(f"## {CC_T2S.convert(p.split('/',1)[1])}\n\n{t}")
                time.sleep(0.4)
            if len(chunks) > 1:
                ok, msg = write_verified_text(
                    rel_dest, "\n\n".join(chunks), "zh.wikisource:現代日本小說集",
                    manifest, convert_t2s=True, min_han=3000, min_han_ratio=0.55
                )
                if ok:
                    print(f"  [OK] {rel_dest} {msg}")
                    results["ok"].append({"dest": rel_dest, "han": manifest["downloaded"][rel_dest]["han"], "source": "zh.wikisource:現代日本小說集"})


def main():
    parser = argparse.ArgumentParser(description="Fetch public domain Chinese literature into raw/")
    parser.add_argument("--skip-wikisource", action="store_true", help="skip Wikisource fetching")
    args = parser.parse_args()

    manifest = load_manifest()
    results = {"ok": [], "skipped": [], "failed": [], "gaps": []}

    fetch_direct_books(manifest, results)
    fetch_verne_and_scifi_pd(manifest, results)
    fetch_chinese_classic_novels(manifest, results)
    if not args.skip_wikisource:
        fetch_wikisource_sets(manifest, results)

    REPORT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    total_new_han = sum(x["han"] for x in results["ok"])
    print("\n================ 拉取完成汇总 ================")
    print(f"新拉取成功: {len(results['ok'])} 本，合计 {total_new_han / 10_000:,.1f} 万汉字")
    print(f"跳过已存在: {len(results['skipped'])} 本")
    print(f"失败/拒绝:  {len(results['failed'])} 本")
    print(f"报告已保存: {REPORT_PATH}")


if __name__ == "__main__":
    main()

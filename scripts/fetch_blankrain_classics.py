#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 BlankRain/ebooks 批量拉取并按作家精准路由外国公版中文名著与部分经典译本。
- C 盘零写入：TMP/TEMP 强制指向 .work/tmp/
- 并发下载 + SSL/连接错误重试
- 自动去重、繁简检测、汉字占比与乱码率门禁
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".work"
TMP_DIR = WORK / "tmp"
RAW_DIR = ROOT / "raw"
MANIFEST_PATH = WORK / "fetch_manifest.json"
REPORT_PATH = WORK / "fetch_blankrain_report.json"

TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)

import requests

HEADERS = {"User-Agent": "world-lit-nanochat-fetcher/1.0"}
BASE = "https://raw.githubusercontent.com/BlankRain/ebooks/master/"
RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_GARBLED = re.compile(r"[\ufffd\ue000-\uf8ff]")

# 精选去重后的精确路由表: (远程文件名, 本地相对路径)
CURATED: List[Tuple[str, str]] = [
    # 03_怪谈推理/_群星
    ("爱伦·坡作品集_爱伦·坡_TXT小说天堂.txt", "03_怪谈推理/_群星/爱伦坡_作品集.txt"),

    # 07_魔幻荒诞
    ("百年孤独_加西亚·马尔克斯_TXT小说天堂.txt", "07_魔幻荒诞/马尔克斯/马尔克斯_百年孤独.txt"),
    ("霍乱时期的爱情_加西亚·马尔克斯_TXT小说天堂.txt", "07_魔幻荒诞/马尔克斯/马尔克斯_霍乱时期的爱情.txt"),
    ("一件事先张扬的凶杀案_加西亚·马尔克斯_TXT小说天堂.txt", "07_魔幻荒诞/马尔克斯/马尔克斯_一件事先张扬的凶杀案.txt"),
    ("迷宫中的将军_加西亚·马尔克斯_TXT小说天堂.txt", "07_魔幻荒诞/马尔克斯/马尔克斯_迷宫中的将军.txt"),
    ("博尔赫斯文集_博尔赫斯_TXT小说天堂.txt", "07_魔幻荒诞/博尔赫斯/博尔赫斯_文集.txt"),
    ("卡夫卡短篇集_卡夫卡_TXT小说天堂.txt", "07_魔幻荒诞/卡夫卡/卡夫卡_短篇集.txt"),
    ("城堡_卡夫卡_TXT小说天堂.txt", "07_魔幻荒诞/卡夫卡/卡夫卡_城堡.txt"),
    ("审判_卡夫卡_TXT小说天堂.txt", "07_魔幻荒诞/卡夫卡/卡夫卡_审判.txt"),

    # 08_欧美俄苏经典/陀思妥耶夫斯基
    ("卡拉马佐夫兄弟_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_卡拉马佐夫兄弟.txt"),
    ("罪与罚_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_罪与罚.txt"),
    ("白痴_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_白痴.txt"),
    ("被侮辱与被损害的人_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_被侮辱与被损害的人.txt"),
    ("外国文学-白夜_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_白夜.txt"),
    ("陀思妥耶夫斯基短篇小说选_陀思妥耶夫斯基_TXT小说天堂.txt", "08_欧美俄苏经典/陀思妥耶夫斯基/陀思妥耶夫斯基_短篇小说选.txt"),

    # 08_欧美俄苏经典/大仲马
    ("基督山伯爵_大仲马_TXT小说天堂.txt", "08_欧美俄苏经典/大仲马/大仲马_基督山伯爵.txt"),

    # 08_欧美俄苏经典/海明威
    ("老人与海_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_老人与海.txt"),
    ("丧钟为谁而鸣_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_丧钟为谁而鸣.txt"),
    ("太阳照常升起_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_太阳照常升起.txt"),
    ("永别了，武器_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_永别了武器.txt"),
    ("海明威短篇小说集_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_短篇小说集.txt"),
    ("尼克·亚当斯故事集_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_尼克亚当斯故事集.txt"),
    ("弗朗西斯·麦康伯短促的幸福生活_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_麦康伯短促的幸福生活.txt"),
    ("那片陌生的天地_海明威_TXT小说天堂.txt", "08_欧美俄苏经典/海明威/海明威_那片陌生的天地.txt"),

    # 08_欧美俄苏经典/_群星 — 托尔斯泰
    ("战争与和平_列夫·托尔斯泰_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/托尔斯泰_战争与和平.txt"),
    ("安娜·卡列尼娜_傅石球_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/托尔斯泰_安娜卡列尼娜.txt"),
    ("幼年·少年·青年_列夫·托尔斯泰_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/托尔斯泰_幼年少年青年.txt"),
    ("托尔斯泰传_罗曼·罗兰_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/罗曼罗兰_托尔斯泰传.txt"),

    # 08_欧美俄苏经典/_群星 — 契诃夫（按年份全套）
    ("契诃夫1880-1884年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1880_1884作品.txt"),
    ("契诃夫1886作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1886作品.txt"),
    ("契诃夫1887年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1887作品.txt"),
    ("契诃夫1888年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1888作品.txt"),
    ("契诃夫1889年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1889作品.txt"),
    ("契诃夫1890年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1890作品.txt"),
    ("契诃夫1891年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1891作品.txt"),
    ("契诃夫1892年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1892作品.txt"),
    ("契诃夫1893年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1893作品.txt"),
    ("契诃夫1894年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1894作品.txt"),
    ("契诃夫1895年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1895作品.txt"),
    ("契诃夫1896年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1896作品.txt"),
    ("契诃夫1897年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1897作品.txt"),
    ("契诃夫1898作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1898作品.txt"),
    ("契诃夫1899年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1899作品.txt"),
    ("契诃夫1900年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1900作品.txt"),
    ("契诃夫1902年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1902作品.txt"),
    ("契诃夫1903年作品_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_1903作品.txt"),
    ("小公务员之死_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_小公务员之死.txt"),
    ("带阁楼的房子_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_带阁楼的房子.txt"),
    ("第六病室_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_第六病室.txt"),
    ("装在套子里的人_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_装在套子里的人.txt"),
    ("跳来跳去的女人_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_跳来跳去的女人.txt"),
    ("鞋匠和魔鬼_契诃夫_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/契诃夫_鞋匠和魔鬼.txt"),

    # 08_欧美俄苏经典/_群星 — 雨果
    ("悲惨世界_维克多·雨果_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/雨果_悲惨世界.txt"),
    ("巴黎圣母院_维克多·雨果_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/雨果_巴黎圣母院.txt"),
    ("九三年_维克多·雨果_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/雨果_九三年.txt"),
    ("笑面人_维克多·雨果_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/雨果_笑面人.txt"),
    ("雨果诗选_维克多·雨果_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/雨果_诗选.txt"),

    # 08_欧美俄苏经典/_群星 — 巴尔扎克
    ("高老头_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_高老头.txt"),
    ("欧也妮·葛朗台_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_欧也妮葛朗台.txt"),
    ("幻灭_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_幻灭.txt"),
    ("幽谷百合_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_幽谷百合.txt"),
    ("交际花盛衰记_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_交际花盛衰记.txt"),
    ("贝姨_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_贝姨.txt"),
    ("邦斯舅舅_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_邦斯舅舅.txt"),
    ("被遗弃的女人_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_被遗弃的女人.txt"),
    ("苏镇舞会_巴尔扎克_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/巴尔扎克_苏镇舞会.txt"),

    # 08_欧美俄苏经典/_群星 — 狄更斯
    ("双城记_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_双城记.txt"),
    ("大卫·科波菲尔_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_大卫科波菲尔.txt"),
    ("远大前程_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_远大前程.txt"),
    ("雾都孤儿_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_雾都孤儿.txt"),
    ("匹克威克外传_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_匹克威克外传.txt"),
    ("董贝父子_狄更斯_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/狄更斯_董贝父子.txt"),

    # 08_欧美俄苏经典/_群星 — 莫泊桑、马克·吐温
    ("漂亮朋友_莫泊桑_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/莫泊桑_漂亮朋友.txt"),
    ("羊脂球_莫泊桑_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/莫泊桑_羊脂球.txt"),
    ("温泉_莫泊桑_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/莫泊桑_温泉.txt"),
    ("哈克贝利.芬历险记_马克·吐温_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/马克吐温_哈克贝利芬历险记.txt"),
    ("百万英镑_马克·吐温_TXT小说天堂.txt", "08_欧美俄苏经典/_群星/马克吐温_百万英镑.txt"),

    # 09_日式审美
    ("海边的卡夫卡_村上春树_TXT小说天堂.txt", "09_日式审美/村上春树/村上春树_海边的卡夫卡.txt"),
    ("罗生门_芥川龙之介_TXT小说天堂.txt", "09_日式审美/芥川龙之介/芥川龙之介_罗生门.txt"),
    ("芥川龙之介短篇小说选_芥川龙之介_TXT小说天堂.txt", "09_日式审美/芥川龙之介/芥川龙之介_短篇小说选.txt"),
    ("芥川龙之介精选集_芥川龙之介_TXT小说天堂.txt", "09_日式审美/芥川龙之介/芥川龙之介_精选集.txt"),
    ("我是猫_夏目漱石_TXT小说天堂.txt", "09_日式审美/_群星/夏目漱石_我是猫.txt"),
    ("人间失格_太宰治_TXT小说天堂.txt", "09_日式审美/_群星/太宰治_人间失格.txt"),
    ("太宰治作品选_太宰治_TXT小说天堂.txt", "09_日式审美/_群星/太宰治_作品选.txt"),
    ("斜阳_太宰治_TXT小说天堂.txt", "09_日式审美/_群星/太宰治_斜阳.txt"),
    ("女生徒_太宰治_TXT小说天堂.txt", "09_日式审美/_群星/太宰治_女生徒.txt"),
    ("跑吧！美乐斯_太宰治_TXT小说天堂.txt", "09_日式审美/_群星/太宰治_跑吧美乐斯.txt"),

    # 10_史传戏剧随笔/莎士比亚（全集一~六，跳过与全集重复的单本）
    ("莎士比亚全集一_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_01.txt"),
    ("莎士比亚全集二_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_02.txt"),
    ("莎士比亚全集三_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_03.txt"),
    ("莎士比亚全集四_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_04.txt"),
    ("莎士比亚全集五_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_05.txt"),
    ("莎士比亚全集六_莎士比亚_TXT小说天堂.txt", "10_史传戏剧随笔/莎士比亚/莎士比亚全集_06.txt"),
]


def decode_best(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "big5"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def fetch_one(src: str, rel_dest: str) -> dict:
    dest = RAW_DIR / rel_dest
    if dest.exists() and dest.stat().st_size > 1000:
        return {"status": "skip", "dest": rel_dest, "src": src, "han": 0}
    url = BASE + quote(src)
    last_err = ""
    for attempt in range(4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}"
                time.sleep(1.0 * (attempt + 1))
                continue
            text = decode_best(r.content).replace("\r\n", "\n").replace("\r", "\n")
            non_ws = len(re.sub(r"\s+", "", text)) or 1
            han = len(RE_HAN.findall(text))
            ratio = han / non_ws
            garbled = len(RE_GARBLED.findall(text)) / non_ws
            if han < 3000:
                return {"status": "reject", "dest": rel_dest, "src": src, "reason": f"汉字过少({han})"}
            if ratio < 0.50:
                return {"status": "reject", "dest": rel_dest, "src": src, "reason": f"汉字占比过低({ratio:.1%})"}
            if garbled > 0.01:
                return {"status": "reject", "dest": rel_dest, "src": src, "reason": f"乱码率过高({garbled:.2%})"}
            dest.parent.mkdir(parents=True, exist_ok=True)
            part = TMP_DIR / (re.sub(r"[^A-Za-z0-9_]", "_", rel_dest)[-50:] + f".{os.getpid()}.part")
            part.write_text(text, encoding="utf-8")
            shutil.move(str(part), str(dest))
            return {"status": "ok", "dest": rel_dest, "src": src, "han": han, "bytes": dest.stat().st_size, "ratio": round(ratio, 4)}
        except Exception as e:
            last_err = str(e)
            time.sleep(1.5 * (attempt + 1))
    return {"status": "fail", "dest": rel_dest, "src": src, "reason": last_err[:160]}


def main():
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {"downloaded": {}}
    ok_list, fail_list, reject_list, skip_list = [], [], [], []
    print(f"Starting download of {len(CURATED)} curated books (6 threads)...", flush=True)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(fetch_one, src, dst): (src, dst) for src, dst in CURATED}
        for i, fut in enumerate(as_completed(futs), 1):
            res = fut.result()
            st = res["status"]
            if st == "ok":
                ok_list.append(res)
                manifest["downloaded"][res["dest"]] = {
                    "source": f"BlankRain/ebooks/{res['src']}",
                    "bytes": res["bytes"],
                    "han": res["han"],
                }
                print(f"  [{i:2d}/{len(CURATED)}] [OK] {res['dest']} ({res['han']:,}字, {res['ratio']:.1%})", flush=True)
            elif st == "skip":
                skip_list.append(res)
                print(f"  [{i:2d}/{len(CURATED)}] [SKIP] {res['dest']}", flush=True)
            elif st == "reject":
                reject_list.append(res)
                print(f"  [{i:2d}/{len(CURATED)}] [REJECT] {res['dest']}: {res['reason']}", flush=True)
            else:
                fail_list.append(res)
                print(f"  [{i:2d}/{len(CURATED)}] [FAIL] {res['dest']}: {res['reason']}", flush=True)

    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(
        json.dumps({"ok": ok_list, "skip": skip_list, "reject": reject_list, "fail": fail_list}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    total_han = sum(x["han"] for x in ok_list)
    print("\n=== BlankRain/ebooks 拉取汇总 ===", flush=True)
    print(f"成功: {len(ok_list)} 本，合计 {total_han / 10_000:,.1f} 万汉字", flush=True)
    print(f"跳过: {len(skip_list)} | 拒绝: {len(reject_list)} | 失败: {len(fail_list)}", flush=True)


if __name__ == "__main__":
    main()

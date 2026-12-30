#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import html
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import opencc

ROOT = Path(__file__).resolve().parent.parent
cc = opencc.OpenCC("t2s")
RE_HAN = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
RE_SCRIPT = re.compile(r"<(script|style|head|title|svg)[^>]*>.*?</\1>", re.S | re.I)
RE_TAG = re.compile(r"<[^>]+>")


def check_epub(epub: Path):
    with zipfile.ZipFile(epub, "r") as zf:
        names = [
            n for n in zf.namelist()
            if n.lower().endswith((".xhtml", ".html", ".htm"))
            and not any(s in n.lower() for s in ("toc.", "nav.", "ncx", "meta-inf/"))
        ]
        sample_chunks = []
        total_han = 0
        total_nonws = 0
        for n in sorted(names):
            raw = zf.read(n).decode("utf-8", errors="replace")
            txt = html.unescape(RE_TAG.sub(" ", RE_SCRIPT.sub(" ", raw)))
            nonws = len(re.sub(r"\s+", "", txt))
            han = len(RE_HAN.findall(txt))
            total_nonws += nonws
            total_han += han
            if len("".join(sample_chunks)) < 40000 and han > 200:
                sample_chunks.append(txt[:5000])
        sample = "".join(sample_chunks)[:40000]
        s_han = "".join(RE_HAN.findall(sample))
        conv = cc.convert(s_han)
        diff = sum(1 for a, b in zip(s_han, conv) if a != b)
        diff_ratio = diff / (len(s_han) or 1)
        han_ratio = total_han / (total_nonws or 1)
        print(f"[{epub.name}]")
        print(f"   files={len(names)} | han={total_han:,} ({total_han/10000:.1f}万) | han_ratio={han_ratio:.1%} | t2s_diff={diff_ratio:.2%}")
        opfs = [n for n in zf.namelist() if n.lower().endswith(".opf")]
        if opfs:
            opf = zf.read(opfs[0]).decode("utf-8", errors="replace")
            mt = re.search(r"<dc:title[^>]*>(.*?)</dc:title>", opf, re.S)
            mc = re.findall(r"<dc:creator[^>]*>(.*?)</dc:creator>", opf, re.S)
            title = mt.group(1).strip() if mt else ""
            print(f"   title={title[:70]} | creators={mc[:6]}")


def dump_toc(pattern: str, max_items: int = 80):
    epubs = list(ROOT.glob(pattern))
    if not epubs:
        return
    epub = epubs[0]
    print(f"\n==================== TOC: {epub.name[:45]} ====================")
    with zipfile.ZipFile(epub, "r") as zf:
        ncx = [n for n in zf.namelist() if n.lower().endswith(".ncx")]
        if not ncx:
            print("No NCX found")
            return
        raw = zf.read(ncx[0]).decode("utf-8", errors="replace")
        root = ET.fromstring(raw)
        ns = "{http://www.daisy.org/z3986/2005/ncx/}"
        navmap = root.find(f"{ns}navMap")
        if navmap is None:
            print("No navMap found")
            return
        nps = navmap.findall(f"{ns}navPoint")
        print(f"Top-level navPoints: {len(nps)}")
        for i, np in enumerate(nps[:max_items], 1):
            t = np.find(f"{ns}navLabel/{ns}text")
            c = np.find(f"{ns}content")
            lbl = t.text.strip() if t is not None and t.text else ""
            src = c.attrib.get("src", "") if c is not None else ""
            print(f"  {i:3d}. {lbl}  [{src}]")
            if len(nps) <= 10:
                for sub in np.findall(f"{ns}navPoint")[:40]:
                    st = sub.find(f"{ns}navLabel/{ns}text")
                    sc = sub.find(f"{ns}content")
                    slbl = st.text.strip() if st is not None and st.text else ""
                    ssrc = sc.attrib.get("src", "") if sc is not None else ""
                    print(f"       - {slbl}  [{ssrc}]")


if __name__ == "__main__":
    print("=== EPUB SUMMARY ===")
    for f in sorted(ROOT.glob("*.epub")):
        check_epub(f)
    dump_toc("*乔治*马丁*.epub", 60)
    dump_toc("*全球悬疑大师*.epub", 60)

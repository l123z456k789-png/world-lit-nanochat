#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
「短篇完结机」微调 · 阶段一：从 raw/ 真名著书库挖掘 100% 真人短篇与真实章节收尾集

严格约束：
1. 仅读取 raw/、eval/probes.json、.work/tokenizer_16k/tokenizer.json、.work/val.jsonl（只读）
2. 全部输出写入 .work/closer_sft/
3. 零新依赖，复用 scripts/clean_and_prepare.py 已验证的抽取、OpenCC 繁转简、非正文剥离与打标逻辑
4. 绝对不启动训练
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

# 路径配置
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "raw"
WORK_DIR = ROOT / ".work"
OUT_DIR = WORK_DIR / "closer_sft"
TOK_DIR = WORK_DIR / "tokenizer_16k"
PROBES_PATH = ROOT / "eval" / "probes.json"
MAIN_VAL_JSONL = WORK_DIR / "val.jsonl"

# C 盘零写入：所有临时目录指向 .work/tmp
TMP_DIR = WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ["TMP"] = str(TMP_DIR)
os.environ["TEMP"] = str(TMP_DIR)
os.environ["TMPDIR"] = str(TMP_DIR)

# 复用 scripts/clean_and_prepare.py
sys.path.insert(0, str(ROOT / "scripts"))
import clean_and_prepare as cap  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

# ---- 正则规则 ----

# 显式分节符（用于长篇章节内部定位自然分节结尾）
RE_SECTION_BREAK = re.compile(
    r"^\s*(?:[*＊]{3,}|\*\s+\*\s+\*|[-—－–=＝~～]{3,}|[◆◇●○◎■□▲△★☆※·•・]{3,}|[◇◆●○]\s+[◇◆●○]\s+[◇◆●○])\s*$"
)
# 合集内常见小节/篇目分隔（孤立序号如 一、二、（三）、1、2、01 或 独立日期落款）
RE_SUBSECTION_HEAD = re.compile(
    r"^(?:[一二三四五六七八九十百零]{1,3}|[（(][一二三四五六七八九十百零\d]{1,3}[）)]|\d{1,3}\.?|[①②③④⑤⑥⑦⑧⑨⑩])\s*$"
)

# 合法句末终结标点（必须是严格规范的句末闭合）
RE_VALID_ENDING = re.compile(r"(?:[。！？]|。”|！”|？”|……”)$")

# 明显未完待续 / 悬念截断 / 章回预告结尾
RE_CLIFFHANGER_TAIL = re.compile(
    r"(?:欲知后事如何|且听下回分解|下回分解|未完待续|待续|下文再表|且看下文|不知后事如何|且看下回|未完|（未完）|\[未完\]|只见[。！？]?$|只听[。！？]?$|便见[。！？]?$|说道[：:]?$|问道[：:]?$|答道[：:]?$|心想[：:]?$|暗想[：:]?$|忽听[。！？]?$|突然[。！？]?$)"
)

# 尾行噪音：日期落款、完结标记、注释、出处、水印等（可剥离后再复检）
RE_TAIL_END_MARKER = re.compile(
    r"^[（(\[【\s—\-—－~～*]*(?:全文完|本章完|本节完|本回完|本篇完|此节完|卷终|终|完|剧终|完结|END|THE\s+END)[）)\]】\s—\-—－~～*。！!.]*$",
    re.I,
)
RE_TAIL_DATE_SIGNOFF = re.compile(
    r"^(?:(?:写于|作于|记于|译于|成稿于|完成于|修订于|补记于|附记于|定稿于|脱稿于|初稿于|稿于|校于|编于|录于)[^。\n]{0,60}[。.]?$"
    r"|(?:[一二三四五六七八九十〇零\d]{4}年[一二三四五六七八九十〇零\d]{1,2}月(?:[一二三四五六七八九十〇零\d]{1,2}日)?(?:[清晨中午傍晚夜晚深夜凌晨草记]|初稿|定稿|修订|于[\u4e00-\u9fff]{1,12})*)[。.]?$"
    r"|(?:公元前?\s*\d{1,4}\s*年.*$)"
    r"|(?:[甲乙丙丁戊己庚辛壬癸][子丑寅卯辰巳午未申酉戌亥]年.*$)"
    r"|(?:民国[一二三四五六七八九十〇零\d]{1,3}年.*$))"
)
RE_TAIL_NOTE_OR_META = re.compile(
    r"^(?:(?:译者注|编者注|作者注|原注|校注|题注|按语|按|注|附注|注释|说明|出处|来源|选自|原载|刊于|初刊|收于|载于|节选自|转自|录自)[：:\s]"
    r"|[（(\[【]\s*(?:注\s*)?\d{1,3}\s*[）)\]】]"
    r"|〔\s*(?:注\s*)?\d{1,3}\s*〕"
    r"|[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]"
    r"|^[\u4e00-\u9fff·•・]{2,20}[（(]\s*[A-Za-z][A-Za-z\s'\-.,]{2,50}\s*[）)][，,、：:]"
    r"|[（(]\s*(?:选自|原载|节选自|注|译注|编注|作者按|译者按|题注|据|见|参见|详见)[^）)]{0,80}[）)][。.]?$"
    r"|[（(]\s*《[^》]{1,40}》[^）)]{0,40}[）)][。.]?$"
    r"|——?\s*《[^》]{1,40}》[。.]?$"
    r"|《[^》]{1,40}》(?:第[一二三四五六七八九十\d]+[卷章节回篇])?[。.]?$"
    r"|【[^】]{0,20}(?:完|注|译|编|出处|来源|未完)[^】]{0,40}】$)"
)
# 带编号或生平年份的章尾译注行（如 (1)乔治·库伦坎普夫（Georg Kulenkampff，1898—1948），……）
RE_TAIL_NUMBERED_FOOTNOTE = re.compile(
    r"^(?:[（(\[]\s*\d{1,3}\s*[）)\]]|\d{1,2}[.、．]\s*)\s*[^\n]{0,280}$"
)
# 样本内不应出现的非正文标题开头（如 后记一、序言、前言、作者按）
RE_NON_BODY_START = re.compile(
    r"^(?:后记|前言|序言|自序|代序|总序|译者序|译序|附记|编者按|译者按|作者简介|题解|解题|说明|附录|内容简介)[一二三四五六七八九十\d\s·—\-：:]*$"
)
# 分类表/大段缩写噪音
RE_TABLE_MARKER = re.compile(r"^[X×]{1,5}$")
RE_TAIL_AUTHOR_SIGN = re.compile(
    r"^(?:——|—|--)\s*[\u4e00-\u9fff·•A-Za-z\s]{1,20}$"
)
# 样本内残留明显脏元数据
RE_DIRTY_BODY = re.compile(
    r"(?:https?://|www\.[a-z0-9\-]+\.[a-z]{2,}|ISBN|图书在版编目|版权所有|侵权必究|微信公众号|扫码关注|TXT下载|电子书下载|Z-?Library|calibre)",
    re.I,
)
# 未完待续单独检测（直接整条丢弃，不剥离）
RE_UNFINISHED_MARKER = re.compile(
    r"(?:未完待续|待续|欲知后事如何|且听下回分解|下回分解|不知后事如何|且看下回分解|（未完）|【未完】|\[未完\])"
)

# 句末切分正则：切分自然句，并保持闭合引号/右括号附着在句末（使用 findall 避免变长 lookbehind）
RE_SENTENCE_TOKEN = re.compile(r"[^。！？…]+(?:……[”’]?|[。！？]+[”’）)】]?|…+)|.+")

# ---- 参数常量 ----

CLASS_A_MIN_HAN = 180
CLASS_A_MAX_HAN = 450

CLASS_B_MIN_HAN = 220
CLASS_B_MAX_HAN = 420
CLASS_B_MIN_CHAPTER_HAN = 460  # 长篇章节/分节需大于此字数才作为 B 类来源

PROMPT_MIN_HAN = 25
PROMPT_MAX_HAN = 80
PROMPT_MAX_RATIO = 0.35

COMPLETION_MIN_TOKENS = 100
COMPLETION_MAX_TOKENS = 270
TOTAL_MAX_TOKENS = 512

TARGET_TOTAL_MIN = 8000
TARGET_TOTAL_MAX = 12000
TARGET_TOTAL = 10500  # 目标落在 8,000~12,000 黄金中段

MAX_PER_AUTHOR = 600          # 单名家上限（500~600 区间）
MAX_PER_QUNXING = 1000        # 群星合集桶（内含多位作家）上限
MAX_GENRE_RATIO = 0.18        # 单主风味占比 <= 18%
VAL_RATIO = 0.05              # ~5% 验证集
SEED = 2026


@dataclass
class CloserSample:
    sample_id: str
    source_type: str       # "A_short" | "B_ending"
    genre: str
    author: str
    micro_tag: str
    quote_ratio: float
    source_file: str
    chapter_id: str
    chapter_key: str       # 用于章节级零泄漏切分
    han_count: int
    prompt_han: int
    completion_han: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    tags: str
    prompt_text: str
    completion_text: str
    full_text: str         # prompt_text + completion_text（不含标签和 eos）
    sha256: str
    han_sha256: str
    prefix_fp: str
    comp_prefix_fp: str
    stripped_tail_lines: int
    split_origin: str      # "chapter_end" | "section_break" | "short_chapter"


def han_only(text: str) -> str:
    return "".join(cap.RE_HAN.findall(text))


def han_count(text: str) -> int:
    return len(cap.RE_HAN.findall(text))


def sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def is_chapter_in_val(chapter_key: str, val_ratio: float = VAL_RATIO) -> bool:
    h = int(hashlib.sha256(chapter_key.encode("utf-8")).hexdigest()[:8], 16)
    return (h % 1000) < int(val_ratio * 1000)


def strip_leading_noise(lines: List[str]) -> List[str]:
    """剥离候选段首的孤立章节标题、分隔符、空行。"""
    out = list(lines)
    while out:
        s = out[0].strip()
        if not s:
            out.pop(0)
            continue
        if cap.RE_BARE_CHAPTER_HEADING.match(s):
            out.pop(0)
            continue
        if RE_SECTION_BREAK.match(s):
            out.pop(0)
            continue
        if cap.RE_FRONT_META_LINE.search(s) and len(s) <= 40:
            out.pop(0)
            continue
        # 单独一行很短的章节标题（如“第一章 偶遇”）且无句末标点
        if len(s) <= 24 and re.match(r"^(?:第[一二三四五六七八九十百千万零\d]+[章回节卷部篇集]|Chapter\s+\d+)", s, re.I):
            out.pop(0)
            continue
        break
    return out


def strip_trailing_noise(lines: List[str], max_strip: int = 8) -> Tuple[List[str], int, bool]:
    """
    迭代剥离末尾噪音行（日期落款、完结标记、编号译注、生平注、出处、水印等）。
    返回: (stripped_lines, num_stripped, hit_unfinished_marker)
    """
    out = [l.strip() for l in lines if l.strip()]
    stripped = 0
    for _ in range(max_strip + 2):
        if not out:
            break
        last = out[-1]
        if RE_UNFINISHED_MARKER.search(last):
            return out, stripped, True
        is_noise = False
        if RE_SECTION_BREAK.match(last):
            is_noise = True
        elif RE_TAIL_END_MARKER.match(last):
            is_noise = True
        elif len(last) <= 80 and RE_TAIL_DATE_SIGNOFF.match(last):
            is_noise = True
        elif len(last) <= 280 and RE_TAIL_NOTE_OR_META.match(last):
            is_noise = True
        elif len(last) <= 300 and RE_TAIL_NUMBERED_FOOTNOTE.match(last):
            # 编号行带括号外文/年份/解释词才视为脚注，防止误删正文中编号列表
            if re.search(r"(?:\d{3,4}\s*[-—–~～]\s*\d{3,4}|[（(][A-Za-z][^）)]{1,40}[）)]|意为|即指|译者|注释|参见|原文|又称|简称)", last):
                is_noise = True
        elif len(last) <= 30 and RE_TAIL_AUTHOR_SIGN.match(last):
            is_noise = True
        elif cap.RE_PAGE_NUM.match(last):
            is_noise = True
        elif len(last) <= 120 and cap.RE_AD_LINE.search(last):
            is_noise = True
        elif len(last) <= 240 and cap.RE_BIO_FOOTNOTE.match(last):
            is_noise = True
        if is_noise and stripped < max_strip + 2:
            out.pop()
            stripped += 1
        else:
            break
    # 也去掉正文中最后一段末尾的内联（完）/【完】
    if out:
        tail = out[-1]
        if RE_UNFINISHED_MARKER.search(tail):
            return out, stripped, True
        cleaned_tail = re.sub(
            r"\s*[（(\[【](?:全文完|本章完|本节完|本回完|本篇完|完|END)[）)\]】]\s*$",
            "",
            tail,
            flags=re.I,
        ).strip()
        if cleaned_tail != tail:
            stripped += 1
            if cleaned_tail:
                out[-1] = cleaned_tail
            else:
                out.pop()
    return out, stripped, False


def check_quotes_balanced(text: str) -> bool:
    if text.count("“") != text.count("”"):
        return False
    # 不允许出现明显悬空的半截 ASCII 双引号
    if text.count('"') % 2 != 0:
        return False
    # 检查中文双引号嵌套/顺序是否合法（任何时刻右引号不能多于左引号）
    depth = 0
    for ch in text:
        if ch == "“":
            depth += 1
        elif ch == "”":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def split_sentences_preserve_paragraphs(text: str) -> List[str]:
    """
    将段落文本切分为自然句子列表，保留换行边界信息以便后续拼接还原自然格式。
    """
    paras = [p.strip() for p in text.split("\n") if p.strip()]
    pieces: List[str] = []
    for pi, p in enumerate(paras):
        # 按句末标点切分，同时避免切出只有标点的碎片
        raw_parts = [s for s in RE_SENTENCE_TOKEN.findall(p) if s]
        merged: List[str] = []
        for part in raw_parts:
            if merged and not cap.RE_HAN.search(part):
                merged[-1] += part
            else:
                merged.append(part)
        for si, s in enumerate(merged):
            if si == len(merged) - 1 and pi < len(paras) - 1:
                pieces.append(s + "\n")
            else:
                pieces.append(s)
    return pieces


def pick_prompt_completion(text: str) -> Optional[Tuple[str, str]]:
    """
    严格按自然句末标点将开头切作 prompt_text（目标约 25~80 汉字，不超过总长 35%），
    其余部分作为 completion_text。
    优先级：
      1) 1~2 句, prompt_han in [25, min(80, 35%)]
      2) 3~4 短句（如短促对白）, prompt_han in [25, min(80, 35%)]
      3) 1~2 句, prompt_han in [15, min(90, 38%)]
    """
    total_han = han_count(text)
    if total_han < 130:
        return None
    sents = split_sentences_preserve_paragraphs(text)
    if len(sents) < 2:
        return None

    tiers = [
        ((2, 1), PROMPT_MIN_HAN, min(PROMPT_MAX_HAN, int(total_han * PROMPT_MAX_RATIO))),
        ((3, 4), PROMPT_MIN_HAN, min(PROMPT_MAX_HAN, int(total_han * PROMPT_MAX_RATIO))),
        ((2, 1), 15, min(90, int(total_han * 0.38))),
    ]

    for n_choices, min_ph, max_ph in tiers:
        if max_ph < min_ph:
            continue
        cands: List[Tuple[str, str]] = []
        for n in n_choices:
            if len(sents) <= n:
                continue
            p = "".join(sents[:n]).strip()
            c = "".join(sents[n:]).strip()
            if not p or not c:
                continue
            ph = han_count(p)
            ch = han_count(c)
            if min_ph <= ph <= max_ph and ch >= 80 and RE_VALID_ENDING.search(p):
                cands.append((p, c))
        if cands:
            for p, c in cands:
                if p.count("“") == p.count("”"):
                    return p, c
            return cands[0]
    return None


def split_paragraphs_by_section_breaks(paras: List[str], allow_subsection_heads: bool = False) -> List[List[str]]:
    """
    按显式分节符（***、--- 等）将段落列表切分为多个自然小节。
    在合集类大章节中（allow_subsection_heads=True），也按孤立序号（一、二、1、2）和独立日期落款切分自然结尾。
    """
    sections: List[List[str]] = []
    cur: List[str] = []
    for p in paras:
        if RE_SECTION_BREAK.match(p):
            if cur:
                sections.append(cur)
                cur = []
        elif allow_subsection_heads and RE_SUBSECTION_HEAD.match(p):
            if cur:
                sections.append(cur)
                cur = []
        elif allow_subsection_heads and len(p) <= 50 and RE_TAIL_DATE_SIGNOFF.match(p):
            if cur:
                sections.append(cur)
                cur = []
        else:
            cur.append(p)
    if cur:
        sections.append(cur)
    return sections


def build_b_ending_candidates(
    paras: List[str],
    min_han: int = 190,
    max_han: int = 440,
) -> List[str]:
    """
    从真实结尾由后往前按完整自然段累加，返回所有总汉字数落在 [min_han, max_han] 之间的
    候选收尾区块（开头必须落在真实自然段首，严禁从半句话中间强行截断）。
    """
    if not paras:
        return []
    acc: List[str] = []
    total_h = 0
    results: List[str] = []
    for p in reversed(paras):
        ph = han_count(p)
        if ph == 0:
            continue
        if total_h + ph > max_han:
            break
        acc.append(p)
        total_h += ph
        if min_han <= total_h <= max_han:
            results.append("\n".join(reversed(acc)))
    return results


def load_probe_ngrams(probes_path: Path, n: int = 12) -> Tuple[List[str], Set[str]]:
    """加载 eval/probes.json 14 道考卷的正文 Han 字符串及其 n-gram 集合用于零重合校验。"""
    data = json.loads(probes_path.read_text(encoding="utf-8"))
    probe_hans: List[str] = []
    ngrams: Set[str] = set()
    for p in data["probes"]:
        prompt = p["prompt"]
        body = re.sub(r"<\|[^|]+\|>", "", prompt)
        h = han_only(body)
        if h:
            probe_hans.append(h)
            if len(h) >= n:
                for i in range(len(h) - n + 1):
                    ngrams.add(h[i : i + n])
            else:
                ngrams.add(h)
    return probe_hans, ngrams


def load_main_val_fingerprints(val_jsonl: Path, k: int = 24) -> Set[str]:
    """从 .work/val.jsonl 提取每块的头/中/尾 24 字汉字指纹，用于检测与主验证集的明显整段重合。"""
    fps: Set[str] = set()
    if not val_jsonl.exists():
        return fps
    with val_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = re.sub(r"<\|[^|]+\|>", "", obj.get("text", ""))
            h = han_only(txt)
            if len(h) >= k:
                # 取头、中、尾多个锚点及每 120 字滑动锚点
                for pos in range(0, len(h) - k + 1, 120):
                    fps.add(h[pos : pos + k])
                fps.add(h[-k:])
    return fps


def has_ngram_overlap(h: str, ng_set: Set[str], n: int) -> bool:
    if len(h) < n:
        return h in ng_set
    for i in range(0, len(h) - n + 1):
        if h[i : i + n] in ng_set:
            return True
    return False


def has_main_val_overlap(h: str, val_fps: Set[str], k: int = 24) -> bool:
    if not val_fps or len(h) < k:
        return False
    # 快速步长检测（步长 6 足以捕获 >=30 字的任何连续重合）
    for i in range(0, len(h) - k + 1, 6):
        if h[i : i + k] in val_fps:
            return True
    if h[-k:] in val_fps:
        return True
    return False


def percentiles(vals: Sequence[int]) -> Dict[str, float]:
    if not vals:
        return {"min": 0, "p10": 0, "median": 0, "p90": 0, "max": 0, "mean": 0.0}
    s = sorted(vals)
    n = len(s)

    def pct(p: float) -> int:
        idx = min(n - 1, max(0, int(round((n - 1) * p))))
        return s[idx]

    return {
        "min": s[0],
        "p10": pct(0.10),
        "median": pct(0.50),
        "p90": pct(0.90),
        "max": s[-1],
        "mean": round(sum(s) / n, 2),
    }


def main() -> None:
    t0 = time.time()
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 加载分词器: {TOK_DIR / 'tokenizer.json'}")
    tok = Tokenizer.from_file(str(TOK_DIR / "tokenizer.json"))
    meta = json.loads((TOK_DIR / "meta.json").read_text(encoding="utf-8"))
    eos_id = int(meta["eos_id"])
    print(f"[INFO] T2S引擎: {cap.T2S_ENGINE} | eos_id={eos_id} | vocab={meta['vocab_size']}")

    probe_hans, probe_12grams = load_probe_ngrams(PROBES_PATH, n=12)
    print(f"[INFO] 已加载评测探针: {len(probe_hans)} 条 ({len(probe_12grams)} 个 12-gram 指纹)")

    main_val_fps = load_main_val_fingerprints(MAIN_VAL_JSONL, k=24)
    print(f"[INFO] 已加载主 val.jsonl 指纹: {len(main_val_fps):,} 个 24-gram 锚点")

    rejects = Counter()
    stats = Counter()

    # 收集 raw/ 下所有支持的文件
    files: List[Tuple[str, str, Path]] = []
    for genre_dir in sorted(RAW_DIR.iterdir()):
        if not genre_dir.is_dir():
            continue
        genre = cap.clean_genre_tag(genre_dir.name)
        for author_dir in sorted(genre_dir.iterdir()):
            if not author_dir.is_dir():
                continue
            author = cap.clean_author_tag(author_dir.name)
            for p in sorted(author_dir.rglob("*")):
                if p.is_file() and p.suffix.lower() in cap.SUPPORTED_EXTS:
                    files.append((genre, author, p))
    print(f"[INFO] 扫描到 {len(files)} 个原始电子书文件")

    # 候选池
    candidates_a: List[CloserSample] = []
    candidates_b: List[CloserSample] = []

    seen_sha: Set[str] = set()
    seen_han_sha: Set[str] = set()
    seen_prefix_fp: Set[str] = set()
    seen_comp_prefix_fp: Set[str] = set()

    def try_register_candidate(
        source_type: str,
        split_origin: str,
        raw_paras: List[str],
        genre: str,
        author: str,
        rel_path: str,
        chapter_id: str,
    ) -> Optional[CloserSample]:
        stats["candidates_inspected"] += 1
        paras = strip_leading_noise(raw_paras)
        paras, n_stripped, hit_unfinished = strip_trailing_noise(paras)
        if hit_unfinished:
            rejects["unfinished_marker"] += 1
            return None
        if not paras:
            rejects["empty_after_strip"] += 1
            return None

        # 跳过首行为“后记一 / 前言 / 序言”等非正文标题的短章/小节
        if paras and len(paras[0]) <= 20 and RE_NON_BODY_START.match(paras[0].strip()):
            rejects["non_body_heading_start"] += 1
            return None

        if source_type == "A_short":
            cand_texts = ["\n".join(paras).strip()]
            h_check = han_count(cand_texts[0])
            if not (CLASS_A_MIN_HAN <= h_check <= CLASS_A_MAX_HAN):
                rejects["length_out_of_range_A"] += 1
                return None
        else:
            cand_texts = build_b_ending_candidates(paras, 190, 440)
            if not cand_texts:
                rejects["no_valid_b_block"] += 1
                return None

        # 对所有候选区块进行全套质检，优先挑选 completion_tokens 落在 [100, 270] 且最接近 185 的自然收尾区块
        best_choice = None
        last_reject = "no_valid_b_block"
        TARGET_COMP_TOKENS = 185
        for text in cand_texts:
            if RE_DIRTY_BODY.search(text):
                last_reject = "dirty_meta_in_body"
                continue
            # 跳过表格/分类分级说明（如连续多行 XXXXX / XXXX / XXX）
            if sum(1 for ln in text.splitlines() if RE_TABLE_MARKER.match(ln.strip())) >= 2:
                last_reject = "table_or_list_noise"
                continue
            if not RE_VALID_ENDING.search(text):
                last_reject = "invalid_ending_punct"
                continue
            if RE_CLIFFHANGER_TAIL.search(text[-20:]):
                last_reject = "cliffhanger_tail"
                continue
            if not check_quotes_balanced(text):
                last_reject = "unbalanced_quotes"
                continue
            pc = pick_prompt_completion(text)
            if pc is None:
                last_reject = "prompt_completion_split_fail"
                continue
            prompt_text, completion_text = pc
            if not RE_VALID_ENDING.search(completion_text):
                last_reject = "completion_invalid_ending"
                continue
            h_full = han_only(text)
            h_comp = han_only(completion_text)
            if len(h_full) < 120 or len(h_comp) < 80:
                last_reject = "too_few_han_chars"
                continue
            micro_tag, q_ratio = cap.classify_micro_tag(text)
            tags = f"<|{genre}|><|{author}|><|{micro_tag}|>"
            tag_ids = tok.encode(tags).ids
            prompt_ids = tok.encode(prompt_text).ids
            comp_ids = tok.encode(completion_text).ids
            p_tok = len(prompt_ids)
            c_tok = len(comp_ids)
            tot_tok = len(tag_ids) + p_tok + c_tok + 1
            if p_tok > 100:
                last_reject = "prompt_tokens_over_100"
                continue
            if c_tok < COMPLETION_MIN_TOKENS:
                last_reject = "completion_tokens_too_short"
                continue
            if c_tok > COMPLETION_MAX_TOKENS:
                last_reject = "completion_tokens_too_long"
                continue
            if tot_tok > TOTAL_MAX_TOKENS:
                last_reject = "total_tokens_over_512"
                continue

            dist = abs(c_tok - TARGET_COMP_TOKENS)
            if best_choice is None or dist < best_choice[0]:
                best_choice = (
                    dist,
                    text,
                    prompt_text,
                    completion_text,
                    h_full,
                    han_count(text),
                    han_count(prompt_text),
                    han_count(completion_text),
                    micro_tag,
                    q_ratio,
                    tags,
                    p_tok,
                    c_tok,
                    tot_tok,
                )

        if best_choice is None:
            rejects[last_reject] += 1
            return None

        (
            _,
            text,
            prompt_text,
            completion_text,
            h_full,
            h_cnt,
            p_han,
            c_han,
            micro_tag,
            q_ratio,
            tags,
            p_tok,
            c_tok,
            tot_tok,
        ) = best_choice

        # 汉字提取与去重指纹
        h_comp = han_only(completion_text)
        s_sha = sha256_hex(text)
        h_sha = sha256_hex(h_full)
        p_fp = h_full[:30]
        cp_fp = h_comp[:30]

        if s_sha in seen_sha or h_sha in seen_han_sha:
            rejects["dup_exact_sha256"] += 1
            return None
        if p_fp in seen_prefix_fp or cp_fp in seen_comp_prefix_fp:
            rejects["dup_prefix_fp"] += 1
            return None

        # 与 eval/probes.json 零重合校验
        if has_ngram_overlap(h_full, probe_12grams, 12):
            rejects["probe_overlap"] += 1
            return None

        # 与主 val.jsonl 明显整段重合避开
        if has_main_val_overlap(h_full, main_val_fps, 24):
            rejects["main_val_overlap"] += 1
            return None

        # 注册去重集合
        seen_sha.add(s_sha)
        seen_han_sha.add(h_sha)
        seen_prefix_fp.add(p_fp)
        seen_comp_prefix_fp.add(cp_fp)

        chapter_key = f"{rel_path}::{chapter_id}"
        return CloserSample(
            sample_id="",  # 最终选中后再编号
            source_type=source_type,
            genre=genre,
            author=author,
            micro_tag=micro_tag,
            quote_ratio=round(q_ratio, 4),
            source_file=rel_path,
            chapter_id=chapter_id,
            chapter_key=chapter_key,
            han_count=h_cnt,
            prompt_han=p_han,
            completion_han=c_han,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            total_tokens=tot_tok,
            tags=tags,
            prompt_text=prompt_text,
            completion_text=completion_text,
            full_text=text,
            sha256=s_sha,
            han_sha256=h_sha,
            prefix_fp=p_fp,
            comp_prefix_fp=cp_fp,
            stripped_tail_lines=n_stripped,
            split_origin=split_origin,
        )

    # 遍历所有书库文件提取候选样本
    for fi, (genre, author, path) in enumerate(files, 1):
        rel_path = str(path.relative_to(ROOT)).replace("\\", "/")
        ext = path.suffix.lower()
        if ext == ".epub":
            raw_chapters = cap.extract_epub_chapters(path)
        else:
            raw_bytes = path.read_bytes()
            decoded, _ = cap.decode_bytes(raw_bytes)
            decoded, _ = cap.strip_leading_non_body_lines(decoded)
            raw_chapters = cap.split_txt_chapters(decoded, path.name)

        stats["total_files"] += 1
        stats["total_raw_chapters"] += len(raw_chapters)

        for ci, (ch_title, ch_text) in enumerate(raw_chapters):
            if cap.detect_non_body_reason(ch_title, ch_text):
                stats["skipped_non_body_chapters"] += 1
                continue
            cleaned, _, _, _ = cap.normalize_text(ch_text)
            if not cleaned:
                continue
            paras = [p.strip() for p in cleaned.split("\n") if p.strip()]
            paras = strip_leading_noise(paras)
            if not paras:
                continue
            ch_id = f"{ci:04d}_{ch_title[:24]}"
            ch_han = han_count("\n".join(paras))

            # 1) 天然短篇 / 短章回（A 类）
            if CLASS_A_MIN_HAN <= ch_han <= CLASS_A_MAX_HAN:
                cand = try_register_candidate("A_short", "short_chapter", paras, genre, author, rel_path, ch_id)
                if cand is not None:
                    candidates_a.append(cand)
                continue

            # 2) 长篇章节：先检查是否有显式分节符（合集大章节同步切分孤立序号/日期落款），再必查真实章节末尾
            if ch_han >= CLASS_B_MIN_CHAPTER_HAN:
                is_giant_anthology = ch_han >= 12_000
                sections = split_paragraphs_by_section_breaks(paras, allow_subsection_heads=is_giant_anthology)
                if len(sections) > 1:
                    # 最后一个小节视为真实 chapter_end，前面的小节视为 section_break
                    for si, sec in enumerate(sections):
                        sec_txt = "\n".join(sec)
                        if is_giant_anthology and cap.detect_non_body_reason(f"sec_{si}", sec_txt):
                            stats["skipped_non_body_subsections"] += 1
                            continue
                        sec_han = han_count(sec_txt)
                        origin = "chapter_end" if si == len(sections) - 1 else "section_break"
                        if CLASS_A_MIN_HAN <= sec_han <= CLASS_A_MAX_HAN and origin == "section_break":
                            cand = try_register_candidate(
                                "A_short", "section_break", sec, genre, author, rel_path, f"{ch_id}_s{si}"
                            )
                            if cand is not None:
                                candidates_a.append(cand)
                        elif sec_han >= CLASS_B_MIN_CHAPTER_HAN:
                            cand = try_register_candidate(
                                "B_ending", origin, sec, genre, author, rel_path, f"{ch_id}_s{si}"
                            )
                            if cand is not None:
                                candidates_b.append(cand)
                else:
                    cand = try_register_candidate("B_ending", "chapter_end", paras, genre, author, rel_path, ch_id)
                    if cand is not None:
                        candidates_b.append(cand)

        if fi % 30 == 0 or fi == len(files):
            print(
                f"[SCAN] {fi}/{len(files)} 文件 | 候选A={len(candidates_a):,} 候选B={len(candidates_b):,} "
                f"| 耗时 {time.time() - t0:.1f}s"
            )

    print(
        f"[POOL] 合格候选池总计: {len(candidates_a) + len(candidates_b):,} "
        f"(A={len(candidates_a):,}, B={len(candidates_b):,})"
    )

    # ---- 均衡采样配比 ----
    # 规则：
    # 1. A 类优先全量收录（受单作家上限与单风味占比 18% 约束）
    # 2. B 类作为主力补充，优先覆盖各作家、各主风味、不同书籍
    # 3. 总量控制在 TARGET_TOTAL_MIN ~ TARGET_TOTAL_MAX (目标 TARGET_TOTAL)
    max_per_genre = int(TARGET_TOTAL * MAX_GENRE_RATIO)

    # 分组：(genre, author) -> list of samples
    pool_a_by_ga: Dict[Tuple[str, str], List[CloserSample]] = defaultdict(list)
    pool_b_by_ga: Dict[Tuple[str, str], List[CloserSample]] = defaultdict(list)
    for s in candidates_a:
        pool_a_by_ga[(s.genre, s.author)].append(s)
    for s in candidates_b:
        pool_b_by_ga[(s.genre, s.author)].append(s)

    for k in pool_a_by_ga:
        rng.shuffle(pool_a_by_ga[k])
    for k in pool_b_by_ga:
        rng.shuffle(pool_b_by_ga[k])

    selected: List[CloserSample] = []
    genre_counts: Counter = Counter()
    author_counts: Counter = Counter()

    def author_cap(ga: Tuple[str, str]) -> int:
        return MAX_PER_QUNXING if ga[1] == "群星" else MAX_PER_AUTHOR

    all_gas = sorted(set(pool_a_by_ga.keys()) | set(pool_b_by_ga.keys()))
    print(
        f"[BALANCE] 覆盖 (风味, 作家) 组合数: {len(all_gas)} | 目标总数: {TARGET_TOTAL} "
        f"| 单风味上限: {max_per_genre} | 单名家上限: {MAX_PER_AUTHOR} | 群星桶上限: {MAX_PER_QUNXING}"
    )

    # 轮询阶段 1：优先收录 A 类（按 (genre, author) 轮询，保证小作家和各风味都能优先拿到 A 类）
    a_iters = {ga: 0 for ga in all_gas}
    progressed = True
    while progressed and len(selected) < TARGET_TOTAL:
        progressed = False
        for ga in all_gas:
            g, a = ga
            if genre_counts[g] >= max_per_genre or author_counts[ga] >= author_cap(ga):
                continue
            idx = a_iters[ga]
            lst = pool_a_by_ga.get(ga, [])
            if idx < len(lst):
                selected.append(lst[idx])
                a_iters[ga] = idx + 1
                genre_counts[g] += 1
                author_counts[ga] += 1
                progressed = True
                if len(selected) >= TARGET_TOTAL:
                    break

    a_selected_count = len(selected)
    print(f"[BALANCE] A 类收录完成: {a_selected_count:,} 条")

    # 轮询阶段 2：用 B 类均衡补足（优先按 chapter_end > section_break 排序，再轮询）
    for ga in pool_b_by_ga:
        lst = pool_b_by_ga[ga]
        ch_ends = [x for x in lst if x.split_origin == "chapter_end"]
        sec_breaks = [x for x in lst if x.split_origin == "section_break"]
        rng.shuffle(ch_ends)
        rng.shuffle(sec_breaks)
        pool_b_by_ga[ga] = ch_ends + sec_breaks

    # 优先补足每个作家至少到均衡水位，同时严格控制单风味 <= 18%
    b_iters = {ga: 0 for ga in all_gas}
    progressed = True
    while progressed and len(selected) < TARGET_TOTAL:
        progressed = False
        # 每次按当前风味占比从低到高排序轮询，促进 10 大主风味均衡
        ordered_gas = sorted(all_gas, key=lambda ga: (genre_counts[ga[0]], author_counts[ga], ga))
        for ga in ordered_gas:
            g, a = ga
            if genre_counts[g] >= max_per_genre or author_counts[ga] >= author_cap(ga):
                continue
            idx = b_iters[ga]
            lst = pool_b_by_ga.get(ga, [])
            if idx < len(lst):
                selected.append(lst[idx])
                b_iters[ga] = idx + 1
                genre_counts[g] += 1
                author_counts[ga] += 1
                progressed = True
                if len(selected) >= TARGET_TOTAL:
                    break

    print(f"[BALANCE] 最终选中总数: {len(selected):,} (A={a_selected_count:,}, B={len(selected) - a_selected_count:,})")

    # 若总量超出 MAX_GENRE_RATIO 约束，迭代收敛确保最终每个主风味严格 <= 18%
    for _ in range(5):
        final_max_genre = int(len(selected) * MAX_GENRE_RATIO)
        if all(c <= final_max_genre for c in genre_counts.values()):
            break
        trimmed: List[CloserSample] = []
        g_keep: Counter = Counter()
        rng.shuffle(selected)
        # A 类优先保留，再优先保留 chapter_end
        selected.sort(key=lambda x: (0 if x.source_type == "A_short" else 1, 0 if x.split_origin == "chapter_end" else 1))
        for s in selected:
            if g_keep[s.genre] < final_max_genre:
                trimmed.append(s)
                g_keep[s.genre] += 1
        selected = trimmed
        genre_counts = g_keep
        print(f"[BALANCE] 收紧单风味 <=18% 上限后总数: {len(selected):,} (单风味最大 {max(genre_counts.values())})")

    # 编号并按 chapter_key 分层切分 train / val (~95% / 5%)
    rng.shuffle(selected)
    train_items: List[CloserSample] = []
    val_items: List[CloserSample] = []

    # 按风味分组，确保每个风味都有 ~5% 进 val
    by_genre: Dict[str, List[CloserSample]] = defaultdict(list)
    for s in selected:
        by_genre[s.genre].append(s)

    for g, items in sorted(by_genre.items()):
        # 先按 chapter_key 哈希分桶
        ch_groups: Dict[str, List[CloserSample]] = defaultdict(list)
        for s in items:
            ch_groups[s.chapter_key].append(s)
        g_val: List[CloserSample] = []
        g_tr: List[CloserSample] = []
        for ck, grp in sorted(ch_groups.items()):
            if is_chapter_in_val(ck, VAL_RATIO):
                g_val.extend(grp)
            else:
                g_tr.extend(grp)
        # 安全兜底：如果某风味 val 为 0，移 1 个 chapter_key
        if not g_val and len(ch_groups) > 1:
            ck_pick = sorted(ch_groups.keys())[0]
            g_val = ch_groups[ck_pick]
            g_tr = [x for x in items if x.chapter_key != ck_pick]
        train_items.extend(g_tr)
        val_items.extend(g_val)

    # 严格断言零泄漏
    tr_sha = {x.sha256 for x in train_items}
    va_sha = {x.sha256 for x in val_items}
    tr_han_sha = {x.han_sha256 for x in train_items}
    va_han_sha = {x.han_sha256 for x in val_items}
    tr_ck = {x.chapter_key for x in train_items}
    va_ck = {x.chapter_key for x in val_items}

    sha_overlap = len(tr_sha & va_sha)
    han_sha_overlap = len(tr_han_sha & va_han_sha)
    ck_overlap = len(tr_ck & va_ck)

    assert sha_overlap == 0, f"train/val sha256 overlap: {sha_overlap}"
    assert han_sha_overlap == 0, f"train/val han_sha256 overlap: {han_sha_overlap}"
    assert ck_overlap == 0, f"train/val chapter_key overlap: {ck_overlap}"

    # 质检断言
    all_final = train_items + val_items
    quote_ok = sum(1 for x in all_final if check_quotes_balanced(x.full_text))
    punct_ok = sum(1 for x in all_final if RE_VALID_ENDING.search(x.completion_text))
    probe_ov = sum(1 for x in all_final if has_ngram_overlap(han_only(x.full_text), probe_12grams, 12))
    main_val_ov = sum(1 for x in all_final if has_main_val_overlap(han_only(x.full_text), main_val_fps, 24))
    comp_range_ok = sum(1 for x in all_final if COMPLETION_MIN_TOKENS <= x.completion_tokens <= COMPLETION_MAX_TOKENS)
    tot_range_ok = sum(1 for x in all_final if x.total_tokens <= TOTAL_MAX_TOKENS)

    assert quote_ok == len(all_final), "存在引号未闭合样本!"
    assert punct_ok == len(all_final), "存在句末标点不完整样本!"
    assert probe_ov == 0, "存在与 eval/probes.json 重合样本!"
    assert comp_range_ok == len(all_final), "存在 completion_tokens 越界样本!"
    assert tot_range_ok == len(all_final), "存在 total_tokens > 512 样本!"

    # 分配稳定 ID 并写出 JSONL
    def write_jsonl(path: Path, items: List[CloserSample], prefix: str) -> None:
        with path.open("w", encoding="utf-8") as f:
            for i, s in enumerate(items):
                s.sample_id = f"{prefix}_{i:05d}"
                obj = {
                    "id": s.sample_id,
                    "source_type": s.source_type,
                    "split_origin": s.split_origin,
                    "genre": s.genre,
                    "author": s.author,
                    "micro_tag": s.micro_tag,
                    "tags": s.tags,
                    "prompt_text": s.prompt_text,
                    "completion_text": s.completion_text,
                    "full_text": s.full_text,
                    "source_file": s.source_file,
                    "chapter_id": s.chapter_id,
                    "chapter_key": s.chapter_key,
                    "han_count": s.han_count,
                    "prompt_han": s.prompt_han,
                    "completion_han": s.completion_han,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "total_tokens": s.total_tokens,
                    "quote_ratio": s.quote_ratio,
                    "stripped_tail_lines": s.stripped_tail_lines,
                    "sha256": s.sha256,
                }
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    train_path = OUT_DIR / "closer_train.jsonl"
    val_path = OUT_DIR / "closer_val.jsonl"
    write_jsonl(train_path, train_items, "tr")
    write_jsonl(val_path, val_items, "va")

    # 统计报表
    final_genres = Counter(x.genre for x in all_final)
    final_authors = Counter(f"{x.genre}/{x.author}" for x in all_final)
    final_unique_authors = Counter(x.author for x in all_final)
    final_micros = Counter(x.micro_tag for x in all_final)
    final_types = Counter(x.source_type for x in all_final)
    final_origins = Counter(x.split_origin for x in all_final)

    p_tok_dist = percentiles([x.prompt_tokens for x in all_final])
    c_tok_dist = percentiles([x.completion_tokens for x in all_final])
    t_tok_dist = percentiles([x.total_tokens for x in all_final])
    h_dist = percentiles([x.han_count for x in all_final])

    # 跨 8 个不同主风味盲抽 8 条（尽量包含 A 类与 B 类）
    blind_samples: List[dict] = []
    genres_list = sorted(by_genre.keys())
    rng.shuffle(genres_list)
    picked_genres = genres_list[:8]
    want_a_slots = 4
    for gi, g in enumerate(picked_genres):
        g_pool = [x for x in all_final if x.genre == g]
        g_a = [x for x in g_pool if x.source_type == "A_short"]
        g_b = [x for x in g_pool if x.source_type == "B_ending"]
        if want_a_slots > 0 and g_a:
            pick = rng.choice(g_a)
            want_a_slots -= 1
        elif g_b:
            pick = rng.choice(g_b)
        else:
            pick = rng.choice(g_pool)
        blind_samples.append({
            "id": pick.sample_id,
            "source_type": pick.source_type,
            "split_origin": pick.split_origin,
            "genre": pick.genre,
            "author": pick.author,
            "micro_tag": pick.micro_tag,
            "tags": pick.tags,
            "source_file": pick.source_file,
            "han_count": pick.han_count,
            "prompt_tokens": pick.prompt_tokens,
            "completion_tokens": pick.completion_tokens,
            "total_tokens": pick.total_tokens,
            "prompt_text": pick.prompt_text,
            "completion_text": pick.completion_text,
            "stripped_tail_lines": pick.stripped_tail_lines,
        })

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "t2s_engine": cap.T2S_ENGINE,
        "eos_id": eos_id,
        "seed": SEED,
        "config": {
            "class_a_han": [CLASS_A_MIN_HAN, CLASS_A_MAX_HAN],
            "class_b_han": [CLASS_B_MIN_HAN, CLASS_B_MAX_HAN],
            "prompt_han": [PROMPT_MIN_HAN, PROMPT_MAX_HAN],
            "prompt_max_ratio": PROMPT_MAX_RATIO,
            "completion_tokens": [COMPLETION_MIN_TOKENS, COMPLETION_MAX_TOKENS],
            "total_max_tokens": TOTAL_MAX_TOKENS,
            "max_per_author_bucket": MAX_PER_AUTHOR,
            "max_per_qunxing_bucket": MAX_PER_QUNXING,
            "max_genre_ratio": MAX_GENRE_RATIO,
            "val_ratio": VAL_RATIO,
        },
        "scan_stats": dict(stats),
        "candidate_pool": {
            "total": len(candidates_a) + len(candidates_b),
            "A_short": len(candidates_a),
            "B_ending": len(candidates_b),
        },
        "reject_reasons": dict(rejects.most_common()),
        "totals": {
            "total": len(all_final),
            "train": len(train_items),
            "val": len(val_items),
            "train_pct": round(100.0 * len(train_items) / max(1, len(all_final)), 2),
            "val_pct": round(100.0 * len(val_items) / max(1, len(all_final)), 2),
            "source_type_counts": dict(final_types),
            "source_type_pct": {k: round(100.0 * v / len(all_final), 2) for k, v in final_types.items()},
            "split_origin_counts": dict(final_origins),
            "micro_tag_counts": dict(final_micros),
            "genre_counts": dict(sorted(final_genres.items(), key=lambda kv: -kv[1])),
            "genre_pct": {k: round(100.0 * v / len(all_final), 2) for k, v in sorted(final_genres.items(), key=lambda kv: -kv[1])},
            "unique_authors_count": len(final_unique_authors),
            "genre_author_buckets_count": len(final_authors),
            "author_counts": dict(sorted(final_authors.items(), key=lambda kv: -kv[1])),
        },
        "distributions": {
            "han_count": h_dist,
            "prompt_tokens": p_tok_dist,
            "completion_tokens": c_tok_dist,
            "total_tokens": t_tok_dist,
        },
        "quality_assertions": {
            "quote_balanced_rate": round(quote_ok / len(all_final), 6),
            "valid_ending_punct_rate": round(punct_ok / len(all_final), 6),
            "completion_tokens_in_range_rate": round(comp_range_ok / len(all_final), 6),
            "total_tokens_le_512_rate": round(tot_range_ok / len(all_final), 6),
            "probe_overlap_count": probe_ov,
            "main_val_overlap_count": main_val_ov,
            "train_val_sha256_overlap": sha_overlap,
            "train_val_han_sha256_overlap": han_sha_overlap,
            "train_val_chapter_overlap": ck_overlap,
        },
        "blind_samples_8": blind_samples,
    }

    report_path = OUT_DIR / "dataset_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 68)
    print(f"[DONE] 输出目录: {OUT_DIR}")
    print(f"  closer_train.jsonl: {len(train_items):,} 条 ({train_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  closer_val.jsonl  : {len(val_items):,} 条 ({val_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  A_short: {final_types['A_short']:,} ({report['totals']['source_type_pct'].get('A_short', 0)}%) | "
          f"B_ending: {final_types['B_ending']:,} ({report['totals']['source_type_pct'].get('B_ending', 0)}%)")
    print(f"  风味数: {len(final_genres)} | 最大风味占比: {max(report['totals']['genre_pct'].values())}% | 作家桶: {len(final_authors)}")
    print(f"  prompt_tokens     : {p_tok_dist}")
    print(f"  completion_tokens : {c_tok_dist}")
    print(f"  total_tokens      : {t_tok_dist}")
    print(f"  断言全部通过: quote=100%, punct=100%, probe_overlap=0, train∩val=0, main_val_overlap={main_val_ov}")
    print(f"  总耗时: {report['elapsed_sec']}s")
    print("=" * 68)


if __name__ == "__main__":
    main()

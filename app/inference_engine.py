# -*- coding: utf-8 -*-
"""
world-lit-nanochat 纯离线只读推理引擎
- 严格只读复用 train.configs / train.model，绝不修改训练脚本或任何断点文件
- 动态读取 .work/tokenizer_16k/tokenizer.json 与 raw/ 目录结构生成标签映射
- 单模型槽位复用，切换权重或运行进化时光机时先卸载旧权重并调用 torch.cuda.empty_cache()
- 支持 Temperature / Top-K / Top-P / Repetition Penalty / No-Repeat N-Gram / EOS 停笔
"""
from __future__ import annotations

import gc
import json
import math
import os
import re
import sys
import threading
import time
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, Generator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from train.configs import get_tier
from train.model import WorldLitGPT

WORK_DIR = ROOT / ".work"
CKPT_DIR = WORK_DIR / "runs" / "mid_01b" / "ckpts"
TOK_JSON_PATH = WORK_DIR / "tokenizer_16k" / "tokenizer.json"
TOK_META_PATH = WORK_DIR / "tokenizer_16k" / "meta.json"
DIARY_PATH = ROOT / "docs" / "evolution_diary.md"
RAW_DIR = ROOT / "raw"
SAVED_WORKS_PATH = WORK_DIR / "saved_works.jsonl"

DEFAULT_TIER = "mid_01b"
SYSTEM_TOKENS = {"<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"}
FORM_TOKENS = ["<|叙事|>", "<|对白|>", "<|描写|>"]

# 仅作为只读白名单展示，绝不读取/触碰 last.pt 与 prev.pt
ALLOWED_CKPT_PATTERN = re.compile(
    r"^(?:milestones/)?(best_val|dpo_best|dpo_v2_best|closer_best|milestone_\d{2,3}(?:pct)?)\.(pt|safetensors)$"
)

# 离线无 raw/ 目录时的默认 10 大流派 → 30 位作家静态映射兜底（不含任何本地文件信息）
DEFAULT_GENRE_AUTHORS: Dict[str, List[str]] = {
    "武侠江湖": ["金庸", "古龙", "温瑞安", "群星"],
    "科幻未来": ["刘慈欣", "阿西莫夫", "阿瑟克拉克", "菲利普迪克", "群星"],
    "怪谈推理": ["柯南道尔", "阿加莎克里斯蒂", "洛夫克拉夫特", "斯蒂芬金", "群星"],
    "奇幻神话": ["托尔金", "罗琳", "乔治马丁", "群星"],
    "魔幻荒诞": ["马尔克斯", "博尔赫斯", "卡夫卡", "群星"],
    "古典白话": ["曹雪芹", "施耐庵", "吴承恩", "群星"],
    "中国现当代": ["鲁迅", "张爱玲", "王小波", "莫言", "群星"],
    "欧美俄苏经典": ["陀思妥耶夫斯基", "海明威", "大仲马", "群星"],
    "日式审美": ["村上春树", "芥川龙之介", "群星"],
    "史传戏剧随笔": ["莎士比亚", "群星"],
}


def _strip_tag(token: str) -> str:
    return token.removeprefix("<|").removesuffix("|>")


def _make_tag(name: str) -> str:
    return f"<|{name}|>"


def load_tokenizer_and_taxonomy(
    tok_json_path: Path = TOK_JSON_PATH,
    tok_meta_path: Path = TOK_META_PATH,
    raw_dir: Path = RAW_DIR,
) -> dict:
    """从 tokenizer.json 动态提取全部特殊标签，并结合 raw/ 目录建立真实流派→作家映射。"""
    if not tok_json_path.exists():
        raise FileNotFoundError(f"找不到分词器文件: {tok_json_path}")

    tok_raw = json.loads(tok_json_path.read_text(encoding="utf-8"))
    added_tokens = [item["content"] for item in tok_raw.get("added_tokens", [])]
    token_id_map = {item["content"]: int(item["id"]) for item in tok_raw.get("added_tokens", [])}

    meta = {}
    if tok_meta_path.exists():
        meta = json.loads(tok_meta_path.read_text(encoding="utf-8"))

    # 1. 系统标签与体裁标签
    system_set = {t for t in added_tokens if t in SYSTEM_TOKENS}
    forms = [t for t in FORM_TOKENS if t in token_id_map]
    # 若词表中存在其他未知体裁则补充，但保留原顺序
    form_set = set(forms)

    # 2. 从 raw/ 目录动态读取流派与作家对应关系；若无 raw/（开源独立运行），则使用内置静态映射
    genre_order: List[str] = []
    genre_authors_map: Dict[str, List[str]] = {}
    claimed_authors: set[str] = set()

    if raw_dir.exists():
        for gdir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
            gname = re.sub(r"^\d+_", "", gdir.name).strip()
            gtag = _make_tag(gname)
            if gtag not in token_id_map:
                continue
            genre_order.append(gtag)
            authors_in_genre: List[str] = []
            for adir in sorted(p for p in gdir.iterdir() if p.is_dir()):
                aname = adir.name.lstrip("_").strip()
                atag = _make_tag(aname)
                if atag in token_id_map and atag not in authors_in_genre:
                    authors_in_genre.append(atag)
                    claimed_authors.add(atag)
            # 将“群星”放到每个流派的最后，视觉体验更佳
            stars = _make_tag("群星")
            if stars in authors_in_genre:
                authors_in_genre.remove(stars)
                authors_in_genre.append(stars)
            genre_authors_map[gtag] = authors_in_genre
    else:
        for gname, anames in DEFAULT_GENRE_AUTHORS.items():
            gtag = _make_tag(gname)
            if gtag not in token_id_map:
                continue
            genre_order.append(gtag)
            authors_in_genre = []
            for aname in anames:
                atag = _make_tag(aname)
                if atag in token_id_map and atag not in authors_in_genre:
                    authors_in_genre.append(atag)
                    claimed_authors.add(atag)
            genre_authors_map[gtag] = authors_in_genre

    genre_set = set(genre_order)

    # 3. 兜底收集所有真实作家标签（确保不遗漏任何 tokenizer 中的作家）
    all_authors: List[str] = []
    for t in added_tokens:
        if t in system_set or t in form_set or t in genre_set:
            continue
        all_authors.append(t)

    # 对未被 raw/ 归类的作家补入兜底列表（正常情况下为空）
    unclaimed = [a for a in all_authors if a not in claimed_authors]
    if unclaimed and genre_order:
        for a in unclaimed:
            if a not in genre_authors_map[genre_order[0]]:
                genre_authors_map[genre_order[0]].append(a)

    # 规范作家总表：按中文拼音/Unicode序（群星放末尾）
    stars = _make_tag("群星")
    all_authors_sorted = sorted([a for a in all_authors if a != stars], key=lambda x: _strip_tag(x))
    if stars in all_authors:
        all_authors_sorted.append(stars)

    genres_payload = [
        {
            "tag": gtag,
            "name": _strip_tag(gtag),
            "id": token_id_map[gtag],
            "authors": [
                {"tag": atag, "name": _strip_tag(atag), "id": token_id_map[atag]}
                for atag in genre_authors_map.get(gtag, [])
            ],
        }
        for gtag in genre_order
    ]

    authors_payload = [
        {
            "tag": atag,
            "name": _strip_tag(atag),
            "id": token_id_map[atag],
            "home_genres": [
                _strip_tag(g) for g in genre_order if atag in genre_authors_map.get(g, []) and g != ""
            ],
        }
        for atag in all_authors_sorted
    ]
    # 对“群星”标注为通用流派
    for item in authors_payload:
        if item["name"] == "群星":
            item["home_genres"] = ["全流派通用"]

    forms_payload = [
        {"tag": ftag, "name": _strip_tag(ftag), "id": token_id_map[ftag]}
        for ftag in forms
    ]

    return {
        "vocab_size": int(meta.get("vocab_size", 16384)),
        "eos_id": int(meta.get("eos_id", token_id_map.get("<|eos|>", 2))),
        "pad_id": int(meta.get("pad_id", token_id_map.get("<|pad|>", 0))),
        "bos_id": int(meta.get("bos_id", token_id_map.get("<|bos|>", 1))),
        "special_token_ids": set(token_id_map.values()),
        "token_id_map": token_id_map,
        "genres": genres_payload,
        "authors": authors_payload,
        "forms": forms_payload,
        "genre_authors_map": genre_authors_map,
    }


def _parse_diary_milestones(diary_path: Path = DIARY_PATH) -> Dict[int, dict]:
    """轻量读取 evolution_diary.md 中的里程碑标题指标，避免启动时加载全部 440MB 权重文件。"""
    result: Dict[int, dict] = {}
    if not diary_path.exists():
        return result
    pat = re.compile(
        r"^## 里程碑 (\d+)%（step=(\d+) · tokens=([\d,]+) · train_loss=([\d.]+) · val_bpb=([N/A\d.]+) · ([^）]+)）"
    )
    for line in diary_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = pat.match(line.strip())
        if not m:
            continue
        pct = int(m.group(1))
        val_bpb_str = m.group(5)
        result[pct] = {
            "pct": pct,
            "step": int(m.group(2)),
            "tokens_seen": int(m.group(3).replace(",", "")),
            "train_loss": float(m.group(4)),
            "val_bpb": None if val_bpb_str == "N/A" else float(val_bpb_str),
            "timestamp": m.group(6).strip(),
        }
    return result


MILESTONE_SUBTITLES = {
    0: "乱码初生",
    25: "学会引号",
    50: "初具人名",
    75: "文风成形",
    100: "完成体",
}


def _read_safetensors_meta(path: Path) -> dict:
    """只读读取 safetensors 头部 metadata（不加载张量本体）。"""
    try:
        from safetensors import safe_open
        with safe_open(str(path), framework="pt", device="cpu") as f:
            return dict(f.metadata() or {})
    except Exception:
        return {}


def _parse_optional_float(val) -> Optional[float]:
    if val is None or val == "" or str(val).lower() in ("none", "nan", "inf", "-inf"):
        return None
    try:
        fv = float(val)
        return None if (math.isnan(fv) or math.isinf(fv)) else round(fv, 4)
    except (TypeError, ValueError):
        return None


def _parse_optional_int(val) -> Optional[int]:
    if val is None or val == "" or str(val).lower() == "none":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def scan_checkpoints(ckpt_dir: Path = CKPT_DIR, diary_path: Path = DIARY_PATH) -> List[dict]:
    """只读扫描白名单 .safetensors / .pt 权重（兼容 milestones/ 子目录，严格忽略 last.pt / prev.pt）。"""
    if not ckpt_dir.exists():
        return []
    diary = _parse_diary_milestones(diary_path)
    items: List[dict] = []

    def _rel_id(p: Path) -> str:
        return p.relative_to(ckpt_dir).as_posix()

    def _sort_key(p: Path) -> Tuple[int, int, str]:
        stem = p.stem
        ext_pri = 0 if p.suffix == ".safetensors" else 1
        if stem == "dpo_v2_best":
            return (0, ext_pri, p.name)
        if stem == "closer_best":
            return (1, ext_pri, p.name)
        if stem == "best_val":
            return (2, ext_pri, p.name)
        if stem == "dpo_best":
            return (3, ext_pri, p.name)
        return (4, ext_pri, p.name)

    candidates: List[Path] = []
    for p in ckpt_dir.iterdir():
        if p.is_file() and ALLOWED_CKPT_PATTERN.match(_rel_id(p)):
            candidates.append(p)
    milestones_dir = ckpt_dir / "milestones"
    if milestones_dir.exists() and milestones_dir.is_dir():
        for p in milestones_dir.iterdir():
            if p.is_file() and ALLOWED_CKPT_PATTERN.match(_rel_id(p)):
                candidates.append(p)
    files = sorted(candidates, key=_sort_key)

    dpo_meta_path = WORK_DIR / "dpo" / "dpo_best_meta.json"
    dpo_meta: dict = {}
    if dpo_meta_path.exists():
        try:
            dpo_meta = json.loads(dpo_meta_path.read_text(encoding="utf-8"))
        except Exception:
            dpo_meta = {}

    dpo_v2_meta_path = WORK_DIR / "dpo_v2" / "dpo_v2_best_meta.json"
    dpo_v2_meta: dict = {}
    if dpo_v2_meta_path.exists():
        try:
            dpo_v2_meta = json.loads(dpo_v2_meta_path.read_text(encoding="utf-8"))
        except Exception:
            dpo_v2_meta = {}

    closer_meta_path = WORK_DIR / "closer_sft" / "closer_best_meta.json"
    closer_meta: dict = {}
    if closer_meta_path.exists():
        try:
            closer_meta = json.loads(closer_meta_path.read_text(encoding="utf-8"))
        except Exception:
            closer_meta = {}

    for p in files:
        rel_id = _rel_id(p)
        stem = p.stem
        fmt = "safetensors" if p.suffix == ".safetensors" else "pt"
        st_meta = _read_safetensors_meta(p) if fmt == "safetensors" else {}
        size_bytes = p.stat().st_size
        if stem == "best_val":
            best_info = diary.get(100, {})
            items.append({
                "id": rel_id,
                "name": p.name,
                "format": fmt,
                "label": f"{p.name}（最佳完成体）",
                "short_label": "最佳权重",
                "stage_note": "预训练最佳",
                "pct": 100,
                "is_best": True,
                "is_milestone": False,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "step": _parse_optional_int(st_meta.get("step")) or best_info.get("step", 7800),
                "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or best_info.get("tokens_seen"),
                "val_bpb": _parse_optional_float(st_meta.get("val_bpb")) or best_info.get("val_bpb", 1.3675),
                "val_loss": _parse_optional_float(st_meta.get("val_loss")),
                "timestamp": st_meta.get("timestamp") or best_info.get("timestamp"),
                "path": str(p),
            })
        elif stem == "dpo_best":
            best_info = diary.get(100, {})
            items.append({
                "id": rel_id,
                "name": p.name,
                "format": fmt,
                "label": f"{p.name} · DPO对齐",
                "short_label": "DPO对齐",
                "stage_note": "偏好对齐 · 反复读",
                "pct": 100,
                "is_best": False,
                "is_milestone": False,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "step": _parse_optional_int(st_meta.get("step")) or dpo_meta.get("step", best_info.get("step", 7800)),
                "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or best_info.get("tokens_seen"),
                "val_bpb": _parse_optional_float(st_meta.get("val_bpb")) or dpo_meta.get("val_bpb"),
                "val_loss": _parse_optional_float(st_meta.get("val_loss")) or dpo_meta.get("val_loss"),
                "timestamp": st_meta.get("timestamp") or dpo_meta.get("timestamp"),
                "path": str(p),
            })
        elif stem == "dpo_v2_best":
            best_info = diary.get(100, {})
            items.append({
                "id": rel_id,
                "name": p.name,
                "format": fmt,
                "label": f"{p.name} · DPO v2",
                "short_label": "DPO v2",
                "stage_note": "推荐默认 · 防刷屏与破题黏性",
                "pct": 100,
                "is_best": True,
                "is_milestone": False,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "step": _parse_optional_int(st_meta.get("step")) or dpo_v2_meta.get("step", best_info.get("step", 7849)),
                "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or best_info.get("tokens_seen"),
                "val_bpb": _parse_optional_float(st_meta.get("val_bpb")) or dpo_v2_meta.get("val_bpb"),
                "val_loss": _parse_optional_float(st_meta.get("val_loss")) or dpo_v2_meta.get("val_loss"),
                "timestamp": st_meta.get("timestamp") or dpo_v2_meta.get("timestamp"),
                "path": str(p),
            })
        elif stem == "closer_best":
            best_info = diary.get(100, {})
            items.append({
                "id": rel_id,
                "name": p.name,
                "format": fmt,
                "label": f"{p.name} · 短篇完结版",
                "short_label": "短篇完结版",
                "stage_note": "短篇完结 · 自然收束（推荐 320 tok）",
                "pct": 100,
                "is_best": False,
                "is_milestone": False,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "step": _parse_optional_int(st_meta.get("step")) or closer_meta.get("step", best_info.get("step", 7849)),
                "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or best_info.get("tokens_seen"),
                "val_bpb": _parse_optional_float(st_meta.get("val_bpb")) or closer_meta.get("val_bpb"),
                "val_loss": _parse_optional_float(st_meta.get("val_loss")) or closer_meta.get("val_loss"),
                "timestamp": st_meta.get("timestamp") or closer_meta.get("timestamp"),
                "path": str(p),
            })
        else:
            m = re.match(r"milestone_(\d{2,3})(?:pct)?$", stem)
            pct = int(m.group(1)) if m else 0
            info = diary.get(pct, {})
            sub = MILESTONE_SUBTITLES.get(pct, f"进度 {pct}%")
            items.append({
                "id": rel_id,
                "name": p.name,
                "format": fmt,
                "label": f"{pct}% · {sub}",
                "short_label": f"{pct}% {sub}",
                "stage_note": sub,
                "pct": pct,
                "is_best": False,
                "is_milestone": True,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024 * 1024), 1),
                "step": _parse_optional_int(st_meta.get("step")) or info.get("step"),
                "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or info.get("tokens_seen"),
                "val_bpb": _parse_optional_float(st_meta.get("val_bpb")) or info.get("val_bpb"),
                "val_loss": _parse_optional_float(st_meta.get("val_loss")),
                "timestamp": st_meta.get("timestamp") or info.get("timestamp"),
                "path": str(p),
            })
    return items


@dataclass
class GenerateParams:
    genre_tag: str = "<|武侠江湖|>"
    author_tag: str = "<|金庸|>"
    form_tag: str = "<|叙事|>"  # 空字符串表示无体裁标签
    prompt: str = ""
    raw_full_context: str = ""  # 若提供则优先用于“顺着继续写”滑动截断
    max_new_tokens: int = 180
    temperature: float = 0.78
    repetition_penalty: float = 1.24
    frequency_penalty: float = 0.30
    no_repeat_ngram_size: int = 4
    top_p: float = 0.90
    top_k: int = 40
    seed: Optional[int] = None
    stop_on_eos: bool = True
    repetition_window: int = 256
    frequency_window: int = 160

    def clamped(self) -> "GenerateParams":
        self.max_new_tokens = max(16, min(512, int(self.max_new_tokens)))
        self.temperature = max(0.0, min(1.8, float(self.temperature)))
        self.repetition_penalty = max(1.0, min(1.8, float(self.repetition_penalty)))
        self.frequency_penalty = max(0.0, min(1.0, float(self.frequency_penalty)))
        self.no_repeat_ngram_size = max(0, min(8, int(self.no_repeat_ngram_size)))
        self.top_p = max(0.1, min(1.0, float(self.top_p)))
        self.top_k = max(0, min(200, int(self.top_k)))
        self.repetition_window = max(32, min(1024, int(self.repetition_window)))
        self.frequency_window = max(16, min(512, int(self.frequency_window)))
        if self.seed is not None and str(self.seed).strip() != "":
            self.seed = int(self.seed)
        else:
            self.seed = None
        return self


_PUNCT_WS_CHARS = frozenset(
    "，。！？、“”‘’：；……—（）《》【】『』「」·．、。，！？；：""''"
    ",. !?;:'\"()[]{}<>-_=+*/\\|~`^\r\n\t\u3000"
)


def _build_punct_token_ids(tokenizer: Tokenizer, special_ids: set[int]) -> set[int]:
    """从词表自动识别纯标点、引号、破折号、省略号与空白换行 token，避免词频累罚误伤正常标点。"""
    punct_ids: set[int] = set()
    vocab_size = tokenizer.get_vocab_size()
    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        text = tokenizer.decode([tid], skip_special_tokens=False)
        if not text:
            continue
        if all(
            (ch in _PUNCT_WS_CHARS) or unicodedata.category(ch)[0] in ("P", "Z")
            for ch in text
        ):
            punct_ids.add(tid)
    return punct_ids


def _apply_frequency_penalty(
    logits: torch.Tensor,
    token_ids: List[int],
    penalty: float,
    skip_ids: set[int],
    window: int = 160,
) -> torch.Tensor:
    """对最近 window 个已生成 token 中的非标点实词施加线性累加扣分：logits[id] -= penalty * count[id]。"""
    if penalty <= 0.0 or not token_ids:
        return logits
    recent = token_ids[-window:]
    counts: Dict[int, int] = {}
    vocab_size = logits.size(-1)
    for tid in recent:
        if tid not in skip_ids and 0 <= tid < vocab_size:
            counts[tid] = counts.get(tid, 0) + 1
    if not counts:
        return logits
    idx = torch.tensor(list(counts.keys()), dtype=torch.long, device=logits.device)
    cnt = torch.tensor(list(counts.values()), dtype=logits.dtype, device=logits.device)
    logits = logits.clone()
    logits[idx] = logits[idx] - penalty * cnt
    return logits


def _apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: List[int],
    penalty: float,
    special_ids: set[int],
    window: int = 256,
) -> torch.Tensor:
    if penalty <= 1.0 or not token_ids:
        return logits
    recent = token_ids[-window:]
    seen = {tid for tid in recent if tid not in special_ids and 0 <= tid < logits.size(-1)}
    if not seen:
        return logits
    idx = torch.tensor(list(seen), dtype=torch.long, device=logits.device)
    selected = logits[idx]
    logits = logits.clone()
    logits[idx] = torch.where(selected > 0, selected / penalty, selected * penalty)
    return logits


def _apply_no_repeat_ngram(
    logits: torch.Tensor,
    token_ids: List[int],
    ngram_size: int,
    special_ids: set[int],
    window: int = 512,
) -> torch.Tensor:
    if ngram_size <= 1 or len(token_ids) < ngram_size:
        return logits
    recent = token_ids[-window:]
    # 过滤掉开头的特殊控制标签，避免标签组合干扰
    body = [t for t in recent if t not in special_ids]
    if len(body) < ngram_size:
        return logits
    prefix = tuple(body[-(ngram_size - 1):])
    banned: set[int] = set()
    limit = len(body) - ngram_size + 1
    for i in range(limit):
        if tuple(body[i : i + ngram_size - 1]) == prefix:
            banned.add(body[i + ngram_size - 1])
    if banned:
        idx = torch.tensor(list(banned), dtype=torch.long, device=logits.device)
        logits = logits.clone()
        logits[idx] = -float("inf")
    return logits


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    generator: Optional[torch.Generator] = None,
) -> int:
    if temperature <= 1e-4:
        return int(torch.argmax(logits, dim=-1).item())
    logits = logits / temperature

    if top_k > 0 and top_k < logits.size(-1):
        v, _ = torch.topk(logits, top_k)
        logits = torch.where(logits < v[-1], torch.full_like(logits, -float("inf")), logits)

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # 始终保留至少第一个最高概率 token
        sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
        sorted_indices_to_remove[0] = False
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        logits = logits.clone()
        logits[indices_to_remove] = -float("inf")

    probs = F.softmax(logits, dim=-1)
    # 数值安全兜底
    if not torch.isfinite(probs).all() or probs.sum() <= 0:
        return int(torch.argmax(logits, dim=-1).item())
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def _safe_decode_diff(tokenizer: Tokenizer, token_ids: List[int], emitted_len: int) -> Tuple[str, int]:
    """
    安全增量解码 BPE 多字节 UTF-8 序列：
    如果末尾出现替换字符 ''，暂缓发送直到后续 token 补全该字符。
    返回 (新增文本片段, 已发送字符长度)
    """
    if not token_ids:
        return "", emitted_len
    full_text = tokenizer.decode(token_ids, skip_special_tokens=False)
    # 忽略末尾未完成的多字节占位符
    clean_text = full_text
    if clean_text.endswith("\ufffd"):
        clean_text = clean_text.rstrip("\ufffd")
    if len(clean_text) <= emitted_len:
        return "", emitted_len
    return clean_text[emitted_len:], len(clean_text)


class InferenceEngine:
    """线程安全的单模型槽位推理引擎。"""

    def __init__(
        self,
        ckpt_dir: Optional[Path] = None,
        default_ckpt: Optional[str] = None,
        tokenizer_json: Optional[Path] = None,
    ):
        env_ckpt_dir = os.environ.get("WORLD_LIT_CKPT_DIR")
        resolved_ckpt_dir = Path(ckpt_dir) if ckpt_dir is not None else (Path(env_ckpt_dir) if env_ckpt_dir else CKPT_DIR)
        # 若默认 .work/runs/mid_01b/ckpts 不存在，自动回退到 model_hub 或当前目录下常见位置
        if ckpt_dir is None and env_ckpt_dir is None and not resolved_ckpt_dir.exists():
            for alt in (ROOT / "model_hub", WORK_DIR / "publish_staging" / "model_hub"):
                if alt.exists():
                    resolved_ckpt_dir = alt
                    break
        self.ckpt_dir = resolved_ckpt_dir
        self.lock = threading.RLock()
        self.stop_event = threading.Event()

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.compute_dtype = torch.bfloat16 if (self.device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        env_tok = os.environ.get("WORLD_LIT_TOKENIZER_JSON")
        tok_candidates = []
        if tokenizer_json is not None:
            tok_candidates.append(Path(tokenizer_json))
        if env_tok:
            tok_candidates.append(Path(env_tok))
        tok_candidates.extend([
            self.ckpt_dir / "tokenizer_16k" / "tokenizer.json",
            self.ckpt_dir / "tokenizer.json",
            TOK_JSON_PATH,
        ])
        chosen_tok = next((p for p in tok_candidates if p.exists()), TOK_JSON_PATH)
        tok_meta_candidate = chosen_tok.parent / "meta.json"
        self.tok_json_path = chosen_tok

        self.tokenizer = Tokenizer.from_file(str(self.tok_json_path))
        self.taxonomy = load_tokenizer_and_taxonomy(
            tok_json_path=self.tok_json_path,
            tok_meta_path=tok_meta_candidate if tok_meta_candidate.exists() else TOK_META_PATH,
        )
        self.eos_id = self.taxonomy["eos_id"]
        self.special_ids = self.taxonomy["special_token_ids"]
        self.punct_token_ids = _build_punct_token_ids(self.tokenizer, self.special_ids)
        self.freq_skip_ids = self.special_ids | self.punct_token_ids

        self.model: Optional[WorldLitGPT] = None
        self.current_ckpt_id: Optional[str] = None
        self.current_ckpt_meta: dict = {}
        self.checkpoints_cache: List[dict] = scan_checkpoints(self.ckpt_dir)
        self._load_lock_state = False

        # 启动时尝试加载默认权重（优先指定，其次 .safetensors，兼容原有 .pt）
        preferred = [
            default_ckpt,
            "dpo_v2_best.safetensors",
            "dpo_v2_best.pt",
            "dpo_best.safetensors",
            "dpo_best.pt",
            "best_val.safetensors",
            "best_val.pt",
        ]
        chosen_id = next(
            (cid for cid in preferred if cid and any(c["id"] == cid for c in self.checkpoints_cache)),
            self.checkpoints_cache[0]["id"] if self.checkpoints_cache else None,
        )
        if chosen_id:
            self.load_checkpoint(chosen_id)

    def request_stop(self) -> None:
        self.stop_event.set()

    def clear_stop(self) -> None:
        self.stop_event.clear()

    def get_vram_info(self) -> dict:
        if self.device != "cuda" or not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "device_name": "CPU",
                "vram_allocated_mb": 0.0,
                "vram_reserved_mb": 0.0,
                "vram_total_mb": 0.0,
            }
        props = torch.cuda.get_device_properties(0)
        return {
            "cuda_available": True,
            "device_name": props.name,
            "vram_allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 1),
            "vram_reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 * 1024), 1),
            "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
        }

    def list_checkpoints(self) -> List[dict]:
        # 刷新文件清单，保留已从真实 payload 读取到的精确元数据
        fresh = scan_checkpoints(self.ckpt_dir)
        if self.current_ckpt_id and self.current_ckpt_meta:
            for item in fresh:
                if item["id"] == self.current_ckpt_id:
                    for k in ("step", "tokens_seen", "val_bpb", "val_loss", "timestamp"):
                        if self.current_ckpt_meta.get(k) is not None:
                            item[k] = self.current_ckpt_meta[k]
        self.checkpoints_cache = fresh
        return fresh

    def unload_model(self) -> None:
        """彻底卸载当前模型并释放 CUDA 显存。"""
        with self.lock:
            if self.model is not None:
                del self.model
                self.model = None
            self.current_ckpt_id = None
            self.current_ckpt_meta = {}
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

    def load_checkpoint(self, ckpt_id: str) -> dict:
        """只读加载指定白名单权重（支持 .safetensors 与原有 .pt）到单模型槽位。"""
        ckpt_id_norm = ckpt_id.replace("\\", "/")
        if not ALLOWED_CKPT_PATTERN.match(ckpt_id_norm):
            raise ValueError(f"不允许加载非白名单文件: {ckpt_id}")
        ckpt_root = self.ckpt_dir.resolve()
        ckpt_path = (self.ckpt_dir / ckpt_id_norm).resolve()
        if not ckpt_path.exists() or not ckpt_path.is_relative_to(ckpt_root):
            raise FileNotFoundError(f"找不到权重文件: {ckpt_id}")

        with self.lock:
            if self.model is not None and self.current_ckpt_id == ckpt_id_norm:
                return dict(self.current_ckpt_meta)

            t0 = time.perf_counter()
            self.unload_model()

            if ckpt_path.suffix == ".safetensors":
                from safetensors.torch import load_file as st_load_file
                state_dict = st_load_file(str(ckpt_path), device="cpu")
                st_meta = _read_safetensors_meta(ckpt_path)
                cfg_dict: dict = {}
                cfg_json_path = self.ckpt_dir / "config.json"
                if cfg_json_path.exists():
                    try:
                        cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8"))
                    except Exception:
                        cfg_dict = {}
                tier_name = st_meta.get("tier") or cfg_dict.get("tier") or cfg_dict.get("name") or DEFAULT_TIER
                use_ve_raw = st_meta.get("use_value_embeds")
                if use_ve_raw is not None:
                    use_ve = str(use_ve_raw).lower() == "true"
                else:
                    use_ve = cfg_dict.get("use_value_embeds")
                payload_meta = {
                    "step": _parse_optional_int(st_meta.get("step")) or 0,
                    "tokens_seen": _parse_optional_int(st_meta.get("tokens_seen")) or 0,
                    "val_bpb": _parse_optional_float(st_meta.get("val_bpb")),
                    "val_loss": _parse_optional_float(st_meta.get("val_loss")),
                    "timestamp": st_meta.get("timestamp"),
                    "format": "safetensors",
                }
            else:
                # 兼容原有 .pt 权重只读加载
                payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
                cfg_dict = payload.get("config") or {}
                tier_name = cfg_dict.get("name", DEFAULT_TIER)
                use_ve = cfg_dict.get("use_value_embeds")
                state_dict = payload["model"]
                payload_meta = {
                    "step": int(payload.get("step", 0)),
                    "tokens_seen": int(payload.get("tokens_seen", 0)),
                    "val_bpb": payload.get("val_bpb"),
                    "val_loss": payload.get("val_loss"),
                    "timestamp": payload.get("timestamp"),
                    "format": "pt",
                }
                del payload

            cfg = get_tier(tier_name, use_value_embeds=use_ve)
            model = WorldLitGPT(cfg)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            missing = [k for k in missing if k not in ("cos", "sin")]
            if missing or unexpected:
                raise RuntimeError(f"权重键名不匹配: missing={missing[:5]} unexpected={unexpected[:5]}")

            del state_dict
            gc.collect()

            val_bpb = payload_meta.get("val_bpb")
            if val_bpb is not None and (math.isnan(float(val_bpb)) or math.isinf(float(val_bpb))):
                val_bpb = None
            val_loss = payload_meta.get("val_loss")
            if val_loss is not None and (math.isnan(float(val_loss)) or math.isinf(float(val_loss))):
                val_loss = None

            meta = {
                "id": ckpt_id_norm,
                "format": payload_meta["format"],
                "step": int(payload_meta.get("step") or 0),
                "tokens_seen": int(payload_meta.get("tokens_seen") or 0),
                "val_bpb": round(float(val_bpb), 4) if val_bpb is not None else None,
                "val_loss": round(float(val_loss), 4) if val_loss is not None else None,
                "timestamp": payload_meta.get("timestamp"),
                "tier": tier_name,
                "sequence_len": cfg.sequence_len,
                "params": int(model.param_ledger()["total"]),
                "dtype": str(self.compute_dtype).replace("torch.", ""),
            }

            model.to(device=self.device, dtype=self.compute_dtype)
            model.eval()

            self.model = model
            self.current_ckpt_id = ckpt_id_norm
            self.current_ckpt_meta = meta
            meta["load_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            meta["vram"] = self.get_vram_info()
            return dict(meta)

    def build_prefix_tags(self, genre_tag: str, author_tag: str, form_tag: str) -> str:
        parts = []
        if genre_tag and genre_tag in self.taxonomy["token_id_map"]:
            parts.append(genre_tag)
        if author_tag and author_tag in self.taxonomy["token_id_map"]:
            parts.append(author_tag)
        if form_tag and form_tag in self.taxonomy["token_id_map"]:
            parts.append(form_tag)
        return "".join(parts)

    def _resolve_tag(self, value: str) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        if raw in self.taxonomy["token_id_map"]:
            return raw
        wrapped = _make_tag(raw)
        if wrapped in self.taxonomy["token_id_map"]:
            return wrapped
        return ""

    def get_public_meta(self) -> dict:
        return {
            "tier": self.current_ckpt_meta.get("tier", DEFAULT_TIER),
            "params": self.current_ckpt_meta.get("params", 110118912),
            "sequence_len": self.current_ckpt_meta.get("sequence_len", 1024),
            "vocab_size": self.taxonomy["vocab_size"],
            "genres": self.taxonomy["genres"],
            "authors": self.taxonomy["authors"],
            "forms": self.taxonomy["forms"],
            "checkpoints": self.list_checkpoints(),
            "current_ckpt": self.current_ckpt_meta,
            "vram": self.get_vram_info(),
            "defaults": {
                "temperature": 0.78,
                "repetition_penalty": 1.24,
                "no_repeat_ngram_size": 4,
                "top_p": 0.90,
                "top_k": 40,
                "max_new_tokens": 180,
                "stop_on_eos": True,
            },
        }

    def generate_stream(
        self,
        params: GenerateParams,
        reset_stop: bool = True,
    ) -> Generator[dict, None, None]:
        """流式自回归生成，yield 事件 dict: start / token / done / error。"""
        params = params.clamped()
        if reset_stop:
            self.clear_stop()

        with self.lock:
            if self.model is None:
                yield {"type": "error", "message": "当前没有已加载的模型权重"}
                return

            model = self.model
            seq_len = model.config.sequence_len
            prefix_tags = self.build_prefix_tags(params.genre_tag, params.author_tag, params.form_tag)

            if params.raw_full_context:
                full_input = params.raw_full_context
            else:
                full_input = f"{prefix_tags}{params.prompt}"

            enc = self.tokenizer.encode(full_input)
            prompt_ids = list(enc.ids)
            if not prompt_ids:
                prompt_ids = [self.taxonomy["bos_id"]]

            # 滑动截断，保护 seq_len=1024（保留标签前缀若可能）
            if len(prompt_ids) >= seq_len:
                tag_ids = list(self.tokenizer.encode(prefix_tags).ids) if prefix_tags else []
                keep_body = seq_len - len(tag_ids) - 1
                if keep_body > 16 and tag_ids:
                    prompt_ids = tag_ids + prompt_ids[-keep_body:]
                else:
                    prompt_ids = prompt_ids[-(seq_len - 1):]

            generator = None
            actual_seed = params.seed
            if actual_seed is not None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(actual_seed)

            idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            all_ids = list(prompt_ids)
            generated_ids: List[int] = []
            emitted_len = 0
            stopped_reason = "length"
            t_start = time.perf_counter()

            yield {
                "type": "start",
                "ckpt_id": self.current_ckpt_id,
                "ckpt_step": self.current_ckpt_meta.get("step"),
                "ckpt_val_bpb": self.current_ckpt_meta.get("val_bpb"),
                "prefix_tags": prefix_tags,
                "genre": _strip_tag(params.genre_tag) if params.genre_tag else "",
                "author": _strip_tag(params.author_tag) if params.author_tag else "",
                "form": _strip_tag(params.form_tag) if params.form_tag else "无体裁",
                "prompt_tokens": len(prompt_ids),
                "seed": actual_seed,
            }

            with torch.inference_mode():
                for _ in range(params.max_new_tokens):
                    if self.stop_event.is_set():
                        stopped_reason = "stopped"
                        break

                    idx_cond = idx[:, -seq_len:]
                    logits = model(idx_cond)[0, -1, :].float()

                    # 若不希望过早停笔或关闭了 eos 停笔，屏蔽 eos
                    if not params.stop_on_eos:
                        logits = logits.clone()
                        logits[self.eos_id] = -float("inf")

                    # 词频累罚（仅统计已生成窗口内的非标点实词，温度缩放前生效）
                    if params.frequency_penalty > 0.0:
                        logits = _apply_frequency_penalty(
                            logits,
                            generated_ids,
                            params.frequency_penalty,
                            self.freq_skip_ids,
                            window=params.frequency_window,
                        )

                    # 防复读惩罚（只在非特殊控制标签上生效）
                    if params.repetition_penalty > 1.0:
                        logits = _apply_repetition_penalty(
                            logits,
                            all_ids,
                            params.repetition_penalty,
                            self.special_ids,
                            window=params.repetition_window,
                        )

                    # No-Repeat N-Gram 拦截死循环
                    if params.no_repeat_ngram_size >= 2:
                        logits = _apply_no_repeat_ngram(
                            logits,
                            all_ids,
                            params.no_repeat_ngram_size,
                            self.special_ids,
                            window=512,
                        )

                    next_tok = _sample_next_token(
                        logits,
                        temperature=params.temperature,
                        top_k=params.top_k,
                        top_p=params.top_p,
                        generator=generator,
                    )

                    if next_tok == self.eos_id and params.stop_on_eos:
                        stopped_reason = "eos"
                        break

                    generated_ids.append(next_tok)
                    all_ids.append(next_tok)
                    idx = torch.cat(
                        [idx, torch.tensor([[next_tok]], dtype=torch.long, device=self.device)],
                        dim=1,
                    )
                    if idx.size(1) > seq_len:
                        idx = idx[:, -seq_len:]

                    delta, emitted_len = _safe_decode_diff(self.tokenizer, generated_ids, emitted_len)
                    if delta:
                        yield {"type": "token", "text": delta, "token_count": len(generated_ids)}

            # 若末尾有剩余字符（非替换符），补齐输出
            final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            if len(final_text) > emitted_len:
                yield {"type": "token", "text": final_text[emitted_len:], "token_count": len(generated_ids)}

            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_count = len(generated_ids)
            ckpt_name = Path(self.current_ckpt_id).stem if self.current_ckpt_id else ""
            yield {
                "type": "done",
                "text": final_text,
                "token_count": tok_count,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(tok_count / elapsed, 1),
                "stopped_reason": stopped_reason,
                "ckpt_id": self.current_ckpt_id,
                "ckpt_name": ckpt_name,
                "frequency_penalty": params.frequency_penalty,
                "vram": self.get_vram_info(),
                "full_context": full_input + final_text,
            }

    def generate_arena_stream(
        self,
        prompt: str,
        lineup: List[dict],
        shared_params: dict,
    ) -> Generator[dict, None, None]:
        """同题跨界大乱斗：复用当前权重依次串行流式生成 2~4 位作家。"""
        self.clear_stop()
        lineup = lineup[:4]
        yield {
            "type": "arena_start",
            "count": len(lineup),
            "ckpt_id": self.current_ckpt_id,
            "prompt": prompt,
        }
        for i, entry in enumerate(lineup):
            if self.stop_event.is_set():
                break
            p = GenerateParams(
                genre_tag=entry.get("genre_tag", ""),
                author_tag=entry.get("author_tag", ""),
                form_tag=entry.get("form_tag", shared_params.get("form_tag", "<|叙事|>")),
                prompt=prompt,
                max_new_tokens=shared_params.get("max_new_tokens", 160),
                temperature=shared_params.get("temperature", 0.78),
                repetition_penalty=shared_params.get("repetition_penalty", 1.24),
                frequency_penalty=shared_params.get("frequency_penalty", 0.30),
                no_repeat_ngram_size=shared_params.get("no_repeat_ngram_size", 4),
                top_p=shared_params.get("top_p", 0.90),
                top_k=shared_params.get("top_k", 40),
                seed=shared_params.get("seed"),
                stop_on_eos=shared_params.get("stop_on_eos", True),
            )
            yield {
                "type": "card_start",
                "index": i,
                "genre": _strip_tag(p.genre_tag),
                "author": _strip_tag(p.author_tag),
                "form": _strip_tag(p.form_tag) if p.form_tag else "无体裁",
            }
            for ev in self.generate_stream(p, reset_stop=False):
                if ev["type"] == "token":
                    yield {"type": "card_token", "index": i, "text": ev["text"], "token_count": ev["token_count"]}
                elif ev["type"] == "done":
                    yield {**ev, "type": "card_done", "index": i}
                elif ev["type"] == "error":
                    yield {"type": "error", "index": i, "message": ev["message"]}
        yield {"type": "arena_done", "vram": self.get_vram_info()}

    def generate_timeline_stream(
        self,
        prompt: str,
        genre_tag: str,
        author_tag: str,
        form_tag: str,
        ckpt_ids: List[str],
        shared_params: dict,
    ) -> Generator[dict, None, None]:
        """进化时光机：逐个加载里程碑权重 → 流式生成 → 立即释放显存，结束自动恢复原权重。"""
        self.clear_stop()
        original_ckpt = self.current_ckpt_id
        available = {c["id"]: c for c in self.list_checkpoints()}
        ordered_ids = [cid for cid in ckpt_ids if cid in available]
        # 按 pct 升序，best_val 放最后
        ordered_ids.sort(key=lambda cid: (available[cid]["pct"], 1 if available[cid]["is_best"] else 0))

        yield {
            "type": "timeline_start",
            "count": len(ordered_ids),
            "original_ckpt": original_ckpt,
        }

        try:
            for i, cid in enumerate(ordered_ids):
                if self.stop_event.is_set():
                    break
                info = available[cid]
                yield {
                    "type": "stage_load",
                    "index": i,
                    "ckpt_id": cid,
                    "label": info["label"],
                    "pct": info["pct"],
                    "val_bpb": info.get("val_bpb"),
                }
                meta = self.load_checkpoint(cid)
                yield {
                    "type": "stage_start",
                    "index": i,
                    "ckpt_id": cid,
                    "label": info["label"],
                    "pct": info["pct"],
                    "step": meta.get("step"),
                    "val_bpb": meta.get("val_bpb"),
                    "vram": self.get_vram_info(),
                }
                p = GenerateParams(
                    genre_tag=genre_tag,
                    author_tag=author_tag,
                    form_tag=form_tag,
                    prompt=prompt,
                    max_new_tokens=shared_params.get("max_new_tokens", 140),
                    temperature=shared_params.get("temperature", 0.78),
                    repetition_penalty=shared_params.get("repetition_penalty", 1.24),
                    frequency_penalty=shared_params.get("frequency_penalty", 0.30),
                    no_repeat_ngram_size=shared_params.get("no_repeat_ngram_size", 4),
                    top_p=shared_params.get("top_p", 0.90),
                    top_k=shared_params.get("top_k", 40),
                    seed=shared_params.get("seed"),
                    stop_on_eos=shared_params.get("stop_on_eos", True),
                )
                for ev in self.generate_stream(p, reset_stop=False):
                    if ev["type"] == "token":
                        yield {"type": "stage_token", "index": i, "text": ev["text"], "token_count": ev["token_count"]}
                    elif ev["type"] == "done":
                        yield {**ev, "type": "stage_done", "index": i}
                    elif ev["type"] == "error":
                        yield {"type": "error", "index": i, "message": ev["message"]}
                # 立即卸载该里程碑权重，释放显存给下一个
                self.unload_model()
        finally:
            if original_ckpt and original_ckpt in available:
                yield {"type": "timeline_restore", "ckpt_id": original_ckpt}
                self.load_checkpoint(original_ckpt)
            yield {
                "type": "timeline_done",
                "restored_ckpt": self.current_ckpt_id,
                "vram": self.get_vram_info(),
            }

    def stream_cocktail_generate(
        self,
        prompt: str,
        ingredients: List[dict],
        negative_ingredient: Optional[dict] = None,
        blend_mode: str = "poe",
        max_new_tokens: int = 180,
        temperature: float = 0.78,
        repetition_penalty: float = 1.24,
        frequency_penalty: float = 0.30,
        no_repeat_ngram_size: int = 4,
        top_p: float = 0.90,
        top_k: int = 40,
        seed: Optional[int] = None,
        stop_on_eos: bool = True,
        repetition_window: int = 256,
        frequency_window: int = 160,
        reset_stop: bool = True,
    ) -> Generator[dict, None, None]:
        """多味文风鸡尾酒（N-Way Logit Blending）：2~5 味正配料 + 可选 1 味负向去味，按前缀长度分桶并行前向传播。"""
        if reset_stop:
            self.clear_stop()

        mode = str(blend_mode or "poe").strip().lower()
        if mode not in ("poe", "moe"):
            mode = "poe"

        if not isinstance(ingredients, list) or len(ingredients) < 2:
            yield {"type": "error", "message": "文风鸡尾酒至少需要 2 味配料"}
            return
        if len(ingredients) > 5:
            ingredients = ingredients[:5]

        # 钳制采样参数（复用 GenerateParams 的钳制逻辑）
        params = GenerateParams(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            repetition_penalty=repetition_penalty,
            frequency_penalty=frequency_penalty,
            no_repeat_ngram_size=no_repeat_ngram_size,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            stop_on_eos=stop_on_eos,
            repetition_window=repetition_window,
            frequency_window=frequency_window,
        ).clamped()

        with self.lock:
            if self.model is None:
                yield {"type": "error", "message": "当前没有已加载的模型权重"}
                return

            model = self.model
            seq_len = model.config.sequence_len

            # 解析正配料
            pos_branches: List[dict] = []
            raw_weights: List[float] = []
            for item in ingredients:
                g_tag = self._resolve_tag(item.get("genre", "") or item.get("genre_tag", ""))
                a_tag = self._resolve_tag(item.get("author", "") or item.get("author_tag", ""))
                f_tag = self._resolve_tag(item.get("style_type", "") or item.get("form_tag", "") or item.get("form", ""))
                prefix_tags = self.build_prefix_tags(g_tag, a_tag, f_tag)
                tag_ids = list(self.tokenizer.encode(prefix_tags).ids) if prefix_tags else []
                try:
                    w = max(0.0, float(item.get("weight", 1.0)))
                except (TypeError, ValueError):
                    w = 1.0
                raw_weights.append(w)
                pos_branches.append({
                    "genre_tag": g_tag,
                    "author_tag": a_tag,
                    "form_tag": f_tag,
                    "genre": _strip_tag(g_tag) if g_tag else "",
                    "author": _strip_tag(a_tag) if a_tag else "",
                    "form": _strip_tag(f_tag) if f_tag else "无体裁",
                    "prefix_tags": prefix_tags,
                    "tag_ids": tag_ids,
                })

            w_sum = sum(raw_weights)
            if w_sum <= 0:
                norm_weights = [1.0 / len(pos_branches)] * len(pos_branches)
            else:
                norm_weights = [w / w_sum for w in raw_weights]
            for b, nw in zip(pos_branches, norm_weights):
                b["weight"] = round(nw, 6)
                b["weight_pct"] = int(round(nw * 100))

            # 调整展示用整数百分比使总和精确为 100
            pct_diff = 100 - sum(b["weight_pct"] for b in pos_branches)
            if pct_diff != 0 and pos_branches:
                max_i = max(range(len(pos_branches)), key=lambda i: norm_weights[i])
                pos_branches[max_i]["weight_pct"] += pct_diff

            # 解析可选负向配料
            neg_branch: Optional[dict] = None
            neg_strength = 0.0
            if isinstance(negative_ingredient, dict):
                try:
                    neg_strength = max(0.0, min(0.8, float(negative_ingredient.get("strength", 0.0))))
                except (TypeError, ValueError):
                    neg_strength = 0.0
                if neg_strength > 0.0:
                    ng = self._resolve_tag(negative_ingredient.get("genre", "") or negative_ingredient.get("genre_tag", ""))
                    na = self._resolve_tag(negative_ingredient.get("author", "") or negative_ingredient.get("author_tag", ""))
                    nf = self._resolve_tag(negative_ingredient.get("style_type", "") or negative_ingredient.get("form_tag", "") or negative_ingredient.get("form", ""))
                    n_prefix = self.build_prefix_tags(ng, na, nf)
                    if n_prefix:
                        neg_branch = {
                            "genre_tag": ng,
                            "author_tag": na,
                            "form_tag": nf,
                            "genre": _strip_tag(ng) if ng else "",
                            "author": _strip_tag(na) if na else "",
                            "form": _strip_tag(nf) if nf else "无体裁",
                            "prefix_tags": n_prefix,
                            "tag_ids": list(self.tokenizer.encode(n_prefix).ids),
                            "strength": round(neg_strength, 3),
                        }

            # 编码共享正文 prompt
            body_ids = list(self.tokenizer.encode(prompt).ids) if prompt else []
            if not body_ids and all(len(b["tag_ids"]) == 0 for b in pos_branches):
                body_ids = [self.taxonomy["bos_id"]]

            all_branches = list(pos_branches) + ([neg_branch] if neg_branch is not None else [])
            num_pos = len(pos_branches)
            weights_t = torch.tensor(norm_weights, dtype=torch.float32, device=self.device).unsqueeze(1)  # [K, 1]

            generator = None
            actual_seed = params.seed
            if actual_seed is not None:
                generator = torch.Generator(device=self.device)
                generator.manual_seed(actual_seed)

            generated_ids: List[int] = []
            emitted_len = 0
            stopped_reason = "length"
            t_start = time.perf_counter()

            yield {
                "type": "start",
                "ckpt_id": self.current_ckpt_id,
                "ckpt_step": self.current_ckpt_meta.get("step"),
                "ckpt_val_bpb": self.current_ckpt_meta.get("val_bpb"),
                "blend_mode": mode,
                "ingredients": [
                    {
                        "genre": b["genre"],
                        "author": b["author"],
                        "form": b["form"],
                        "weight_pct": b["weight_pct"],
                        "prefix_tags": b["prefix_tags"],
                    }
                    for b in pos_branches
                ],
                "negative_ingredient": (
                    {
                        "genre": neg_branch["genre"],
                        "author": neg_branch["author"],
                        "form": neg_branch["form"],
                        "strength": neg_branch["strength"],
                    }
                    if neg_branch is not None
                    else None
                ),
                "prompt_tokens": len(body_ids),
                "seed": actual_seed,
            }

            with torch.inference_mode():
                for _ in range(params.max_new_tokens):
                    if self.stop_event.is_set():
                        stopped_reason = "stopped"
                        break

                    # 按实际序列长度分桶，零 padding 保持精确因果注意力语义
                    buckets: Dict[int, List[Tuple[int, List[int]]]] = {}
                    for b_idx, branch in enumerate(all_branches):
                        t_ids = branch["tag_ids"]
                        max_body = max(0, seq_len - len(t_ids))
                        b_body = body_ids[-max_body:] if max_body > 0 else []
                        seq = t_ids + b_body
                        if not seq:
                            seq = [self.taxonomy["bos_id"]]
                        buckets.setdefault(len(seq), []).append((b_idx, seq))

                    # 每个桶一次 forward
                    branch_logits: List[Optional[torch.Tensor]] = [None] * len(all_branches)
                    for _, group in buckets.items():
                        x = torch.tensor([seq for _, seq in group], dtype=torch.long, device=self.device)
                        out = model(x)[:, -1, :].float()
                        for row_i, (b_idx, _) in enumerate(group):
                            branch_logits[b_idx] = out[row_i]

                    # 计算各支路 log_softmax
                    pos_log_probs = F.log_softmax(
                        torch.stack([branch_logits[i] for i in range(num_pos)], dim=0),  # type: ignore[arg-type]
                        dim=-1,
                    )  # [K, V]

                    if mode == "poe":
                        z_mix = (weights_t * pos_log_probs).sum(dim=0)
                    else:
                        pos_probs = torch.exp(pos_log_probs)
                        p_mix = (weights_t * pos_probs).sum(dim=0)
                        z_mix = torch.log(torch.clamp(p_mix, min=1e-12))

                    if neg_branch is not None:
                        neg_log_probs = F.log_softmax(branch_logits[num_pos], dim=-1)  # type: ignore[arg-type]
                        z_mix = (1.0 + neg_strength) * z_mix - neg_strength * neg_log_probs

                    # 数值安全处理，防止 NaN / Inf 污染采样
                    if not torch.isfinite(z_mix).all():
                        z_mix = torch.nan_to_num(z_mix, nan=-1e4, posinf=1e4, neginf=-1e4)

                    logits = z_mix

                    # 屏蔽 EOS（若用户关闭）
                    if not params.stop_on_eos:
                        logits = logits.clone()
                        logits[self.eos_id] = -float("inf")

                    # 词频累罚（仅统计已生成窗口内的非标点实词，温度缩放前生效）
                    if params.frequency_penalty > 0.0:
                        logits = _apply_frequency_penalty(
                            logits,
                            generated_ids,
                            params.frequency_penalty,
                            self.freq_skip_ids,
                            window=params.frequency_window,
                        )

                    # 对共享已生成正文施加防复读惩罚
                    if params.repetition_penalty > 1.0:
                        logits = _apply_repetition_penalty(
                            logits,
                            body_ids,
                            params.repetition_penalty,
                            self.special_ids,
                            window=params.repetition_window,
                        )

                    # No-Repeat N-Gram 拦截死循环
                    if params.no_repeat_ngram_size >= 2:
                        logits = _apply_no_repeat_ngram(
                            logits,
                            body_ids,
                            params.no_repeat_ngram_size,
                            self.special_ids,
                            window=512,
                        )

                    # 零成本计算温度缩放后的 Top-5 候选词及概率（供前端气泡透视）
                    if params.temperature <= 1e-4:
                        cand_probs = F.softmax(logits, dim=-1)
                    else:
                        cand_probs = F.softmax(logits / params.temperature, dim=-1)
                    if not torch.isfinite(cand_probs).all():
                        cand_probs = torch.nan_to_num(cand_probs, nan=0.0, posinf=0.0, neginf=0.0)
                    top5_vals, top5_ids = torch.topk(cand_probs, k=min(5, cand_probs.size(-1)))
                    top5_list = [
                        {
                            "text": self.tokenizer.decode([int(tid)], skip_special_tokens=False),
                            "prob": round(float(pval) * 100.0, 1),
                        }
                        for pval, tid in zip(top5_vals.tolist(), top5_ids.tolist())
                    ]

                    next_tok = _sample_next_token(
                        logits,
                        temperature=params.temperature,
                        top_k=params.top_k,
                        top_p=params.top_p,
                        generator=generator,
                    )

                    if next_tok == self.eos_id and params.stop_on_eos:
                        stopped_reason = "eos"
                        break

                    # 计算每位正配料对 sampled next_tok 的相对贡献占比（最大余数法保证总和 100%）
                    tok_probs_i = torch.exp(pos_log_probs[:, next_tok]).tolist()
                    weighted_scores = [norm_weights[i] * max(0.0, tok_probs_i[i]) for i in range(num_pos)]
                    score_sum = sum(weighted_scores)
                    if score_sum > 0.0:
                        raw_pcts = [(s / score_sum) * 100.0 for s in weighted_scores]
                    else:
                        raw_pcts = [w * 100.0 for w in norm_weights]
                    floor_pcts = [int(x) for x in raw_pcts]
                    rem = 100 - sum(floor_pcts)
                    if rem > 0:
                        order = sorted(range(num_pos), key=lambda i: raw_pcts[i] - floor_pcts[i], reverse=True)
                        for idx_k in order[:rem]:
                            floor_pcts[idx_k] += 1
                    dominant_idx = max(
                        range(num_pos),
                        key=lambda i: (weighted_scores[i], norm_weights[i]),
                    )

                    generated_ids.append(next_tok)
                    body_ids.append(next_tok)

                    delta, emitted_len = _safe_decode_diff(self.tokenizer, generated_ids, emitted_len)
                    if delta:
                        yield {
                            "type": "token",
                            "text": delta,
                            "token_count": len(generated_ids),
                            "contrib": floor_pcts,
                            "dominant_idx": dominant_idx,
                            "top5": top5_list,
                        }

            # 补齐末尾剩余字符
            final_text = self.tokenizer.decode(generated_ids, skip_special_tokens=False)
            if len(final_text) > emitted_len:
                yield {
                    "type": "token",
                    "text": final_text[emitted_len:],
                    "token_count": len(generated_ids),
                }

            elapsed = max(1e-6, time.perf_counter() - t_start)
            tok_count = len(generated_ids)
            ckpt_name = Path(self.current_ckpt_id).stem if self.current_ckpt_id else ""
            yield {
                "type": "done",
                "text": final_text,
                "token_count": tok_count,
                "elapsed_sec": round(elapsed, 2),
                "tok_per_sec": round(tok_count / elapsed, 1),
                "stopped_reason": stopped_reason,
                "ckpt_id": self.current_ckpt_id,
                "ckpt_name": ckpt_name,
                "frequency_penalty": params.frequency_penalty,
                "vram": self.get_vram_info(),
                "full_context": prompt + final_text,
                "blend_mode": mode,
            }


# ---------------- 书签收藏 JSONL 持久化 ----------------

def load_saved_works(path: Path = SAVED_WORKS_PATH) -> List[dict]:
    if not path.exists():
        return []
    works: List[dict] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            works.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    works.reverse()
    return works


def save_work(entry: dict, path: Path = SAVED_WORKS_PATH) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "id": uuid.uuid4().hex[:10],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "genre": str(entry.get("genre", "")),
        "author": str(entry.get("author", "")),
        "form": str(entry.get("form", "")),
        "prompt": str(entry.get("prompt", "")),
        "text": str(entry.get("text", "")),
        "ckpt_id": str(entry.get("ckpt_id", "best_val.pt")),
        "token_count": int(entry.get("token_count", 0)),
        "tok_per_sec": float(entry.get("tok_per_sec", 0.0)),
        "temperature": float(entry.get("temperature", 0.78)),
        "repetition_penalty": float(entry.get("repetition_penalty", 1.24)),
        "no_repeat_ngram_size": int(entry.get("no_repeat_ngram_size", 4)),
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def delete_work(work_id: str, path: Path = SAVED_WORKS_PATH) -> bool:
    if not path.exists():
        return False
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    kept = []
    removed = False
    for line in lines:
        line_s = line.strip()
        if not line_s:
            continue
        try:
            obj = json.loads(line_s)
        except json.JSONDecodeError:
            continue
        if obj.get("id") == work_id:
            removed = True
            continue
        kept.append(json.dumps(obj, ensure_ascii=False))
    if removed:
        tmp = path.with_suffix(".jsonl.tmp")
        tmp.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        os.replace(tmp, path)
    return removed

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
world-lit-nanochat 16k 中文文学 ByteLevel BPE 分词器训练、校验与语料编码脚本
- 词表大小: 16,384
- 所有特殊控制标签（<|pad|>/<|bos|>/<|eos|>/<|unk|>、10 大主风味、全部作家名、3 类微标签）均注册为单 ID special token
- 仅使用 train.jsonl 训练分词器，严防验证集泄露
- 校验特殊标签单 ID 与中文文学句子 100% 无损编解码
- 输出 train_tokens.bin / val_tokens.bin (uint16 memmap) 供预训练直接读取
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Iterator, List

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
TOK_DIR = WORK_DIR / "tokenizer_16k"

os.environ.setdefault("TMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TEMP", str(WORK_DIR / "tmp"))
(WORK_DIR / "tmp").mkdir(parents=True, exist_ok=True)
TOK_DIR.mkdir(parents=True, exist_ok=True)

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers

VOCAB_SIZE = 16384
BASE_SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]
MICRO_TAGS = ["<|对白|>", "<|叙事|>", "<|描写|>"]

TEST_SENTENCES = [
    "<|武侠江湖|><|金庸|><|对白|>郭靖笑道：“黄蓉，你看这大漠孤烟，倒真有一番气象！”",
    "<|武侠江湖|><|温瑞安|><|叙事|>刀光一闪，血雨腥风——谁也没料到，那一剑竟快得连影子都追不上……",
    "<|科幻未来|><|菲利普迪克|><|描写|>仿生人静静站在霓虹雨幕下，眼眸里映出电子羊冰冷而微弱的磷光。",
    "<|中国现当代|><|张爱玲|><|描写|>那是一袭旧绸袍子，在潮湿的梅雨夜里，泛着苍凉、凄婉而矜持的幽光。",
    "<|中国现当代|><|王小波|><|叙事|>我年轻的时候，常常在黄昏的操场上发呆，觉得生活既荒诞又有趣。",
    "<|中国现当代|><|莫言|><|描写|>高密东北乡的高粱地红得像烧着了似的，晚风卷着泥土与酒糟的腥甜。",
    "<|日式审美|><|村上春树|><|叙事|>我坐在吧台角落喝了一杯冰啤酒，唱片机里正缓缓流淌着爵士钢琴的旋律。",
    "<|古典白话|><|曹雪芹|><|对白|>黛玉抿嘴一笑：“你这呆子，又在胡说些什么？”宝玉忙道：“好妹妹，且听我慢慢分辨。”",
    "<|魔幻荒诞|><|博尔赫斯|><|描写|>那座无限分岔的花园里，每一条小径都通向另一个平行的时间迷宫。",
    "<|史传戏剧随笔|><|莎士比亚|><|对白|>生存还是毁灭，这是一个值得考虑的问题。",
]


def collect_special_tokens(jsonl_path: Path) -> List[str]:
    genres = set()
    authors = set()
    with jsonl_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("genre"):
                genres.add(f"<|{obj['genre']}|>")
            if obj.get("author"):
                authors.add(f"<|{obj['author']}|>")
    specials = list(BASE_SPECIAL_TOKENS)
    for t in sorted(genres) + sorted(authors) + MICRO_TAGS:
        if t not in specials:
            specials.append(t)
    return specials


def iter_train_texts(train_path: Path, max_chunks: int = 24000, seed: int = 2026) -> Iterator[str]:
    """
    从 train.jsonl 中均匀抽样 max_chunks 条切片用于 BPE 词表训练（约 2,500 万字，覆盖全部风味与作家），
    并按中文标点/换行切为短句再喂给 ByteLevel BPE，避免无空格中文整段被当作超长词导致训练变慢。
    """
    import random
    import re
    all_lines = train_path.read_text(encoding="utf-8").splitlines()
    all_lines = [l for l in all_lines if l.strip()]
    if len(all_lines) > max_chunks:
        rng = random.Random(seed)
        all_lines = rng.sample(all_lines, max_chunks)
    splitter = re.compile(r"(?<=[。！？；\n])")
    for line in all_lines:
        txt = json.loads(line)["text"]
        # 去掉开头控制标签（已作为 special_tokens 注册）
        parts = txt.split("|>")
        body = parts[3] if len(parts) >= 4 else txt
        for seg in splitter.split(body):
            s = seg.strip()
            if s:
                yield s


def encode_split_to_bin(tokenizer: Tokenizer, jsonl_path: Path, bin_path: Path, eos_id: int) -> tuple[int, int, int]:
    """返回 (total_chunks, total_chars, total_tokens)"""
    total_chunks = 0
    total_chars = 0
    total_tokens = 0
    batch_texts: List[str] = []
    batch_size = 512

    with bin_path.open("wb") as fout:
        with jsonl_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                txt = json.loads(line)["text"]
                batch_texts.append(txt)
                total_chunks += 1
                total_chars += len(txt)
                if len(batch_texts) >= batch_size:
                    encs = tokenizer.encode_batch(batch_texts)
                    arr_list: List[int] = []
                    for e in encs:
                        arr_list.extend(e.ids)
                        arr_list.append(eos_id)
                    np.asarray(arr_list, dtype=np.uint16).tofile(fout)
                    total_tokens += len(arr_list)
                    batch_texts.clear()
            if batch_texts:
                encs = tokenizer.encode_batch(batch_texts)
                arr_list = []
                for e in encs:
                    arr_list.extend(e.ids)
                    arr_list.append(eos_id)
                np.asarray(arr_list, dtype=np.uint16).tofile(fout)
                total_tokens += len(arr_list)
    return total_chunks, total_chars, total_tokens


def main() -> None:
    t0 = time.time()
    train_path = WORK_DIR / "train.jsonl"
    val_path = WORK_DIR / "val.jsonl"
    all_path = WORK_DIR / "cleaned_balanced.jsonl"

    if not train_path.exists() or not val_path.exists():
        print("[ERROR] 缺少 train.jsonl 或 val.jsonl，请先运行 clean_and_prepare.py --full", file=sys.stderr)
        sys.exit(1)

    special_tokens = collect_special_tokens(all_path if all_path.exists() else train_path)
    print(f"[TOK] 收集到 {len(special_tokens)} 个特殊控制标签（基础/主风味/作家名/微标签）")

    # 训练 ByteLevel BPE 分词器
    tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=[AddedToken(t, special=True, single_word=False, normalized=False) for t in special_tokens],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )

    print(f"[TOK] 开始基于 {train_path.name} 训练 {VOCAB_SIZE:,} 词表 ByteLevel BPE...")
    t_train = time.time()
    tokenizer.train_from_iterator(iter_train_texts(train_path), trainer=trainer)
    print(f"[TOK] 训练完成，耗时 {time.time() - t_train:.1f}s，实际词表大小={tokenizer.get_vocab_size():,}")

    # 确保所有特殊标签单 ID 注册
    single_id_failures = []
    special_id_map = {}
    for st in special_tokens:
        ids = tokenizer.encode(st).ids
        if len(ids) != 1:
            single_id_failures.append((st, ids))
        else:
            special_id_map[st] = ids[0]

    if single_id_failures:
        print(f"[ERROR] 以下特殊标签不是单 ID: {single_id_failures}", file=sys.stderr)
        sys.exit(1)

    # 中文文学句子 100% 无损编解码校验
    lossless_ok = True
    roundtrip_results = []
    for s in TEST_SENTENCES:
        enc = tokenizer.encode(s)
        dec = tokenizer.decode(enc.ids, skip_special_tokens=False)
        ok = dec == s
        if not ok:
            lossless_ok = False
        roundtrip_results.append({
            "ok": ok,
            "chars": len(s),
            "tokens": len(enc.ids),
            "chars_per_tok": round(len(s) / max(1, len(enc.ids)), 3),
            "sample": s[:48],
        })
        if not ok:
            print(f"[WARN] 编解码不一致:\n  ORIG: {s}\n  DECD: {dec}")

    tok_json_path = TOK_DIR / "tokenizer.json"
    tokenizer.save(str(tok_json_path))
    print(f"[TOK] 分词器已保存 -> {tok_json_path}")

    # 编码 train / val 为 uint16 memmap 二进制文件
    eos_id = special_id_map["<|eos|>"]
    train_bin = WORK_DIR / "train_tokens.bin"
    val_bin = WORK_DIR / "val_tokens.bin"

    print("[TOK] 正在编码 val.jsonl -> val_tokens.bin...")
    val_chunks, val_chars, val_tokens = encode_split_to_bin(tokenizer, val_path, val_bin, eos_id)
    val_cpt = val_chars / max(1, val_tokens)

    print("[TOK] 正在编码 train.jsonl -> train_tokens.bin...")
    train_chunks, train_chars, train_tokens = encode_split_to_bin(tokenizer, train_path, train_bin, eos_id)
    train_cpt = train_chars / max(1, train_tokens)

    # 验证集文本（不含特殊标签）单独抽样算纯中文压缩率
    pure_chars = 0
    pure_tokens = 0
    with val_path.open("r", encoding="utf-8") as fin:
        for i, line in enumerate(fin):
            if i >= 2000:
                break
            txt = json.loads(line)["text"]
            # 去掉开头三个控制标签
            parts = txt.split("|>")
            body = parts[3] if len(parts) >= 4 else txt
            pure_chars += len(body)
            pure_tokens += len(tokenizer.encode(body).ids)
    pure_cpt = pure_chars / max(1, pure_tokens)

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "target_vocab_size": VOCAB_SIZE,
        "special_token_count": len(special_tokens),
        "single_id_all_pass": len(single_id_failures) == 0,
        "lossless_roundtrip_all_pass": lossless_ok,
        "eos_id": eos_id,
        "pad_id": special_id_map["<|pad|>"],
        "bos_id": special_id_map["<|bos|>"],
        "unk_id": special_id_map["<|unk|>"],
        "special_tokens": special_id_map,
        "train_chunks": train_chunks,
        "train_chars": train_chars,
        "train_tokens": train_tokens,
        "train_chars_per_token": round(train_cpt, 4),
        "val_chunks": val_chunks,
        "val_chars": val_chars,
        "val_tokens": val_tokens,
        "val_chars_per_token": round(val_cpt, 4),
        "val_pure_body_chars_per_token": round(pure_cpt, 4),
        "roundtrip_results": roundtrip_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    meta_path = TOK_DIR / "meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OK] 特殊标签单 ID 校验: PASS ({len(special_tokens)}/{len(special_tokens)})")
    print(f"[OK] 无损编解码校验: {'PASS' if lossless_ok else 'FAIL'} ({len(TEST_SENTENCES)} 句)")
    print(f"[OK] 实测压缩率: train={train_cpt:.3f} 字符/token | val={val_cpt:.3f} 字符/token | val纯正文={pure_cpt:.3f} 字符/token")
    print(f"[OK] train_tokens={train_tokens:,} ({train_bin.stat().st_size/1e6:.1f} MB) | val_tokens={val_tokens:,} ({val_bin.stat().st_size/1e6:.1f} MB)")
    print(f"[OK] 总耗时 {time.time() - t0:.1f}s -> {meta_path}")


if __name__ == "__main__":
    main()

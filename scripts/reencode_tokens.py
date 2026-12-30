#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复用已训练的 .work/tokenizer_16k/tokenizer.json，快速重编 train_tokens.bin 与 val_tokens.bin（无需重训词表）"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
TOK_DIR = WORK_DIR / "tokenizer_16k"


def encode_split(tok: Tokenizer, jsonl_path: Path, bin_path: Path, eos_id: int) -> tuple[int, int, int]:
    total_chunks = 0
    total_chars = 0
    total_tokens = 0
    batch: list[str] = []
    with bin_path.open("wb") as fout, jsonl_path.open("r", encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            txt = json.loads(line)["text"]
            batch.append(txt)
            total_chunks += 1
            total_chars += len(txt)
            if len(batch) >= 512:
                arr: list[int] = []
                for e in tok.encode_batch(batch):
                    arr.extend(e.ids)
                    arr.append(eos_id)
                np.asarray(arr, dtype=np.uint16).tofile(fout)
                total_tokens += len(arr)
                batch.clear()
        if batch:
            arr = []
            for e in tok.encode_batch(batch):
                arr.extend(e.ids)
                arr.append(eos_id)
            np.asarray(arr, dtype=np.uint16).tofile(fout)
            total_tokens += len(arr)
    return total_chunks, total_chars, total_tokens


def main() -> None:
    t0 = time.time()
    tok = Tokenizer.from_file(str(TOK_DIR / "tokenizer.json"))
    meta_path = TOK_DIR / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    eos_id = int(meta["eos_id"])

    val_chunks, val_chars, val_tokens = encode_split(tok, WORK_DIR / "val.jsonl", WORK_DIR / "val_tokens.bin", eos_id)
    tr_chunks, tr_chars, tr_tokens = encode_split(tok, WORK_DIR / "train.jsonl", WORK_DIR / "train_tokens.bin", eos_id)

    meta["train_chunks"] = tr_chunks
    meta["train_chars"] = tr_chars
    meta["train_tokens"] = tr_tokens
    meta["train_chars_per_token"] = round(tr_chars / max(1, tr_tokens), 4)
    meta["val_chunks"] = val_chunks
    meta["val_chars"] = val_chars
    meta["val_tokens"] = val_tokens
    meta["val_chars_per_token"] = round(val_chars / max(1, val_tokens), 4)
    meta["reencode_elapsed_sec"] = round(time.time() - t0, 1)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[REENCODE] train={tr_chunks:,} chunks -> {tr_tokens:,} tokens ({(WORK_DIR/'train_tokens.bin').stat().st_size/1e6:.1f} MB, {meta['train_chars_per_token']:.3f} c/t)")
    print(f"[REENCODE] val={val_chunks:,} chunks -> {val_tokens:,} tokens ({(WORK_DIR/'val_tokens.bin').stat().st_size/1e6:.1f} MB, {meta['val_chars_per_token']:.3f} c/t)")
    print(f"[REENCODE] 耗时 {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

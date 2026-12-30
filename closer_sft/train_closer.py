#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""阶段二：「短篇完结机」温和 SFT 微调脚本（closer_sft/train_closer.py）

核心约束：
- 起点权重：.work/runs/mid_01b/ckpts/dpo_v2_best.pt（只读）
- 独立输出：.work/runs/mid_01b/ckpts/closer_best.pt（bfloat16 weights-only）
- 严格 Loss Masking：控制标签 + prompt_text + pad 位全部设为 -100，仅对 completion_text + <|eos|> 计算交叉熵 Loss
- 超参：bfloat16, max_seq_len=512, 动态 batch padding, AdamW(lr=1.5e-5, wd=0.01, grad_clip=1.0),
        Cosine 退火 + 10% warmup, micro_batch=4 x grad_accum=8 (eff_batch=32), 2.0 epochs (392 步)
- 双重体检与早停：每 0.25 epoch（49 步）评估 closer_val.jsonl (loss, eos_acc, eos_prob) 与
        .work/val_tokens.bin (main_val_bpb <= 1.48 红线)；连续 3 次评估 closer_val_loss 反弹自动早停
- 100% 离线，全部日志与元数据写入 .work/closer_sft/，C 盘零写入。
"""
from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
WORK_CLOSER = WORK_DIR / "closer_sft"
TMP_DIR = WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
WORK_CLOSER.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TORCH_HOME", str(WORK_DIR / "torch_cache"))
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from train.configs import get_tier
from train.model import WorldLitGPT
from train.train_pretrain import (
    compute_val_bytes_per_token,
    evaluate_val_bpb,
    save_weights_only,
)

CKPT_DIR = WORK_DIR / "runs" / "mid_01b" / "ckpts"
BASE_CKPT = CKPT_DIR / "dpo_v2_best.pt"
OUT_CKPT = CKPT_DIR / "closer_best.pt"
TOK_JSON = WORK_DIR / "tokenizer_16k" / "tokenizer.json"
VAL_BIN = WORK_DIR / "val_tokens.bin"
VAL_JSONL = WORK_DIR / "val.jsonl"
TRAIN_PATH = WORK_CLOSER / "closer_train.jsonl"
VAL_PATH = WORK_CLOSER / "closer_val.jsonl"
META_OUT = WORK_CLOSER / "closer_best_meta.json"
LOG_OUT = WORK_CLOSER / "train_log.json"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_model_from_ckpt(ckpt_path: Path, device: str) -> tuple[WorldLitGPT, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("config") or {}
    tier_name = cfg_dict.get("name", "mid_01b")
    cfg = get_tier(tier_name, use_value_embeds=cfg_dict.get("use_value_embeds"))
    model = WorldLitGPT(cfg)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    missing = [k for k in missing if k not in ("cos", "sin")]
    if missing or unexpected:
        raise RuntimeError(f"Weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.to(device=device, dtype=torch.bfloat16)
    return model, ckpt


def encode_dataset(
    tokenizer: Tokenizer,
    rows: list[dict],
    eos_id: int,
    max_seq_len: int = 512,
) -> list[dict]:
    encoded = []
    for item in rows:
        p_ids = tokenizer.encode(item["tags"] + item["prompt_text"]).ids
        c_ids = tokenizer.encode(item["completion_text"]).ids + [eos_id]
        full_ids = p_ids + c_ids
        if len(full_ids) > max_seq_len:
            # 保险截断（当前数据最大 352，不会触发）
            keep_c = max(1, max_seq_len - len(p_ids))
            c_ids = c_ids[:keep_c]
            if c_ids[-1] != eos_id:
                c_ids[-1] = eos_id
            full_ids = p_ids + c_ids
        encoded.append({
            "id": item.get("id", ""),
            "full_ids": full_ids,
            "prompt_len": len(p_ids),
            "comp_len": len(c_ids),
        })
    return encoded


def collate_micro_batch(
    batch: list[dict],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, list[int], int]:
    """动态按 batch 内最大长度 pad，严格把 control tags + prompt_text + pad 位设为 -100。"""
    max_len = max(len(ex["full_ids"]) for ex in batch)
    t_len = max_len - 1  # causal LM shifted length
    bsz = len(batch)

    inp = torch.full((bsz, t_len), pad_id, dtype=torch.long)
    tgt = torch.full((bsz, t_len), -100, dtype=torch.long)
    eos_positions: list[int] = []
    valid_tokens = 0

    for i, ex in enumerate(batch):
        ids = ex["full_ids"]
        plen = ex["prompt_len"]
        seq_t = len(ids) - 1
        inp[i, :seq_t] = torch.tensor(ids[:-1], dtype=torch.long)
        # 仅保留 completion_text + <|eos|> 对应的 target（index 从 plen-1 到 seq_t-1）
        comp_start = max(0, plen - 1)
        tgt[i, comp_start:seq_t] = torch.tensor(ids[comp_start + 1 : seq_t + 1], dtype=torch.long)
        eos_pos = seq_t - 1
        eos_positions.append(eos_pos)
        valid_tokens += seq_t - comp_start

    return inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True), eos_positions, valid_tokens


def cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_ratio + (1.0 - min_ratio) * cosine)


@torch.no_grad()
def evaluate_closer_val(
    model: WorldLitGPT,
    val_enc: list[dict],
    pad_id: int,
    eos_id: int,
    device: str,
    batch_size: int = 8,
) -> dict:
    model.eval()
    total_nll = 0.0
    total_toks = 0
    eos_correct = 0
    eos_prob_sum = 0.0
    n_samples = len(val_enc)

    for start in range(0, n_samples, batch_size):
        batch = val_enc[start : start + batch_size]
        inp, tgt, eos_positions, valid_toks = collate_micro_batch(batch, pad_id, device)
        logits = model(inp)  # (B, T, V) float32
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            tgt.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_toks += valid_toks

        for i, pos in enumerate(eos_positions):
            pos_logits = logits[i, pos, :]
            pred_id = int(torch.argmax(pos_logits).item())
            if pred_id == eos_id:
                eos_correct += 1
            prob = float(F.softmax(pos_logits, dim=-1)[eos_id].item())
            eos_prob_sum += prob

    model.train()
    return {
        "closer_val_loss": round(total_nll / max(1, total_toks), 4),
        "eos_acc": round(eos_correct / max(1, n_samples), 4),
        "eos_prob": round(eos_prob_sum / max(1, n_samples), 4),
    }


def main() -> int:
    # 超参（严格遵循任务要求）
    seed = 42
    max_seq_len = 512
    lr = 1.5e-5
    weight_decay = 0.01
    grad_clip = 1.0
    micro_batch = 4
    grad_accum = 8
    eff_batch = micro_batch * grad_accum  # 32
    epochs = 2
    max_main_val_bpb = 1.48
    patience = 3

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    print(f"[CloserSFT] 设备={device} | 起点权重={BASE_CKPT.name} | 目标={OUT_CKPT.name}", flush=True)

    tokenizer = Tokenizer.from_file(str(TOK_JSON))
    eos_id = tokenizer.token_to_id("<|eos|>")
    pad_id = tokenizer.token_to_id("<|pad|>")
    assert eos_id == 2 and pad_id == 0, f"Unexpected special ids: eos={eos_id}, pad={pad_id}"

    train_rows = load_jsonl(TRAIN_PATH)
    val_rows = load_jsonl(VAL_PATH)
    train_enc = encode_dataset(tokenizer, train_rows, eos_id=eos_id, max_seq_len=max_seq_len)
    val_enc = encode_dataset(tokenizer, val_rows, eos_id=eos_id, max_seq_len=max_seq_len)
    print(f"[CloserSFT] 编码完成: train={len(train_enc)} 条 | val={len(val_enc)} 条 | eos_id={eos_id} | pad_id={pad_id}", flush=True)

    # 快速自检 mask 边界
    sample_inp, sample_tgt, sample_eos_pos, sample_valid = collate_micro_batch(train_enc[:2], pad_id, "cpu")
    for idx_s in range(2):
        assert int(sample_tgt[idx_s, sample_eos_pos[idx_s]].item()) == eos_id, "EOS target mismatch!"
        assert int(sample_tgt[idx_s, 0].item()) == -100, "Prompt start not masked!"
        comp_start = train_enc[idx_s]["prompt_len"] - 1
        assert int(sample_tgt[idx_s, comp_start - 1].item()) == -100, "Prompt tail not masked!"
        assert int(sample_tgt[idx_s, comp_start].item()) != -100, "Completion start wrongly masked!"
    print("[CloserSFT] Loss Masking 自检通过（tags + prompt + pad 均严格为 -100，仅 completion + <|eos|> 计 Loss）", flush=True)

    # 载入底座模型与 val_bpb 换算系数
    model, base_ckpt = load_model_from_ckpt(BASE_CKPT, device)
    model_seq_len = int(getattr(model, "seq_len", getattr(getattr(model, "config", None), "sequence_len", 1024)))
    base_step = int(base_ckpt.get("step", 7849))
    base_tokens_seen = int(base_ckpt.get("tokens_seen", 0))
    bytes_per_token = compute_val_bytes_per_token(VAL_JSONL, VAL_BIN)

    # Step 0 基线体检
    base_closer = evaluate_closer_val(model, val_enc, pad_id, eos_id, device, batch_size=8)
    base_vloss, base_vbpb = evaluate_val_bpb(
        model, VAL_BIN, model_seq_len, device, batch_size=4, bytes_per_token=bytes_per_token
    )
    print(
        f"[Step 000 | Ep 0.00 | BASE dpo_v2_best.pt] "
        f"closer_val_loss={base_closer['closer_val_loss']:.4f} "
        f"eos_acc={base_closer['eos_acc']*100:.2f}% "
        f"eos_prob={base_closer['eos_prob']*100:.2f}% "
        f"main_val_bpb={base_vbpb:.4f}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay
    )

    steps_per_epoch = len(train_enc) // eff_batch  # 6272 // 32 = 196
    total_steps = steps_per_epoch * epochs  # 392
    warmup_steps = max(1, int(round(total_steps * 0.10)))  # 39
    eval_every = max(1, round(steps_per_epoch * 0.25))  # 49
    print(
        f"[CloserSFT] lr={lr:.2e} wd={weight_decay} clip={grad_clip} "
        f"eff_batch={eff_batch} ({micro_batch}x{grad_accum}) "
        f"epochs={epochs} total_steps={total_steps} warmup={warmup_steps} eval_every={eval_every} "
        f"redline_bpb<={max_main_val_bpb:.2f}",
        flush=True,
    )

    history = [{
        "step": 0,
        "epoch": 0.0,
        "lr": 0.0,
        "train_loss": None,
        **base_closer,
        "main_val_loss": round(base_vloss, 4),
        "main_val_bpb": round(base_vbpb, 4),
        "selected": False,
    }]

    best_loss = float("inf")
    best_record = None
    best_state_cpu = None
    no_improve_count = 0
    early_stopped = False

    global_step = 0
    rng = random.Random(seed)
    model.train()

    for epoch in range(1, epochs + 1):
        order = list(train_enc)
        rng.shuffle(order)

        for step_in_ep in range(steps_per_epoch):
            start_i = step_in_ep * eff_batch
            batch_examples = order[start_i : start_i + eff_batch]
            cur_lr = cosine_lr(global_step, total_steps, lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            # 先计算整个 effective batch 的有效 completion token 总数，做精确 token 加权平均
            eff_valid_tokens = sum(ex["comp_len"] for ex in batch_examples)
            step_nll_sum = 0.0

            for m_idx in range(0, len(batch_examples), micro_batch):
                mb = batch_examples[m_idx : m_idx + micro_batch]
                inp, tgt, _, _ = collate_micro_batch(mb, pad_id, device)
                logits = model(inp)
                loss_sum = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                scaled_loss = loss_sum / max(1, eff_valid_tokens)
                scaled_loss.backward()
                step_nll_sum += float(loss_sum.detach().item())

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            global_step += 1
            step_train_loss = step_nll_sum / max(1, eff_valid_tokens)

            if (global_step % eval_every == 0) or (global_step == total_steps):
                ep_prog = round((epoch - 1) + (step_in_ep + 1) / steps_per_epoch, 2)
                c_val = evaluate_closer_val(model, val_enc, pad_id, eos_id, device, batch_size=8)
                v_loss, v_bpb = evaluate_val_bpb(
                    model, VAL_BIN, model_seq_len, device, batch_size=4, bytes_per_token=bytes_per_token
                )
                rec = {
                    "step": global_step,
                    "epoch": ep_prog,
                    "lr": round(cur_lr, 8),
                    "train_loss": round(step_train_loss, 4),
                    **c_val,
                    "main_val_loss": round(v_loss, 4),
                    "main_val_bpb": round(v_bpb, 4),
                    "selected": False,
                }
                history.append(rec)

                ok_bpb = v_bpb <= max_main_val_bpb
                mark = ""
                if ok_bpb and c_val["closer_val_loss"] < best_loss:
                    best_loss = c_val["closer_val_loss"]
                    best_record = rec
                    best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    no_improve_count = 0
                    mark = " ★BEST"
                else:
                    no_improve_count += 1
                    if not ok_bpb:
                        mark = " ⚠BPB_OVER"
                    else:
                        mark = f" (no_imp {no_improve_count}/{patience})"

                print(
                    f"[Step {global_step:03d} | Ep {ep_prog:.2f}] lr={cur_lr:.2e} "
                    f"tr_loss={step_train_loss:.4f} "
                    f"closer_val={c_val['closer_val_loss']:.4f} "
                    f"eos_acc={c_val['eos_acc']*100:.2f}% "
                    f"eos_prob={c_val['eos_prob']*100:.2f}% "
                    f"main_bpb={v_bpb:.4f}{mark}",
                    flush=True,
                )

                if no_improve_count >= patience:
                    print(f"[CloserSFT] 连续 {patience} 次评估 closer_val_loss 未创新低，触发早停！", flush=True)
                    early_stopped = True
                    break

        if early_stopped:
            break

    elapsed_s = round(time.perf_counter() - t_start, 1)
    peak_vram_gib = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        if torch.cuda.is_available()
        else 0.0
    )

    if best_state_cpu is None or best_record is None:
        raise RuntimeError("未找到满足 main_val_bpb <= 1.48 的有效权重！")

    best_record["selected"] = True
    # 载入最优权重并按与 dpo_v2_best.pt 完全一致的 bfloat16 weights-only 格式保存
    model.load_state_dict(best_state_cpu)
    model.to(dtype=torch.bfloat16)
    save_step = base_step + best_record["step"]
    save_weights_only(
        OUT_CKPT,
        model,
        step=save_step,
        tokens_seen=base_tokens_seen,
        val_bpb=best_record["main_val_bpb"],
        val_loss=best_record["main_val_loss"],
    )

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta = {
        "ckpt_name": "closer_best.pt",
        "base_ckpt": "dpo_v2_best.pt",
        "step": save_step,
        "sft_step": best_record["step"],
        "best_epoch": best_record["epoch"],
        "tokens_seen": base_tokens_seen,
        "val_bpb": best_record["main_val_bpb"],
        "val_loss": best_record["main_val_loss"],
        "closer_val_loss": best_record["closer_val_loss"],
        "eos_acc": best_record["eos_acc"],
        "eos_prob": best_record["eos_prob"],
        "base_main_val_bpb": round(base_vbpb, 4),
        "base_closer_val_loss": base_closer["closer_val_loss"],
        "base_eos_prob": base_closer["eos_prob"],
        "early_stopped": early_stopped,
        "elapsed_s": elapsed_s,
        "peak_vram_gib": peak_vram_gib,
        "hyperparams": {
            "lr": lr,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "micro_batch": micro_batch,
            "grad_accum": grad_accum,
            "eff_batch": eff_batch,
            "epochs": epochs,
            "max_seq_len": max_seq_len,
            "eval_every": eval_every,
            "patience": patience,
            "max_main_val_bpb": max_main_val_bpb,
            "seed": seed,
        },
        "timestamp": now_str,
    }
    META_OUT.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    LOG_OUT.write_text(
        json.dumps({"meta": meta, "history": history}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    sz_mb = OUT_CKPT.stat().st_size / (1024 * 1024)
    print(
        f"\n[CloserSFT] 完成！耗时={elapsed_s}s | 峰值显存={peak_vram_gib:.3f} GiB | "
        f"最优步数=Step {best_record['step']} (Ep {best_record['epoch']:.2f}) | "
        f"closer_val_loss={best_record['closer_val_loss']:.4f} | "
        f"eos_acc={best_record['eos_acc']*100:.2f}% | "
        f"eos_prob={best_record['eos_prob']*100:.2f}% | "
        f"main_val_bpb={best_record['main_val_bpb']:.4f} | "
        f"文件={OUT_CKPT.name} ({sz_mb:.1f} MiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

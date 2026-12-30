#!/usr/bin/env python3
"""Iter-2 阶段二：基于 dpo_best.pt 的纯 PyTorch 离线 RPO-DPO 训练脚本。

核心约束：
- 绝不覆盖任何旧权重（仅输出 .work/runs/mid_01b/ckpts/dpo_v2_best.pt）；
- Policy 初始权重与离线预缓存 Reference 模型同为 dpo_best.pt；
- DPO + 轻量 NLL 正样本锚定损失：L = L_DPO + lambda * NLL_mean(y_w | x)；
- 每 0.5 epoch 双重评估：dpo_v2_val.jsonl (loss/acc/margin/cΔ/rΔ) + val_tokens.bin (val_bpb)；
- 首选 lr=1.2e-5（beta=0.10, lam=0.04, eff_batch=16, 3 epochs）；若无 checkpoint 满足
  val_bpb <= 1.40 且 cΔ >= -0.40，自动降回 lr=7e-6 重跑一轮并择优保存。
- 全部缓存与日志写入 .work/dpo_v2/，C 盘零写入。
"""

from __future__ import annotations

import argparse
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
WORK_DPO_V2 = WORK_DIR / "dpo_v2"
TMP_DIR = WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
WORK_DPO_V2.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TORCH_HOME", str(WORK_DIR / "torch_cache"))
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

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
BASE_CKPT = CKPT_DIR / "dpo_best.pt"
OUT_CKPT = CKPT_DIR / "dpo_v2_best.pt"
TOK_JSON = WORK_DIR / "tokenizer_16k" / "tokenizer.json"
TOK_META = WORK_DIR / "tokenizer_16k" / "meta.json"
VAL_BIN = WORK_DIR / "val_tokens.bin"
VAL_JSONL = WORK_DIR / "val.jsonl"
TRAIN_PATH = WORK_DPO_V2 / "dpo_v2_train.jsonl"
VAL_PATH = WORK_DPO_V2 / "dpo_v2_val.jsonl"
REF_CACHE_PATH = WORK_DPO_V2 / "ref_logps.pt"
META_OUT = WORK_DPO_V2 / "dpo_v2_best_meta.json"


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


def encode_pair(tokenizer: Tokenizer, item: dict, seq_len: int) -> dict:
    prompt_ids = tokenizer.encode(item["prompt"]).ids
    chosen_ids = tokenizer.encode(item["chosen"]).ids
    rejected_ids = tokenizer.encode(item["rejected"]).ids

    def build_seq(p_ids: list[int], c_ids: list[int]) -> tuple[list[int], int]:
        max_p = max(1, seq_len - len(c_ids))
        p_cut = p_ids[-max_p:] if len(p_ids) > max_p else p_ids
        if len(p_cut) + len(c_ids) > seq_len:
            c_ids = c_ids[: seq_len - len(p_cut)]
        return p_cut + c_ids, len(p_cut)

    c_full, c_plen = build_seq(prompt_ids, chosen_ids)
    r_full, r_plen = build_seq(prompt_ids, rejected_ids)
    return {
        "prompt_id": item["prompt_id"],
        "track": item.get("track", ""),
        "genre": item.get("genre", ""),
        "c_full": c_full,
        "c_plen": c_plen,
        "c_len": len(c_full) - c_plen,
        "r_full": r_full,
        "r_plen": r_plen,
        "r_len": len(r_full) - r_plen,
    }


def sequence_completion_logp(
    model: WorldLitGPT,
    full_ids: list[int],
    prompt_len: int,
    device: str,
) -> tuple[torch.Tensor, int]:
    """严格只对 completion token 求对数概率之和（mask 掉 prompt 与控制标签）。"""
    inp = torch.tensor([full_ids[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor(full_ids[1:], dtype=torch.long, device=device)
    logits = model(inp)[0].float()
    log_probs = F.log_softmax(logits, dim=-1)
    start = max(0, prompt_len - 1)
    comp_tgt = tgt[start:]
    comp_lp = log_probs[start:].gather(dim=-1, index=comp_tgt.unsqueeze(-1)).squeeze(-1)
    return comp_lp.sum(), int(comp_tgt.numel())


def precompute_ref_logps(
    model: WorldLitGPT,
    train_enc: list[dict],
    val_enc: list[dict],
    device: str,
    cache_path: Path,
) -> dict:
    model.eval()
    t0 = time.perf_counter()
    cache = {"ref_ckpt": str(BASE_CKPT), "train": {}, "val": {}}
    with torch.inference_mode():
        for split_name, data in (("train", train_enc), ("val", val_enc)):
            for ex in data:
                c_lp, c_n = sequence_completion_logp(model, ex["c_full"], ex["c_plen"], device)
                r_lp, r_n = sequence_completion_logp(model, ex["r_full"], ex["r_plen"], device)
                cache[split_name][ex["prompt_id"]] = {
                    "ref_c_lp": float(c_lp.item()),
                    "ref_r_lp": float(r_lp.item()),
                    "c_n": c_n,
                    "r_n": r_n,
                }
    torch.save(cache, cache_path)
    dt = time.perf_counter() - t0
    print(f"[Ref Cache] Precomputed {len(train_enc)} train + {len(val_enc)} val pairs from dpo_best.pt in {dt:.2f}s -> {cache_path}", flush=True)
    return cache


def evaluate_dpo_val(
    model: WorldLitGPT,
    val_enc: list[dict],
    ref_val: dict,
    beta: float,
    lam: float,
    device: str,
) -> dict:
    model.eval()
    losses, dpo_losses, nll_losses, margins, c_deltas, r_deltas = [], [], [], [], [], []
    wins = 0

    with torch.inference_mode():
        for ex in val_enc:
            pid = ex["prompt_id"]
            ref = ref_val[pid]
            c_lp, c_n = sequence_completion_logp(model, ex["c_full"], ex["c_plen"], device)
            r_lp, _ = sequence_completion_logp(model, ex["r_full"], ex["r_plen"], device)

            c_delta = float(c_lp.item()) - ref["ref_c_lp"]
            r_delta = float(r_lp.item()) - ref["ref_r_lp"]
            margin = beta * (c_delta - r_delta)
            dpo_loss = -math.log(max(1e-12, 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin))))))
            nll_mean = -float(c_lp.item()) / max(1, c_n)
            total = dpo_loss + lam * nll_mean

            losses.append(total)
            dpo_losses.append(dpo_loss)
            nll_losses.append(nll_mean)
            margins.append(margin)
            c_deltas.append(c_delta)
            r_deltas.append(r_delta)
            if margin > 0.0:
                wins += 1

    model.train()
    n = max(1, len(val_enc))
    return {
        "val_total_loss": round(sum(losses) / n, 4),
        "val_dpo_loss": round(sum(dpo_losses) / n, 4),
        "val_nll_chosen": round(sum(nll_losses) / n, 4),
        "val_pref_acc": round(wins / n, 4),
        "val_reward_margin": round(sum(margins) / n, 4),
        "val_c_delta": round(sum(c_deltas) / n, 3),
        "val_r_delta": round(sum(r_deltas) / n, 3),
    }


def cosine_lr(step: int, total_steps: int, max_lr: float, warmup_steps: int, min_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_ratio + (1.0 - min_ratio) * cosine)


def run_single(
    lr: float,
    tag: str,
    beta: float,
    lam: float,
    epochs: int,
    eff_batch: int,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    max_val_bpb: float,
    min_c_delta: float,
    tokenizer: Tokenizer,
    train_enc: list[dict],
    val_enc: list[dict],
    ref_cache: dict,
    bytes_per_token: float,
    device: str,
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    t_start = time.perf_counter()
    model, base_ckpt = load_model_from_ckpt(BASE_CKPT, device)
    seq_len = int(getattr(model, "seq_len", getattr(getattr(model, "config", None), "sequence_len", 1024)))
    base_step = int(base_ckpt.get("step", 7835))
    base_tokens_seen = int(base_ckpt.get("tokens_seen", 0))

    ref_train = ref_cache["train"]
    ref_val = ref_cache["val"]

    base_dpo = evaluate_dpo_val(model, val_enc, ref_val, beta, lam, device)
    base_vloss, base_vbpb = evaluate_val_bpb(model, VAL_BIN, seq_len, device, batch_size=4, bytes_per_token=bytes_per_token)
    print(f"\n[{tag} | Step 0 BASE (dpo_best.pt)] val_dpo={base_dpo['val_dpo_loss']} acc={base_dpo['val_pref_acc']*100:.1f}% val_bpb={base_vbpb:.4f}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
    steps_per_epoch = math.ceil(len(train_enc) / eff_batch)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(2, int(round(total_steps * 0.10)))
    eval_every = max(1, round(steps_per_epoch * 0.5))

    print(
        f"[{tag}] lr={lr:.2e} beta={beta} lam={lam} epochs={epochs} "
        f"eff_batch={eff_batch} total_steps={total_steps} warmup={warmup_steps} eval_every={eval_every}",
        flush=True,
    )

    history = [{
        "step": 0,
        "epoch": 0.0,
        "lr": 0.0,
        "train_dpo_loss": None,
        "train_nll_chosen": None,
        "train_margin": None,
        **base_dpo,
        "val_loss": round(base_vloss, 4),
        "val_bpb": round(base_vbpb, 4),
    }]

    best_score = None
    best_record = None
    best_state_cpu = None
    fallback_score = None
    fallback_record = None
    fallback_state_cpu = None

    global_step = 0
    rng = random.Random(seed)
    model.train()

    for epoch in range(1, epochs + 1):
        order = list(train_enc)
        rng.shuffle(order)

        for start_i in range(0, len(order), eff_batch):
            batch = order[start_i : start_i + eff_batch]
            cur_lr = cosine_lr(global_step, total_steps, lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            optimizer.zero_grad(set_to_none=True)
            b_dpo, b_nll, b_margin = [], [], []
            b_len = len(batch)

            for ex in batch:
                ref = ref_train[ex["prompt_id"]]
                c_lp, c_n = sequence_completion_logp(model, ex["c_full"], ex["c_plen"], device)
                r_lp, _ = sequence_completion_logp(model, ex["r_full"], ex["r_plen"], device)

                c_delta = c_lp - ref["ref_c_lp"]
                r_delta = r_lp - ref["ref_r_lp"]
                margin = beta * (c_delta - r_delta)
                dpo_loss = -F.logsigmoid(margin)
                nll_mean = -c_lp / max(1, c_n)
                loss = (dpo_loss + lam * nll_mean) / b_len
                loss.backward()

                b_dpo.append(float(dpo_loss.detach().item()))
                b_nll.append(float(nll_mean.detach().item()))
                b_margin.append(float(margin.detach().item()))

            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            global_step += 1

            is_last_in_epoch = (start_i + eff_batch) >= len(order)
            if (global_step % eval_every == 0) or is_last_in_epoch or (global_step == total_steps):
                ep_prog = round((epoch - 1) + min(1.0, (start_i + len(batch)) / len(order)), 2)
                dpo_m = evaluate_dpo_val(model, val_enc, ref_val, beta, lam, device)
                v_loss, v_bpb = evaluate_val_bpb(model, VAL_BIN, seq_len, device, batch_size=4, bytes_per_token=bytes_per_token)
                rec = {
                    "step": global_step,
                    "epoch": ep_prog,
                    "lr": round(cur_lr, 8),
                    "train_dpo_loss": round(sum(b_dpo) / len(b_dpo), 4),
                    "train_nll_chosen": round(sum(b_nll) / len(b_nll), 4),
                    "train_margin": round(sum(b_margin) / len(b_margin), 4),
                    **dpo_m,
                    "val_loss": round(v_loss, 4),
                    "val_bpb": round(v_bpb, 4),
                }
                history.append(rec)

                # 严格合格线: val_bpb <= 1.40 且 cΔ >= -0.40
                strict_ok = (v_bpb <= max_val_bpb) and (dpo_m["val_c_delta"] >= min_c_delta)
                score = (dpo_m["val_pref_acc"], -dpo_m["val_dpo_loss"], -abs(v_bpb - base_vbpb))
                mark = ""
                if strict_ok and (best_score is None or score > best_score):
                    best_score = score
                    best_record = rec
                    best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    mark = " ★STRICT_BEST"

                # 次级安全记录（仅当整个 run 无 strict_ok 时参考）
                if v_bpb <= max_val_bpb:
                    fb_score = (dpo_m["val_c_delta"], dpo_m["val_pref_acc"], -dpo_m["val_dpo_loss"])
                    if fallback_score is None or fb_score > fallback_score:
                        fallback_score = fb_score
                        fallback_record = rec
                        fallback_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

                print(
                    f"[{tag} | Step {global_step:02d} | Ep {ep_prog:.2f}] lr={cur_lr:.2e} "
                    f"tr_dpo={rec['train_dpo_loss']:.4f} val_dpo={rec['val_dpo_loss']:.4f} "
                    f"acc={rec['val_pref_acc']*100:.1f}% margin={rec['val_reward_margin']:+.3f} "
                    f"cΔ={rec['val_c_delta']:+.2f} rΔ={rec['val_r_delta']:+.2f} "
                    f"val_bpb={v_bpb:.4f}{mark}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t_start
    peak_mib = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    log_payload = {
        "tag": tag,
        "lr": lr,
        "beta": beta,
        "lam": lam,
        "epochs": epochs,
        "eff_batch": eff_batch,
        "base_ckpt": str(BASE_CKPT),
        "base_step": base_step,
        "base_val_bpb": round(base_vbpb, 4),
        "total_steps": global_step,
        "elapsed_s": round(elapsed, 2),
        "peak_vram_mib": round(peak_mib, 1),
        "strict_best_found": best_record is not None,
        "best_record": best_record,
        "fallback_record": fallback_record,
        "history": history,
    }
    log_path = WORK_DPO_V2 / f"dpo_v2_train_log_{tag}.json"
    log_path.write_text(json.dumps(log_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # 释放显存
    del model, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "log": log_payload,
        "base_step": base_step,
        "base_tokens_seen": base_tokens_seen,
        "base_val_bpb": base_vbpb,
        "best_record": best_record,
        "best_state_cpu": best_state_cpu,
        "fallback_record": fallback_record,
        "fallback_state_cpu": fallback_state_cpu,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=1.2e-5)
    parser.add_argument("--fallback-lr", type=float, default=7e-6)
    parser.add_argument("--beta", type=float, default=0.10)
    parser.add_argument("--lam", type=float, default=0.04)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--eff-batch", type=int, default=16)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-val-bpb", type=float, default=1.40)
    parser.add_argument("--min-c-delta", type=float, default=-0.40)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = Tokenizer.from_file(str(TOK_JSON))
    train_items = load_jsonl(TRAIN_PATH)
    val_items = load_jsonl(VAL_PATH)

    # 只读加载 dpo_best.pt 计算并缓存 reference logps
    ref_model, _ = load_model_from_ckpt(BASE_CKPT, device)
    seq_len = int(getattr(ref_model, "seq_len", getattr(getattr(ref_model, "config", None), "sequence_len", 1024)))
    train_enc = [encode_pair(tokenizer, x, seq_len) for x in train_items]
    val_enc = [encode_pair(tokenizer, x, seq_len) for x in val_items]

    if REF_CACHE_PATH.exists():
        ref_cache = torch.load(REF_CACHE_PATH, map_location="cpu", weights_only=False)
        if (
            ref_cache.get("ref_ckpt") != str(BASE_CKPT)
            or len(ref_cache.get("train", {})) != len(train_enc)
            or len(ref_cache.get("val", {})) != len(val_enc)
        ):
            ref_cache = precompute_ref_logps(ref_model, train_enc, val_enc, device, REF_CACHE_PATH)
        else:
            print(f"[Ref Cache] Reusing existing {REF_CACHE_PATH}", flush=True)
    else:
        ref_cache = precompute_ref_logps(ref_model, train_enc, val_enc, device, REF_CACHE_PATH)

    del ref_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bytes_per_token = compute_val_bytes_per_token(TOK_META, VAL_JSONL)

    # 第一轮主跑: lr = 1.2e-5
    r1 = run_single(
        lr=args.lr,
        tag="lr12e6",
        beta=args.beta,
        lam=args.lam,
        epochs=args.epochs,
        eff_batch=args.eff_batch,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        seed=args.seed,
        max_val_bpb=args.max_val_bpb,
        min_c_delta=args.min_c_delta,
        tokenizer=tokenizer,
        train_enc=train_enc,
        val_enc=val_enc,
        ref_cache=ref_cache,
        bytes_per_token=bytes_per_token,
        device=device,
    )

    triggered_fallback = False
    chosen_run = r1
    chosen_record = r1["best_record"]
    chosen_state = r1["best_state_cpu"]

    # 若主跑无 strict 达标点，自动降回 lr=7e-6 重跑
    if chosen_record is None:
        triggered_fallback = True
        print(f"\n[Fallback] lr={args.lr:.2e} 未找到满足 val_bpb<={args.max_val_bpb} 且 cΔ>={args.min_c_delta} 的 checkpoint，自动降回 lr={args.fallback_lr:.2e} 重跑...", flush=True)
        r2 = run_single(
            lr=args.fallback_lr,
            tag="lr7e6_fallback",
            beta=args.beta,
            lam=args.lam,
            epochs=args.epochs,
            eff_batch=args.eff_batch,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
            max_val_bpb=args.max_val_bpb,
            min_c_delta=args.min_c_delta,
            tokenizer=tokenizer,
            train_enc=train_enc,
            val_enc=val_enc,
            ref_cache=ref_cache,
            bytes_per_token=bytes_per_token,
            device=device,
        )
        if r2["best_record"] is not None:
            chosen_run = r2
            chosen_record = r2["best_record"]
            chosen_state = r2["best_state_cpu"]
        else:
            # 两者均无 strict 点时，择优 val_bpb<=1.40 下 cΔ 最高者
            cands = [(r1, r1["fallback_record"], r1["fallback_state_cpu"]), (r2, r2["fallback_record"], r2["fallback_state_cpu"])]
            cands = [c for c in cands if c[1] is not None]
            if cands:
                cands.sort(key=lambda x: (x[1]["val_pref_acc"], x[1]["val_c_delta"], -x[1]["val_dpo_loss"]), reverse=True)
                chosen_run, chosen_record, chosen_state = cands[0]

    assert chosen_record is not None and chosen_state is not None, "No eligible checkpoint found in either run!"

    # 保存最优权重至 dpo_v2_best.pt（bfloat16 weights-only）
    save_model, _ = load_model_from_ckpt(BASE_CKPT, device)
    save_model.load_state_dict({k: v.to(device=device, dtype=torch.bfloat16) for k, v in chosen_state.items()})
    save_weights_only(
        OUT_CKPT,
        save_model,
        step=chosen_run["base_step"] + chosen_record["step"],
        tokens_seen=chosen_run["base_tokens_seen"],
        val_bpb=float(chosen_record["val_bpb"]),
        val_loss=float(chosen_record["val_loss"]),
    )

    meta = {
        "id": OUT_CKPT.name,
        "base_ckpt": BASE_CKPT.name,
        "tag": chosen_run["log"]["tag"],
        "triggered_fallback": triggered_fallback,
        "strict_ok": (chosen_record["val_bpb"] <= args.max_val_bpb) and (chosen_record["val_c_delta"] >= args.min_c_delta),
        "lr": chosen_run["log"]["lr"],
        "beta": args.beta,
        "lam": args.lam,
        "dpo_step": chosen_record["step"],
        "step": chosen_run["base_step"] + chosen_record["step"],
        "epoch": chosen_record["epoch"],
        "val_pref_acc": chosen_record["val_pref_acc"],
        "val_dpo_loss": chosen_record["val_dpo_loss"],
        "val_reward_margin": chosen_record["val_reward_margin"],
        "val_c_delta": chosen_record["val_c_delta"],
        "val_r_delta": chosen_record["val_r_delta"],
        "val_bpb": chosen_record["val_bpb"],
        "val_loss": chosen_record["val_loss"],
        "base_val_bpb": round(chosen_run["base_val_bpb"], 4),
        "peak_vram_mib": chosen_run["log"]["peak_vram_mib"],
        "elapsed_s": chosen_run["log"]["elapsed_s"],
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    META_OUT.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[DONE] SAVED {OUT_CKPT} | meta={json.dumps(meta, ensure_ascii=False)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

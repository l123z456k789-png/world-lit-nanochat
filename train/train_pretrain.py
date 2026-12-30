#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
world-lit-nanochat 离线预训练引擎（支持断点续训、val_bpb 评估、best_val.pt 与跨界探针进化日记）
特性：
- 支持三档配置一键切换：sweetspot_75m / mid_01b / full_150m（默认关闭 value_embeds）
- 硬锁 dataloader_num_workers=0（Windows 防内存暴涨）
- bfloat16 混合精度 + NaN/Inf 熔断保护 + Ctrl+C 优雅紧急存盘
- 三重保险：
  1) 每 25 分钟自动存可恢复断点（last.pt + prev.pt 原子轮转，含权重/优化器/步数/RNG/最优记录）
  2) 每 0.25 epoch 评估全量 val_tokens.bin 的 val_bpb，自动刷新保存最优纯模型权重 best_val.pt
  3) 在 0% / 25% / 50% / 75% / 100% 里程碑节点跑 eval/probes.json 写入 docs/evolution_diary.md 并存快照
- 所有缓存与产物严格留在 D:\\My GPT\\world-lit-nanochat\\.work\\（docs/evolution_diary.md 按规范写入项目内）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

# Instant feedback before heavy torch import so double-clicking shows text in <1s
print("[START] Launching world-lit mid_01b offline training...", flush=True)

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 严格本地离线环境变量隔离（C 盘零写入、零联网）
os.environ.setdefault("TMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TEMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TORCH_HOME", str(WORK_DIR / "torch_cache"))
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(WORK_DIR / "cache" / "torchinductor"))
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf_home"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
(WORK_DIR / "tmp").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "torch_cache").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "cache" / "torchinductor").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "hf_home").mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train.configs import get_tier
from train.model import WorldLitGPT

# Windows 硬锁
DATALOADER_NUM_WORKERS = 0
MILESTONE_PERCENTS = (0, 25, 50, 75, 100)


class _TeeLogger:
    """将终端 stdout 同步写入 UTF-8 日志文件，实时 flush 不丢行"""
    def __init__(self, log_path: Path):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._orig = sys.stdout
        self._file = log_path.open("a", encoding="utf-8", buffering=1)

    def write(self, data: str) -> int:
        self._orig.write(data)
        self._orig.flush()
        self._file.write(data)
        self._file.flush()
        return len(data)

    def flush(self) -> None:
        self._orig.flush()
        self._file.flush()

    def close(self) -> None:
        try:
            self._file.close()
        except Exception:
            pass


class PackedTokenDataset(Dataset):
    """连续打包 token 数组的只读 Dataset（uint16 memmap）"""
    def __init__(self, tokens_bin_path: Path, seq_len: int):
        self.seq_len = seq_len
        self.data = np.memmap(str(tokens_bin_path), dtype=np.uint16, mode="r")
        self.n_chunks = max(1, (len(self.data) - 1) // seq_len)

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        end = start + self.seq_len + 1
        if end > len(self.data):
            chunk_np = np.zeros(self.seq_len + 1, dtype=np.int64)
            avail = len(self.data) - start
            chunk_np[:avail] = self.data[start:len(self.data)].astype(np.int64)
            chunk = torch.from_numpy(chunk_np)
        else:
            chunk = torch.from_numpy(self.data[start:end].astype(np.int64))
        return chunk[:-1], chunk[1:]


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def compute_val_bytes_per_token(tok_meta_path: Path, val_jsonl_path: Path) -> float:
    """精确计算 val 集平均每 token 对应的 UTF-8 字节数，用于换算标准 val_bpb"""
    if tok_meta_path.exists() and val_jsonl_path.exists():
        try:
            meta = json.loads(tok_meta_path.read_text(encoding="utf-8"))
            val_tokens = int(meta.get("val_tokens", 0))
            if val_tokens > 0:
                total_bytes = 0
                with val_jsonl_path.open("r", encoding="utf-8") as fin:
                    for line in fin:
                        if line.strip():
                            total_bytes += len(json.loads(line)["text"].encode("utf-8"))
                if total_bytes > 0:
                    return total_bytes / val_tokens
        except Exception:
            pass
    # 保守兜底（1.45 字符/token × ~2.8 字节/字符）
    return 4.0


@torch.no_grad()
def evaluate_val_bpb(
    model: WorldLitGPT,
    val_bin_path: Path,
    seq_len: int,
    device: str,
    batch_size: int,
    bytes_per_token: float,
    max_batches: Optional[int] = None,
) -> tuple[float, float]:
    """在 val_tokens.bin 上评估平均 cross-entropy loss (nats/tok) 与 val_bpb (bits/byte)"""
    model.eval()
    ds = PackedTokenDataset(val_bin_path, seq_len)
    loader = DataLoader(
        ds,
        batch_size=max(1, batch_size),
        shuffle=False,
        num_workers=DATALOADER_NUM_WORKERS,
        drop_last=False,
    )
    total_loss_nats = 0.0
    total_tokens = 0
    for b_idx, (x, y) in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        loss = model(x, y, loss_reduction="sum")
        n_tok = int(y.numel())
        total_loss_nats += float(loss.detach().item())
        total_tokens += n_tok
    model.train()
    if total_tokens == 0:
        return float("inf"), float("inf")
    mean_loss = total_loss_nats / total_tokens
    val_bpb = mean_loss / (math.log(2.0) * max(1e-6, bytes_per_token))
    return mean_loss, val_bpb


def save_rotating_checkpoint(
    ckpt_dir: Path,
    model: WorldLitGPT,
    optimizer: torch.optim.Optimizer,
    *,
    step: int,
    tokens_seen: int,
    elapsed_sec: float,
    loss_val: float,
    best_val_bpb: float,
    best_val_step: int,
    last_val_bpb: Optional[float],
    triggered_milestones: list[int],
    triggered_eval_quarters: list[int],
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_dir / "last.pt"
    prev_path = ckpt_dir / "prev.pt"
    tmp_path = ckpt_dir / "last.pt.tmp"

    payload = {
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "tokens_seen": tokens_seen,
        "elapsed_sec": elapsed_sec,
        "loss": float(loss_val),
        "best_val_bpb": float(best_val_bpb),
        "best_val_step": int(best_val_step),
        "last_val_bpb": None if last_val_bpb is None else float(last_val_bpb),
        "triggered_milestones": list(triggered_milestones),
        "triggered_eval_quarters": list(triggered_eval_quarters),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    torch.save(payload, tmp_path)
    if last_path.exists():
        shutil.copy2(last_path, prev_path)
    os.replace(tmp_path, last_path)
    return last_path


def save_weights_only(path: Path, model: WorldLitGPT, *, step: int, tokens_seen: int, val_bpb: float, val_loss: float) -> Path:
    """保存纯模型权重（不含优化器状态，体积小、便于推理与防过拟合回退）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({
        "config": model.config.to_dict(),
        "model": model.state_dict(),
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "val_bpb": float(val_bpb),
        "val_loss": float(val_loss),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }, tmp)
    os.replace(tmp, path)
    return path


def load_checkpoint(ckpt_path: Path, model: WorldLitGPT, optimizer: Optional[torch.optim.Optimizer] = None) -> dict:
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(payload["model"], strict=False)
    missing = [k for k in missing if k not in ("cos", "sin")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    if "torch_rng" in payload and payload["torch_rng"] is not None:
        torch.set_rng_state(payload["torch_rng"])
    if torch.cuda.is_available() and payload.get("cuda_rng") is not None:
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
    return payload


def _load_hf_tokenizer(tok_json_path: Optional[Path]):
    if tok_json_path is None or not tok_json_path.exists():
        return None
    try:
        from tokenizers import Tokenizer
        return Tokenizer.from_file(str(tok_json_path))
    except Exception as exc:
        print(f"[WARN] 加载分词器失败 ({tok_json_path}): {exc}")
        return None


def run_milestone_probes(
    model: WorldLitGPT,
    probes_path: Path,
    diary_path: Path,
    *,
    milestone_pct: int,
    step: int,
    tokens_seen: int,
    loss_val: float,
    val_bpb: Optional[float] = None,
    tokenizer=None,
    max_new_tokens_override: Optional[int] = None,
    max_probes: Optional[int] = None,
) -> None:
    """在 0%/25%/50%/75%/100% 节点运行探针题库并追加到 evolution_diary.md"""
    diary_path.parent.mkdir(parents=True, exist_ok=True)
    if not probes_path.exists():
        return
    data = json.loads(probes_path.read_text(encoding="utf-8"))
    probes = data.get("probes", [])
    if max_probes is not None:
        probes = probes[:max_probes]
    max_new = int(max_new_tokens_override or data.get("max_new_tokens", 180))
    temperature = float(data.get("temperature", 0.8))
    top_k = int(data.get("top_k", 40))
    bpb_str = f"{val_bpb:.4f}" if val_bpb is not None else "N/A"

    lines = [
        f"\n## 里程碑 {milestone_pct}%（step={step} · tokens={tokens_seen:,} · train_loss={loss_val:.4f} · val_bpb={bpb_str} · {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}）\n"
    ]
    if tokenizer is None:
        lines.append("> _未找到正式分词器，仅记录节点与探针清单。_\n")
        for p in probes:
            lines.append(f"- **{p['label']}** `{p['tags']}`：{p['prompt']}")
    else:
        for p in probes:
            enc = tokenizer.encode(p["prompt"])
            ids = enc.ids if hasattr(enc, "ids") else list(enc)
            out_ids = model.generate(ids, max_new_tokens=max_new, temperature=temperature, top_k=top_k)
            gen_text = tokenizer.decode(out_ids[len(ids):], skip_special_tokens=False)
            lines.append(f"### {p['label']} `{p['tags']}`")
            lines.append(f"> **Prompt**: {p['prompt']}")
            lines.append(f"> **Output**: {gen_text}\n")

    with diary_path.open("a", encoding="utf-8") as fout:
        fout.write("\n".join(lines) + "\n")
    model.train()


def format_duration(sec: float) -> str:
    sec = max(0, int(round(sec)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    return f"{m}m{s:02d}s"


def train(args: argparse.Namespace) -> None:
    if not args.confirm_formal_train:
        raise SystemExit(
            "[SAFEGUARD] 未传 --confirm-formal-train 拒绝启动训练。"
            " 如需 GPU 摸底测速，请运行 train/benchmark_tiers.py。"
        )
    if not args.tokens_bin or not args.tokens_bin.exists():
        raise SystemExit(f"[ERROR] 缺少训练 token 二进制文件: {args.tokens_bin}")

    tee: Optional[_TeeLogger] = None
    if args.log_file:
        tee = _TeeLogger(args.log_file)
        sys.stdout = tee

    try:
        cfg = get_tier(args.tier, use_value_embeds=args.use_value_embeds)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_float32_matmul_precision("high")
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

        dataset = PackedTokenDataset(args.tokens_bin, cfg.sequence_len)
        total_train_tokens = len(dataset.data)
        tokens_per_step = args.device_batch_size * args.grad_accum_steps * cfg.sequence_len
        steps_per_epoch = max(1.0, total_train_tokens / max(1, tokens_per_step))

        if args.total_steps is not None and args.total_steps > 0:
            total_steps = int(args.total_steps)
        else:
            total_steps = max(1, int(math.ceil(steps_per_epoch * args.epochs)))

        smoke_steps_env = os.environ.get("WORLDLIT_SMOKE_STEPS", "").strip()
        smoke_dir_env = os.environ.get("WORLDLIT_SMOKE_DIR", "").strip()
        if smoke_steps_env:
            total_steps = int(smoke_steps_env)
            args.warmup_steps = 1
            args.log_every = 1
            args.val_max_batches = 2
            args.probe_max_new_tokens = 12
            args.probe_max_count = 1
            args.skip_milestone_ckpt = True
            print(f"[SMOKE_MODE] WORLDLIT_SMOKE_STEPS={total_steps} | WORLDLIT_SMOKE_DIR={smoke_dir_env or '(default)'}", flush=True)

        warmup_steps = args.warmup_steps if args.warmup_steps is not None else max(10, int(total_steps * 0.03))

        print(f"========== world-lit-nanochat 离线预训练 ==========")
        print(f"[TIME] {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | device={device}")
        print(f"[DATA] train_bin={args.tokens_bin} ({total_train_tokens:,} tokens) | steps/epoch={steps_per_epoch:.1f}")
        print(f"[PLAN] tier={cfg.name} | epochs={args.epochs} | total_steps={total_steps:,} | warmup={warmup_steps} | tok/step={tokens_per_step:,} (bs={args.device_batch_size} x ga={args.grad_accum_steps} x seq={cfg.sequence_len})")

        model = WorldLitGPT(cfg).to(device)
        ledger = model.param_ledger()
        print(f"[MODEL] {cfg.name} use_ve={cfg.use_value_embeds} total={ledger['total']:,} trunk={ledger['non_embedding_trunk']:,}")

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.max_lr,
            betas=(0.9, 0.95),
            weight_decay=args.weight_decay,
            fused=(device == "cuda"),
        )

        # 硬锁 num_workers=0，防止 Windows 多进程复制内存暴涨
        loader = DataLoader(
            dataset,
            batch_size=args.device_batch_size,
            shuffle=True,
            num_workers=DATALOADER_NUM_WORKERS,
            pin_memory=(device == "cuda"),
            drop_last=True,
        )
        data_iter = iter(loader)

        run_dir = Path(smoke_dir_env) if smoke_dir_env else (args.run_dir if args.run_dir else (WORK_DIR / "runs" / cfg.name))
        ckpt_dir = run_dir / "ckpts"
        diary_path = (run_dir / "diary.md") if smoke_dir_env else (args.diary_path if args.diary_path else (ROOT / "docs" / "evolution_diary.md"))
        probes_path = ROOT / "eval" / "probes.json"
        tok_json_path = args.tokenizer_json if args.tokenizer_json else (WORK_DIR / "tokenizer_16k" / "tokenizer.json")
        tokenizer = _load_hf_tokenizer(tok_json_path)

        val_bin = args.val_tokens_bin if args.val_tokens_bin else (WORK_DIR / "val_tokens.bin")
        has_val = val_bin.exists()
        bytes_per_token = compute_val_bytes_per_token(
            WORK_DIR / "tokenizer_16k" / "meta.json",
            WORK_DIR / "val.jsonl",
        )
        print(f"[VAL] val_bin={val_bin} (exists={has_val}) | bytes/token={bytes_per_token:.4f}")
        print(f"[TOK] tokenizer={'LOADED' if tokenizer is not None else 'MISSING'} ({tok_json_path})")
        print(f"[OUT] ckpt_dir={ckpt_dir} | diary={diary_path}")

        start_step = 0
        tokens_seen = 0
        elapsed_prev = 0.0
        best_val_bpb = float("inf")
        best_val_step = 0
        last_val_bpb: Optional[float] = None
        triggered_milestones: list[int] = []
        triggered_eval_quarters: list[int] = []

        if args.resume:
            ckpt_path = ckpt_dir / "last.pt"
            if ckpt_path.exists():
                meta = load_checkpoint(ckpt_path, model, optimizer)
                start_step = int(meta["step"])
                tokens_seen = int(meta["tokens_seen"])
                elapsed_prev = float(meta.get("elapsed_sec", 0.0))
                best_val_bpb = float(meta.get("best_val_bpb", float("inf")))
                best_val_step = int(meta.get("best_val_step", 0))
                last_val_bpb = meta.get("last_val_bpb", None)
                triggered_milestones = list(meta.get("triggered_milestones", []))
                triggered_eval_quarters = list(meta.get("triggered_eval_quarters", []))
                print(f"[RESUME] 从 {ckpt_path} 恢复: step={start_step:,}/{total_steps:,} | tokens={tokens_seen:,} | best_val_bpb={best_val_bpb:.4f}@{best_val_step}")
            else:
                print(f"[WARN] 未找到续训断点 {ckpt_path}，从 step=0 全新启动。")

        t_start = time.time()
        last_ckpt_time = time.time()
        last_log_time = time.time()
        ckpt_interval_sec = max(60.0, args.ckpt_interval_min * 60.0)
        last_loss = 0.0
        eval_quarter_step = max(1.0, steps_per_epoch * 0.25)

        if start_step >= total_steps:
            print(f"[DONE] 已达目标总步数 {start_step:,}/{total_steps:,}，无需继续训练。")
            return

        step = start_step
        try:
            for step in range(start_step, total_steps):
                lr = cosine_lr(step, total_steps, args.max_lr, args.min_lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(args.grad_accum_steps):
                    try:
                        x, y = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        x, y = next(data_iter)
                    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                    loss = model(x, y) / args.grad_accum_steps
                    loss.backward()
                    step_loss += float(loss.detach().item())

                if not math.isfinite(step_loss):
                    raise RuntimeError(f"[FATAL] step={step+1} 出现非有限 loss={step_loss}，立即熔断停机！")

                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"[FATAL] step={step+1} 出现非有限 grad_norm={grad_norm}，立即熔断停机！")

                optimizer.step()
                last_loss = step_loss
                tokens_seen += tokens_per_step
                cur_step = step + 1

                # 定时日志输出（每 log_every 步或首尾步）
                now = time.time()
                if cur_step == 1 or cur_step == total_steps or cur_step % args.log_every == 0 or (now - last_log_time >= 30.0):
                    elapsed = elapsed_prev + (now - t_start)
                    tok_s = (cur_step - start_step) * tokens_per_step / max(1e-6, now - t_start)
                    eta_sec = (total_steps - cur_step) * tokens_per_step / max(1.0, tok_s)
                    vram_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if torch.cuda.is_available() else 0.0
                    ep_now = tokens_seen / max(1, total_train_tokens)
                    print(
                        f"[STEP {cur_step:5d}/{total_steps}] ep={ep_now:.2f} | loss={last_loss:.4f} | gnorm={grad_norm:.2f} | "
                        f"lr={lr:.2e} | {tok_s:,.0f} tok/s | vram={vram_gb:.2f}G | elapsed={format_duration(elapsed)} | eta={format_duration(eta_sec)}"
                    )
                    last_log_time = now

                # 每 0.25 epoch 评估一次 val_bpb 并刷新 best_val.pt
                cur_quarter = int(cur_step // eval_quarter_step)
                force_final_eval = (cur_step == total_steps and (-1 not in triggered_eval_quarters))
                if has_val and ((cur_quarter >= 1 and cur_quarter not in triggered_eval_quarters) or force_final_eval):
                    val_loss, val_bpb = evaluate_val_bpb(
                        model, val_bin, cfg.sequence_len, device,
                        batch_size=args.device_batch_size,
                        bytes_per_token=bytes_per_token,
                        max_batches=args.val_max_batches,
                    )
                    last_val_bpb = val_bpb
                    if cur_quarter >= 1 and cur_quarter not in triggered_eval_quarters:
                        triggered_eval_quarters.append(cur_quarter)
                    if force_final_eval:
                        triggered_eval_quarters.append(-1)
                    tag = ""
                    if val_bpb < best_val_bpb:
                        best_val_bpb = val_bpb
                        best_val_step = cur_step
                        bp = save_weights_only(
                            ckpt_dir / "best_val.pt", model,
                            step=cur_step, tokens_seen=tokens_seen, val_bpb=val_bpb, val_loss=val_loss,
                        )
                        tag = f"  ★ NEW BEST -> {bp.name}"
                    print(f"[VAL] step={cur_step:5d} (ep={tokens_seen/max(1,total_train_tokens):.2f}) | val_loss={val_loss:.4f} | val_bpb={val_bpb:.4f} | best={best_val_bpb:.4f}@{best_val_step}{tag}")

                # 0%/25%/50%/75%/100% 里程碑探针 + 快照
                pct = int(cur_step * 100 / total_steps)
                for mp in MILESTONE_PERCENTS:
                    if mp not in triggered_milestones and ((mp == 0 and step == 0) or pct >= mp):
                        print(f"[MILESTONE] 触发 {mp}% 探针与快照...")
                        run_milestone_probes(
                            model, probes_path, diary_path,
                            milestone_pct=mp, step=cur_step, tokens_seen=tokens_seen,
                            loss_val=last_loss, val_bpb=last_val_bpb,
                            tokenizer=tokenizer,
                            max_new_tokens_override=args.probe_max_new_tokens,
                            max_probes=args.probe_max_count,
                        )
                        if not args.skip_milestone_ckpt:
                            snap = save_weights_only(
                                ckpt_dir / f"milestone_{mp:03d}.pt", model,
                                step=cur_step, tokens_seen=tokens_seen,
                                val_bpb=(last_val_bpb if last_val_bpb is not None else float("nan")),
                                val_loss=last_loss,
                            )
                            print(f"[SNAPSHOT] {snap}")
                        triggered_milestones.append(mp)

                # 每 25 分钟自动原子轮转断点
                now = time.time()
                if now - last_ckpt_time >= ckpt_interval_sec:
                    elapsed = elapsed_prev + (now - t_start)
                    p = save_rotating_checkpoint(
                        ckpt_dir, model, optimizer,
                        step=cur_step, tokens_seen=tokens_seen, elapsed_sec=elapsed,
                        loss_val=last_loss, best_val_bpb=best_val_bpb, best_val_step=best_val_step,
                        last_val_bpb=last_val_bpb, triggered_milestones=triggered_milestones,
                        triggered_eval_quarters=triggered_eval_quarters,
                    )
                    print(f"[CKPT] 定时断点已保存 step={cur_step:,} -> {p}")
                    last_ckpt_time = now

        except KeyboardInterrupt:
            elapsed = elapsed_prev + (time.time() - t_start)
            p = save_rotating_checkpoint(
                ckpt_dir, model, optimizer,
                step=step + 1, tokens_seen=tokens_seen, elapsed_sec=elapsed,
                loss_val=last_loss, best_val_bpb=best_val_bpb, best_val_step=best_val_step,
                last_val_bpb=last_val_bpb, triggered_milestones=triggered_milestones,
                triggered_eval_quarters=triggered_eval_quarters,
            )
            print(f"\n[INTERRUPTED] 收到 Ctrl+C，已紧急保存可恢复断点 step={step+1:,} -> {p}")
            print("[TIP] 下次双击 2_离线断点续训_01B.bat 即可无缝继续。")
            return

        elapsed = elapsed_prev + (time.time() - t_start)
        p = save_rotating_checkpoint(
            ckpt_dir, model, optimizer,
            step=total_steps, tokens_seen=tokens_seen, elapsed_sec=elapsed,
            loss_val=last_loss, best_val_bpb=best_val_bpb, best_val_step=best_val_step,
            last_val_bpb=last_val_bpb, triggered_milestones=triggered_milestones,
            triggered_eval_quarters=triggered_eval_quarters,
        )
        print("==================================================")
        print(f"[DONE] 训练圆满完成！总耗时: {format_duration(elapsed)}")
        print(f"[DONE] 最终断点: {p}")
        print(f"[DONE] 最终 val_bpb: {last_val_bpb if last_val_bpb is not None else 'N/A'} | 最优 best_val.pt: {best_val_bpb:.4f} @ step {best_val_step:,}")
        print(f"[DONE] 进化日记: {diary_path}")
        print("==================================================")
    finally:
        if tee is not None:
            sys.stdout = tee._orig
            tee.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="world-lit-nanochat offline pretraining engine")
    parser.add_argument("--tier", choices=["sweetspot_75m", "mid_01b", "full_150m"], default="mid_01b")
    parser.add_argument("--use-value-embeds", action="store_true", default=False, help="可选开启 value_embeds（默认关闭）")
    parser.add_argument("--tokens-bin", type=Path, default=WORK_DIR / "train_tokens.bin")
    parser.add_argument("--val-tokens-bin", type=Path, default=WORK_DIR / "val_tokens.bin")
    parser.add_argument("--tokenizer-json", type=Path, default=WORK_DIR / "tokenizer_16k" / "tokenizer.json")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--diary-path", type=Path, default=None)
    parser.add_argument("--log-file", type=Path, default=None)
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--device-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--total-steps", type=int, default=None, help="可选手动覆盖总步数（冒烟测试用）")
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--max-lr", type=float, default=5e-4)
    parser.add_argument("--min-lr", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--ckpt-interval-min", type=float, default=25.0, help="自动存断点间隔（分钟，默认 25 分钟）")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--val-max-batches", type=int, default=None, help="冒烟测试可选限制 val batch 数")
    parser.add_argument("--probe-max-new-tokens", type=int, default=None, help="冒烟测试可选限制生成长度")
    parser.add_argument("--probe-max-count", type=int, default=None, help="冒烟测试可选限制探针条数")
    parser.add_argument("--skip-milestone-ckpt", action="store_true", default=False)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--confirm-formal-train", action="store_true", help="显式确认启动训练")
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()

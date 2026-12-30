#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RTX 5060 (8GB) 20 步合成假数据摸底基准
- 严格 ≤20 步前向+反向，使用随机假 token，总时长 ≤2 分钟
- 自动探测安全 device_batch_size，确保峰值显存严格 < 6.0 GiB
- 记录精确真实参数量（含开启/关闭 value_embeds 对照）、峰值显存、tokens/s 及 2~3 遍语料训练总时长估算
"""
from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK_DIR = ROOT / ".work"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("TMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TEMP", str(WORK_DIR / "tmp"))
os.environ.setdefault("TORCH_HOME", str(WORK_DIR / "torch_cache"))
(WORK_DIR / "tmp").mkdir(parents=True, exist_ok=True)
(WORK_DIR / "torch_cache").mkdir(parents=True, exist_ok=True)

import torch

from train.configs import TIERS, get_tier
from train.model import WorldLitGPT

VRAM_CAP_GIB = 6.0
BATCH_CANDIDATES = [8, 6, 4, 3, 2, 1]
WARMUP_STEPS = 2
MEASURE_STEPS = 18  # 2 + 18 = 20 步总计

# 对应里程碑语料量（汉字数，估算 1 汉字 ≈ 0.85~1.0 token；取保守 1.0 token/汉字 估算上限时长）
TIER_CORPUS_CHARS = {
    "sweetspot_75m": 120_000_000,
    "mid_01b": 200_000_000,
    "full_150m": 400_000_000,
}


def try_batch(tier_name: str, batch_size: int, steps: int = 2) -> tuple[bool, float]:
    """探测给定 batch_size 是否满足峰值显存 < 6.0 GiB"""
    cfg = get_tier(tier_name, use_value_embeds=False)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = None
    opt = None
    try:
        model = WorldLitGPT(cfg).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), fused=True)
        for _ in range(steps):
            x = torch.randint(0, cfg.vocab_size, (batch_size, cfg.sequence_len), device="cuda")
            y = torch.randint(0, cfg.vocab_size, (batch_size, cfg.sequence_len), device="cuda")
            opt.zero_grad(set_to_none=True)
            loss = model(x, y)
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
        ok = peak_gib < VRAM_CAP_GIB
        return ok, peak_gib
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            return False, 99.0
        raise
    finally:
        del opt, model
        gc.collect()
        torch.cuda.empty_cache()


def benchmark_tier(tier_name: str) -> dict:
    cfg = get_tier(tier_name, use_value_embeds=False)
    cfg_ve = get_tier(tier_name, use_value_embeds=True)

    # 先算关闭 vs 开启 value_embeds 的参数对比（CPU meta/直接计数）
    m_off = WorldLitGPT(cfg)
    ledger_off = m_off.param_ledger()
    del m_off
    m_on = WorldLitGPT(cfg_ve)
    ledger_on = m_on.param_ledger()
    del m_on

    safe_bs = 1
    probe_peak = 0.0
    for bs in BATCH_CANDIDATES:
        ok, peak = try_batch(tier_name, bs, steps=2)
        if ok:
            safe_bs = bs
            probe_peak = peak
            break

    # 正式跑 20 步（2 warmup + 18 计时）
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = WorldLitGPT(cfg).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95), fused=True)

    t_meas_start = None
    for s in range(WARMUP_STEPS + MEASURE_STEPS):
        x = torch.randint(0, cfg.vocab_size, (safe_bs, cfg.sequence_len), device="cuda")
        y = torch.randint(0, cfg.vocab_size, (safe_bs, cfg.sequence_len), device="cuda")
        if s == WARMUP_STEPS:
            torch.cuda.synchronize()
            t_meas_start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = model(x, y)
        loss.backward()
        opt.step()

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t_meas_start
    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_resv = torch.cuda.max_memory_reserved() / (1024 ** 3)
    tok_per_step = safe_bs * cfg.sequence_len
    tok_per_sec = (MEASURE_STEPS * tok_per_step) / elapsed

    corpus_chars = TIER_CORPUS_CHARS[tier_name]
    est_2ep_h = (corpus_chars * 2.0) / tok_per_sec / 3600.0
    est_3ep_h = (corpus_chars * 3.0) / tok_per_sec / 3600.0

    del opt, model
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "tier": tier_name,
        "arch": f"L{cfg.n_layer}-H{cfg.n_head}-D{cfg.n_embd}",
        "sequence_len": cfg.sequence_len,
        "vocab_size": cfg.vocab_size,
        "use_value_embeds": False,
        "ledger": ledger_off,
        "ve_enabled_total": ledger_on["total"],
        "ve_saved_params": ledger_on["total"] - ledger_off["total"],
        "safe_device_batch_size": safe_bs,
        "probe_peak_gib": round(probe_peak, 3),
        "peak_allocated_gib": round(peak_alloc, 3),
        "peak_reserved_gib": round(peak_resv, 3),
        "tokens_per_sec": round(tok_per_sec, 1),
        "corpus_chars_ref": corpus_chars,
        "est_hours_2ep": round(est_2ep_h, 2),
        "est_hours_3ep": round(est_3ep_h, 2),
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA 不可用")
    torch.set_float32_matmul_precision("high")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"[GPU] {gpu_name} ({total_vram:.2f} GiB) | 安全峰值上限={VRAM_CAP_GIB:.1f} GiB")

    t0 = time.perf_counter()
    results = []
    for name in ("sweetspot_75m", "mid_01b", "full_150m"):
        print(f"--- Benchmarking {name} ---")
        r = benchmark_tier(name)
        results.append(r)
        print(
            f"[{name}] {r['arch']} | total={r['ledger']['total']/1e6:.2f}M (省 VE {r['ve_saved_params']/1e6:.2f}M) "
            f"| bs={r['safe_device_batch_size']} | peak={r['peak_allocated_gib']:.2f} GiB (resv {r['peak_reserved_gib']:.2f}) "
            f"| {r['tokens_per_sec']:,.0f} tok/s | 2ep≈{r['est_hours_2ep']:.2f}h 3ep≈{r['est_hours_3ep']:.2f}h"
        )

    total_sec = time.perf_counter() - t0
    out_json = WORK_DIR / "benchmark_tiers.json"
    out_json.write_text(json.dumps({
        "gpu": gpu_name,
        "total_vram_gib": round(total_vram, 2),
        "vram_cap_gib": VRAM_CAP_GIB,
        "benchmark_total_sec": round(total_sec, 1),
        "results": results,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Saved {out_json} (total elapsed {total_sec:.1f}s)")


if __name__ == "__main__":
    main()

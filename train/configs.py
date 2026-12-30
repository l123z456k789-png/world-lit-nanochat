# -*- coding: utf-8 -*-
"""
world-lit-nanochat 可扩档模型配置预设
- 全部锁定: max_seq_len=1024, bfloat16, vocab_size=16384, dataloader_num_workers=0
- 核心架构优化: use_value_embeds 默认 False（关闭查表层，省下显存和参数预算给真实 Transformer 主干）
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Dict


@dataclass(frozen=True)
class ModelTierConfig:
    name: str
    description: str
    sequence_len: int = 1024
    vocab_size: int = 16384
    n_layer: int = 10
    n_head: int = 10
    n_kv_head: int = 10
    n_embd: int = 640
    use_value_embeds: bool = False  # 默认关闭
    dropout: float = 0.0
    dtype: str = "bfloat16"
    dataloader_num_workers: int = 0  # Windows 防内存暴涨硬锁

    def to_dict(self) -> dict:
        return asdict(self)


TIERS: Dict[str, ModelTierConfig] = {
    "sweetspot_75m": ModelTierConfig(
        name="sweetspot_75m",
        description="Tier 1 黄金甜点首发（1.2 亿字语料 · ~70M 真实参数）",
        n_layer=10,
        n_head=10,
        n_kv_head=10,
        n_embd=640,
        use_value_embeds=False,
    ),
    "mid_01b": ModelTierConfig(
        name="mid_01b",
        description="Tier 2 0.1B 进阶档（2.0 亿字语料 · ~110M 真实参数）",
        n_layer=12,
        n_head=12,
        n_kv_head=12,
        n_embd=768,
        use_value_embeds=False,
    ),
    "full_150m": ModelTierConfig(
        name="full_150m",
        description="Tier 3 终极完全体（4.0 亿字+语料 · ~138M 真实参数）",
        n_layer=16,
        n_head=12,
        n_kv_head=12,
        n_embd=768,
        use_value_embeds=False,
    ),
}


def get_tier(name: str, use_value_embeds: bool | None = None) -> ModelTierConfig:
    if name not in TIERS:
        raise ValueError(f"Unknown tier '{name}'. Available: {list(TIERS.keys())}")
    cfg = TIERS[name]
    if use_value_embeds is not None and use_value_embeds != cfg.use_value_embeds:
        d = cfg.to_dict()
        d["use_value_embeds"] = bool(use_value_embeds)
        cfg = ModelTierConfig(**d)
    return cfg

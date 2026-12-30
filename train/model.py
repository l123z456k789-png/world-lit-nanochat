# -*- coding: utf-8 -*-
"""
world-lit-nanochat 独立 nanochat 风格 GPT 主干（原生 Windows CUDA + SDPA）
关键优化：
- `use_value_embeds` 可配置且默认 False（把显存与参数预算全留给真实 Transformer 层）
- 保留 RoPE、RMSNorm、QK-Norm、ReLU² MLP、resid_lambdas / x0_lambdas、smear / backout、logit softcap=15
- 使用 PyTorch 原生 F.scaled_dot_product_attention(..., is_causal=True)，无需 Triton / FA3
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from train.configs import ModelTierConfig


def rms_norm(x: torch.Tensor) -> torch.Tensor:
    return F.rms_norm(x, (x.size(-1),))


def has_ve(layer_idx: int, n_layer: int, use_value_embeds: bool) -> bool:
    if not use_value_embeds:
        return False
    return layer_idx % 2 == (n_layer - 1) % 2


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, T, H, D)
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    y1 = x1 * cos + x2 * sin
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], dim=3)


class Linear(nn.Linear):
    """Master weights in fp32, forward matmul in activation dtype (bfloat16)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight.to(dtype=x.dtype))


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelTierConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = cfg.n_head
        self.n_kv_head = cfg.n_kv_head
        self.n_embd = cfg.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0, f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
        assert self.n_head % self.n_kv_head == 0

        self.c_q = Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = Linear(self.n_embd, self.n_embd, bias=False)

        self.ve_gate_channels = 12
        self.ve_gate = (
            Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, cfg.n_layer, cfg.use_value_embeds)
            else None
        )

    def forward(
        self,
        x: torch.Tensor,
        ve: Optional[torch.Tensor],
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        B, T, _ = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)

        if ve is not None and self.ve_gate is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 3.0 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve

        cos, sin = cos_sin
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = rms_norm(q) * 1.2
        k = rms_norm(k) * 1.2

        # (B, H, T, D) for PyTorch SDPA
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if self.n_kv_head != self.n_head:
            rep = self.n_head // self.n_kv_head
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, self.n_embd)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, cfg: ModelTierConfig):
        super().__init__()
        self.c_fc = Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.c_proj = Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.c_fc(x)
        x = F.relu(x).square()
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, cfg: ModelTierConfig, layer_idx: int):
        super().__init__()
        self.attn = CausalSelfAttention(cfg, layer_idx)
        self.mlp = MLP(cfg)

    def forward(
        self,
        x: torch.Tensor,
        ve: Optional[torch.Tensor],
        cos_sin: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        x = x + self.attn(rms_norm(x), ve, cos_sin)
        x = x + self.mlp(rms_norm(x))
        return x


class WorldLitGPT(nn.Module):
    def __init__(self, cfg: ModelTierConfig, pad_vocab_size_to: int = 64):
        super().__init__()
        self.config = cfg
        self.padded_vocab_size = ((cfg.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to

        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(self.padded_vocab_size, cfg.n_embd),
            "h": nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layer)]),
        })
        self.lm_head = Linear(cfg.n_embd, self.padded_vocab_size, bias=False)

        # Learnables from modded-nanogpt / nanochat
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(cfg.n_layer))
        self.smear_gate = Linear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))

        # 可开关的 value_embeds（默认关闭）
        head_dim = cfg.n_embd // cfg.n_head
        kv_dim = cfg.n_kv_head * head_dim
        if cfg.use_value_embeds:
            self.value_embeds = nn.ModuleDict({
                str(i): nn.Embedding(self.padded_vocab_size, kv_dim)
                for i in range(cfg.n_layer)
                if has_ve(i, cfg.n_layer, True)
            })
        else:
            self.value_embeds = nn.ModuleDict()

        # RoPE cache
        self.rotary_seq_len = cfg.sequence_len * 2
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

        self.init_weights()

    def _precompute_rotary(self, seq_len: int, head_dim: int, base: int = 100000):
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        t = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos()[None, :, None, :].to(torch.bfloat16)
        sin = freqs.sin()[None, :, None, :].to(torch.bfloat16)
        return cos, sin

    @torch.no_grad()
    def init_weights(self) -> None:
        nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=0.8)
        nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = math.sqrt(3.0) * (self.config.n_embd ** -0.5)
        for block in self.transformer.h:
            nn.init.uniform_(block.attn.c_q.weight, -s, s)
            nn.init.uniform_(block.attn.c_k.weight, -s, s)
            nn.init.uniform_(block.attn.c_v.weight, -s, s)
            nn.init.zeros_(block.attn.c_proj.weight)
            nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            nn.init.zeros_(block.mlp.c_proj.weight)
            if block.attn.ve_gate is not None:
                nn.init.zeros_(block.attn.ve_gate.weight)
        for ve in self.value_embeds.values():
            nn.init.uniform_(ve.weight, -s, s)
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.0)
        nn.init.zeros_(self.smear_gate.weight)
        self.smear_lambda.fill_(0.0)
        self.backout_lambda.fill_(0.2)

    def param_ledger(self) -> Dict[str, int]:
        wte = sum(p.numel() for p in self.transformer.wte.parameters())
        lm_head = sum(p.numel() for p in self.lm_head.parameters())
        ve = sum(p.numel() for p in self.value_embeds.parameters())
        blocks = sum(p.numel() for p in self.transformer.h.parameters())
        scalars = (
            self.resid_lambdas.numel()
            + self.x0_lambdas.numel()
            + self.smear_gate.weight.numel()
            + self.smear_lambda.numel()
            + self.backout_lambda.numel()
        )
        total = wte + lm_head + ve + blocks + scalars
        return {
            "wte": wte,
            "lm_head": lm_head,
            "value_embeds": ve,
            "transformer_blocks": blocks,
            "scalars": scalars,
            "non_embedding_trunk": blocks + scalars,
            "total": total,
        }

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        loss_reduction: str = "mean",
    ):
        B, T = idx.size()
        cos_sin = (self.cos[:, :T].to(idx.device), self.sin[:, :T].to(idx.device))

        compute_dtype = torch.bfloat16 if self.config.dtype == "bfloat16" else torch.float16
        x = self.transformer.wte(idx).to(compute_dtype)
        x = rms_norm(x)

        if T > 1:
            gate = self.smear_lambda.to(x.dtype) * torch.sigmoid(self.smear_gate(x[:, 1:, :24]))
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)

        x0 = x
        backout_layer = self.config.n_layer // 2
        x_backout = None
        for i, block in enumerate(self.transformer.h):
            x = self.resid_lambdas[i].to(x.dtype) * x + self.x0_lambdas[i].to(x.dtype) * x0
            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None
            x = block(x, ve, cos_sin)
            if i == backout_layer:
                x_backout = x

        if x_backout is not None:
            x = x - self.backout_lambda.to(x.dtype) * x_backout
        x = rms_norm(x)

        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        logits = 15.0 * torch.tanh(logits / 15.0)

        if targets is not None:
            return F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1,
                reduction=loss_reduction,
            )
        return logits

    @torch.no_grad()
    def generate(
        self,
        tokens: list[int],
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int | None = 40,
    ) -> list[int]:
        self.eval()
        device = next(self.parameters()).device
        idx = torch.tensor([tokens], dtype=torch.long, device=device)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.sequence_len:]
            logits = self(idx_cond)[:, -1, :]
            if temperature <= 0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                probs = F.softmax(logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_tok], dim=1)
        return idx[0].tolist()

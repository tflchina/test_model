import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int
    max_seq_len: int
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_hidden_dim: int
    rope_theta: float
    rms_norm_eps: float
    dropout: float
    moe_enabled: bool
    moe_num_experts: int
    moe_top_k: int
    moe_hidden_dim: int

    @staticmethod
    def from_json(path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        return ModelConfig(**raw)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rope(q: torch.Tensor, k: torch.Tensor, theta: float, position_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q,k: [B, H, T, D]
    head_dim = q.size(-1)
    if head_dim % 2 != 0:
        raise ValueError("head_dim must be even to use RoPE")

    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=q.device, dtype=q.dtype) / head_dim))
    angles = torch.einsum("bt,d->btd", position_ids.to(q.dtype), freqs)
    cos = torch.repeat_interleave(torch.cos(angles), 2, dim=-1).unsqueeze(1)
    sin = torch.repeat_interleave(torch.sin(angles), 2, dim=-1).unsqueeze(1)

    q_out = (q * cos) + (rotate_half(q) * sin)
    k_out = (k * cos) + (rotate_half(k) * sin)
    return q_out, k_out


class MultiHeadAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.kv_group_size = cfg.n_heads // cfg.n_kv_heads
        self.scale = self.head_dim ** -0.5
        self.dropout = cfg.dropout
        self.rope_theta = cfg.rope_theta

        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, causal_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, self.rope_theta, position_ids)

        if self.kv_group_size > 1:
            k = k.repeat_interleave(self.kv_group_size, dim=1)
            v = v.repeat_interleave(self.kv_group_size, dim=1)

        attn_scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        if causal_mask is not None:
            attn_scores = attn_scores.masked_fill(causal_mask == 0, float("-inf"))

        attn_probs = F.softmax(attn_scores, dim=-1)
        attn_probs = F.dropout(attn_probs, p=self.dropout, training=self.training)

        out = torch.matmul(attn_probs, v)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        out = self.o_proj(out)
        return out


class MLP(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.gate_proj(x)) * self.up_proj(x)
        x = self.down_proj(x)
        return F.dropout(x, p=self.dropout, training=self.training)


class SparseMoE(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_experts = cfg.moe_num_experts
        self.top_k = cfg.moe_top_k
        if self.top_k < 1 or self.top_k > self.num_experts:
            raise ValueError("moe_top_k must be in [1, moe_num_experts]")

        self.router = nn.Linear(cfg.dim, self.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [MLP(cfg.dim, cfg.moe_hidden_dim, cfg.dropout) for _ in range(self.num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        bsz, seq_len, dim = x.shape
        flat_x = x.reshape(-1, dim)

        logits = self.router(flat_x)
        topk_vals, topk_idx = torch.topk(logits, k=self.top_k, dim=-1)
        topk_weights = F.softmax(topk_vals, dim=-1)

        out = torch.zeros_like(flat_x)
        for expert_id, expert in enumerate(self.experts):
            for k_slot in range(self.top_k):
                token_mask = topk_idx[:, k_slot] == expert_id
                if token_mask.any():
                    chosen = flat_x[token_mask]
                    expert_out = expert(chosen)
                    out[token_mask] += expert_out * topk_weights[token_mask, k_slot].unsqueeze(-1)

        return out.view(bsz, seq_len, dim)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.self_attn = MultiHeadAttention(cfg)
        self.post_attn_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)

        if cfg.moe_enabled:
            self.ffn = SparseMoE(cfg)
        else:
            self.ffn = MLP(cfg.dim, cfg.ffn_hidden_dim, cfg.dropout)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor, causal_mask: Optional[torch.Tensor]) -> torch.Tensor:
        x = x + self.self_attn(self.input_norm(x), position_ids, causal_mask)
        x = x + self.ffn(self.post_attn_norm(x))
        return x


class DeepSeekV3LikeModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([DecoderLayer(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.dim, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        # common weight tying pattern
        self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        if seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len={self.cfg.max_seq_len}")

        x = self.embed_tokens(input_ids)
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        causal_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).unsqueeze(0).unsqueeze(0)

        for layer in self.layers:
            x = layer(x, position_ids, causal_mask)

        x = self.final_norm(x)
        logits = self.lm_head(x)
        return logits


def benchmark(model: nn.Module, device: torch.device, batch_size: int, seq_len: int, warmup: int, steps: int) -> Dict[str, float]:
    model.eval()
    cfg = model.cfg

    with torch.no_grad():
        for _ in range(warmup):
            input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
            _ = model(input_ids)

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        start = time.perf_counter()
        for _ in range(steps):
            input_ids = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
            _ = model(input_ids)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

    tokens = batch_size * seq_len * steps
    return {
        "total_time_sec": elapsed,
        "avg_step_time_ms": (elapsed / steps) * 1000.0,
        "tokens_per_sec": tokens / elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="DeepSeek V3-like model runner for performance analysis")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config JSON")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()

    cfg = ModelConfig.from_json(args.config)
    device = torch.device(args.device)
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    model = DeepSeekV3LikeModel(cfg).to(device=device, dtype=dtype_map[args.dtype])

    stats = benchmark(
        model=model,
        device=device,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        warmup=args.warmup,
        steps=args.steps,
    )

    print("=== DeepSeek V3-like Performance Report ===")
    print(f"config: {Path(args.config).resolve()}")
    print(f"device: {device}")
    print(f"dtype: {args.dtype}")
    print(f"batch_size: {args.batch_size}, seq_len: {args.seq_len}")
    for k, v in stats.items():
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()

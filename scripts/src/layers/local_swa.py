"""
LocalSlidingWindowAttention: Sliding Window Attention (Every 4th Layer)
Handles exact local token copying and syntax, complementing the global O(1) HRR + Mamba streams.
Uses PyTorch Scaled Dot-Product Attention (SDPA) with causal sliding window masking and RoPE.
"""

import math
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.bitlinear import BitLinear


def apply_rotary_emb(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Applies Rotary Position Embedding (RoPE) to x: [B, num_heads, S, head_dim]."""
    d = x.shape[-1]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    rotated = torch.cat((-x2, x1), dim=-1)
    return (x * cos) + (rotated * sin)


class RotaryEmbedding(nn.Module):
    """Computes rotary sin/cos frequencies for sliding window attention."""
    def __init__(self, dim: int, max_seq_len: int = 8192, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, dtype=self.inv_freq.dtype, device=self.inv_freq.device)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def get_cos_sin(self, seq_len: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.size(0):
            self._build_cache(max(seq_len, self.cos_cached.size(0) * 2))
        return self.cos_cached[:seq_len].to(device), self.sin_cached[:seq_len].to(device)


class LocalSlidingWindowAttention(nn.Module):
    """
    Sliding-Window Attention with causal local window mask and monotonic RoPE position tracking.
    """
    def __init__(
        self,
        d_model: int = 512,
        num_heads: int = 8,
        window_size: int = 256,
        use_bitlinear: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.window_size = window_size
        self.scale = 1.0 / math.sqrt(self.head_dim)

        linear_cls = BitLinear if use_bitlinear else nn.Linear
        self.q_proj = linear_cls(d_model, d_model, bias=False)
        self.k_proj = linear_cls(d_model, d_model, bias=False)
        self.v_proj = linear_cls(d_model, d_model, bias=False)
        self.out_proj = linear_cls(d_model, d_model, bias=False)

        self.rotary = RotaryEmbedding(self.head_dim)
        self.out_norm = nn.RMSNorm(d_model)
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def _create_sliding_window_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        """
        Creates causal sliding-window boolean attention mask of shape [1, 1, S, S]:
        True = attend, False = masked out (SDPA boolean convention).
        Query at i can attend to key at j if: 0 <= i - j < window_size.
        """
        i = torch.arange(seq_len, device=device).unsqueeze(1)
        j = torch.arange(seq_len, device=device).unsqueeze(0)
        diff = i - j
        valid = (diff >= 0) & (diff < self.window_size)
        return valid.view(1, 1, seq_len, seq_len)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, int]]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor, int]]]:
        b, s, d = x.shape
        h = self.num_heads
        hd = self.head_dim

        q = self.q_proj(x).view(b, s, h, hd).transpose(1, 2)
        k = self.k_proj(x).view(b, s, h, hd).transpose(1, 2)
        v = self.v_proj(x).view(b, s, h, hd).transpose(1, 2)

        # Unpack KV cache and true absolute RoPE position offset
        if kv_cache is not None:
            if isinstance(kv_cache, tuple) and len(kv_cache) == 3:
                prev_k, prev_v, abs_pos = kv_cache
            else:
                prev_k, prev_v = kv_cache
                abs_pos = prev_k.size(2)
        else:
            prev_k, prev_v, abs_pos = None, None, 0

        cos, sin = self.rotary.get_cos_sin(abs_pos + s, x.device)
        cos = cos[abs_pos : abs_pos + s].view(1, 1, s, hd).to(x.dtype)
        sin = sin[abs_pos : abs_pos + s].view(1, 1, s, hd).to(x.dtype)

        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        if prev_k is not None and prev_v is not None:
            k = torch.cat([prev_k, k], dim=2)
            v = torch.cat([prev_v, v], dim=2)

        # Trim KV cache to window_size when single-step decoding, or after building chunk mask
        if s == 1:
            if k.size(2) > self.window_size:
                k = k[:, :, -self.window_size :]
                v = v[:, :, -self.window_size :]
            out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
        elif prev_k is None:
            attn_mask = self._create_sliding_window_mask(s, x.device)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
            if k.size(2) > self.window_size:
                k = k[:, :, -self.window_size :]
                v = v[:, :, -self.window_size :]
        else:
            total_k = k.size(2)
            past_k_len = total_k - s
            q_idx = torch.arange(past_k_len, total_k, device=x.device).unsqueeze(1)
            k_idx = torch.arange(total_k, device=x.device).unsqueeze(0)
            diff = q_idx - k_idx
            attn_mask = ((diff >= 0) & (diff < self.window_size)).view(1, 1, s, total_k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=self.scale)
            if k.size(2) > self.window_size:
                k = k[:, :, -self.window_size :]
                v = v[:, :, -self.window_size :]

        out = out.transpose(1, 2).contiguous().view(b, s, d)
        out = self.out_proj(self.out_norm(out))

        new_abs_pos = abs_pos + s
        new_cache = (k, v, new_abs_pos) if (kv_cache is not None or use_cache) else None
        return out, new_cache

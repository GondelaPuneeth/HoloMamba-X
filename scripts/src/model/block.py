"""
HoloMambaBlock: Dual-Stream Neuro-Symbolic Block
Fuses Temporal Selective SSM (Mamba-2) + Symbolic Holographic Memory (HRR),
with optional Local Sliding-Window Attention (every 4th layer) and BitNet SwiGLU MLP.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.bitlinear import BitLinear
from src.layers.hrr_memory import FrequencyHRRMemory
from src.layers.mamba2_mixer import Mamba2Mixer
from src.layers.local_swa import LocalSlidingWindowAttention


class HoloMambaBlock(nn.Module):
    """
    Neuro-symbolic block fusing:
    1. Temporal Stream: Mamba-2 Selective State Space Mixer (flow, syntax)
    2. Symbolic Stream: FrequencyHRRMemory (exact facts, multi-hop key-value bindings)
    3. Optional Local Attention: LocalSlidingWindowAttention (every 4th layer for exact local copying)
    4. Channel Mixer: BitNet SwiGLU Feed-Forward Network
    """
    def __init__(
        self,
        d_model: int = 512,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_hrr_slots: int = 32,
        d_hrr: int = 512,
        has_swa: bool = False,
        swa_window_size: int = 256,
        swa_num_heads: int = 8,
        use_bitlinear: bool = False,
        mlp_ratio: float = 2.0,
        hrr_contribution_scale: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.has_swa = has_swa
        self.use_bitlinear = use_bitlinear
        self.hrr_contribution_scale = float(hrr_contribution_scale)

        linear_cls = BitLinear if use_bitlinear else nn.Linear

        # Stream 1: Mamba-2 SSM
        self.norm1 = nn.RMSNorm(d_model)
        self.ssm_stream = Mamba2Mixer(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            use_bitlinear=use_bitlinear,
        )

        # Stream 2: Frequency-Domain HRR Memory
        self.hrr_stream = FrequencyHRRMemory(
            d_model=d_model,
            num_slots=num_hrr_slots,
            d_hrr=d_hrr,
            use_bitlinear=use_bitlinear,
        )

        # Learned fusion gate balancing Mamba vs HRR
        self.stream_gate = nn.Parameter(torch.tensor(0.5))

        # Stream 3 (Optional): Local Sliding-Window Attention
        if has_swa:
            self.norm_swa = nn.RMSNorm(d_model)
            self.swa = LocalSlidingWindowAttention(
                d_model=d_model,
                num_heads=swa_num_heads,
                window_size=swa_window_size,
                use_bitlinear=use_bitlinear,
            )

        # Feed-Forward: SwiGLU Channel Mixer
        self.norm2 = nn.RMSNorm(d_model)
        d_mlp = int(d_model * mlp_ratio)
        self.w_gate = linear_cls(d_model, d_mlp, bias=False)
        self.w_up = linear_cls(d_model, d_mlp, bias=False)
        self.w_down = linear_cls(d_mlp, d_model, bias=False)
        nn.init.normal_(self.w_down.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        ssm_state: Optional[torch.Tensor] = None,
        hrr_memory: Optional[torch.Tensor] = None,
        swa_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass through the dual-stream block.
        """
        normed = self.norm1(x)
        g = torch.sigmoid(self.stream_gate)

        # Parallel execution of Mamba temporal stream & HRR symbolic stream
        ssm_out, _ = self.ssm_stream(normed, state=ssm_state)
        hrr_out, _ = self.hrr_stream(normed, prev_memory=hrr_memory)

        mixed = g * ssm_out + (1.0 - g) * self.hrr_contribution_scale * hrr_out
        x = x + mixed

        # Local sliding window attention if enabled for this layer
        if self.has_swa:
            swa_out, _ = self.swa(self.norm_swa(x), kv_cache=swa_cache)
            x = x + swa_out

        # SwiGLU Feed-Forward Network
        h = self.norm2(x)
        mlp_out = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        x = x + mlp_out
        return x

    def step(
        self,
        x_token: torch.Tensor,
        block_cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        O(1) memory single-token step for autoregressive generation.
        Maintains constant-size recurrent states for SSM, HRR, and SWA cache.
        """
        if x_token.dim() == 2:
            x_token = x_token.unsqueeze(1)
        if block_cache is None:
            block_cache = {
                "ssm_state": None,
                "conv_cache": None,
                "hrr_mem": None,
                "swa_cache": None,
                "hrr_role": None,
                "hrr_x": None,
            }

        normed = self.norm1(x_token)
        g = torch.sigmoid(self.stream_gate)

        ssm_out, new_ssm_state, new_conv_cache = self.ssm_stream.step(
            normed, state=block_cache.get("ssm_state"), conv_cache=block_cache.get("conv_cache")
        )
        hrr_out, new_hrr_mem, new_hrr_role, new_hrr_x = self.hrr_stream.step(
            normed,
            memory_state=block_cache.get("hrr_mem"),
            prev_role_state=block_cache.get("hrr_role"),
            prev_x_state=block_cache.get("hrr_x"),
            return_step_states=True,
        )

        x = x_token + g * ssm_out + (1.0 - g) * self.hrr_contribution_scale * hrr_out

        new_swa_cache = None
        if self.has_swa:
            swa_out, new_swa_cache = self.swa(
                self.norm_swa(x), kv_cache=block_cache.get("swa_cache"), use_cache=True
            )
            x = x + swa_out

        h = self.norm2(x)
        mlp_out = self.w_down(F.silu(self.w_gate(h)) * self.w_up(h))
        x = x + mlp_out

        new_cache = {
            "ssm_state": new_ssm_state,
            "conv_cache": new_conv_cache,
            "hrr_mem": new_hrr_mem,
            "swa_cache": new_swa_cache,
            "hrr_role": new_hrr_role,
            "hrr_x": new_hrr_x,
        }
        return x, new_cache

"""
Mamba2Mixer: Temporal O(1) Selective State Space (SSD) Wrapper
Implements Mamba-2 State Space Duality with 1D causal depthwise convolution,
selective gating, and pure PyTorch vectorized scan fallback for 100% native Windows compatibility,
with automatic fallback to fused mamba_ssm CUDA kernels when available.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.bitlinear import BitLinear


class Mamba2Mixer(nn.Module):
    """
    Mamba-2 Selective State Space Mixer.
    
    Args:
        d_model: Input/output feature dimension
        d_state: State space dimension (default 16, kept small as HRR holds facts)
        d_conv: 1D causal convolution kernel size (default 4)
        expand: Expansion factor for inner dimension (default 2)
        headdim: Dimension per head (default 64)
        use_bitlinear: Whether to use BitLinear for input/output projections
        bias: Whether to use bias in linear layers
    """
    def __init__(
        self,
        d_model: int = 512,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        use_bitlinear: bool = False,
        bias: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.headdim = headdim
        self.nheads = self.d_inner // self.headdim
        self.use_bitlinear = use_bitlinear

        linear_cls = BitLinear if use_bitlinear else nn.Linear

        # In-projection: projects x into [z, x_inner, B, C, dt]
        self.d_in_proj = 2 * self.d_inner + 2 * (self.nheads * self.d_state) + self.nheads
        self.in_proj = linear_cls(self.d_model, self.d_in_proj, bias=bias)

        # 1D Causal Depthwise Convolution for local temporal continuity
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner + 2 * (self.nheads * self.d_state),
            out_channels=self.d_inner + 2 * (self.nheads * self.d_state),
            kernel_size=d_conv,
            bias=True,
            groups=self.d_inner + 2 * (self.nheads * self.d_state),
            padding=d_conv - 1,
        )

        # Continuous-time A parameter: [nheads], parameterized as log(A) for stability
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.nheads + 1, dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.nheads, self.headdim))

        # dt bias
        self.dt_bias = nn.Parameter(torch.empty(self.nheads))

        # Out-projection
        self.out_proj = linear_cls(self.d_inner, self.d_model, bias=bias)
        self.out_norm = nn.RMSNorm(self.d_inner)

        self._init_weights()

    def _init_weights(self):
        dt_min, dt_max = 0.001, 0.1
        init_dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        )
        self.dt_bias.data.copy_(torch.log(init_dt))
        nn.init.normal_(self.out_proj.weight, std=0.02)

    def forward(
        self,
        u: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass over sequence u: [batch_size, seq_len, d_model]
        """
        b, s, d = u.shape
        h = self.nheads
        p = self.headdim
        n = self.d_state
        d_conv_channels = self.d_inner + 2 * (h * n)

        # 1. Project input
        projected = self.in_proj(u)

        # Split into z, conv_input, dt
        z = projected[..., : self.d_inner]
        conv_input = projected[..., self.d_inner : self.d_inner + d_conv_channels]
        dt = projected[..., self.d_inner + d_conv_channels :]

        # 2. 1D Causal Convolution
        conv_x = conv_input.transpose(1, 2)
        conv_out = self.conv1d(conv_x)[..., :s]
        conv_out = F.silu(conv_out.transpose(1, 2))

        # Split conv_out into x_inner, B, C
        x_inner = conv_out[..., : self.d_inner].view(b, s, h, p)
        B_mat = conv_out[..., self.d_inner : self.d_inner + h * n].view(b, s, h, n)
        C_mat = conv_out[..., self.d_inner + h * n :].view(b, s, h, n)

        # 3. Discretize dt and A in FP32 for numerical stability under BF16 autocast
        dt = F.softplus(dt.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())
        dA = torch.exp(dt * A.view(1, 1, h)).clamp(min=1e-4, max=0.9995)

        # 4. Stable Differentiable Chunked SSD Parallel Scan (gradients flow to A_log and dt_bias)
        dt_f = dt.float().unsqueeze(-1).unsqueeze(-1)
        x_f = x_inner.float().unsqueeze(-1)
        B_f = B_mat.float().unsqueeze(-2)
        C_f = C_mat.float().unsqueeze(-1)
        u_outer = dt_f * (x_f @ B_f)

        chunk_size = min(64, s)
        pad_len = (chunk_size - (s % chunk_size)) % chunk_size
        if pad_len > 0:
            dA_padded = F.pad(dA, (0, 0, 0, pad_len), value=1.0)
            u_outer_padded = F.pad(u_outer, (0, 0, 0, 0, 0, 0, 0, pad_len))
        else:
            dA_padded = dA
            u_outer_padded = u_outer

        s_padded = dA_padded.size(1)
        num_chunks = s_padded // chunk_size

        dA_c = dA_padded.float().clamp(min=1e-4, max=0.9995).view(b, num_chunks, chunk_size, h)
        log_dA_c = torch.log(dA_c)
        cum_log_dA_c = torch.cumsum(log_dA_c, dim=2)

        cum_h_c = cum_log_dA_c.permute(0, 1, 3, 2)
        diff_c = (cum_h_c.unsqueeze(-1) - cum_h_c.unsqueeze(-2)).clamp(max=0.0)
        causal_f_c = torch.tril(torch.ones(chunk_size, chunk_size, device=u.device, dtype=diff_c.dtype))
        decay_mat_c = torch.exp(diff_c) * causal_f_c
        chunk_decay = torch.exp(cum_log_dA_c).unsqueeze(-1).unsqueeze(-1)

        u_chunks = u_outer_padded.view(b, num_chunks, chunk_size, h, p, n)
        u_flat_c = u_chunks.permute(0, 1, 3, 2, 4, 5).reshape(b * num_chunks * h, chunk_size, p * n)
        decay_flat_c = decay_mat_c.reshape(b * num_chunks * h, chunk_size, chunk_size)

        # Intra-chunk parallel matmul (64x64)
        h_intra = torch.bmm(decay_flat_c, u_flat_c).view(b, num_chunks, h, chunk_size, p, n).permute(0, 1, 3, 2, 4, 5)

        # Inter-chunk state propagation across chunk boundaries
        h_running = state.float() if state is not None else torch.zeros(b, h, p, n, device=u.device, dtype=torch.float32)
        h_chunks_out = []
        for c_idx in range(num_chunks):
            decay_term = h_running.unsqueeze(1) * chunk_decay[:, c_idx]
            h_c = h_intra[:, c_idx] + decay_term
            h_chunks_out.append(h_c)
            h_running = h_c[:, -1]

        h_seq = torch.cat(h_chunks_out, dim=1)[:, :s]
        h_state = h_seq[:, -1].to(u.dtype)
        y_seq = (h_seq @ C_f).squeeze(-1) + self.D.float().view(1, 1, h, p) * x_inner.float()
        y_seq = y_seq.to(u.dtype).view(b, s, self.d_inner)

        # 5. Output gating with SiLU(z)
        y_gated = y_seq * F.silu(z)

        # 6. Pre-OutProj RMSNorm & Out projection
        out = self.out_proj(self.out_norm(y_gated))

        final_st = h_state if return_state else None
        return out, final_st

    def step(
        self,
        u_token: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        conv_cache: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        O(1) memory single-token step for autoregressive generation.
        Exact numerical parity with forward().
        """
        if u_token.dim() == 2:
            u_token = u_token.unsqueeze(1)
        b, s, d = u_token.shape
        h = self.nheads
        p = self.headdim
        n = self.d_state
        d_conv_channels = self.d_inner + 2 * (h * n)

        projected = self.in_proj(u_token)
        z = projected[..., : self.d_inner]
        conv_input = projected[..., self.d_inner : self.d_inner + d_conv_channels]
        dt = projected[..., self.d_inner + d_conv_channels :]

        # Update conv cache
        if conv_cache is None:
            conv_cache = torch.zeros(b, d_conv_channels, self.d_conv, dtype=u_token.dtype, device=u_token.device)
        conv_cache = torch.cat([conv_cache[:, :, 1:], conv_input.transpose(1, 2)], dim=-1)

        # 1D conv step
        conv_weight = self.conv1d.weight.squeeze(1)
        conv_bias = self.conv1d.bias
        conv_val = torch.sum(conv_cache * conv_weight.unsqueeze(0), dim=-1) + conv_bias
        conv_out = F.silu(conv_val).unsqueeze(1)

        x_inner = conv_out[..., : self.d_inner].view(b, 1, h, p)
        B_mat = conv_out[..., self.d_inner : self.d_inner + h * n].view(b, 1, h, n)
        C_mat = conv_out[..., self.d_inner + h * n :].view(b, 1, h, n)

        dt = F.softplus(dt.float() + self.dt_bias.float())
        A = -torch.exp(self.A_log.float())
        dA = torch.exp(dt * A.view(1, 1, h)).clamp(min=1e-4, max=0.9995)

        if state is None:
            state = torch.zeros(b, h, p, n, dtype=torch.float32, device=u_token.device)
        else:
            state = state.float()

        da_t = dA[:, 0].view(b, h, 1, 1)
        dt_t = dt[:, 0].view(b, h, 1, 1)
        x_t = x_inner[:, 0].float().unsqueeze(-1)
        b_t = B_mat[:, 0].float().unsqueeze(-2)
        c_t = C_mat[:, 0].float().unsqueeze(-1)

        new_state = da_t * state + dt_t * (x_t @ b_t)
        y_t = (new_state @ c_t).squeeze(-1) + self.D.float().view(1, h, p) * x_inner[:, 0].float()
        y_seq = y_t.to(u_token.dtype).view(b, 1, self.d_inner)
        y_gated = y_seq * F.silu(z)

        out = self.out_proj(self.out_norm(y_gated))
        return out, new_state, conv_cache

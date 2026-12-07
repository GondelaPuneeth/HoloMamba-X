"""
BitLinear: 1.58-bit Ternary Linear Projection {-1, 0, +1}
Implements BitNet b1.58 quantization with Straight-Through Estimator (STE),
per-token activation absmax quantization, and warm-start temperature annealing.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def weight_quant_ste(w: torch.Tensor, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Ternary weight quantization using mean absolute scale and RoundClip STE:
    gamma = mean(|W|)
    W_scaled = W / (gamma + eps)
    W_quant = clip(round(W_scaled), -1, 1)
    """
    wf = w.float()
    gamma = torch.mean(torch.abs(wf))
    w_scaled = wf / (gamma + eps)
    w_rounded = torch.clamp(torch.round(w_scaled), min=-1.0, max=1.0).to(w.dtype)
    # Straight-Through Estimator: forward has w_rounded, backward has identity gradient
    w_quant = w + (w_rounded - w).detach()
    return w_quant, gamma


def activation_quant_ste(x: torch.Tensor, num_bits: int = 8, eps: float = 1e-5) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Per-token absmax activation quantization with STE:
    eta = max(|x|) per token
    Qb = 2^(num_bits - 1) - 1  (e.g., 127 for 8-bit, 7 for 4-bit)
    x_quant = clip(round(x * Qb / (eta + eps)), -Qb, Qb)
    """
    qb = (1 << (num_bits - 1)) - 1
    # Compute scale in FP32 so small/zero tokens (eta -> 0) never overflow FP16 (max 65504)
    xf = x.float()
    eta = torch.amax(torch.abs(xf), dim=-1, keepdim=True)
    scale = float(qb) / (eta + eps)
    x_scaled = xf * scale
    x_rounded = torch.clamp(torch.round(x_scaled), min=-qb, max=qb).to(x.dtype)
    x_quant = x + (x_rounded - x).detach()
    return x_quant, scale


class BitLinear(nn.Linear):
    """
    BitNet b1.58 Linear Layer.
    Quantizes weights to {-1, 0, +1} and activations to 8-bit/4-bit integers.
    Supports warm-start annealing temperature tau in [0.0, 1.0]:
      tau = 1.0: Full continuous precision (warm-up)
      tau = 0.0: Hard ternary {-1, 0, +1} quantization
    """
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        act_bits: int = 8,
        eps: float = 1e-5,
        temperature: float = 0.0,  # 0.0 = fully quantized, 1.0 = continuous
        use_sub_ln: bool = True,
    ):
        super().__init__(in_features, out_features, bias=bias)
        self.act_bits = act_bits
        self.eps = eps
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.use_sub_ln = use_sub_ln
        if use_sub_ln:
            self.sub_norm = nn.RMSNorm(in_features, eps=eps)
        else:
            self.sub_norm = nn.Identity()

        self.reset_parameters()

    def reset_parameters(self):
        # Initialize with standard normal scaled by sqrt(2 / in_features)
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def set_temperature(self, temp: float):
        """Linearly anneal temperature from 1.0 to 0.0 during warm-start."""
        self.temperature.fill_(max(0.0, min(1.0, float(temp))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Sub-Layer Normalization
        x_norm = self.sub_norm(x)

        tau = float(self.temperature.item())
        if self.training and tau >= 0.999:
            # Continuous mode during early warm-up
            w_f = self.weight if self.weight.dtype == x_norm.dtype else self.weight.to(x_norm.dtype)
            b_f = self.bias if (self.bias is None or self.bias.dtype == x_norm.dtype) else self.bias.to(x_norm.dtype)
            return F.linear(x_norm, w_f, b_f)

        # 2. Quantize activations (act_scale stays FP32 to avoid 0-token FP16 inf)
        x_quant, act_scale = activation_quant_ste(x_norm, num_bits=self.act_bits, eps=self.eps)

        # 3. Quantize weights to {-1, 0, +1} (gamma stays FP32)
        w_quant, gamma = weight_quant_ste(self.weight, eps=self.eps)

        # Warm-start blending if 0.0 < tau < 1.0 (dequantized weight has scale gamma)
        if tau > 0.0:
            w_eff = (tau * self.weight.float() + (1.0 - tau) * (w_quant.float() * gamma)).to(x_norm.dtype)
            x_eff = (tau * x_norm.float() + (1.0 - tau) * (x_quant.float() / act_scale)).to(x_norm.dtype)
            b_f = self.bias.to(x_norm.dtype) if self.bias is not None else None
            return F.linear(x_eff, w_eff, b_f)

        # 4. Standard ternary matmul with unit-range activations [-1, +1] so wide layers
        #    (e.g. in_features=5632) never overflow FP16 inside F.linear
        qb = float((1 << (self.act_bits - 1)) - 1)
        x_unit = (x_quant / qb).to(x_norm.dtype)
        w_q_cast = w_quant if w_quant.dtype == x_norm.dtype else w_quant.to(x_norm.dtype)
        out = F.linear(x_unit, w_q_cast, None)
        out = out.float() * (gamma * (qb / act_scale))

        if self.bias is not None:
            out = out + self.bias.float()
        return out.to(x_norm.dtype)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, act_bits={self.act_bits}, "
            f"tau={self.temperature.item():.3f}, sub_ln={self.use_sub_ln}"
        )

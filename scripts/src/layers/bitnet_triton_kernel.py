"""
src/layers/bitnet_triton_kernel.py
Fused 2-bit Ternary GEMV Kernel (Triton) + 256-Entry L1-LUT Fallback for HoloMamba-X 1.5B.
Reads 4-per-byte uint8 packed ternary weights {-1, 0, +1} directly from VRAM (<1 GB total)
and unpacks inside GPU registers (Triton) or via a 2 KB L1-resident LUT (pure PyTorch).
Both paths are 100% CUDA-Graph compatible.
"""

from __future__ import annotations

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _bitnet_ternary_gemv_kernel(
        x_ptr,          # [M_tokens, K] (bf16/fp16)
        w_ptr,          # [N, K // 4] (uint8 packed: 4 ternary codes {0,1,2} -> {-1,0,+1})
        out_ptr,        # [M_tokens, N]
        gamma_ptr,      # scalar fp16/fp32
        bias_ptr,       # [N] or dummy
        N,
        K_PACKED,       # K // 4
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_KP: tl.constexpr,
    ):
        """
        Fused single-token (M=1) 2-bit ternary GEMV:
        Unpacks uint8 -> {-1, 0, +1} inside GPU registers without materializing BF16 weights.
        """
        pid_n = tl.program_id(0)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for kp_start in range(0, K_PACKED, BLOCK_KP):
            offs_kp = kp_start + tl.arange(0, BLOCK_KP)
            mask_kp = offs_kp < K_PACKED

            # Load packed uint8 tile [BLOCK_N, BLOCK_KP]
            w_ptrs = w_ptr + offs_n[:, None] * K_PACKED + offs_kp[None, :]
            packed = tl.load(w_ptrs, mask=mask_n[:, None] & mask_kp[None, :], other=1).to(tl.int32)

            # Unpack 4 ternary weights in registers: {0, 1, 2} -> {-1.0, 0.0, +1.0}
            w0 = ((packed & 3) - 1).to(tl.float32)
            w1 = (((packed >> 2) & 3) - 1).to(tl.float32)
            w2 = (((packed >> 4) & 3) - 1).to(tl.float32)
            w3 = (((packed >> 6) & 3) - 1).to(tl.float32)

            # Load corresponding 4 strided input activation slices [BLOCK_KP]
            base_k = offs_kp * 4
            x0 = tl.load(x_ptr + base_k + 0, mask=mask_kp, other=0.0).to(tl.float32)
            x1 = tl.load(x_ptr + base_k + 1, mask=mask_kp, other=0.0).to(tl.float32)
            x2 = tl.load(x_ptr + base_k + 2, mask=mask_kp, other=0.0).to(tl.float32)
            x3 = tl.load(x_ptr + base_k + 3, mask=mask_kp, other=0.0).to(tl.float32)

            # Accumulate ternary dot product in FP32
            acc += tl.sum(w0 * x0[None, :] + w1 * x1[None, :] + w2 * x2[None, :] + w3 * x3[None, :], axis=1)

        gamma = tl.load(gamma_ptr).to(tl.float32)
        acc = acc * gamma
        if HAS_BIAS:
            bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + bias

        tl.store(out_ptr + offs_n, acc, mask=mask_n)


_LUT_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_ternary_lut(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """256x4 LUT mapping every uint8 byte directly to 4 ternary values in {-1, 0, +1} (2 KB in L1)."""
    key = (device, dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        vals = torch.arange(256, dtype=torch.int32)
        c0 = (vals & 0x03) - 1
        c1 = ((vals >> 2) & 0x03) - 1
        c2 = ((vals >> 4) & 0x03) - 1
        c3 = ((vals >> 6) & 0x03) - 1
        lut = torch.stack([c0, c1, c2, c3], dim=1).to(device=device, dtype=dtype).contiguous()
        _LUT_CACHE[key] = lut
    return lut


def ternary_lut_linear(
    x: torch.Tensor,
    packed_2d: torch.Tensor,
    gamma: torch.Tensor,
    shape: Tuple[int, int],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast pure-PyTorch 256-entry L1-LUT unpack + GEMM fallback (works on all GPUs/CPU)."""
    lut = _get_ternary_lut(x.device, x.dtype)
    out_f, in_f = shape
    w = lut[packed_2d.to(torch.int32)].reshape(out_f, -1)[:, :in_f] * gamma.to(dtype=x.dtype, device=x.device)
    b = bias.to(dtype=x.dtype, device=x.device) if bias is not None else None
    return F.linear(x, w, b)


def fused_ternary_linear(
    x: torch.Tensor,
    packed_2d: torch.Tensor,
    gamma: torch.Tensor,
    shape: Tuple[int, int],
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Dispatches to the fused Triton 2-bit register-unpacking GEMV kernel for single-token
    CUDA decode (M=1, K%4==0), and falls back cleanly to the 256-entry L1-LUT path otherwise.
    """
    out_f, in_f = shape
    x_2d = x.reshape(-1, in_f)

    if (
        HAS_TRITON
        and x_2d.is_cuda
        and x_2d.shape[0] == 1
        and (in_f % 4 == 0)
        and packed_2d.is_contiguous()
    ):
        x_flat = x_2d.contiguous().view(-1)
        out = torch.empty((1, out_f), dtype=x.dtype, device=x.device)
        k_packed = in_f // 4
        block_n = 32
        block_kp = 128 if k_packed >= 128 else 32
        grid = (triton.cdiv(out_f, block_n),)
        has_bias = bias is not None
        bias_ptr = bias if has_bias else gamma
        _bitnet_ternary_gemv_kernel[grid](
            x_flat,
            packed_2d,
            out,
            gamma,
            bias_ptr,
            out_f,
            k_packed,
            HAS_BIAS=has_bias,
            BLOCK_N=block_n,
            BLOCK_KP=block_kp,
            num_warps=4,
        )
        return out.view(*x.shape[:-1], out_f)

    return ternary_lut_linear(x, packed_2d, gamma, shape, bias)


class FusedPackedBitLinear(nn.Module):
    """
    Ultra-low-VRAM (<1 GB) drop-in replacement for BitLinear using row-aligned packed uint8
    weights and fused Triton GEMV (or 256-entry L1-LUT fallback when Triton is unavailable).
    """

    def __init__(
        self,
        packed_weight: torch.Tensor,
        gamma: torch.Tensor,
        shape: Tuple[int, int],
        bias: Optional[torch.Tensor] = None,
        sub_norm: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        out_f, in_f = shape
        self.out_features = out_f
        self.in_features = in_f

        # Convert flat packed stream into row-aligned [out_f, ceil(in_f / 4)] uint8
        if in_f % 4 == 0 and packed_weight.numel() == (out_f * in_f) // 4:
            packed_2d = packed_weight.view(out_f, in_f // 4).contiguous()
        else:
            # Rare non-multiple-of-4 layer: re-pack per row so Triton/LUT indexing stays row-aligned
            p = packed_weight.to(torch.int32)
            flat = torch.stack(
                [p & 3, (p >> 2) & 3, (p >> 4) & 3, (p >> 6) & 3], dim=1
            ).reshape(-1)[: out_f * in_f].view(out_f, in_f)
            pad = (4 - (in_f % 4)) % 4
            if pad:
                flat = F.pad(flat, (0, pad), value=1)
            g = flat.view(out_f, -1, 4).to(torch.uint8)
            packed_2d = (g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)).contiguous()

        self.register_buffer("packed_weight", packed_2d)
        self.register_buffer("gamma", gamma.to(torch.float32).reshape(1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float16).contiguous())
        else:
            self.bias = None
        self.sub_norm = sub_norm if sub_norm is not None else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.sub_norm(x)
        return fused_ternary_linear(
            x_norm,
            self.packed_weight,
            self.gamma,
            (self.out_features, self.in_features),
            self.bias,
        )
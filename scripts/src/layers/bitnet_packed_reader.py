"""
src/layers/bitnet_packed_reader.py
Optimized 1.58-Bit Ternary Packed Weights Saver & Low-RAM/Low-VRAM Reader for HoloMamba-X 1.5B.
- keep_packed_in_vram=True: Uses FusedPackedBitLinear (Triton 2-bit GEMV / 256-LUT, <1.0 GB VRAM).
- keep_packed_in_vram=False: Uses nn.Sequential(sub_norm, nn.Linear) with exact unpacked weights (2.73 GB BF16).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.bitlinear import BitLinear, weight_quant_ste
from src.layers.bitnet_triton_kernel import FusedPackedBitLinear, HAS_TRITON

PACKED_MAGIC = "holomamba-bitnet-packed-v1"
PackedBitLinear = FusedPackedBitLinear  # Backward-compatible alias


def pack_ternary_weight(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Tuple[int, int]]:
    """
    Quantizes a floating-point weight matrix [out, in] to {-1, 0, +1} and packs
    4 ternary values per uint8 byte: mapping {-1 -> 0, 0 -> 1, +1 -> 2}.
    """
    with torch.no_grad():
        w_q, gamma = weight_quant_ste(weight.float())
        codes = torch.clamp(torch.round(w_q), -1.0, 1.0).to(torch.int8) + 1
        flat = codes.reshape(-1).to(torch.uint8)
        pad = (4 - (flat.numel() % 4)) % 4
        if pad:
            flat = F.pad(flat, (0, pad), value=1)
        grouped = flat.view(-1, 4)
        packed = (
            grouped[:, 0]
            | (grouped[:, 1] << 2)
            | (grouped[:, 2] << 4)
            | (grouped[:, 3] << 6)
        ).contiguous()
        return packed.cpu(), gamma.detach().to(torch.float16).cpu(), (int(weight.shape[0]), int(weight.shape[1]))


def unpack_ternary_weight(
    packed: torch.Tensor,
    gamma: torch.Tensor,
    shape: Tuple[int, int],
    dtype: torch.dtype = torch.float16,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Unpacks 4-per-byte uint8 ternary tensor back into scaled weights gamma * {-1, 0, +1}."""
    p = packed.to(device=device) if device is not None else packed
    g = gamma.to(device=device, dtype=dtype) if device is not None else gamma.to(dtype=dtype)
    c0 = (p & 0x03).to(torch.int8) - 1
    c1 = ((p >> 2) & 0x03).to(torch.int8) - 1
    c2 = ((p >> 4) & 0x03).to(torch.int8) - 1
    c3 = ((p >> 6) & 0x03).to(torch.int8) - 1
    unpacked = torch.stack([c0, c1, c2, c3], dim=1).reshape(-1)[: shape[0] * shape[1]]
    return unpacked.view(shape).to(dtype) * g


def save_packed_bitnet_checkpoint(
    model: nn.Module,
    save_path: str | Path,
    arch_config: Dict[str, Any] | None = None,
    metadata: Dict[str, Any] | None = None,
) -> Path:
    """Exports a trained HoloMambaLM model to a compact packed .bitnet checkpoint."""
    out_path = Path(save_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    packed_layers: Dict[str, Dict[str, Any]] = {}
    other_state: Dict[str, torch.Tensor] = {}
    bitlinear_weight_keys: set[str] = set()

    for mod_name, mod in model.named_modules():
        if isinstance(mod, BitLinear):
            w_key = f"{mod_name}.weight" if mod_name else "weight"
            bitlinear_weight_keys.add(w_key)
            packed, gamma, shape = pack_ternary_weight(mod.weight)
            packed_layers[mod_name] = {
                "packed": packed,
                "gamma": gamma,
                "shape": shape,
            }

    for k, v in model.state_dict().items():
        if k in bitlinear_weight_keys:
            continue
        if k == "embed.weight" or k == "lm_head.weight":
            if k == "lm_head.weight" and "embed.weight_int8" in other_state:
                continue
            vf = v.detach().float().cpu()
            scale = vf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6) / 127.0
            other_state["embed.weight_int8"] = torch.round(vf / scale).clamp(-127, 127).to(torch.int8)
            other_state["embed.weight_scale"] = scale.to(torch.float16)
        elif v.is_floating_point():
            other_state[k] = v.detach().to(torch.float16).cpu()
        else:
            other_state[k] = v.detach().cpu()

    payload = {
        "format": PACKED_MAGIC,
        "arch": arch_config or (model.get_arch_config() if hasattr(model, "get_arch_config") else {}),
        "metadata": metadata or {},
        "packed_layers": packed_layers,
        "other_state": other_state,
    }
    torch.save(payload, out_path)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[BitNetPackedReader] Saved {len(packed_layers)} packed BitLinear layers -> {out_path} ({size_mb:.2f} MB)")
    return out_path


def _set_submodule(root: nn.Module, path: str, new_mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_mod)


def load_packed_bitnet_model(
    checkpoint_path: str | Path,
    model: nn.Module,
    device: torch.device | str = "cuda",
    keep_packed_in_vram: bool = True,
) -> nn.Module:
    """
    Efficient mmap-backed loader for packed .bitnet checkpoints.
    - keep_packed_in_vram=True: swaps every BitLinear to FusedPackedBitLinear (Triton/LUT, <1 GB VRAM).
    - keep_packed_in_vram=False: swaps every BitLinear to nn.Sequential(sub_norm, nn.Linear) (fast BF16).
    """
    path = Path(checkpoint_path)
    try:
        payload = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    except TypeError:
        payload = torch.load(path, map_location="cpu", weights_only=False)

    other_state = dict(payload["other_state"])
    if "embed.weight_int8" in other_state:
        emb_q = other_state.pop("embed.weight_int8").to(torch.float16)
        emb_s = other_state.pop("embed.weight_scale").to(torch.float16)
        emb_w = emb_q * emb_s
        other_state["embed.weight"] = emb_w
        other_state["lm_head.weight"] = emb_w

    model.load_state_dict(other_state, strict=False)

    packed_layers: Dict[str, Dict[str, Any]] = payload["packed_layers"]
    for mod_name, info in packed_layers.items():
        orig_mod = model.get_submodule(mod_name)
        bias = orig_mod.bias.detach() if getattr(orig_mod, "bias", None) is not None else None
        sub_norm = getattr(orig_mod, "sub_norm", None) or nn.Identity()

        if keep_packed_in_vram:
            packed_mod = FusedPackedBitLinear(
                packed_weight=info["packed"],
                gamma=info["gamma"],
                shape=tuple(info["shape"]),
                bias=bias,
                sub_norm=sub_norm,
            )
            _set_submodule(model, mod_name, packed_mod)
        else:
            w = unpack_ternary_weight(
                info["packed"],
                info["gamma"],
                tuple(info["shape"]),
                dtype=orig_mod.weight.dtype,
            )
            lin = nn.Linear(w.shape[1], w.shape[0], bias=bias is not None, dtype=w.dtype)
            lin.weight.data.copy_(w)
            if bias is not None:
                lin.bias.data.copy_(bias.to(w.dtype))
            _set_submodule(model, mod_name, nn.Sequential(sub_norm, lin))

    model.to(device)
    model.eval()
    return model
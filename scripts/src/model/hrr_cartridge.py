"""
src/model/hrr_cartridge.py
Non-Parametric Holographic Knowledge Cartridge Engine for HoloMamba-X.
Compresses external world trivia, textbooks, moral rules, and user context into
O(1) complex phase states so a compact HRR model can recall massive knowledge in minimal GPU VRAM.
"""

from typing import Optional
import torch
from src.model.holomamba_lm import HoloMambaLM

_CARTRIDGE_CACHE: dict = {}
_MAX_CACHE_SIZE: int = 32


def _clone_cartridge(cache: dict) -> dict:
    """Clones tensor values in model_cache so cache entries are immutable."""
    def _clone_block(b: dict) -> dict:
        return {
            k: (v.clone() if isinstance(v, torch.Tensor) else v)
            for k, v in b.items()
        }
    return {
        "enc": [_clone_block(b) for b in cache["enc"]],
        "core": [[_clone_block(b) for b in loop] for loop in cache["core"]],
        "dec": [_clone_block(b) for b in cache["dec"]],
    }


@torch.no_grad()
def build_knowledge_cartridge(
    model: HoloMambaLM,
    input_ids: torch.Tensor,
    max_tokens: int = 64,
) -> dict:
    """
    Streams tokenized facts/rules through HoloMambaLM in O(1) recurrent mode
    and extracts the bound Holographic Memory (hrr_mem) and SSM states across all layers.
    Includes an LRU cache to instantly return cartridges for identical prefix token streams.
    """
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    if input_ids.size(1) > max_tokens:
        input_ids = input_ids[:, :max_tokens]

    cache_key = (
        id(model),
        tuple(input_ids[0].tolist()),
    )
    if cache_key in _CARTRIDGE_CACHE:
        return _clone_cartridge(_CARTRIDGE_CACHE[cache_key])

    model.eval()
    for m in model.modules():
        if hasattr(m, "reset_step_cache"):
            m.reset_step_cache()

    model_cache = None
    for t in range(input_ids.size(1)):
        _, model_cache = model.step_token(input_ids[:, t : t + 1], model_cache=model_cache)

    # Clear local sliding-window KV caches so cartridge is strictly O(1) global state
    for block_c in model_cache["enc"] + model_cache["dec"]:
        block_c["swa_cache"] = None
        block_c["conv_cache"] = None
    for loop_c in model_cache["core"]:
        for block_c in loop_c:
            block_c["swa_cache"] = None
            block_c["conv_cache"] = None

    if len(_CARTRIDGE_CACHE) >= _MAX_CACHE_SIZE:
        oldest_key = next(iter(_CARTRIDGE_CACHE))
        _CARTRIDGE_CACHE.pop(oldest_key, None)
    _CARTRIDGE_CACHE[cache_key] = _clone_cartridge(model_cache)

    return _clone_cartridge(model_cache)


@torch.no_grad()
def merge_cartridges(cartridge_a: dict, cartridge_b: dict, weight_b: float = 0.5) -> dict:
    """
    Holographic Superposition: Combines two knowledge/moral cartridges in O(1) space
    via weighted complex phase addition without growing tensor dimensions!
    """
    weight_a = 1.0 - weight_b

    def _blend_tensor(ta: Optional[torch.Tensor], tb: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if ta is not None and tb is not None:
            return weight_a * ta + weight_b * tb
        if ta is not None:
            return ta.clone()
        if tb is not None:
            return tb.clone()
        return None

    def _blend_block(ba: dict, bb: dict) -> dict:
        hrr_a, hrr_b = ba.get("hrr_mem"), bb.get("hrr_mem")
        ssm_a, ssm_b = ba.get("ssm_state"), bb.get("ssm_state")
        role_a, role_b = ba.get("hrr_role"), bb.get("hrr_role")
        x_a, x_b = ba.get("hrr_x"), bb.get("hrr_x")
        return {
            "ssm_state": _blend_tensor(ssm_a, ssm_b),
            "conv_cache": None,
            "hrr_mem": _blend_tensor(hrr_a, hrr_b),
            "swa_cache": None,
            "hrr_role": role_b.clone() if role_b is not None else (role_a.clone() if role_a is not None else None),
            "hrr_x": x_b.clone() if x_b is not None else (x_a.clone() if x_a is not None else None),
        }

    return {
        "enc": [_blend_block(a, b) for a, b in zip(cartridge_a["enc"], cartridge_b["enc"])],
        "core": [
            [_blend_block(a, b) for a, b in zip(loop_a, loop_b)]
            for loop_a, loop_b in zip(cartridge_a["core"], cartridge_b["core"])
        ],
        "dec": [_blend_block(a, b) for a, b in zip(cartridge_a["dec"], cartridge_b["dec"])],
    }

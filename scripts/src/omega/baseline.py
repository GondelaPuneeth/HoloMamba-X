"""Minimal Omega baseline built on the original modular model.

This module intentionally does not replace src/model. It exposes a typed factory
and measurement helpers so future Omega experiments are traceable.
"""

from __future__ import annotations

import yaml
from typing import Any, Dict

import torch

from src.model.holomamba_lm import HoloMambaLM


def load_omega_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_omega_baseline(config: Dict[str, Any], device: str = "cpu") -> HoloMambaLM:
    m = config["model"]
    return HoloMambaLM(
        vocab_size=int(m.get("vocab_size", 32000)),
        d_model=int(m["d_model"]),
        num_encoder_layers=int(m.get("num_encoder_layers", 2)),
        num_core_layers=int(m.get("num_core_layers", 4)),
        num_decoder_layers=int(m.get("num_decoder_layers", 2)),
        system2_loops=int(m.get("system2_loops", 4)),
        d_state=int(m.get("d_state", 16)),
        d_conv=int(m.get("d_conv", 4)),
        expand=int(m.get("expand", 2)),
        num_hrr_slots=int(m.get("num_hrr_slots", 8)),
        d_hrr=int(m.get("d_hrr", 64)),
        swa_layer_interval=int(m.get("swa_layer_interval", 4)),
        swa_window_size=int(m.get("swa_window_size", 64)),
        swa_num_heads=int(m.get("swa_num_heads", 8)),
        use_bitlinear=bool(m.get("use_bitlinear", False)),
    ).to(device)


def measure_model(model: torch.nn.Module) -> dict:
    params = sum(p.numel() for p in model.parameters())
    unique = {id(p.data): p.numel() for p in model.parameters()}
    return {
        "unique_parameters": params,
        "unique_parameter_groups": len(unique),
        "fp32_weight_bytes": params * 4,
        "fp16_weight_bytes": params * 2,
        "effective_depth": getattr(model, "effective_depth", None),
        "physical_layers": getattr(model, "total_physical_layers", None),
    }
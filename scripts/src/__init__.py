"""HoloMamba-X: Hybrid State-Space, Holographic Memory & Recurrent System-2 Architecture"""

try:
    from src.layers.bitlinear import BitLinear
    from src.layers.hrr_memory import FrequencyHRRMemory
    from src.layers.mamba2_mixer import Mamba2Mixer
    from src.layers.local_swa import LocalSlidingWindowAttention
    from src.model.block import HoloMambaBlock
    from src.model.system2_router import System2RecurrentCore
    from src.model.holomamba_lm import HoloMambaLM
except Exception:
    pass

__all__ = [
    "BitLinear",
    "FrequencyHRRMemory",
    "Mamba2Mixer",
    "LocalSlidingWindowAttention",
    "HoloMambaBlock",
    "System2RecurrentCore",
    "HoloMambaLM",
]

"""
System2RecurrentCore: Adaptive Computation Time (ACT) Reasoning Loop
Loops the middle core layers dynamically with learned step embeddings and halting probabilities.
Turns a 16-physical-layer model into 40-72 effective layers of reasoning depth with ZERO extra weight VRAM.
"""

from typing import List, Tuple, Optional
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.layers.bitlinear import BitLinear


class System2RecurrentCore(nn.Module):
    """
    Recurrent System-2 reasoning core with dynamic halting router.
    Executes all reasoning loops by default for exact forward/step state parity,
    and supports explicit adaptive halting thresholds when halt_threshold is adjusted.
    """
    def __init__(
        self,
        layers: nn.ModuleList,
        d_model: int = 512,
        max_reasoning_loops: int = 3,
        use_bitlinear: bool = False,
    ):
        super().__init__()
        self.layers = layers
        self.d_model = d_model
        self.max_reasoning_loops = max_reasoning_loops
        self.halt_threshold = 0.85
        self.adaptive_halt = False
        self.last_loops_executed = max_reasoning_loops

        # Step embeddings: informs the layers which reasoning iteration they are executing
        self.loop_embeddings = nn.Embedding(max_reasoning_loops, d_model)
        nn.init.normal_(self.loop_embeddings.weight, mean=0.0, std=0.02)
        self.loop_lora_A = nn.Parameter(torch.randn(max_reasoning_loops, d_model, 32) * (0.02 / (d_model ** 0.5)))
        self.loop_lora_B = nn.Parameter(torch.zeros(max_reasoning_loops, 32, d_model))

        # Halting router: predicts per-token halting probability in [0, 1]
        router_cls = BitLinear if use_bitlinear else nn.Linear
        self.halt_router = router_cls(d_model, 1, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        use_checkpointing: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Executes recurrent System-2 thinking loop.
        """
        x_init = x
        accumulated_state = torch.zeros_like(x)
        halt_sum = torch.zeros_like(x[..., :1]) + 1e-6
        ponder_cost = torch.tensor(0.0, device=x.device)
        loops_count = 0

        # Trigger early exit only if adaptive_halt=True or caller explicitly lowered halt_threshold
        allow_early_exit = (not self.training) and (self.adaptive_halt or self.halt_threshold < 0.84)

        for loop_idx in range(self.max_reasoning_loops):
            loops_count += 1
            step_emb = self.loop_embeddings(torch.tensor(loop_idx, device=x.device))
            x = x + step_emb

            for block in self.layers:
                if use_checkpointing and self.training:
                    x = checkpoint(block, x, use_reentrant=False)
                else:
                    x = block(x)

            lora_a = self.loop_lora_A[loop_idx].to(x.device, dtype=x.dtype)
            lora_b = self.loop_lora_B[loop_idx].to(x.device, dtype=x.dtype)
            x = x + (x @ lora_a) @ lora_b
            halt_prob = torch.sigmoid(self.halt_router(x))
            accumulated_state = accumulated_state + halt_prob * x
            halt_sum = halt_sum + halt_prob
            ponder_cost = ponder_cost + (halt_prob - 0.5).pow(2).mean()

            if allow_early_exit and halt_prob.mean().item() >= self.halt_threshold:
                break

        self.last_loops_executed = loops_count
        out = x_init + (accumulated_state / halt_sum)
        return out, ponder_cost

    def step(
        self,
        x_token: torch.Tensor,
        core_caches: Optional[List[List[dict]]] = None,
    ) -> Tuple[torch.Tensor, List[List[dict]]]:
        """
        O(1) memory single-token step through recurrent System-2 reasoning loops.
        Each (loop_idx, layer_idx) maintains its own persistent block_cache across tokens t-1 -> t.
        """
        if x_token.dim() == 2:
            x_token = x_token.unsqueeze(1)
        if core_caches is None:
            core_caches = [
                [None for _ in range(len(self.layers))]
                for _ in range(self.max_reasoning_loops)
            ]

        x_init = x_token
        accumulated_state = torch.zeros_like(x_token)
        halt_sum = torch.zeros_like(x_token[..., :1]) + 1e-6
        x = x_token
        loops_count = 0

        allow_early_exit = (not self.training) and (self.adaptive_halt or self.halt_threshold < 0.84)

        for loop_idx in range(self.max_reasoning_loops):
            loops_count += 1
            step_emb = self.loop_embeddings.weight[loop_idx]
            x = x + step_emb
            for layer_idx, block in enumerate(self.layers):
                x, core_caches[loop_idx][layer_idx] = block.step(x, core_caches[loop_idx][layer_idx])
            lora_a = self.loop_lora_A[loop_idx].to(x.device, dtype=x.dtype)
            lora_b = self.loop_lora_B[loop_idx].to(x.device, dtype=x.dtype)
            x = x + (x @ lora_a) @ lora_b
            halt_prob = torch.sigmoid(self.halt_router(x))
            accumulated_state = accumulated_state + halt_prob * x
            halt_sum = halt_sum + halt_prob

            if allow_early_exit and halt_prob.mean().item() >= self.halt_threshold:
                break

        self.last_loops_executed = loops_count
        return x_init + (accumulated_state / halt_sum), core_caches

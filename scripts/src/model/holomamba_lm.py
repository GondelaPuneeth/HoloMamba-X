"""
HoloMambaLM: Full Causal Language Model with System-2 Recurrent Reasoning
Assembles Encoder, System-2 Recurrent Core, and Decoder layers with weight-tied LM head.
Configurable for Micro-Prototype (35M), TinyStories (150M), Gargi-Omni (420M), and Target Master (1.5B BitNet).
"""

import math
from typing import Optional, Tuple, Callable, List, Union
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from src.model.block import HoloMambaBlock
from src.model.system2_router import System2RecurrentCore
from src.layers.bitlinear import BitLinear


class HoloMambaLM(nn.Module):
    """
    HoloMamba-X Full Language Model.
    """
    def __init__(
        self,
        vocab_size: int = 32000,
        d_model: int = 512,
        num_encoder_layers: int = 2,
        num_core_layers: int = 4,
        num_decoder_layers: int = 2,
        system2_loops: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        num_hrr_slots: int = 32,
        d_hrr: int = 512,
        swa_layer_interval: int = 4,
        swa_window_size: int = 256,
        swa_num_heads: int = 8,
        use_bitlinear: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_encoder_layers = num_encoder_layers
        self.num_core_layers = num_core_layers
        self.num_decoder_layers = num_decoder_layers
        self.system2_loops = system2_loops
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.num_hrr_slots = num_hrr_slots
        self.d_hrr = d_hrr
        self.swa_layer_interval = swa_layer_interval
        self.swa_window_size = swa_window_size
        self.swa_num_heads = swa_num_heads
        self.use_bitlinear = use_bitlinear
        self.total_physical_layers = num_encoder_layers + num_core_layers + num_decoder_layers
        self.effective_depth = num_encoder_layers + (num_core_layers * system2_loops) + num_decoder_layers

        # Token Embeddings
        self.embed = nn.Embedding(vocab_size, d_model)

        def make_block(layer_idx: int) -> HoloMambaBlock:
            has_swa = (layer_idx % swa_layer_interval == (swa_layer_interval - 1))
            return HoloMambaBlock(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                num_hrr_slots=num_hrr_slots,
                d_hrr=d_hrr,
                has_swa=has_swa,
                swa_window_size=swa_window_size,
                swa_num_heads=swa_num_heads,
                use_bitlinear=use_bitlinear,
            )

        # 1. Encoder Layers
        self.encoder = nn.ModuleList([make_block(i) for i in range(num_encoder_layers)])

        # 2. System-2 Core Layers
        core_layers = nn.ModuleList([
            make_block(num_encoder_layers + i) for i in range(num_core_layers)
        ])
        self.system2_core = System2RecurrentCore(
            layers=core_layers,
            d_model=d_model,
            max_reasoning_loops=system2_loops,
            use_bitlinear=use_bitlinear,
        )

        # 3. Decoder Layers
        self.decoder = nn.ModuleList([
            make_block(num_encoder_layers + num_core_layers + i)
            for i in range(num_decoder_layers)
        ])

        # Final Norm and Head (tied with embeddings to save 150MB-500MB VRAM)
        self.final_norm = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

    def get_arch_config(self) -> dict:
        """Returns the full architecture configuration dictionary."""
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "num_encoder_layers": self.num_encoder_layers,
            "num_core_layers": self.num_core_layers,
            "num_decoder_layers": self.num_decoder_layers,
            "system2_loops": self.system2_loops,
            "d_state": self.d_state,
            "d_conv": self.d_conv,
            "expand": self.expand,
            "num_hrr_slots": self.num_hrr_slots,
            "d_hrr": self.d_hrr,
            "swa_layer_interval": self.swa_layer_interval,
            "swa_window_size": self.swa_window_size,
            "swa_num_heads": self.swa_num_heads,
            "use_bitlinear": self.use_bitlinear,
        }

    def set_bitnet_temperature(self, temp: float):
        """Set warm-start temperature across all BitLinear layers."""
        for m in self.modules():
            if isinstance(m, BitLinear):
                m.set_temperature(temp)

    def forward(
        self,
        input_ids: torch.Tensor,
        use_checkpointing: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass over sequence input_ids: [B, S]
        """
        x = self.embed(input_ids) * math.sqrt(self.d_model)

        # 1. Encoder
        for block in self.encoder:
            if use_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        # 2. System-2 Reasoning Core (supports optional cross-GPU sharding cleanly)
        core_param = next(self.system2_core.parameters(), None)
        if core_param is not None and x.device != core_param.device:
            x = x.to(core_param.device)
        x, ponder_cost = self.system2_core(x, use_checkpointing=use_checkpointing)

        # 3. Decoder & LM head
        head_dev = self.final_norm.weight.device
        if x.device != head_dev:
            x = x.to(head_dev)
        if ponder_cost.device != head_dev:
            ponder_cost = ponder_cost.to(head_dev)
        for block in self.decoder:
            if use_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)

        logits = self.lm_head(self.final_norm(x))
        return logits, ponder_cost

    def _init_model_cache(self, external_hrr_cartridge: Optional[object] = None) -> dict:
        if isinstance(external_hrr_cartridge, dict) and "enc" in external_hrr_cartridge:
            import copy
            return copy.deepcopy(external_hrr_cartridge)
        return {
            "enc": [
                {"ssm_state": None, "conv_cache": None, "hrr_mem": external_hrr_cartridge, "swa_cache": None, "hrr_role": None, "hrr_x": None}
                for _ in range(len(self.encoder))
            ],
            "core": [
                [
                    {"ssm_state": None, "conv_cache": None, "hrr_mem": external_hrr_cartridge, "swa_cache": None, "hrr_role": None, "hrr_x": None}
                    for _ in range(len(self.system2_core.layers))
                ]
                for _ in range(self.system2_core.max_reasoning_loops)
            ],
            "dec": [
                {"ssm_state": None, "conv_cache": None, "hrr_mem": external_hrr_cartridge, "swa_cache": None, "hrr_role": None, "hrr_x": None}
                for _ in range(len(self.decoder))
            ],
        }

    @torch.no_grad()
    def step_token(
        self,
        token_ids: torch.Tensor,
        model_cache: Optional[dict] = None,
        external_hrr_cartridge: Optional[object] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Single-token O(1) forward step with optional Holographic Knowledge Cartridge.
        """
        if model_cache is None:
            model_cache = self._init_model_cache(external_hrr_cartridge)

        x = self.embed(token_ids) * math.sqrt(self.d_model)
        for i, block in enumerate(self.encoder):
            x, model_cache["enc"][i] = block.step(x, model_cache["enc"][i])

        core_param = next(self.system2_core.parameters(), None)
        if core_param is not None and x.device != core_param.device:
            x = x.to(core_param.device)
        x, model_cache["core"] = self.system2_core.step(x, model_cache["core"])

        head_dev = self.final_norm.weight.device
        if x.device != head_dev:
            x = x.to(head_dev)
        for i, block in enumerate(self.decoder):
            x, model_cache["dec"][i] = block.step(x, model_cache["dec"][i])

        logits = self.lm_head(self.final_norm(x))
        return logits, model_cache

    @torch.no_grad()
    def prefill(
        self,
        input_ids: torch.Tensor,
        external_hrr_cartridge: Optional[object] = None,
        model_cache: Optional[dict] = None,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Prefills all tokens of input_ids [B, S] into O(1) recurrent state cache
        and returns (last_token_logits [B, 1, vocab_size], model_cache).
        """
        self.eval()
        if model_cache is None:
            for m in self.modules():
                if hasattr(m, "reset_step_cache"):
                    m.reset_step_cache()
            model_cache = self._init_model_cache(external_hrr_cartridge)

        last_logits = None
        for t in range(input_ids.size(1)):
            last_logits, model_cache = self.step_token(
                input_ids[:, t : t + 1],
                model_cache=model_cache,
                external_hrr_cartridge=external_hrr_cartridge,
            )
        return last_logits, model_cache

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
        repetition_window: int = 64,
        eos_token_id: int = 50256,
        stop_token_ids: Optional[List[int]] = None,
        stop_strings: Optional[List[str]] = None,
        external_hrr_cartridge: Optional[object] = None,
        model_cache: Optional[dict] = None,
        prefilled_logits: Optional[torch.Tensor] = None,
        decode_fn: Optional[Callable[[List[int]], str]] = None,
        return_state: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, dict, torch.Tensor]]:
        """
        True O(1) VRAM & O(1) compute-per-token autoregressive generation.
        - Prefills the full prompt if model_cache is not provided.
        - Supports prefilled_logits so a prefilled cache does not re-step the last prompt token.
        - Applies repetition_penalty strictly over newly generated tokens (within repetition_window)
          so prompt cognitive tags (<sense>, <invariants>, etc.) are never suppressed.
        - Stops immediately on eos_token_id, stop_token_ids, or stop_strings (e.g. '</tool_call>', '\\nUser:').
        - When return_state=True, returns (output_ids, model_cache, last_logits) for mid-generation
          tool observation injection and seamless continuation.
        """
        self.eval()
        prompt_len = input_ids.size(1)
        stop_set = {eos_token_id}
        if stop_token_ids:
            stop_set.update(stop_token_ids)
        active_stop_strings = stop_strings if stop_strings is not None else ["\nUser:", "</tool_call>"]

        # 1. Prefill cache over prompt tokens if not already prefilled
        if prefilled_logits is not None and model_cache is not None:
            logits = prefilled_logits
        elif model_cache is None:
            logits, model_cache = self.prefill(
                input_ids,
                external_hrr_cartridge=external_hrr_cartridge,
                model_cache=None,
            )
        else:
            # Backward-compatible path when caller prefilled input_ids[:, :-1] and passed model_cache
            logits, model_cache = self.step_token(
                input_ids[:, -1:],
                model_cache=model_cache,
                external_hrr_cartridge=external_hrr_cartridge,
            )

        last_logits = logits

        # 2. Decode new tokens in strict O(1) time per token
        for step_i in range(max_new_tokens):
            if step_i > 0:
                logits, model_cache = self.step_token(
                    curr_token,
                    model_cache=model_cache,
                    external_hrr_cartridge=external_hrr_cartridge,
                )
                last_logits = logits

            next_token_logits = logits[:, -1, :].float().clone()

            # Windowed Repetition Penalty over generated tokens ONLY (never penalize prompt tags!)
            if repetition_penalty != 1.0 and input_ids.size(1) > prompt_len:
                gen_window = input_ids[:, max(prompt_len, input_ids.size(1) - repetition_window) :]
                score = torch.gather(next_token_logits, 1, gen_window)
                score = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
                next_token_logits.scatter_(1, gen_window, score)

            if temperature <= 1e-5 or top_k == 1:
                curr_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            else:
                next_token_logits = next_token_logits / max(temperature, 1e-5)

                if top_k > 0:
                    v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                    next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")

                probs = torch.softmax(next_token_logits, dim=-1)
                if 0.0 < top_p < 1.0:
                    sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
                    sorted_indices_to_remove[:, 0] = 0
                    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                    probs[indices_to_remove] = 0.0
                    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

                curr_token = torch.multinomial(probs, num_samples=1)

            # Stop check 1: EOS or stop_token_ids
            if int(curr_token[0, 0].item()) in stop_set:
                break

            input_ids = torch.cat([input_ids, curr_token], dim=1)

            # Stop check 2: stop_strings (e.g. '</tool_call>' or '\nUser:')
            if decode_fn is not None and active_stop_strings and input_ids.size(1) >= prompt_len + 2:
                gen_text = decode_fn(input_ids[0, prompt_len:].tolist())
                matched_stop = False
                for s_str in active_stop_strings:
                    if s_str in gen_text:
                        matched_stop = True
                        break
                if matched_stop or gen_text.endswith("\nUser"):
                    break

        if return_state:
            return input_ids, model_cache, last_logits
        return input_ids

"""
src/layers/hrr_memory.py
Multi-Frequency Holographic Associative Memory (Bochner Phase Interference)
- Binds K unit-modulus complex phase frequencies z_role(t-1) with real linear Value vectors v(t).
- Constructive interference across K slots isolates matching Keys (cos(0) = 1.0) while
  destructively canceling non-matching Keys around the unit circle.
- Transition Novelty Gate suppresses consecutive duplicate pad tokens automatically.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.layers.bitlinear import BitLinear


class FrequencyHRRMemory(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        num_slots: int = 32,
        d_hrr: int = 512,
        erase_bias_init: float = 2.0,
        use_bitlinear: bool = False,
        act_bits: int = 8,
    ):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.d_hrr = d_hrr
        self.erase_bias_init = erase_bias_init
        self.use_bitlinear = use_bitlinear

        linear_cls = BitLinear if use_bitlinear else nn.Linear

        # Role & Query project to K orthogonal frequency slots [num_slots * d_hrr]
        self.proj_role = linear_cls(d_model, num_slots * d_hrr, bias=False)
        self.proj_query = linear_cls(d_model, num_slots * d_hrr, bias=False)

        # Filler projects Value token into clean real vector space [d_hrr] (broadcast across K slots)
        self.proj_filler = linear_cls(d_model, d_hrr, bias=False)

        # Content-selective write and slot read gates
        self.proj_slot_write = linear_cls(d_model, num_slots, bias=True)
        self.proj_erase = nn.Linear(d_model, num_slots, bias=True)
        self.proj_read_attn = linear_cls(d_model, num_slots, bias=True)

        # Normalize BEFORE proj_out so residual branch starts clean without blasting std=1 noise
        self.out_norm = nn.RMSNorm(d_hrr)
        self.proj_out = linear_cls(d_hrr, d_model, bias=False)

        self._last_step_role: Optional[torch.Tensor] = None
        self._last_step_x: Optional[torch.Tensor] = None
        self._init_weights()

    def _init_weights(self):
        nn.init.constant_(self.proj_erase.bias, self.erase_bias_init)
        nn.init.normal_(self.proj_erase.weight, std=0.01)
        if hasattr(self.proj_slot_write, "bias") and self.proj_slot_write.bias is not None:
            nn.init.constant_(self.proj_slot_write.bias, 1.0)
        if hasattr(self.proj_role, "weight"):
            nn.init.normal_(self.proj_role.weight, std=2.5 / math.sqrt(self.d_model))
        if hasattr(self.proj_query, "weight"):
            nn.init.normal_(self.proj_query.weight, std=0.001)
        if hasattr(self.proj_out, "weight"):
            nn.init.normal_(self.proj_out.weight, std=0.02)

    def _to_unit_complex(self, raw_angles: torch.Tensor) -> torch.Tensor:
        """Forms exact unit-modulus complex vectors z = exp(i * theta), |z| == 1.0 forever."""
        theta = raw_angles.float()
        return torch.polar(torch.ones_like(theta), theta)

    def forward(
        self,
        x: torch.Tensor,
        prev_memory: Optional[torch.Tensor] = None,
        return_memory: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, s, d = x.shape
        k = self.num_slots
        dh = self.d_hrr
        orig_dtype = x.dtype

        # 1. Shift input by 1 token so Key at (t-1) binds with Value at (t)
        x_prev = F.pad(x[:, :-1], (0, 0, 1, 0))

        role_raw = self.proj_role(x_prev).view(b, s, k, dh).float()
        query_raw = (self.proj_role(x).view(b, s, k, dh) + self.proj_query(x).view(b, s, k, dh)).float()

        role_cos, role_sin = torch.cos(role_raw), torch.sin(role_raw)
        query_cos, query_sin = torch.cos(query_raw), torch.sin(query_raw)

        v_filler = self.proj_filler(x).float().view(b, s, 1, dh)

        with torch.no_grad():
            last_role_raw = self.proj_role(x[:, -1:]).view(b, k, dh)
            self._last_step_role = self._to_unit_complex(last_role_raw).detach()
            self._last_step_x = x[:, -1:].detach()

        # 2. Transition Novelty Gate: suppresses writing when consecutive tokens are identical
        cos_sim = F.cosine_similarity(x_prev.float(), x.float(), dim=-1, eps=1e-5).clamp(-1.0, 1.0)
        novelty = (1.0 - cos_sim.pow(2)).view(b, s, 1, 1)

        write_gate = (
            novelty
            * torch.sigmoid(self.proj_slot_write(x_prev).float()).view(b, s, k, 1)
            * torch.sigmoid(self.proj_erase(x).float()).view(b, s, k, 1)
        )

        # 3. Native FP32 Parallel Prefix Scan
        wv = write_gate * v_filler
        mem_real = torch.cumsum(wv * role_cos, dim=1)
        mem_imag = torch.cumsum(wv * role_sin, dim=1)

        if prev_memory is not None:
            mem_real = mem_real + prev_memory.real.float().unsqueeze(1)
            mem_imag = mem_imag + prev_memory.imag.float().unsqueeze(1)

        # 4. Unbind via trigonometric identity: Re(M_t * conj(z_query))
        unbound_k = mem_real * query_cos + mem_imag * query_sin

        read_attn = F.softmax(self.proj_read_attn(x).float(), dim=-1).view(b, s, k, 1)
        retrieved_all = torch.sum(read_attn * unbound_k, dim=2)

        out = self.proj_out(self.out_norm(retrieved_all.to(orig_dtype)))
        final_mem = torch.complex(mem_real[:, -1], mem_imag[:, -1]) if return_memory else None
        return out, final_mem

    def reset_step_cache(self):
        """Clears single-step role/token buffers before a new generation call."""
        self._last_step_role = None
        self._last_step_x = None

    def step(
        self,
        x_token: torch.Tensor,
        memory_state: Optional[torch.Tensor] = None,
        prev_role_state: Optional[torch.Tensor] = None,
        prev_x_state: Optional[torch.Tensor] = None,
        return_step_states: bool = False,
    ):
        """
        Single-token O(1) HRR step that mirrors forward() exactly at t=0 and across all System-2 loops.
        When return_step_states=True (used by HoloMambaBlock.step), relies exclusively on explicit
        prev_role_state / prev_x_state from the per-loop block cache so recurrent loops never overwrite each other.
        """
        if x_token.dim() == 2:
            x_token = x_token.unsqueeze(1)
        b = x_token.size(0)
        k = self.num_slots
        dh = self.d_hrr
        orig_dtype = x_token.dtype

        role_curr_raw = self.proj_role(x_token).view(b, k, dh)
        query_raw = role_curr_raw + self.proj_query(x_token).view(b, k, dh)
        v_filler = self.proj_filler(x_token).float().view(b, 1, dh)

        z_role_curr = self._to_unit_complex(role_curr_raw)
        z_query = self._to_unit_complex(query_raw)

        if memory_state is None:
            memory_state = torch.zeros(b, k, dh, dtype=z_role_curr.dtype, device=x_token.device)
        else:
            memory_state = memory_state.to(z_role_curr.dtype)

        if return_step_states:
            role_ref = prev_role_state
            x_ref = prev_x_state
        else:
            role_ref = prev_role_state if prev_role_state is not None else self._last_step_role
            x_ref = prev_x_state if prev_x_state is not None else self._last_step_x

        if role_ref is None or x_ref is None or role_ref.size(0) != b:
            # Exact parity with forward() at token t=0 where x_prev = 0
            prev_x = torch.zeros_like(x_token)
            zero_role_raw = self.proj_role(prev_x).view(b, k, dh)
            prev_role = self._to_unit_complex(zero_role_raw)
        else:
            prev_role = role_ref
            prev_x = x_ref

        bound = prev_role * v_filler
        cos_sim = F.cosine_similarity(prev_x.float(), x_token.float(), dim=-1, eps=1e-5).clamp(-1.0, 1.0)
        novelty = (1.0 - cos_sim.pow(2)).view(b, 1, 1)

        write_gate = (
            novelty
            * torch.sigmoid(self.proj_slot_write(prev_x).float()).view(b, k, 1)
            * torch.sigmoid(self.proj_erase(x_token).float()).view(b, k, 1)
        )

        next_role = z_role_curr.detach()
        next_x = x_token.detach()
        if not return_step_states:
            self._last_step_role = next_role
            self._last_step_x = next_x

        new_mem = memory_state + write_gate * bound
        unbound_k = (new_mem * torch.conj(z_query)).real
        read_attn = F.softmax(self.proj_read_attn(x_token).float(), dim=-1).view(b, k, 1)
        retrieved = torch.sum(read_attn * unbound_k, dim=1)

        out = self.proj_out(self.out_norm(retrieved.to(orig_dtype))).unsqueeze(1)
        if return_step_states:
            return out, new_mem, next_role, next_x
        return out, new_mem

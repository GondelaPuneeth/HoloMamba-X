"""Fair untied Pure Mamba-2 + SWA (W=128) MQAR unblock test matching A* (2L untied RoPE) fixes & 5-stage curriculum."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HOLOMAMBA_FAST_SMOKE", "0")

REPO_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = Path(__file__).resolve().parent
OUT_DIR = REPO_DIR / "results" / "rtx5050"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(SCRIPTS_DIR))
import fix_transformer_mqar as ftm  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


ARCH_CONFIGS: Dict[str, Dict[str, Any]] = {
    "B_untied_8L_25M": {
        "n_layers": 8,
        "d_model": 192,
        "n_heads": 8,
        "d_ff": 704,
        "swa_pattern": "every_4",
        "swa_layers": [3, 7],
        "swa_window_size": 128,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "description": "8-layer untied Pure Mamba-2 + SWA (layers 3, 7; W=128) matched to ~25M params",
    },
    "B_untied_2L_25M": {
        "n_layers": 2,
        "d_model": 224,
        "n_heads": 7,
        "d_ff": 1152,
        "swa_pattern": "last",
        "swa_layers": [1],
        "swa_window_size": 128,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "description": "2-layer untied Pure Mamba-2 + SWA (layer 1; W=128) matching A* depth & width (d=224, h=7, ~25M params)",
    },
}


def fast_mamba2_forward(
    self: nn.Module,
    x: torch.Tensor,
    ssm_state: Optional[torch.Tensor] = None,
    conv_cache: Optional[torch.Tensor] = None,
    return_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Mathematically equivalent batched-matmul Mamba-2 SSD forward pass (~2.45x faster at S=1024)."""
    b, s, _ = x.shape
    h, p, n = self.n_heads, self.headdim, self.d_state
    orig_dtype = x.dtype

    proj = self.in_proj(x)
    z = proj[..., : self.d_inner]
    conv_in = proj[..., self.d_inner : self.d_inner + self.d_conv_ch].transpose(1, 2)
    dt_raw = proj[..., self.d_inner + self.d_conv_ch :]

    if conv_cache is None:
        conv_cache = torch.zeros(b, self.d_conv_ch, self.d_conv - 1, device=x.device, dtype=orig_dtype)
    else:
        conv_cache = conv_cache.to(device=x.device, dtype=orig_dtype)

    conv_padded = torch.cat([conv_cache, conv_in], dim=-1)
    conv_out = F.conv1d(conv_padded, self.conv1d.weight, self.conv1d.bias, groups=self.d_conv_ch)
    conv_out = F.silu(conv_out).transpose(1, 2)
    new_conv_cache = conv_padded[:, :, -(self.d_conv - 1) :].detach() if return_state else None

    x_in = conv_out[..., : self.d_inner].view(b, s, h, p).float()
    B_mat = conv_out[..., self.d_inner : self.d_inner + h * n].view(b, s, h, n).float()
    C_mat = conv_out[..., self.d_inner + h * n :].view(b, s, h, n).float()

    dt = F.softplus(dt_raw.float() + self.dt_bias.float())
    A = -torch.exp(self.A_log.float())
    dA = torch.exp(dt * A.view(1, 1, h)).clamp(min=1e-4, max=0.9995)

    state = (
        torch.zeros(b, h, p, n, device=x.device, dtype=torch.float32)
        if ssm_state is None
        else ssm_state.float()
    )

    if s == 1:
        state = dA[:, 0].view(b, h, 1, 1) * state + dt[:, 0].view(b, h, 1, 1) * (
            x_in[:, 0].unsqueeze(-1) @ B_mat[:, 0].unsqueeze(-2)
        )
        y = (state @ C_mat[:, 0].unsqueeze(-1)).squeeze(-1) + self.D.float().view(1, h, p) * x_in[:, 0]
        y_seq = y.unsqueeze(1)
    else:
        c = min(self.chunk_size, s)
        pad = (c - (s % c)) % c
        if pad:
            x_in_p = F.pad(x_in, (0, 0, 0, 0, 0, pad))
            B_p = F.pad(B_mat, (0, 0, 0, 0, 0, pad))
            C_p = F.pad(C_mat, (0, 0, 0, 0, 0, pad))
            dt_p = F.pad(dt, (0, 0, 0, pad))
            dA_p = F.pad(dA, (0, 0, 0, pad), value=1.0)
        else:
            x_in_p, B_p, C_p, dt_p, dA_p = x_in, B_mat, C_mat, dt, dA

        n_chunks = x_in_p.size(1) // c
        x_h = x_in_p.view(b, n_chunks, c, h, p).permute(0, 1, 3, 2, 4)
        B_h = B_p.view(b, n_chunks, c, h, n).permute(0, 1, 3, 2, 4)
        C_h = C_p.view(b, n_chunks, c, h, n).permute(0, 1, 3, 2, 4)
        dt_h = dt_p.view(b, n_chunks, c, h).permute(0, 1, 3, 2)
        log_dA = torch.log(dA_p.view(b, n_chunks, c, h).permute(0, 1, 3, 2))
        L_cum = torch.cumsum(log_dA, dim=-1)

        diff = L_cum.unsqueeze(-1) - L_cum.unsqueeze(-2)
        cache_key = (c, str(x.device))
        causal = getattr(self, "_causal_cache", {}).get(cache_key)
        if causal is None:
            causal = torch.tril(torch.ones(c, c, device=x.device, dtype=torch.bool)).view(1, 1, 1, c, c)
            self._causal_cache = {cache_key: causal}
        M = torch.where(causal, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))

        cb = torch.matmul(C_h, B_h.transpose(-1, -2)) * M
        y_intra = torch.matmul(cb, x_h * dt_h.unsqueeze(-1))

        decay_to_end = torch.exp((L_cum[..., -1:] - L_cum).clamp(max=0.0))
        x_scaled = x_h * (dt_h * decay_to_end).unsqueeze(-1)
        chunk_states = torch.matmul(x_scaled.transpose(-1, -2), B_h)
        chunk_decay = torch.exp(L_cum[..., -1]).view(b, n_chunks, h, 1, 1)
        decay_from_start = torch.exp(L_cum).unsqueeze(-1)

        if n_chunks == 1:
            y_inter = torch.matmul(C_h[:, 0], state.transpose(-1, -2)) * decay_from_start[:, 0]
            y_seq = (y_intra[:, 0] + y_inter).permute(0, 2, 1, 3)[:, :s] + self.D.float().view(
                1, 1, h, p
            ) * x_in
            state = chunk_decay[:, 0] * state + chunk_states[:, 0]
        else:
            all_states = []
            for ci in range(n_chunks):
                all_states.append(state)
                state = chunk_decay[:, ci] * state + chunk_states[:, ci]
            prev_states = torch.stack(all_states, dim=1)
            y_inter = torch.matmul(C_h, prev_states.transpose(-1, -2)) * decay_from_start
            y_seq = (y_intra + y_inter).permute(0, 1, 3, 2, 4).reshape(b, n_chunks * c, h, p)[:, :s]
            y_seq = y_seq + self.D.float().view(1, 1, h, p) * x_in

    y_gated = y_seq.to(orig_dtype).reshape(b, s, self.d_inner) * F.silu(z)
    out = self.out_proj(self.out_norm(y_gated))
    return out, (state.detach() if return_state else None), new_conv_cache


class UntiedMamba2SWALM(nn.Module):
    """Untied Pure Mamba-2 + SWA language model supporting forward_hidden, parallel forward, and O(1) step()."""

    def __init__(self, ns: Dict[str, Any], cfg: Dict[str, Any], vocab_size: int = 50257):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        self.embed_scale = 1.0

        self.embed = nn.Embedding(vocab_size, self.d_model)
        self.layers = nn.ModuleList(
            [
                ns["HoloMambaBlock"](
                    self.d_model,
                    d_ff=int(cfg["d_ff"]),
                    d_state=int(cfg["d_state"]),
                    d_conv=int(cfg["d_conv"]),
                    expand=int(cfg["expand"]),
                    n_heads=int(cfg["n_heads"]),
                    use_hrr=False,
                    use_decay=False,
                    has_swa=(i in cfg["swa_layers"]),
                    swa_window_size=int(cfg["swa_window_size"]),
                )
                for i in range(self.n_layers)
            ]
        )
        self.final_norm = ns["RMSNorm"](self.d_model)
        self.lm_head = nn.Linear(self.d_model, vocab_size, bias=False)
        self._init_weights()
        for blk in self.layers:
            blk.ssm.forward = types.MethodType(fast_mamba2_forward, blk.ssm)

    def _init_weights(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)
            nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.02)
            for mod in self.modules():
                if isinstance(mod, nn.Linear) and mod is not self.lm_head:
                    nn.init.normal_(mod.weight, mean=0.0, std=0.02)
            rstd = 0.02 / math.sqrt(2 * self.n_layers)
            for blk in self.layers:
                nn.init.normal_(blk.ssm.out_proj.weight, mean=0.0, std=rstd)
                nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=rstd)
                if blk.has_swa:
                    nn.init.normal_(blk.swa.out_proj.weight, mean=0.0, std=rstd)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_state: bool = False,
        last_token_only: bool = False,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        x = self.embed(input_ids) * self.embed_scale
        new_states: Optional[List[Dict[str, Any]]] = [] if return_state else None
        for i, layer in enumerate(self.layers):
            st_i = states[i] if states is not None else None
            x, new_st = layer(
                x, block_state=st_i, return_state=return_state, detach_state=detach_state
            )
            if return_state and new_states is not None:
                new_states.append(new_st)
        h = self.final_norm(x[:, -1:, :] if last_token_only else x)
        return h, new_states

    def forward(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_state: bool = False,
        last_token_only: bool = False,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        h, new_states = self.forward_hidden(
            input_ids,
            states=states,
            return_state=return_state,
            last_token_only=last_token_only,
            detach_state=detach_state,
        )
        return self.lm_head(h), new_states

    @torch.no_grad()
    def step(
        self, token_id: torch.Tensor, states: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        return self.forward(token_id, states=states, return_state=True)


def run_self_checks(ns: Dict[str, Any], device: torch.device) -> Dict[str, int]:
    param_counts: Dict[str, int] = {}
    for arch_name, cfg in ARCH_CONFIGS.items():
        ns["set_seed"](42)
        m = UntiedMamba2SWALM(ns, cfg, vocab_size=ns["CONFIG"]["vocab_size"]).to(device)
        n_params = sum(p.numel() for p in m.parameters())
        param_counts[arch_name] = n_params

        assert m.embed.weight.data_ptr() != m.lm_head.weight.data_ptr(), "lm_head must be untied"
        ids = torch.randint(0, 1000, (1, 37), device=device)

        m.train()
        logits_tr, _ = m(ids)
        loss_tr = F.cross_entropy(logits_tr[:, :-1].reshape(-1, m.vocab_size), ids[:, 1:].reshape(-1))
        loss_tr.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

        m.eval()
        prev_m, prev_c = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:
            with torch.no_grad():
                h, _ = m.forward_hidden(ids)
                mk = torch.zeros_like(ids, dtype=torch.bool)
                mk[:, -5:] = True
                diff_mask = float((m.lm_head(h)[mk] - m.lm_head(h[mk])).abs().max().item())
                assert diff_mask < 1e-5, f"Masked lm_head diff={diff_mask}"

                logits_par, _ = m(ids, return_state=True)
                st = None
                step_logits = []
                for t in range(ids.size(1)):
                    lt, st = m.step(ids[:, t : t + 1], states=st)
                    step_logits.append(lt)
                max_diff = float(
                    (logits_par.float() - torch.cat(step_logits, dim=1).float()).abs().max().item()
                )
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_m
            torch.backends.cudnn.allow_tf32 = prev_c
        assert max_diff < 1e-4, f"Step parity diff={max_diff} for {arch_name}"
        print(
            f"[SELF-CHECK PASS] {arch_name:<16s} params={n_params:,} ({(n_params-25e6)/25e6*100:+.2f}% vs 25M) "
            f"| masked_lm_diff={diff_mask:.1e} | step_parity={max_diff:.2e}",
            flush=True,
        )
        del m
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return param_counts


@torch.no_grad()
def eval_mqar_grid_masked(model: UntiedMamba2SWALM, ns: Dict[str, Any]) -> Tuple[Dict[str, Dict[str, float]], float]:
    """Exact notebook eval_mqar_grid using sliced lm_head(h[mask]) for 10x faster vocab projection."""
    model.eval()
    cfg = ns["CONFIG"]
    device = ns["DEVICE"]
    amp_dtype = ns["AMP_DTYPE"]
    min_eval_gap = cfg["swa_window_size"] + 32
    grid: Dict[str, Dict[str, float]] = {}

    for s_len in cfg["mqar_eval_seq_lens"]:
        grid[str(s_len)] = {}
        for n_kv in cfg["mqar_eval_kv_pairs"]:
            if 4 * n_kv + min_eval_gap > s_len:
                continue
            correct, total = 0, 0
            bs = 4 if s_len <= 1024 else (2 if s_len <= 2048 else 1)
            n_batches = cfg["mqar_eval_batches"] * (2 if s_len >= 4096 else 1)
            for _ in range(n_batches):
                xb, yb = ftm.vec_mqar_batch(bs, s_len, n_kv, min_gap=min_eval_gap, overwrite_frac=0.0, device=device)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    h, _ = model.forward_hidden(xb)
                    mask = yb != -100
                    logits_mk = model.lm_head(h[mask])
                correct += int((logits_mk.argmax(dim=-1) == yb[mask]).sum().item())
                total += int(mask.sum().item())
                del h, logits_mk, xb, yb
            grid[str(s_len)][str(n_kv)] = round(correct / max(1, total), 4)

    ov_correct, ov_total = 0, 0
    s_ov = cfg["mqar_overwrite_seq_len"]
    kv_ov = cfg["mqar_overwrite_kv"]
    for _ in range(cfg["mqar_eval_batches"] * 2):
        xb, yb = ftm.vec_mqar_batch(
            2, s_ov, kv_ov, min_gap=min_eval_gap, overwrite_frac=0.5, overwrite_updates=2, only_score_overwritten=True, device=device
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            h, _ = model.forward_hidden(xb)
            mask = yb != -100
            logits_mk = model.lm_head(h[mask])
        ov_correct += int((logits_mk.argmax(dim=-1) == yb[mask]).sum().item())
        ov_total += int(mask.sum().item())
        del h, logits_mk, xb, yb
    overwrite_acc = round(ov_correct / max(1, ov_total), 4)
    return grid, overwrite_acc


def compute_run_averages(grid: Dict[str, Dict[str, float]]) -> Tuple[Dict[str, float], Dict[str, float]]:
    full_by_s = {s: round(statistics.mean(list(grid[s].values())), 4) for s in ["512", "1024", "2048", "4096"]}
    lfl_by_s = {
        s: round(statistics.mean([grid[s][kv] for kv in ["16", "32", "64"]]), 4)
        for s in ["512", "1024", "2048", "4096"]
    }
    return full_by_s, lfl_by_s


def train_and_eval_b_untied(
    ns: Dict[str, Any], arch_name: str, seed: int, args: argparse.Namespace
) -> Dict[str, Any]:
    device = ns["DEVICE"]
    amp_dtype = ns["AMP_DTYPE"]
    use_scaler = ns["USE_SCALER"]
    cfg = ARCH_CONFIGS[arch_name]

    ns["set_seed"](seed)
    model = UntiedMamba2SWALM(ns, cfg, vocab_size=ns["CONFIG"]["vocab_size"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    lr = args.lr
    wd = args.wd
    betas = (0.9, 0.98)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    stages = [
        ("S64_KV4", 64, [4], 12, args.bs, 1, args.s64_kv4_steps, 0.0),
        ("S64_KV8", 64, [8], 12, args.bs, 1, 400, 0.0),
        ("S128_KV12", 128, [12], 24, args.bs, 1, 500, 0.0),
        ("S512_ramp", 512, [16, 32], 160, 16, 1, args.s512_steps, 0.33),
        ("S1024_ramp", 1024, [16, 32, 64], 160, 8, 2, args.s1024_steps, 0.33),
    ]

    t0 = time.time()
    model.train()
    g_step = 0
    stage_logs: List[Dict[str, Any]] = []

    for st_idx, (st_name, s_tr, kv_choices, gap_tr, bs_tr, ga_tr, max_steps, ov_rate) in enumerate(stages):
        ema_loss: Optional[float] = None
        ema_acc: Optional[float] = None
        streak97 = 0
        snapped = False
        steps_run = 0
        st_t0 = time.time()

        for step in range(1, max_steps + 1):
            g_step += 1
            steps_run = step
            if g_step <= args.warmup:
                lr_now = lr * (g_step / float(max(1, args.warmup)))
            elif st_idx == len(stages) - 1:
                prog = step / float(max(1, max_steps))
                lr_now = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            else:
                lr_now = lr
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            kv_tr = random.choice(kv_choices)
            ov_tr = 0.5 if (ov_rate > 0 and step % 3 == 0) else 0.0

            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            correct_cnt, total_cnt = 0, 0
            for _ in range(ga_tr):
                xb, yb = ftm.vec_mqar_batch(
                    bs_tr, s_tr, kv_tr, min_gap=gap_tr, overwrite_frac=ov_tr, device=device
                )
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                    h, _ = model.forward_hidden(xb)
                    mk = yb != -100
                    logits_mk = model.lm_head(h[mk])
                    loss = F.cross_entropy(logits_mk, yb[mk]) / ga_tr
                scaler.scale(loss).backward()
                loss_sum += float(loss.item())
                with torch.no_grad():
                    correct_cnt += int((logits_mk.argmax(dim=-1) == yb[mk]).sum().item())
                    total_cnt += int(mk.sum().item())
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            acc_val = correct_cnt / max(1, total_cnt)
            ema_loss = loss_sum if ema_loss is None else 0.9 * ema_loss + 0.1 * loss_sum
            ema_acc = acc_val if ema_acc is None else 0.9 * ema_acc + 0.1 * acc_val
            streak97 = streak97 + 1 if (ema_acc >= 0.97 and ema_loss < 0.15) else 0

            if step == 1 or step % 250 == 0 or step == max_steps:
                print(
                    f"  [{arch_name:<16s} s={seed}] {st_name:<10s} {step:4d}/{max_steps} "
                    f"| lr={lr_now:.1e} | ema_loss={ema_loss:.3f} | ema_acc={ema_acc*100:5.1f}% | {time.time()-t0:.1f}s",
                    flush=True,
                )

            if st_idx < len(stages) - 1 and step >= 200 and streak97 >= args.advance_patience:
                snapped = True
                print(
                    f"  [{arch_name:<16s} s={seed}] {st_name:<10s} snapped>97% at step {step} ({time.time()-t0:.1f}s) -> advancing",
                    flush=True,
                )
                break

        stage_logs.append(
            {
                "stage": st_name,
                "seq_len": s_tr,
                "kv_choices": kv_choices,
                "min_gap": gap_tr,
                "batch_size": bs_tr,
                "grad_accum": ga_tr,
                "overwrite_prob": ov_rate,
                "steps_run": steps_run,
                "max_steps": max_steps,
                "snapped": snapped,
                "final_ema_loss": round(float(ema_loss or 0.0), 4),
                "final_ema_acc": round(float(ema_acc or 0.0), 4),
                "stage_sec": round(time.time() - st_t0, 1),
            }
        )

    train_sec = round(time.time() - t0, 1)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    eval_t0 = time.time()
    grid, ov_acc = eval_mqar_grid_masked(model, ns)
    eval_sec = round(time.time() - eval_t0, 1)
    full_by_s, lfl_by_s = compute_run_averages(grid)

    print(
        f"  [{arch_name:<16s} s={seed}] GRID ({train_sec:.1f}s train + {eval_sec:.1f}s eval): "
        f"full={full_by_s} | KV[16,32,64]={lfl_by_s} | Ov={ov_acc*100:.2f}%",
        flush=True,
    )

    del opt, scaler, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": arch_name,
        "params": n_params,
        "seed": seed,
        "total_steps": g_step,
        "train_sec": train_sec,
        "eval_sec": eval_sec,
        "stage_logs": stage_logs,
        "grid": grid,
        "full_grid_mean_by_s": full_by_s,
        "kv16_32_64_mean_by_s": lfl_by_s,
        "overwrite_acc": ov_acc,
    }


def _stat_dict(vals: List[float]) -> Dict[str, Any]:
    return {
        "mean": round(statistics.mean(vals), 4),
        "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
        "n": len(vals),
    }


def summarize_arch_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    s_lens = ["512", "1024", "2048", "4096"]
    grid_by_s_kv: Dict[str, Dict[str, Any]] = {}
    full_mean_by_s: Dict[str, Any] = {}
    lfl_mean_by_s: Dict[str, Any] = {}

    for s in s_lens:
        grid_by_s_kv[s] = {}
        for kv in runs[0]["grid"][s].keys():
            grid_by_s_kv[s][kv] = _stat_dict([r["grid"][s][kv] for r in runs])
        full_mean_by_s[s] = _stat_dict([r["full_grid_mean_by_s"][s] for r in runs])
        lfl_mean_by_s[s] = _stat_dict([r["kv16_32_64_mean_by_s"][s] for r in runs])

    return {
        "n_seeds": len(runs),
        "seeds": [r["seed"] for r in runs],
        "params": runs[0]["params"],
        "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 1),
        "mean_total_steps": round(statistics.mean(r["total_steps"] for r in runs), 1),
        "grid_by_s_kv": grid_by_s_kv,
        "full_grid_mean_by_s": full_mean_by_s,
        "kv16_32_64_mean_by_s": lfl_mean_by_s,
        "overwrite_acc_s2048_kv32": _stat_dict([r["overwrite_acc"] for r in runs]),
    }


def build_reference_comparison() -> Dict[str, Any]:
    exp1_fixed_path = OUT_DIR / "exp1_transformer_fixed.json"
    metrics_path = OUT_DIR / "paper1_verified_metrics.json"
    d1 = json.loads(exp1_fixed_path.read_text(encoding="utf-8"))
    d2 = json.loads(metrics_path.read_text(encoding="utf-8"))

    ref_cohorts = {
        "A_Transformer_Fixed_2L_25M": (
            d1["configs"]["A_Transformer_Fixed_2L_25M"]["runs"],
            "RTX 5050 BF16 (3 seeds)",
        ),
        "A_Transformer_Fixed_2L_d256": (
            d1["configs"]["A_Transformer_Fixed_2L_d256"]["runs"],
            "RTX 5050 BF16 (3 seeds)",
        ),
        "C_HoloMamba_NoDecay_v3": (
            d2["exp1_mqar"]["v3_t4_fp16"]["raw_runs"]["C_HoloMamba_NoDecay"],
            "Kaggle T4 FP16 v3 (2 seeds)",
        ),
        "D_HoloMamba_Decay_v3": (
            d2["exp1_mqar"]["v3_t4_fp16"]["raw_runs"]["D_HoloMamba_Decay"],
            "Kaggle T4 FP16 v3 (2 seeds)",
        ),
        "B_PureMamba2_SWA_v3_tied": (
            d2["exp1_mqar"]["v3_t4_fp16"]["raw_runs"]["B_PureMamba2_SWA"],
            "Kaggle T4 FP16 v3 (2 seeds)",
        ),
    }

    like_for_like = {}
    for name, (runs, hw) in ref_cohorts.items():
        full_by_s, lfl_by_s = {}, {}
        for s in ["512", "1024", "2048", "4096"]:
            full_vals = [statistics.mean(list(r["grid"][s].values())) for r in runs]
            lfl_vals = [statistics.mean([r["grid"][s][kv] for kv in ["16", "32", "64"]]) for r in runs]
            full_by_s[s] = _stat_dict(full_vals)
            lfl_by_s[s] = _stat_dict(lfl_vals)
        ovs = [r["overwrite_acc"] for r in runs]
        like_for_like[name] = {
            "cohort": hw,
            "full_grid_mean_by_s": full_by_s,
            "kv16_32_64_mean_by_s": lfl_by_s,
            "overwrite_acc_s2048_kv32": _stat_dict(ovs),
        }

    a_star_training_protocol = {
        "note": "exp1_transformer_fixed.json records aggregate run metrics; exact training curriculum and per-stage distractor gaps/overwrites are specified in fix_transformer_mqar.py and realized stage counts below come directly from the RTX 5050 training logs (task-1101, task-1180).",
        "optimizer": "AdamW(lr=5e-4, betas=(0.9, 0.98), weight_decay=0.0, warmup_steps=40, grad_clip=1.0)",
        "stages": [
            {"stage": "S64_KV4", "seq_len": 64, "kv": [4], "min_gap": 12, "bs": 32, "ga": 1, "max_steps": 1600, "overwrite_prob": 0.0},
            {"stage": "S64_KV8", "seq_len": 64, "kv": [8], "min_gap": 12, "bs": 32, "ga": 1, "max_steps": 400, "overwrite_prob": 0.0},
            {"stage": "S128_KV12", "seq_len": 128, "kv": [12], "min_gap": 24, "bs": 32, "ga": 1, "max_steps": 500, "overwrite_prob": 0.0},
            {"stage": "S512_ramp", "seq_len": 512, "kv": [16, 32], "min_gap": 160, "bs": 16, "ga": 1, "max_steps": 600, "overwrite_prob": 0.33, "overwrite_detail": "ov_frac=0.5 on step%3==0, overwrite_updates=1"},
            {"stage": "S1024_ramp", "seq_len": 1024, "kv": [16, 32, 64], "min_gap": 160, "bs": 8, "ga": 2, "max_steps": 600, "overwrite_prob": 0.33, "overwrite_detail": "ov_frac=0.5 on step%3==0, overwrite_updates=1, cosine decay lr->0.1*lr"},
        ],
        "realized_stage_steps_from_rtx5050_logs": {
            "A_Transformer_Fixed_2L_25M": {
                "seed_42": {"S64_KV4": 1412, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2612},
                "seed_1337": {"S64_KV4": 884, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2084},
                "seed_2025": {"S64_KV4": 1564, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2764},
            },
            "A_Transformer_Fixed_2L_d256": {
                "seed_42": {"S64_KV4": 1397, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2597},
                "seed_1337": {"S64_KV4": 1194, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2394},
                "seed_2025": {"S64_KV4": 1135, "S64_KV8": 200, "S128_KV12": 200, "S512_ramp": 200, "S1024_ramp": 600, "total": 2335},
            },
        },
    }
    return {"a_star_training_protocol": a_star_training_protocol, "like_for_like_comparison": like_for_like}


def write_payload(payload: Dict[str, Any]) -> None:
    text = json.dumps(payload, indent=2)
    (OUT_DIR / "exp1_mamba2_untied_unblock.json").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archs", type=str, default="B_untied_8L_25M,B_untied_2L_25M")
    parser.add_argument("--seeds", type=str, default="42,1337,2025")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--s64_kv4_steps", type=int, default=1600)
    parser.add_argument("--s512_steps", type=int, default=600)
    parser.add_argument("--s1024_steps", type=int, default=600)
    parser.add_argument("--advance_patience", type=int, default=40)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--self_check_only", action="store_true")
    args = parser.parse_args()

    ns = ftm.load_notebook_core()
    param_counts = run_self_checks(ns, ns["DEVICE"])
    if args.self_check_only:
        return

    archs = [a.strip() for a in args.archs.split(",") if a.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    ref = build_reference_comparison()
    all_runs: Dict[str, List[Dict[str, Any]]] = {a: [] for a in ARCH_CONFIGS}
    out_file = OUT_DIR / "exp1_mamba2_untied_unblock.json"
    if args.resume and out_file.exists():
        prev = json.loads(out_file.read_text(encoding="utf-8"))
        for k, runs in prev.get("b_untied_runs", {}).items():
            if k in all_runs:
                all_runs[k] = list(runs)
        print(
            f"[RESUME] Loaded existing runs: { {k: [r['seed'] for r in v] for k, v in all_runs.items()} }",
            flush=True,
        )

    summaries: Dict[str, Any] = {
        k: summarize_arch_runs(v) for k, v in all_runs.items() if v
    }

    for arch_name in archs:
        done_seeds = {r["seed"] for r in all_runs[arch_name]}
        for seed in seeds:
            if seed in done_seeds:
                print(f"[RESUME] Skipping completed {arch_name} seed={seed}", flush=True)
                continue
            print(f"\n=== Running {arch_name} | seed={seed} ===", flush=True)
            res = train_and_eval_b_untied(ns, arch_name, seed, args)
            all_runs[arch_name].append(res)
            all_runs[arch_name].sort(key=lambda r: seeds.index(r["seed"]) if r["seed"] in seeds else r["seed"])
            summaries[arch_name] = summarize_arch_runs(all_runs[arch_name])
            payload = {
                "hardware": "NVIDIA GeForce RTX 5050 Laptop GPU (8 GB, AMP BF16)",
                "protocol": "Exact A* (A_Transformer_Fixed) optimizer, residual scaling, untied sliced lm_head, and 5-stage curriculum",
                "config": vars(args),
                "arch_specs": {k: {**ARCH_CONFIGS[k], "params": param_counts[k]} for k in ARCH_CONFIGS},
                "b_untied_summary": summaries,
                "b_untied_runs": all_runs,
                **ref,
            }
            write_payload(payload)

    print("\n================ B_UNTIED SUMMARY TABLE (3 SEEDS) ================", flush=True)
    for arch_name, s in summaries.items():
        kv_str = " | ".join(
            f"S={sl}: {s['kv16_32_64_mean_by_s'][sl]['mean']*100:.2f}±{s['kv16_32_64_mean_by_s'][sl]['std']*100:.2f}%"
            for sl in ["512", "1024", "2048", "4096"]
        )
        full_str = " | ".join(
            f"S={sl}: {s['full_grid_mean_by_s'][sl]['mean']*100:.2f}±{s['full_grid_mean_by_s'][sl]['std']*100:.2f}%"
            for sl in ["512", "1024", "2048", "4096"]
        )
        ov = s["overwrite_acc_s2048_kv32"]
        print(f"{arch_name} ({s['params']:,} params, mean_steps={s['mean_total_steps']}, mean_sec={s['mean_train_sec']}s):")
        print(f"  Full grid     : {full_str} | Ov={ov['mean']*100:.2f}±{ov['std']*100:.2f}%")
        print(f"  KV=[16,32,64] : {kv_str}")
    print(f"\nSaved JSON to: {OUT_DIR / 'exp1_mamba2_untied_unblock.json'}", flush=True)


if __name__ == "__main__":
    main()

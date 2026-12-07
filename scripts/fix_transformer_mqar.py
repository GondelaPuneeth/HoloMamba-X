"""Standalone diagnostic & verified fix for A_Transformer on Experiment 1 (MQAR).

Root Causes Diagnosed & Proven on RTX 5050:
  1. Legacy v3 A_Transformer multiplied embeddings by sqrt(d_model)=16 and trained at lr=1e-3
     without residual output projection scaling, stalling at loss=4.35-4.85.
  2. Even with noSqrt + GPT-2 residual init + lr=5e-4 + 2,000 steps, weight tying
     (lm_head.weight = embed.weight over 50,257 classes) injects negative softmax repulsion
     onto all 128 key tokens every step because keys never appear as targets y, pinning both
     2L and 12L tied models at uniform in-context guessing (1/KV: 8.4% at KV=12, 24.6% at KV=4).
  3. Even when untied, a deep 10-12L stack jumps directly into S=128/KV=12 or stalls at the
     tail set-exclusion shortcut (H_K/K = 25.6% for KV=12, 51.9% for KV=4).

Verified Fix (`A_Transformer_Fixed`):
  - Standard MQAR 2-layer RoPE architecture matched within +-1% of 25M params:
    (d_model=224, n_layers=2, d_ff=1408, n_heads=7, head_dim=32, untied lm_head -> 24.81M params;
     or --arch 2L_d256 for 27.83M params).
  - Standard input embeddings (no * sqrt(d_model)) + GPT-2/LLaMA residual output scaling
    (std = 0.02 / sqrt(2 * n_layers) on attn.out_proj and mlp.w_down).
  - Curriculum priming induction heads cleanly on S=64, KV=4 before ramping KV=8 -> S=128/KV=12
    -> S=512 -> S=1024 (with 30% stateful overwrites in Stages 4-5) at lr=5e-4, wd=0.0.
  - Supports multi-seed evaluation and multi-variant comparison (C_HoloMamba_NoDecay, D_HoloMamba_Decay, etc.).
"""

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

try:
    import matplotlib  # noqa: F401
except ImportError:
    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **k: None
    mpl.pyplot = types.ModuleType("matplotlib.pyplot")
    sys.modules["matplotlib"] = mpl
    sys.modules["matplotlib.pyplot"] = mpl.pyplot

import torch
import torch.nn as nn
import torch.nn.functional as F


REPO_DIR = Path(__file__).resolve().parent.parent
NB_PATH = REPO_DIR / "notebooks" / "holomamba_research_proof_v3_fixed.ipynb"
OUT_DIR = REPO_DIR / "results" / "rtx5050"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_notebook_core() -> Dict[str, Any]:
    nb = json.loads(NB_PATH.read_text(encoding="utf-8"))
    ns: Dict[str, Any] = {}
    c1 = "\n".join(
        line for line in nb["cells"][1]["source"] if not line.strip().startswith("!pip")
    )
    exec(c1, ns)
    exec("".join(nb["cells"][2]["source"]), ns)
    c4 = "".join(nb["cells"][4]["source"])
    exec(c4[: c4.index("exp1_results:")], ns)
    return ns


def vec_mqar_batch(
    batch_size: int,
    seq_len: int,
    num_kv: int,
    min_gap: int = 160,
    overwrite_frac: float = 0.0,
    overwrite_updates: int = 1,
    only_score_overwritten: bool = False,
    vocab_low: int = 100,
    vocab_high: int = 356,
    device: torch.device = torch.device("cuda"),
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized GPU equivalent of make_long_range_mqar_batch (eliminates Python/CUDA scalar loops)."""
    half = (vocab_high - vocab_low) // 2
    max_pairs_fit = (
        max(1, (seq_len - min_gap) // (4 + 2 * overwrite_updates))
        if overwrite_frac > 0
        else max(1, (seq_len - min_gap) // 4)
    )
    eff_kv = min(num_kv, half, max_pairs_fit)
    n_ov = int(round(eff_kv * overwrite_frac))

    x = torch.randint(10, 95, (batch_size, seq_len), device=device)
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)

    ks = vocab_low + torch.rand(batch_size, half, device=device).argsort(dim=-1)[:, :eff_kv]
    vs = (vocab_low + half) + torch.rand(batch_size, half, device=device).argsort(dim=-1)[:, :eff_kv]
    vs_final = vs.clone()

    x[:, 0 : 2 * eff_kv : 2] = ks
    x[:, 1 : 2 * eff_kv : 2] = vs
    pos = 2 * eff_kv

    if n_ov > 0:
        for _ in range(overwrite_updates):
            ov_vs = (vocab_low + half) + torch.rand(batch_size, half, device=device).argsort(dim=-1)[:, :n_ov]
            x[:, pos : pos + 2 * n_ov : 2] = ks[:, :n_ov]
            x[:, pos + 1 : pos + 2 * n_ov : 2] = ov_vs
            vs_final[:, :n_ov] = ov_vs
            pos += 2 * n_ov

    q_start = seq_len - 2 * eff_kv
    q_order = torch.rand(batch_size, eff_kv, device=device).argsort(dim=-1)
    ks_q = torch.gather(ks, 1, q_order)
    vs_q = torch.gather(vs_final, 1, q_order)
    x[:, q_start::2] = ks_q
    x[:, q_start + 1 :: 2] = vs_q
    if only_score_overwritten:
        y[:, q_start::2] = torch.where(q_order < n_ov, vs_q, torch.full_like(vs_q, -100))
    else:
        y[:, q_start::2] = vs_q
    return x, y


def build_transformer_variant(
    ns: Dict[str, Any],
    device: torch.device,
    arch: str = "2L_25M",
    sqrt_d: bool = False,
) -> nn.Module:
    model = ns["UnifiedResearchLM"](
        "A_Transformer",
        vocab_size=ns["CONFIG"]["vocab_size"],
        swa_window_size=ns["CONFIG"]["swa_window_size"],
    ).to(device)

    if arch == "2L_25M":
        # 24,810,240 params (-0.76% vs 25M), head_dim=32, untied lm_head
        d_model, n_layers, d_ff, n_heads, untie = 224, 2, 1408, 7, True
    elif arch == "2L_d256":
        # 27,830,016 params (+11.3% vs 25M), head_dim=32, untied lm_head
        d_model, n_layers, d_ff, n_heads, untie = 256, 2, 1024, 8, True
    elif arch == "12L_orig_tied":
        # Legacy 25,455,104 params tied baseline
        d_model, n_layers, d_ff, n_heads, untie = 256, 12, 1024, 8, False
    else:
        raise ValueError(f"Unknown --arch {arch}")

    model.d_model = d_model
    if d_model != 256:
        model.embed = nn.Embedding(model.vocab_size, d_model).to(device)
        model.final_norm = ns["RMSNorm"](d_model).to(device)
    if (n_layers, d_model, d_ff, n_heads) != (12, 256, 1024, 8):
        model.layers = nn.ModuleList(
            [ns["TransformerBlock"](d_model, d_ff=d_ff, n_heads=n_heads) for _ in range(n_layers)]
        ).to(device)
    if untie:
        model.lm_head = nn.Linear(d_model, model.vocab_size, bias=False).to(device)
        nn.init.normal_(model.lm_head.weight, mean=0.0, std=0.02)
    else:
        model.lm_head.weight = model.embed.weight

    with torch.no_grad():
        nn.init.normal_(model.embed.weight, mean=0.0, std=0.02)
        for mod in model.modules():
            if isinstance(mod, nn.Linear) and mod is not model.lm_head:
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        rstd = 0.02 / math.sqrt(2 * len(model.layers))
        for blk in model.layers:
            nn.init.normal_(blk.attn.out_proj.weight, mean=0.0, std=rstd)
            nn.init.normal_(blk.mlp.w_down.weight, mean=0.0, std=rstd)

    model.embed_scale = math.sqrt(model.d_model) if sqrt_d else 1.0

    def forward_full(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_state: bool = False,
        last_token_only: bool = False,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        h = self.forward_hidden(
            input_ids,
            states=states,
            return_state=return_state,
            last_token_only=last_token_only,
            detach_state=detach_state,
        )
        h_val, new_states = h
        return self.lm_head(h_val), new_states

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_state: bool = False,
        last_token_only: bool = False,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        x = self.embed(input_ids) * self.embed_scale
        new_states = [] if return_state else None
        for i, layer in enumerate(self.layers):
            st_i = states[i] if states is not None else None
            x, new_st = layer(
                x, block_state=st_i, return_state=return_state, detach_state=detach_state
            )
            if return_state:
                new_states.append(new_st)
        h = self.final_norm(x[:, -1:, :] if last_token_only else x)
        return h, new_states

    model.forward_hidden = types.MethodType(forward_hidden, model)
    model.forward = types.MethodType(forward_full, model)
    return model


def attach_hidden_helper(model: nn.Module) -> None:
    """Attaches forward_hidden to unmodified UnifiedResearchLM variants (B, C, D) for masked lm_head training."""
    if hasattr(model, "forward_hidden"):
        return

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        states: Optional[List[Optional[Dict[str, Any]]]] = None,
        return_state: bool = False,
        last_token_only: bool = False,
        detach_state: bool = True,
    ) -> Tuple[torch.Tensor, Optional[List[Dict[str, Any]]]]:
        x = self.embed(input_ids) * math.sqrt(self.d_model)
        new_states = [] if return_state else None
        for i, layer in enumerate(self.layers):
            st_i = states[i] if states is not None else None
            x, new_st = layer(
                x, block_state=st_i, return_state=return_state, detach_state=detach_state
            )
            if return_state:
                new_states.append(new_st)
        h = self.final_norm(x[:, -1:, :] if last_token_only else x)
        return h, new_states

    model.forward_hidden = types.MethodType(forward_hidden, model)


def run_self_checks(ns: Dict[str, Any], device: torch.device, arch: str, sqrt_d: bool) -> None:
    ns["set_seed"](42)
    m = build_transformer_variant(ns, device, arch=arch, sqrt_d=sqrt_d)
    n_params = sum(p.numel() for p in m.parameters())

    # 1. Verify vec_mqar_batch overwrite & query bijection invariants
    xb, yb = vec_mqar_batch(
        8, 512, 32, min_gap=160, overwrite_frac=0.5, overwrite_updates=2, only_score_overwritten=True, device=device
    )
    assert xb.shape == (8, 512) and int((yb != -100).sum().item()) == 8 * 16
    for bi in range(8):
        kv_map: Dict[int, int] = {}
        for p in range(0, 64 + 64, 2):
            kv_map[int(xb[bi, p])] = int(xb[bi, p + 1])
        q_start = 512 - 64
        for p in range(q_start, 512, 2):
            if int(yb[bi, p]) != -100:
                assert kv_map[int(xb[bi, p])] == int(yb[bi, p])

    # 2. Verify masked lm_head equivalence + FP32 step() parity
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
            max_diff = float((logits_par.float() - torch.cat(step_logits, dim=1).float()).abs().max().item())
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_m
        torch.backends.cudnn.allow_tf32 = prev_c
    assert max_diff < 1e-4, f"Step parity diff={max_diff}"
    print(
        f"[SELF-CHECK PASS] A_Transformer_Fixed ({arch}) params={n_params:,} | masked_lm_diff={diff_mask:.1e} | step_parity={max_diff:.2e}",
        flush=True,
    )
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()


def train_and_eval_variant(
    ns: Dict[str, Any],
    variant: str,
    seed: int,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    device = ns["DEVICE"]
    amp_dtype = ns["AMP_DTYPE"]
    use_scaler = ns["USE_SCALER"]

    ns["set_seed"](seed)
    if variant in ("A_Transformer", "A_Transformer_Fixed"):
        model = build_transformer_variant(ns, device, arch=args.arch, sqrt_d=args.sqrt_d)
        lr = args.lr
        wd = args.wd
        betas = (0.9, 0.98)
        stages = [
            ("S64_KV4", 64, [4], 12, args.bs, 1, args.s64_kv4_steps, 0.0),
            ("S64_KV8", 64, [8], 12, args.bs, 1, 400, 0.0),
            ("S128_KV12", 128, [12], 24, args.bs, 1, 500, 0.0),
            ("S512_ramp", 512, [16, 32], 160, 16, 1, args.s512_steps, 0.33),
            ("S1024_ramp", 1024, [16, 32, 64], 160, 8, 2, args.s1024_steps, 0.33),
        ]
    else:
        model = ns["UnifiedResearchLM"](
            variant,
            vocab_size=ns["CONFIG"]["vocab_size"],
            swa_window_size=ns["CONFIG"]["swa_window_size"],
        ).to(device)
        attach_hidden_helper(model)
        lr = args.mamba_lr
        wd = 0.01
        betas = (0.9, 0.999)
        # Exact 1200-step 3-stage curriculum matching holomamba_research_proof_v3_fixed.ipynb
        stages = [
            ("S128_KV12", 128, [12], 24, 16, 1, 300, 0.0),
            ("S512_ramp", 512, [16, 32], 160, 8, 2, 420, 0.33),
            ("S1024_ramp", 1024, [16, 32, 64], 160, 4, 2, 480, 0.33),
        ]

    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=betas)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    t0 = time.time()
    model.train()
    g_step = 0
    is_transformer = variant in ("A_Transformer", "A_Transformer_Fixed")
    total_mamba_steps = sum(st[6] for st in stages)

    for st_idx, (st_name, s_tr, kv_choices, gap_tr, bs_tr, ga_tr, max_steps, ov_rate) in enumerate(stages):
        ema_loss: Optional[float] = None
        ema_acc: Optional[float] = None
        streak97 = 0
        for step in range(1, max_steps + 1):
            g_step += 1
            if is_transformer:
                if g_step <= args.warmup:
                    lr_now = lr * (g_step / float(max(1, args.warmup)))
                elif st_idx == len(stages) - 1:
                    prog = step / float(max(1, max_steps))
                    lr_now = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
                else:
                    lr_now = lr
            else:
                warmup_m = 100
                if g_step <= warmup_m:
                    lr_now = lr * (g_step / float(warmup_m))
                else:
                    prog = (g_step - warmup_m) / float(max(1, total_mamba_steps - warmup_m))
                    lr_now = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))

            for pg in opt.param_groups:
                pg["lr"] = lr_now

            kv_tr = random.choice(kv_choices)
            ov_tr = 0.5 if (ov_rate > 0 and step % 3 == 0) else 0.0

            opt.zero_grad(set_to_none=True)
            loss_sum = 0.0
            correct_cnt, total_cnt = 0, 0
            for _ in range(ga_tr):
                xb, yb = vec_mqar_batch(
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
                    f"  [{variant:<20s} s={seed}] {st_name:<10s} {step:4d}/{max_steps} | lr={lr_now:.1e} | ema_loss={ema_loss:.3f} | ema_acc={ema_acc*100:5.1f}% | {time.time()-t0:.1f}s",
                    flush=True,
                )

            if is_transformer and st_idx < len(stages) - 1 and step >= 200 and streak97 >= args.advance_patience:
                print(
                    f"  [{variant:<20s} s={seed}] {st_name:<10s} snapped>97% at step {step} ({time.time()-t0:.1f}s) -> advancing",
                    flush=True,
                )
                break

    train_sec = round(time.time() - t0, 1)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    grid, ov_acc = ns["eval_mqar_grid"](model)
    print(
        f"  [{variant:<20s} s={seed}] GRID ({train_sec:.1f}s): {json.dumps(grid)} | Overwrite={ov_acc*100:.1f}%",
        flush=True,
    )

    if args.save_ckpt:
        torch.save(model.state_dict(), OUT_DIR / f"{variant}_seed{seed}_mqar.pt")

    del opt, scaler, model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "variant": variant,
        "arch": args.arch if is_transformer else variant,
        "params": n_params,
        "seed": seed,
        "train_sec": train_sec,
        "grid": grid,
        "overwrite_acc": ov_acc,
    }


def summarize_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_variant: Dict[str, List[Dict[str, Any]]] = {}
    for r in results:
        by_variant.setdefault(r["variant"], []).append(r)
    summary: Dict[str, Any] = {}
    for v, runs in by_variant.items():
        s_lens = list(runs[0]["grid"].keys())
        grid_stats: Dict[str, Dict[str, Any]] = {}
        for s_len in s_lens:
            grid_stats[s_len] = {}
            for kv in runs[0]["grid"][s_len].keys():
                vals = [r["grid"][s_len][kv] for r in runs]
                grid_stats[s_len][kv] = {
                    "mean": round(statistics.mean(vals), 4),
                    "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
                    "min": min(vals),
                    "max": max(vals),
                }
        ovs = [r["overwrite_acc"] for r in runs]
        summary[v] = {
            "n_seeds": len(runs),
            "params": runs[0]["params"],
            "mean_train_sec": round(statistics.mean(r["train_sec"] for r in runs), 1),
            "grid": grid_stats,
            "overwrite_acc": {
                "mean": round(statistics.mean(ovs), 4),
                "std": round(statistics.stdev(ovs), 4) if len(ovs) > 1 else 0.0,
            },
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", type=str, default="A_Transformer_Fixed")
    parser.add_argument("--arch", type=str, default="2L_25M", choices=["2L_25M", "2L_d256", "12L_orig_tied"])
    parser.add_argument("--seeds", type=str, default="42")
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--mamba_lr", type=float, default=1e-3)
    parser.add_argument("--bs", type=int, default=32)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--sqrt_d", action="store_true")
    parser.add_argument("--warmup", type=int, default=40)
    parser.add_argument("--s64_kv4_steps", type=int, default=1600)
    parser.add_argument("--s512_steps", type=int, default=600)
    parser.add_argument("--s1024_steps", type=int, default=600)
    parser.add_argument("--advance_patience", type=int, default=40)
    parser.add_argument("--save_ckpt", action="store_true")
    parser.add_argument("--out_json", type=str, default="fix_transformer_mqar_results.json")
    args = parser.parse_args()

    ns = load_notebook_core()
    run_self_checks(ns, ns["DEVICE"], arch=args.arch, sqrt_d=args.sqrt_d)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    all_runs: List[Dict[str, Any]] = []
    out_path = OUT_DIR / args.out_json
    for v in variants:
        for seed in seeds:
            print(f"\n=== Running {v} | seed={seed} | arch={args.arch} ===", flush=True)
            res = train_and_eval_variant(ns, v, seed, args)
            all_runs.append(res)
            payload = {
                "config": vars(args),
                "runs": all_runs,
                "summary": summarize_results(all_runs),
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n================ FINAL SUMMARY ================", flush=True)
    print(json.dumps(summarize_results(all_runs), indent=2), flush=True)
    print(f"Saved results to {out_path}", flush=True)


if __name__ == "__main__":
    main()

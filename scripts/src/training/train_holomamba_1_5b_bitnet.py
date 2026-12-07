"""
src/training/train_holomamba_1_5b_bitnet.py
Least-GPU Trainer & Shared Primitives for HoloMamba-X BitNet.
Supports 1.5B (4.5B Effective Depth via System-2 K=4) on Kaggle 2x T4 (sharded)
or 420M / 150M on a single 8 GB RTX 5050 Laptop GPU using:
  - BitNet b1.58 ternary linear weights (cosine tau annealing 1.0 -> 0.0)
  - GaLore low-rank optimizer (rank=128) with fallback to 8-bit AdamW / AdamW
  - Native Tensor Core AMP (FP16 + GradScaler on cc < 8.0 T4; BF16 on cc >= 8.0)
  - Direct-on-device initialization, FP16 auto-pruning resume checkpoints, and packed .bitnet export
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.layers.bitnet_packed_reader import save_packed_bitnet_checkpoint
from src.model.holomamba_lm import HoloMambaLM
from src.training.holomamba_1_5b_datasets import (
    HoloMamba15BCurriculumDataset,
    build_subword_tokenizer,
)


STAGES: Tuple[str, ...] = ("primary_english", "secondary_graduate", "qwen_reasoning")

MODEL_PRESETS: Dict[str, Dict[str, object]] = {
    "1.5b": {
        "d_model": 2048,
        "num_encoder_layers": 4,
        "num_core_layers": 8,
        "num_decoder_layers": 4,
        "system2_loops": 4,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "num_hrr_slots": 64,
        "d_hrr": 64,
        "swa_layer_interval": 999,
        "use_bitlinear": True,
    },
    "420m": {
        "d_model": 1024,
        "num_encoder_layers": 3,
        "num_core_layers": 10,
        "num_decoder_layers": 3,
        "system2_loops": 4,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "num_hrr_slots": 32,
        "d_hrr": 64,
        "swa_layer_interval": 999,
        "use_bitlinear": True,
    },
    "150m": {
        "d_model": 768,
        "num_encoder_layers": 3,
        "num_core_layers": 6,
        "num_decoder_layers": 3,
        "system2_loops": 3,
        "d_state": 16,
        "d_conv": 4,
        "expand": 2,
        "num_hrr_slots": 32,
        "d_hrr": 64,
        "swa_layer_interval": 999,
        "use_bitlinear": True,
    },
}


def _build_least_gpu_optimizer(model: nn.Module, lr: float, weight_decay: float, galore_rank: int = 128):
    """Uses GaLoreAdamW8bit -> bitsandbytes AdamW8bit -> torch AdamW with explicit fallback logging."""
    galore_params, regular_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= galore_rank * 2 and "embed" not in name and "lm_head" not in name:
            galore_params.append(p)
        else:
            regular_params.append(p)

    try:
        from galore_torch import GaLoreAdamW8bit
        print(f"[Optimizer] GaLoreAdamW8bit (rank={galore_rank}, {len(galore_params)} low-rank matrices)")
        return GaLoreAdamW8bit(
            [
                {"params": regular_params},
                {"params": galore_params, "rank": galore_rank, "update_proj_gap": 200, "scale": 0.25, "proj_type": "std"},
            ],
            lr=lr,
            weight_decay=weight_decay,
        )
    except ImportError:
        pass
    except Exception as exc:
        print(f"[Optimizer] GaLoreAdamW8bit fallback ({type(exc).__name__}: {exc})")

    try:
        import bitsandbytes as bnb
        print("[Optimizer] bitsandbytes AdamW8bit")
        return bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=weight_decay)
    except ImportError:
        pass
    except Exception as exc:
        print(f"[Optimizer] bitsandbytes AdamW8bit fallback ({type(exc).__name__}: {exc})")

    print("[Optimizer] Standard PyTorch AdamW (install galore-torch / bitsandbytes for lower VRAM)")
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


def _anneal_tau(step: int, total_steps: int, enable: bool) -> float:
    if not enable or total_steps <= 1:
        return 0.0
    anneal_steps = max(1, int(total_steps * 0.20))
    if step >= anneal_steps:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * (step / float(anneal_steps))))


def _select_amp_dtype(device: torch.device, use_amp: bool) -> Tuple[torch.dtype, bool]:
    """
    Selects hardware-accelerated AMP dtype and whether GradScaler is required.
    Turing/Volta (compute capability < 8.0, e.g. Kaggle T4 sm_75) lacks native
    BF16 Tensor Cores, so FP16 + GradScaler is used.
    """
    if not use_amp or device.type != "cuda":
        return torch.float32, False
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return torch.float16, True
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _clip_grad_norm_multidevice(parameters, max_norm: float) -> float:
    """Device-safe L2 gradient norm clipping when model spans multiple GPUs."""
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return 0.0
    devices = {p.grad.device for p in params}
    if len(devices) == 1:
        return float(nn.utils.clip_grad_norm_(params, max_norm))

    total_sq = 0.0
    with torch.no_grad():
        for p in params:
            g_norm = p.grad.detach().float().norm(2)
            total_sq += float(g_norm.item() ** 2)
        total_norm = total_sq ** 0.5
        clip_coef = max_norm / (total_norm + 1e-6)
        if clip_coef < 1.0:
            for p in params:
                p.grad.detach().mul_(clip_coef)
    return total_norm


def _resolve_sharding(
    shard_mode: str,
    device: torch.device,
    core_device: Optional[torch.device],
) -> Tuple[bool, Optional[torch.device]]:
    """Determines whether system2_core should be placed on a secondary GPU."""
    target_core = core_device
    if target_core is None and device.type == "cuda" and torch.cuda.device_count() > 1:
        alt_idx = 1 if (device.index or 0) == 0 else 0
        target_core = torch.device(f"cuda:{alt_idx}")

    should_shard = (
        shard_mode == "on"
        or (
            shard_mode == "auto"
            and device.type == "cuda"
            and target_core is not None
            and target_core.type == "cuda"
            and device != target_core
        )
    )
    return should_shard, (target_core if should_shard else None)


def _init_student_direct(
    arch: Dict[str, Any],
    device: torch.device,
    shard_core_device: Optional[torch.device] = None,
    warn_scale: Optional[str] = None,
) -> HoloMambaLM:
    """Instantiates HoloMambaLM directly on target device to avoid FP32 CPU RAM spikes."""
    if device.type == "cuda" and shard_core_device is None and warn_scale == "1.5b":
        vram_gb = torch.cuda.get_device_properties(device).total_memory / (1024**3)
        if vram_gb < 11.5:
            print(
                f"[Warning] GPU {device} has {vram_gb:.2f} GB VRAM, which is tight/insufficient "
                f"for 1.5B FP32 weights+grads (10.9 GB before optimizer). Recommended:\n"
                f"  - Kaggle 2x T4: --device cuda:0 --shard-student auto\n"
                f"  - Local 8 GB GPU: --model-scale 420m (or 150m)",
                flush=True,
            )

    with torch.device(device):
        student = HoloMambaLM(**arch)
    if shard_core_device is not None and shard_core_device != device:
        student.system2_core.to(shard_core_device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return student


def _save_resume_and_bitnet(
    student: HoloMambaLM,
    stage: str,
    step: int,
    final_loss: float,
    loss_curve: List[Tuple[int, float]],
    save_dir: Path,
    prefix: str,
    fp32_resume: bool = False,
    keep_all_resumes: bool = False,
    bitnet_filename: Optional[str] = None,
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Saves CPU FP16 resume checkpoint (pruning prior stages) and packed .bitnet weights."""
    save_dir.mkdir(parents=True, exist_ok=True)
    resume_sd = {
        k: (v.detach().cpu().half() if (not fp32_resume and v.is_floating_point()) else v.detach().cpu())
        for k, v in student.state_dict().items()
    }
    resume_path = save_dir / f"{prefix}_{stage}_resume.pt"
    torch.save(
        {
            "arch": student.get_arch_config(),
            "stage": stage,
            "step": step,
            "state_dict": resume_sd,
            "loss_curve": loss_curve,
        },
        resume_path,
    )
    del resume_sd

    if not keep_all_resumes:
        stage_idx = STAGES.index(stage) if stage in STAGES else -1
        for prev_i in range(max(0, stage_idx)):
            old_resume = save_dir / f"{prefix}_{STAGES[prev_i]}_resume.pt"
            if old_resume.exists():
                try:
                    old_resume.unlink()
                except OSError:
                    pass

    meta = {"stage": stage, "step": step, "loss": final_loss, "loss_curve": loss_curve[-10:]}
    if extra_metadata:
        meta.update(extra_metadata)

    bitnet_out = save_dir / (bitnet_filename or f"{prefix}_{stage}.bitnet")
    save_packed_bitnet_checkpoint(
        student,
        bitnet_out,
        arch_config=student.get_arch_config(),
        metadata=meta,
    )
    return resume_path


def _print_stage_curve(stage: str, loss_curve: List[Tuple[int, float]], final_loss: float, max_steps: int) -> None:
    print(f"\n=== Loss Curve Summary [{stage}] ===", flush=True)
    milestones = sorted({
        1,
        max(1, max_steps // 10),
        max(1, max_steps // 4),
        max(1, max_steps // 2),
        max(1, (3 * max_steps) // 4),
        max_steps,
    })
    curve_map = dict(loss_curve)
    for ms in milestones:
        if ms in curve_map:
            print(f"  Step {ms:>4d}: loss = {curve_map[ms]:.4f}")
    print(f"  Final:     loss = {final_loss:.4f}\n", flush=True)


def train_stage(
    model: HoloMambaLM,
    stage: str,
    encode_fn,
    eos_id: int,
    device: torch.device,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    galore_rank: int,
    use_amp: bool,
    anneal_bitnet: bool,
    save_dir: Path,
    qwen_jsonl: Optional[str] = None,
    offline_smoke: bool = False,
    log_every: int = 10,
    fp32_resume: bool = False,
    keep_all_resumes: bool = False,
) -> Tuple[float, List[Tuple[int, float]]]:
    ds = HoloMamba15BCurriculumDataset(
        encode_fn=encode_fn,
        eos_id=eos_id,
        stage=stage,
        seq_len=seq_len,
        qwen_jsonl_path=qwen_jsonl,
        offline_smoke=offline_smoke,
    )
    loader = DataLoader(ds, batch_size=batch_size)
    optimizer = _build_least_gpu_optimizer(model, lr=lr, weight_decay=0.05, galore_rank=galore_rank)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps), eta_min=lr * 0.1)
    amp_dtype, use_scaler = _select_amp_dtype(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    accum_counter = 0
    step_loss = 0.0
    last_step_loss = 0.0
    t0 = time.time()
    loss_curve: List[Tuple[int, float]] = []

    while step < max_steps:
        produced_any = False
        for x, y in loader:
            produced_any = True
            tau = _anneal_tau(step, max_steps, anneal_bitnet and stage == "primary_english")
            model.set_bitnet_temperature(tau)

            x, y = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                logits, ponder_cost = model(x, use_checkpointing=(device.type == "cuda"))
                ce = F.cross_entropy(logits.reshape(-1, model.vocab_size), y.reshape(-1))
                total = ce + 0.01 * ponder_cost
                scaled_loss = total / grad_accum

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            step_loss += float(total.detach().item())
            accum_counter += 1

            if accum_counter % grad_accum == 0:
                if use_scaler:
                    scaler.unscale_(optimizer)
                _clip_grad_norm_multidevice(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                step += 1
                last_step_loss = step_loss / grad_accum
                loss_curve.append((step, last_step_loss))
                step_loss = 0.0

                if step % log_every == 0 or step == 1 or step == max_steps:
                    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if device.type == "cuda" else 0.0
                    print(
                        f"[{stage}] step {step}/{max_steps} | loss={last_step_loss:.4f} | "
                        f"tau={tau:.3f} | vram={vram_gb:.2f}GB | {time.time() - t0:.1f}s",
                        flush=True,
                    )
                if step >= max_steps:
                    break
        if not produced_any:
            break

    if accum_counter % grad_accum != 0:
        if use_scaler:
            scaler.unscale_(optimizer)
        _clip_grad_norm_multidevice(model.parameters(), 1.0)
        if use_scaler:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        last_step_loss = step_loss / max(1, accum_counter % grad_accum)
        step += 1
        loss_curve.append((step, last_step_loss))

    final_loss = loss_curve[-1][1] if loss_curve else last_step_loss
    del optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    _save_resume_and_bitnet(
        student=model,
        stage=stage,
        step=step,
        final_loss=final_loss,
        loss_curve=loss_curve,
        save_dir=save_dir,
        prefix="holomamba_1_5b",
        fp32_resume=fp32_resume,
        keep_all_resumes=keep_all_resumes,
    )
    _print_stage_curve(stage, loss_curve, final_loss, max_steps)
    return final_loss, loss_curve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HoloMamba-X 1.5B BitNet Least-GPU Trainer")
    p.add_argument("--config", type=str, default="configs/holomamba_1_5b_tutor.yaml")
    p.add_argument("--model-scale", choices=["1.5b", "420m", "150m"], default="1.5b")
    p.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--galore-rank", type=int, default=128)
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--core-device", type=str, default=None, help="Optional secondary GPU for sharded system2_core")
    p.add_argument("--shard-student", choices=["auto", "on", "none"], default="auto")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--anneal-bitnet", action="store_true")
    p.add_argument("--qwen-jsonl", type=str, default=None, help="Optional local Qwen2.5-distilled JSONL")
    p.add_argument("--offline-smoke", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--fp32-resume", action="store_true")
    p.add_argument("--keep-all-resumes", action="store_true")
    p.add_argument("--save-dir", type=str, default="checkpoints/holomamba_1_5b_bitnet")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    model_cfg: Dict[str, Any] = {"vocab_size": 50304, **MODEL_PRESETS[args.model_scale]}
    if args.model_scale == "1.5b" and cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        model_cfg.update(loaded.get("model", {}))

    device = torch.device(args.device)
    req_core = torch.device(args.core_device) if args.core_device else None
    _, shard_core = _resolve_sharding(args.shard_student, device, req_core)
    model = _init_student_direct(model_cfg, device=device, shard_core_device=shard_core, warn_scale=args.model_scale)

    total_p = sum(p.numel() for p in model.parameters())
    print(f"HoloMamba-X ({args.model_scale}) initialized on {device} (core={shard_core or device}) | Params={total_p / 1e9:.2f}B | EffDepth={model.effective_depth} layers")

    completed_stage_idx = -1
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        resumed_stage = ckpt.get("stage")
        model.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        if resumed_stage in STAGES:
            completed_stage_idx = STAGES.index(resumed_stage)
        del ckpt
        gc.collect()
        print(f"Resumed from {args.resume} (completed through stage='{resumed_stage}')")

    encode_fn, eos_id = build_subword_tokenizer(vocab_limit=model.vocab_size)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    all_losses: Dict[str, float] = {}
    all_curves: Dict[str, List[Tuple[int, float]]] = {}

    for st in stages:
        if args.stage == "all" and st in STAGES and STAGES.index(st) <= completed_stage_idx:
            print(f"[Resume] Skipping completed stage: {st}")
            continue
        stage_lr = args.lr * 0.4 if st == "qwen_reasoning" else args.lr
        fl, lc = train_stage(
            model=model,
            stage=st,
            encode_fn=encode_fn,
            eos_id=eos_id,
            device=device,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=stage_lr,
            galore_rank=args.galore_rank,
            use_amp=args.amp,
            anneal_bitnet=args.anneal_bitnet,
            save_dir=save_dir,
            qwen_jsonl=args.qwen_jsonl,
            offline_smoke=args.offline_smoke,
            fp32_resume=args.fp32_resume,
            keep_all_resumes=args.keep_all_resumes,
        )
        all_losses[st] = fl
        all_curves[st] = lc

    (save_dir / "loss_curves.json").write_text(
        json.dumps({"final_losses": all_losses, "curves": all_curves}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()

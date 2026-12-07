"""
src/training/distill_qwen_to_holomamba_1_5b.py
Path A: Qwen2.5 -> HoloMamba-X BitNet Knowledge Distillation Trainer & Shared Distillation Helpers.
Transfers graduate English, STEM explanations, and inch-by-inch CoT teaching from a frozen
4-bit NF4 Qwen2.5 teacher into HoloMamba-X using token-averaged Top-K sparse (or exact chunked)
KL-divergence + Cross-Entropy + System-2 ponder regularization:
    L = alpha * T^2 * KL(softmax(z_T / T) || log_softmax(z_S / T)) + (1 - alpha) * CE + 0.01 * ponder
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model.holomamba_lm import HoloMambaLM
from src.training.holomamba_1_5b_datasets import HoloMamba15BCurriculumDataset
from src.training.train_holomamba_1_5b_bitnet import (
    MODEL_PRESETS,
    STAGES,
    _anneal_tau,
    _build_least_gpu_optimizer,
    _clip_grad_norm_multidevice,
    _init_student_direct,
    _print_stage_curve,
    _resolve_sharding,
    _save_resume_and_bitnet,
    _select_amp_dtype,
)


def _load_frozen_qwen_teacher_smart(teacher_id: str, teacher_device: torch.device):
    """Loads Qwen2.5 teacher in 4-bit NF4 with compute dtype matched to GPU architecture."""
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(teacher_id)
    if teacher_device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(teacher_device)
        compute_dtype = (
            torch.bfloat16
            if (major >= 8 and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
        dev_idx = teacher_device.index if teacher_device.index is not None else 0
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_id,
            quantization_config=bnb_cfg,
            device_map={"": dev_idx},
        )
    else:
        teacher = AutoModelForCausalLM.from_pretrained(
            teacher_id, torch_dtype=torch.float32
        ).to(teacher_device)

    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    return teacher, tok


def _compute_distill_loss(
    student_logits: torch.Tensor,
    y: torch.Tensor,
    ponder_cost: torch.Tensor,
    vocab_size: int,
    teacher_topk: Optional[Tuple[torch.Tensor, torch.Tensor]],
    teacher_full_logits: Optional[torch.Tensor],
    alpha_kl: float,
    temperature: float,
) -> Tuple[torch.Tensor, float]:
    """
    Computes token-averaged loss = alpha * KL + (1 - alpha) * CE + 0.01 * ponder.
    Flattens [B, S, *] -> [B*S, *] before kl_div(..., reduction='batchmean') so KL matches CE scale,
    and supports Top-K sparse KL to save ~1.2 GB VRAM and ~240x inter-GPU transfer.
    """
    ce_loss = F.cross_entropy(student_logits.reshape(-1, vocab_size), y.reshape(-1))

    if teacher_topk is not None:
        t_vals, t_idx = teacher_topk
        s_topk = torch.gather(student_logits, dim=-1, index=t_idx)
        k_dim = t_vals.size(-1)
        s_log_p = F.log_softmax(s_topk.reshape(-1, k_dim).float() / temperature, dim=-1)
        t_p = F.softmax(t_vals.reshape(-1, k_dim).float() / temperature, dim=-1)
        kl_loss = F.kl_div(s_log_p, t_p, reduction="batchmean") * (temperature ** 2)
        total = alpha_kl * kl_loss + (1.0 - alpha_kl) * ce_loss + 0.01 * ponder_cost
    elif teacher_full_logits is not None:
        v_min = min(student_logits.size(-1), teacher_full_logits.size(-1))
        b_s = student_logits.size(0) * student_logits.size(1)
        s_flat = student_logits[..., :v_min].reshape(b_s, v_min)
        t_flat = teacher_full_logits[..., :v_min].reshape(b_s, v_min)
        chunk_tok = 64
        kl_sum = torch.tensor(0.0, device=student_logits.device)
        for start in range(0, b_s, chunk_tok):
            end = min(b_s, start + chunk_tok)
            s_log_p = F.log_softmax(s_flat[start:end].float() / temperature, dim=-1)
            t_p = F.softmax(t_flat[start:end].float() / temperature, dim=-1)
            kl_sum = kl_sum + F.kl_div(s_log_p, t_p, reduction="sum")
        kl_loss = (kl_sum / max(1, b_s)) * (temperature ** 2)
        total = alpha_kl * kl_loss + (1.0 - alpha_kl) * ce_loss + 0.01 * ponder_cost
    else:
        total = ce_loss + 0.01 * ponder_cost

    return total, float(ce_loss.detach().item())


def distill_stage(
    student: HoloMambaLM,
    teacher: Optional[nn.Module],
    encode_fn,
    eos_id: int,
    stage: str,
    device: torch.device,
    teacher_device: torch.device,
    max_steps: int,
    batch_size: int,
    grad_accum: int,
    seq_len: int,
    lr: float,
    galore_rank: int,
    alpha_kl: float,
    temperature: float,
    kl_topk: int,
    use_amp: bool,
    anneal_bitnet: bool,
    save_dir: Path,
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
        offline_smoke=offline_smoke,
    )
    loader = DataLoader(ds, batch_size=batch_size)
    optimizer = _build_least_gpu_optimizer(student, lr=lr, weight_decay=0.05, galore_rank=galore_rank)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, max_steps), eta_min=lr * 0.1)
    amp_dtype, use_scaler = _select_amp_dtype(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    student.train()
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
            student.set_bitnet_temperature(tau)

            teacher_topk = None
            teacher_full_logits = None
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(input_ids=x.to(teacher_device), use_cache=False).logits
                    v_shared = min(student.vocab_size, t_logits.size(-1))
                    if kl_topk > 0:
                        k_eff = min(kl_topk, v_shared)
                        t_vals, t_idx = torch.topk(t_logits[..., :v_shared], k=k_eff, dim=-1)
                        teacher_topk = (t_vals.to(device, non_blocking=True), t_idx.to(device, non_blocking=True))
                    else:
                        teacher_full_logits = t_logits.to(device, non_blocking=True)
                    del t_logits

            x_dev, y_dev = x.to(device), y.to(device)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp and device.type == "cuda"):
                student_logits, ponder_cost = student(x_dev, use_checkpointing=(device.type == "cuda"))
                total, _ = _compute_distill_loss(
                    student_logits=student_logits,
                    y=y_dev,
                    ponder_cost=ponder_cost,
                    vocab_size=student.vocab_size,
                    teacher_topk=teacher_topk,
                    teacher_full_logits=teacher_full_logits,
                    alpha_kl=alpha_kl,
                    temperature=temperature,
                )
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
                _clip_grad_norm_multidevice(student.parameters(), 1.0)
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
                        f"[Path-A Distill:{stage}] step {step}/{max_steps} | loss={last_step_loss:.4f} | "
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
        _clip_grad_norm_multidevice(student.parameters(), 1.0)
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
        student=student,
        stage=stage,
        step=step,
        final_loss=final_loss,
        loss_curve=loss_curve,
        save_dir=save_dir,
        prefix="holomamba_1_5b_distill",
        fp32_resume=fp32_resume,
        keep_all_resumes=keep_all_resumes,
        extra_metadata={"distilled_from": "Qwen2.5"},
    )
    _print_stage_curve(stage, loss_curve, final_loss, max_steps)
    return final_loss, loss_curve


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Path A: Qwen2.5 -> HoloMamba-X BitNet Distillation")
    p.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--model-scale", choices=["1.5b", "420m", "150m"], default="1.5b")
    p.add_argument("--stage", choices=[*STAGES, "all"], default="all")
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--galore-rank", type=int, default=128)
    p.add_argument("--alpha-kl", type=float, default=0.7, help="Weight on KL distillation vs hard CE")
    p.add_argument("--temperature", type=float, default=2.0, help="Distillation softmax temperature")
    p.add_argument("--kl-topk", type=int, default=128, help="Sparse Top-K teacher logits (0 = chunked exact KL)")
    p.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--teacher-device", type=str, default=None, help="Optional secondary GPU for frozen teacher")
    p.add_argument("--shard-student", choices=["auto", "on", "none"], default="auto")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--anneal-bitnet", action="store_true")
    p.add_argument("--offline-smoke", action="store_true", help="Skip downloading teacher for offline smoke test")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--fp32-resume", action="store_true")
    p.add_argument("--keep-all-resumes", action="store_true")
    p.add_argument("--save-dir", type=str, default="checkpoints/holomamba_1_5b_qwen_distill")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    teacher_device = torch.device(args.teacher_device) if args.teacher_device else device
    _, shard_core = _resolve_sharding(args.shard_student, device, teacher_device if teacher_device != device else None)

    if args.offline_smoke:
        teacher = None
        vocab_size = 50304
        encode_fn = lambda t: list(t.encode("utf-8", errors="ignore"))
        eos_id = 0
    else:
        teacher, tok = _load_frozen_qwen_teacher_smart(args.teacher, teacher_device)
        vocab_size = int(getattr(teacher.config, "vocab_size", len(tok)))
        encode_fn = lambda t: tok.encode(t, add_special_tokens=False)
        eos_id = int(tok.eos_token_id or 0)

    arch = {"vocab_size": vocab_size, **MODEL_PRESETS[args.model_scale]}
    student = _init_student_direct(arch, device=device, shard_core_device=shard_core, warn_scale=args.model_scale)

    total_p = sum(p.numel() for p in student.parameters())
    print(f"Path A Student ({args.model_scale}): HoloMamba-X BitNet ({total_p / 1e9:.2f}B params, {student.effective_depth} eff layers) | Student={device} (core={shard_core or device}) | Teacher={teacher_device}")

    completed_stage_idx = -1
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        resumed_stage = ckpt.get("stage")
        student.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        if resumed_stage in STAGES:
            completed_stage_idx = STAGES.index(resumed_stage)
        del ckpt
        gc.collect()
        print(f"Resumed student from {args.resume} (completed through stage='{resumed_stage}')")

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
        fl, lc = distill_stage(
            student=student,
            teacher=teacher,
            encode_fn=encode_fn,
            eos_id=eos_id,
            stage=st,
            device=device,
            teacher_device=teacher_device,
            max_steps=args.max_steps,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            seq_len=args.seq_len,
            lr=stage_lr,
            galore_rank=args.galore_rank,
            alpha_kl=args.alpha_kl,
            temperature=args.temperature,
            kl_topk=args.kl_topk,
            use_amp=args.amp,
            anneal_bitnet=args.anneal_bitnet,
            save_dir=save_dir,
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

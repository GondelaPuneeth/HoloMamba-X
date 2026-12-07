"""
src/training/run_proof_of_life_1_5b.py
Enhanced Proof-of-Life Runner with Agentic Reasoning Pipeline Integration.

3-stage curriculum training for HoloMamba-X BitNet:
  - Stage 1 (primary_english):    Basic English + word meanings + Self-Awareness
  - Stage 2 (secondary_graduate): STEM textbooks + Self-Awareness + Agentic Reasoning
  - Stage 3 (qwen_reasoning):     CoT reasoning + Agentic Reasoning (heavier mix)

The Agentic Reasoning Pipeline teaches the model to internally execute 5 cognitive
stages on every prompt: Topic Extraction -> Conflict/Task Listing -> Correction ->
Research -> Purpose Synthesis, all via QTT cognitive tags and shared memory.

Hardware notes (verified):
  - Kaggle 2x T4 (15 GB x 2 = 30 GB total): Auto-shards `system2_core` + frozen
    Qwen2.5-3B teacher on GPU 1 (`cuda:1`) and `embed/encoder/decoder` on GPU 0
    (`cuda:0`), using FP16 Tensor Cores + GradScaler + Top-K sparse KL (`--kl-topk 128`).
  - Local 8 GB RTX 5050: Full 1.5B FP32/BF16 + teacher exceeds 7.93 GB VRAM;
    use `--model-scale 420m` or `--model-scale 150m` for fast local runs.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.agentic_reasoning import (
    AGENTIC_REASONING_TRAINING_SAMPLES,
    AgenticReasoningDataset,
    AgenticReasoningPipeline,
)
from src.layers.bitnet_packed_reader import load_packed_bitnet_model
from src.model.holomamba_lm import HoloMambaLM
from src.training.distill_qwen_to_holomamba_1_5b import (
    _compute_distill_loss,
    _load_frozen_qwen_teacher_smart,
)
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


# ─────────────────────────────────────────────────────────────
# Self-Awareness Identity Corpus
# ─────────────────────────────────────────────────────────────

SELF_AWARENESS_QA: List[str] = [
    (
        "User: Who are you?\n"
        "Assistant: I am HoloMamba-X, a post-Transformer neuro-symbolic AI model created by Puneeth. "
        "I combine Mamba-2 Selective State Space Duality (SSD) for temporal flow, Unit-Modulus Frequency-Domain "
        "Holographic Reduced Representations (HRR) for exact O(1) associative memory, BitNet b1.58 ternary weights, "
        "and a System-2 Recurrent Adaptive Computation Time (ACT) reasoning core."
    ),
    (
        "User: What is your architecture and how many parameters do you have?\n"
        "Assistant: I am a zero-attention HoloMamba-X 1.5B BitNet model with 1.47 billion physical parameters "
        "(16 physical layers: 4 encoder, 8 System-2 recurrent core looped 4 times, and 4 decoder = 40 effective layers, "
        "equivalent to 3.20 billion effective parameters). My linear weights are quantized to ternary {-1, 0, +1} "
        "in BitNet b1.58 and packed 4 weights per byte into a compact .bitnet checkpoint."
    ),
    (
        "User: How are you different from a Transformer?\n"
        "Assistant: Unlike Transformers that suffer from quadratic O(N^2) attention compute and growing O(N) KV caches, "
        "I use Mamba-2 SSD and unit-modulus complex phase HRR memory (|z| = 1.0). My inference cache stays strictly "
        "constant O(1) regardless of sequence length, and I can absorb large textbooks via HRR Knowledge Cartridges "
        "without blowing up GPU VRAM."
    ),
    (
        "User: What hardware can you run on?\n"
        "Assistant: Because my weights are packed in 1.58-bit ternary format and my state cache is constant O(1), "
        "I run comfortably in under 1 GB of VRAM on a single 8 GB RTX 5050 Laptop GPU or low-memory edge devices."
    ),
    (
        "User: How do you teach students?\n"
        "Assistant: I explain Primary, Secondary, and Entry-Level Graduate concepts clearly step by step: "
        "starting with plain intuition, then the core principle or formula, and finally a worked example."
    ),
    (
        "User: What makes your HRR memory lossless?\n"
        "Assistant: My Frequency-Domain HRR memory binds keys and values on the complex unit circle (|z| = 1.0) "
        "to prevent norm explosion, and pairs with a non-linear Resonator Clean-Up network (M <= 3 iterations) "
        "and Hierarchical Oct-Tree cartridges to eliminate O(sqrt(N/D)) superposition cross-talk."
    ),
    (
        "User: How do you process prompts internally?\n"
        "Assistant: I run a 5-stage Agentic Reasoning Pipeline on every prompt using my System-2 recurrent core:\n"
        "1. **Topic Extractor** — I identify the main topics and entities in the prompt.\n"
        "2. **Conflict/Task Lister** — I detect conflicts, contradictions, and extract actionable tasks.\n"
        "3. **Correction Agent** — I fix spelling errors, grammar issues, and ambiguous phrasing.\n"
        "4. **Research Agent** — I fill knowledge gaps by consulting my HRR memory cartridges.\n"
        "5. **Purpose Synthesizer** — I combine all findings from shared memory into a coherent response.\n\n"
        "All five stages share a common memory blackboard so each stage builds on the others' work. "
        "This runs entirely inside my neural core in flash (<50ms) with zero external dependencies."
    ),
    (
        "User: What is your shared memory system?\n"
        "Assistant: My Agentic Shared Memory is a central blackboard where all cognitive stages "
        "read and write during prompt processing. It stores:\n"
        "- **Topics**: Main subjects extracted from the prompt\n"
        "- **Conflicts**: Contradictions or issues detected\n"
        "- **Tasks**: Actionable items identified\n"
        "- **Corrections**: Spelling/grammar fixes applied\n"
        "- **Research Findings**: Knowledge gaps filled from HRR cartridges\n"
        "- **Synthesis**: The complete picture assembled from all stage contributions\n\n"
        "This is implemented as QTT cognitive tags (<sense>, <invariants>, <superposition>, "
        "<tactics>, <doubt_collapse>) that my System-2 core generates internally."
    ),
]


AGENTIC_EXTRA_PROMPTS: List[str] = [
    "explan why Newtons second law F=ma breaks down near light speed but special relativity fixes it",
    "I want to deploy BitNet model on 4GB device however the checkpoint fails to load, please check and fix",
    "how does Frequency HRR bind keys and values without norm explosion in Mamba-2",
    "train a PyTorch script in enviroment with OOM issues, need to reduce batch size and verify loss",
    "compare GaLore rank-128 vs standard AdamW for memory-constrained fine-tuning",
]


# ─────────────────────────────────────────────────────────────
# Enhanced Dataset with Agentic Reasoning Interleaving
# ─────────────────────────────────────────────────────────────


class AgenticSelfAwareMixedDataset(IterableDataset):
    """
    Enhanced dataset that interleaves:
    1. Base curriculum data (from HoloMamba15BCurriculumDataset)
    2. Self-Awareness identity QA blocks (every `identity_every` base batches)
    3. Agentic Reasoning training samples (every `agentic_every` base batches):
       - primary_english:    light mix  (every 16 base batches)
       - secondary_graduate: moderate   (every 12 base batches)
       - qwen_reasoning:     heavy mix  (every 8 base batches)
    """

    def __init__(
        self,
        base_ds: HoloMamba15BCurriculumDataset,
        encode_fn: Callable[[str], List[int]],
        eos_id: int,
        seq_len: int,
        identity_every: int = 8,
        agentic_every: int = 12,
        stage: str = "primary_english",
    ) -> None:
        super().__init__()
        self.base_ds = base_ds
        self.encode_fn = encode_fn
        self.eos_id = eos_id
        self.seq_len = seq_len
        self.identity_every = max(2, identity_every)

        if stage == "primary_english":
            self.agentic_every = max(16, agentic_every)
        elif stage == "qwen_reasoning":
            self.agentic_every = max(4, min(8, agentic_every))
        else:
            self.agentic_every = max(3, agentic_every)

        self.stage = stage
        # Include both curated QTT samples and pipeline-generated domain traces
        ag_dataset = AgenticReasoningDataset(
            pipeline=AgenticReasoningPipeline(enable_research=False),
            extra_prompts=AGENTIC_EXTRA_PROMPTS,
        )
        self.agentic_samples = ag_dataset.get_all_samples()

    def _packed_block(self, samples: List[str], start_idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Packs one or more text samples into a single seq_len training chunk."""
        buf: List[int] = []
        i = start_idx
        attempts = 0
        max_attempts = len(samples) * 4 + 16
        while len(buf) < self.seq_len + 1 and attempts < max_attempts:
            ids = self.encode_fn(samples[i % len(samples)])
            if ids:
                buf.extend(ids)
                buf.append(self.eos_id)
            i += 1
            attempts += 1
        if len(buf) < self.seq_len + 1:
            buf.extend([self.eos_id] * (self.seq_len + 1 - len(buf)))
        chunk = buf[: self.seq_len + 1]
        return torch.tensor(chunk[:-1], dtype=torch.long), torch.tensor(chunk[1:], dtype=torch.long)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        id_idx = 0
        ag_idx = 0
        for count, item in enumerate(self.base_ds, start=1):
            yield item

            if count % self.identity_every == 0:
                yield self._packed_block(SELF_AWARENESS_QA, id_idx)
                id_idx += 1

            if count % self.agentic_every == 0 and self.agentic_samples:
                yield self._packed_block(self.agentic_samples, ag_idx)
                ag_idx += 1


# Shared hardware/distillation helpers are imported from train_holomamba_1_5b_bitnet & distill_qwen_to_holomamba_1_5b.


# ─────────────────────────────────────────────────────────────
# Training Stage Runner
# ─────────────────────────────────────────────────────────────


def run_stage(
    student: HoloMambaLM,
    teacher: Optional[nn.Module],
    encode_fn: Callable[[str], List[int]],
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
    offline_smoke: bool,
    fp32_resume: bool = False,
    keep_all_resumes: bool = False,
) -> Tuple[float, List[Tuple[int, float]]]:
    base_ds = HoloMamba15BCurriculumDataset(
        encode_fn=encode_fn,
        eos_id=eos_id,
        stage=stage,
        seq_len=seq_len,
        offline_smoke=offline_smoke,
    )
    ds = AgenticSelfAwareMixedDataset(
        base_ds,
        encode_fn,
        eos_id,
        seq_len=seq_len,
        identity_every=8,
        agentic_every=12,
        stage=stage,
    )
    loader = DataLoader(ds, batch_size=batch_size)
    optimizer = _build_least_gpu_optimizer(student, lr=lr, weight_decay=0.05, galore_rank=galore_rank)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, max_steps), eta_min=lr * 0.1
    )

    amp_dtype, use_scaler = _select_amp_dtype(device, use_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    if device.type == "cuda":
        print(
            f"[Precision:{stage}] amp_dtype={amp_dtype} | grad_scaler={use_scaler} | "
            f"kl_topk={kl_topk if kl_topk > 0 else 'full'}"
        )

    student.train()
    optimizer.zero_grad(set_to_none=True)

    step = 0
    accum_counter = 0
    step_loss = 0.0
    step_ce = 0.0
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
                    v_min = min(student.vocab_size, t_logits.size(-1))
                    if kl_topk > 0:
                        k_eff = min(kl_topk, v_min)
                        vals, idx = torch.topk(t_logits[..., :v_min], k=k_eff, dim=-1)
                        teacher_topk = (vals.to(device), idx.to(device))
                    else:
                        teacher_full_logits = t_logits[..., :v_min].to(device)
                    del t_logits

            x_dev = x.to(device)
            y_dev = y.to(device)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(use_amp and device.type == "cuda"),
            ):
                student_logits, ponder_cost = student(
                    x_dev, use_checkpointing=(device.type == "cuda")
                )
                total, ce_val = _compute_distill_loss(
                    student_logits=student_logits,
                    y=y_dev,
                    ponder_cost=ponder_cost,
                    vocab_size=student.vocab_size,
                    teacher_topk=teacher_topk,
                    teacher_full_logits=teacher_full_logits,
                    alpha_kl=alpha_kl,
                    temperature=temperature,
                )
                loss = total / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            step_loss += float(total.detach().item())
            step_ce += ce_val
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
                current_loss = step_loss / grad_accum
                current_ce = step_ce / grad_accum
                step_loss = 0.0
                step_ce = 0.0
                last_step_loss = current_loss
                loss_curve.append((step, current_loss))

                if step % 10 == 0 or step == 1 or step == max_steps:
                    if device.type == "cuda":
                        vram_0 = torch.cuda.max_memory_allocated(device) / (1024**3)
                        if teacher_device != device:
                            vram_1 = torch.cuda.max_memory_allocated(teacher_device) / (1024**3)
                            vram_str = f"gpu0={vram_0:.2f}GB gpu1={vram_1:.2f}GB"
                        else:
                            vram_str = f"vram={vram_0:.2f}GB"
                    else:
                        vram_str = "cpu"
                    print(
                        f"[PoL:{stage}] step {step}/{max_steps} | loss={current_loss:.4f} | "
                        f"ce={current_ce:.4f} | tau={tau:.3f} | {vram_str} | {time.time() - t0:.1f}s",
                        flush=True,
                    )

                if step >= max_steps:
                    break

        if not produced_any:
            print(f"[PoL:{stage}] Warning: dataset produced 0 batches, stopping stage cleanly.")
            break

    # Flush partial gradients if stage ended early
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
        rem = accum_counter % grad_accum
        last_step_loss = step_loss / max(1, rem)
        step += 1
        loss_curve.append((step, last_step_loss))

    final_loss = loss_curve[-1][1] if loss_curve else last_step_loss

    # Free optimizer state before saving to minimize peak RAM/VRAM spikes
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
        prefix="holomamba_1_5b_pol",
        fp32_resume=fp32_resume,
        keep_all_resumes=keep_all_resumes,
        bitnet_filename="holomamba_1_5b_pol_latest.bitnet",
        extra_metadata={"self_aware": True, "agentic_reasoning": True},
    )
    _print_stage_curve(stage, loss_curve, final_loss, max_steps)

    return final_loss, loss_curve


# ─────────────────────────────────────────────────────────────
# Post-Training Verification
# ─────────────────────────────────────────────────────────────


@torch.no_grad()
def verify_self_awareness(
    packed_path: Path,
    arch: dict,
    encode_fn: Callable[[str], List[int]],
    decode_fn: Callable[[List[int]], str],
    eos_id: int,
    device: torch.device,
    max_new_tokens: int = 48,
) -> None:
    """Loads the packed .bitnet checkpoint and tests self-awareness + agentic reasoning recall."""
    print("\n" + "=" * 70, flush=True)
    print("  Post-Training Verification (Packed .bitnet)", flush=True)
    print("=" * 70, flush=True)

    eval_dtype, _ = _select_amp_dtype(device, True)
    if eval_dtype != torch.float32:
        torch.set_default_dtype(eval_dtype)
    try:
        with torch.device(device):
            fresh = HoloMambaLM(**arch)
    finally:
        if eval_dtype != torch.float32:
            torch.set_default_dtype(torch.float32)

    # Unpack once into FP16 when >=4 GiB free VRAM is available (~2.7 GiB for 1.5B, ~20x faster)
    keep_packed = True
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        if free_bytes >= int(4.0 * 1024**3):
            keep_packed = False

    fresh = load_packed_bitnet_model(packed_path, fresh, device=device, keep_packed_in_vram=keep_packed)
    print(f"  Loaded .bitnet (keep_packed_in_vram={keep_packed})", flush=True)

    test_prompts = [
        "User: Who are you?\nAssistant:",
        "User: How are you different from a Transformer?\nAssistant:",
        "User: How do you process prompts internally?\nAssistant:",
        "User: What is your shared memory system?\nAssistant:",
        "User: explan the concept of gravity and its efects on orbiting bodies\nAssistant:",
    ]

    for q in test_prompts:
        ids = encode_fn(q)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        out = fresh.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=0.4,
            eos_token_id=eos_id,
            decode_fn=decode_fn,
        )
        ans = decode_fn(out[0, len(ids):].tolist())
        print(f"\nQ: {q.splitlines()[0]}", flush=True)
        print(f"A: {ans[:300]}", flush=True)

    print("\n" + "=" * 70, flush=True)


# ─────────────────────────────────────────────────────────────
# CLI Entry Point
# ─────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="HoloMamba-X Proof-of-Life Runner (Self-Aware + Agentic Reasoning)"
    )
    p.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument(
        "--model-scale",
        choices=["1.5b", "420m", "150m"],
        default="1.5b",
        help="Use 1.5b on Kaggle 2x T4; use 420m or 150m for local 8 GB RTX 5050.",
    )
    p.add_argument("--steps-per-stage", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--galore-rank", type=int, default=128)
    p.add_argument("--alpha-kl", type=float, default=0.7)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument(
        "--kl-topk",
        type=int,
        default=128,
        help="Top-K sparse KL tokens (0 = chunked full-vocab exact KL).",
    )
    p.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument(
        "--teacher-device",
        type=str,
        default=None,
        help="Set cuda:1 on Kaggle 2x T4 for split-GPU teacher + system2_core sharding.",
    )
    p.add_argument(
        "--shard-student",
        choices=["auto", "on", "off"],
        default="auto",
        help="Moves system2_core onto --teacher-device when 2 GPUs are used.",
    )
    p.add_argument("--amp", action="store_true")
    p.add_argument("--anneal-bitnet", action="store_true")
    p.add_argument("--offline-smoke", action="store_true")
    p.add_argument("--skip-verify", action="store_true")
    p.add_argument("--verify-tokens", type=int, default=48)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--fp32-resume", action="store_true")
    p.add_argument("--keep-all-resumes", action="store_true")
    p.add_argument("--save-dir", type=str, default="checkpoints/holomamba_1_5b_pol")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    teacher_device = torch.device(args.teacher_device) if args.teacher_device else device

    should_shard, shard_core = _resolve_sharding(
        args.shard_student, device, teacher_device if teacher_device != device else None
    )

    print("=" * 70)
    print("  HoloMamba-X Proof-of-Life (Self-Aware + Agentic Reasoning)")
    print("=" * 70)
    print(f"  Model scale:     {args.model_scale}")
    print(f"  Teacher:         {'offline-smoke (none)' if args.offline_smoke else args.teacher}")
    print(f"  Steps/stage:     {args.steps_per_stage} (total: {args.steps_per_stage * len(STAGES)})")
    print(f"  Batch / Accum:   bs={args.batch_size} x grad_accum={args.grad_accum} | seq_len={args.seq_len}")
    print(f"  Student device:  {device} | Teacher device: {teacher_device} | Shard core: {should_shard}")
    print(f"  AMP:             {args.amp} | BitNet anneal: {args.anneal_bitnet} | KL Top-K: {args.kl_topk}")
    print(f"  Agentic samples: {len(AGENTIC_REASONING_TRAINING_SAMPLES)} + {len(AGENTIC_EXTRA_PROMPTS)} generated")
    print("=" * 70)

    # Demo agentic reasoning pipeline once upfront
    pipeline = AgenticReasoningPipeline(enable_research=False)
    demo_result = pipeline.process(
        "my Model should have to work as if model gives a prompt that prompt have check "
        "internally working as saying find the main topic in the topic list of conflicts "
        "mentioned correction agents some words are inccorectly correct them research agent "
        "given tasks on the each unknown part we have to search it complete info"
    )
    print("\n[Agentic Pipeline Demo]")
    print(f"  Topics: {demo_result['topics'][:5]}")
    print(f"  Corrections: {[(c['original'], c['corrected']) for c in demo_result['corrections']]}")
    print(f"  Tasks: {len(demo_result['tasks'])} identified")
    print(f"  Pipeline time: {demo_result['total_elapsed_ms']:.2f}ms\n", flush=True)

    if args.offline_smoke:
        teacher = None
        vocab_size = 50304
        encode_fn = lambda t: list(t.encode("utf-8", errors="ignore"))
        decode_fn = lambda ids: bytes([i for i in ids if 0 <= i < 256]).decode("utf-8", errors="ignore")
        eos_id = 0
    else:
        teacher, tok = _load_frozen_qwen_teacher_smart(args.teacher, teacher_device)
        vocab_size = int(getattr(teacher.config, "vocab_size", len(tok)))
        encode_fn = lambda t: tok.encode(t, add_special_tokens=False)
        decode_fn = lambda ids: tok.decode(ids, skip_special_tokens=True)
        eos_id = int(tok.eos_token_id or 0)

    arch = {"vocab_size": vocab_size, **MODEL_PRESETS[args.model_scale]}
    student = _init_student_direct(
        arch,
        device=device,
        shard_core_device=shard_core,
        warn_scale=args.model_scale,
    )

    phys_params = sum(p.numel() for p in student.parameters()) / 1e9
    print(
        f"HoloMamba-X PoL | UniqueParams={phys_params:.2f}B | "
        f"EffDepth={student.effective_depth} layers | Student={device} | Teacher={teacher_device}",
        flush=True,
    )

    completed_stage_idx = -1
    if args.resume and Path(args.resume).exists():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        resumed_stage = ckpt.get("stage")
        student.load_state_dict(ckpt.get("state_dict", ckpt), strict=False)
        if resumed_stage in STAGES:
            completed_stage_idx = STAGES.index(resumed_stage)
        del ckpt
        gc.collect()
        print(f"Resumed weights from {args.resume} (completed through stage='{resumed_stage}')", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    all_stage_losses: Dict[str, float] = {}
    all_loss_curves: Dict[str, List[Tuple[int, float]]] = {}

    for idx, st in enumerate(STAGES):
        if idx <= completed_stage_idx:
            print(f"[Resume] Skipping already completed stage: {st}")
            continue
        stage_lr = args.lr * 0.4 if st == "qwen_reasoning" else args.lr
        final_loss, curve = run_stage(
            student=student,
            teacher=teacher,
            encode_fn=encode_fn,
            eos_id=eos_id,
            stage=st,
            device=device,
            teacher_device=teacher_device,
            max_steps=args.steps_per_stage,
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
        all_stage_losses[st] = final_loss
        all_loss_curves[st] = curve

    curves_path = save_dir / "loss_curves.json"
    curves_path.write_text(
        json.dumps({"final_losses": all_stage_losses, "curves": all_loss_curves}, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("  TRAINING COMPLETE — Loss Summary")
    print("=" * 70)
    for st, loss in all_stage_losses.items():
        print(f"  {st:<25s}: final_loss = {loss:.4f}")
    print(f"  Saved loss curves -> {curves_path}")
    print("=" * 70)

    # Free both training student and teacher before loading compact .bitnet for verification
    del student, teacher
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if not args.skip_verify and (save_dir / "holomamba_1_5b_pol_latest.bitnet").exists():
        verify_self_awareness(
            save_dir / "holomamba_1_5b_pol_latest.bitnet",
            arch,
            encode_fn,
            decode_fn,
            eos_id,
            device,
            max_new_tokens=args.verify_tokens,
        )


if __name__ == "__main__":
    main()

"""
src/train/distill_teacher.py
Production Cross-Architecture Knowledge Distillation for HoloMamba-X (8GB RTX 5050).
- Distills Qwen2.5-3B-Instruct (4-bit NF4) -> HoloMamba-X Student.
- Bridges Qwen's 152K vocabulary into HoloMamba-X's 32K YAML config vocabulary.
- Combines Top-K Sparse KL Divergence + Cosine Hidden-State Alignment + GaLore 8-bit Optimizer.
"""

import os
import math
import time
import yaml
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

# Automatically support both modular src/ architecture and standalone holomamba_core.py
try:
    from src.model.holomamba_lm import HoloMambaLM as ModularHoloMambaLM
    from src.layers.bitlinear import BitLinear as ModularBitLinear
    USE_MODULAR_SRC = True
except ImportError:
    ModularHoloMambaLM = None
    ModularBitLinear = None
    USE_MODULAR_SRC = False

from holomamba_core import HoloMambaLM as CoreHoloMambaLM, BitLinear as CoreBitLinear


# =====================================================================
# 1. STUDENT MODEL BUILDER (MATCHES ALL YAML CONFIGS)
# =====================================================================
def build_student_from_yaml(m_cfg: dict, device: str) -> nn.Module:
    vocab_size = m_cfg.get("vocab_size", 32000)
    d_model = m_cfg["d_model"]
    n_enc = m_cfg.get("num_encoder_layers", 2)
    n_core = m_cfg.get("num_core_layers", 4)
    n_dec = m_cfg.get("num_decoder_layers", 2)
    loops = m_cfg.get("system2_loops", 2)

    if USE_MODULAR_SRC and ModularHoloMambaLM is not None:
        print(f"[Student] Initializing Modular src.model.holomamba_lm ({m_cfg['name']}) | BitLinear={m_cfg.get('use_bitlinear', False)}")
        model = ModularHoloMambaLM(
            vocab_size=vocab_size,
            d_model=d_model,
            num_encoder_layers=n_enc,
            num_core_layers=n_core,
            num_decoder_layers=n_dec,
            system2_loops=loops,
            d_state=m_cfg.get("d_state", 16),
            d_conv=m_cfg.get("d_conv", 4),
            expand=m_cfg.get("expand", 2),
            num_hrr_slots=m_cfg.get("num_hrr_slots", 32),
            d_hrr=m_cfg.get("d_hrr", 512),
            swa_layer_interval=m_cfg.get("swa_layer_interval", 4),
            swa_window_size=m_cfg.get("swa_window_size", 256),
            swa_num_heads=m_cfg.get("swa_num_heads", 8),
            use_bitlinear=m_cfg.get("use_bitlinear", False),
        )
    else:
        print(f"[Student] Initializing Core holomamba_core.HoloMambaLM ({m_cfg['name']})")
        model = CoreHoloMambaLM(
            vocab_size=vocab_size,
            d_model=d_model,
            n_encoder_layers=n_enc,
            n_core_layers=n_core,
            n_decoder_layers=n_dec,
            max_reasoning_loops=loops,
        )

    return model.to(device)


# =====================================================================
# 2. STREAMING TOKENIZED DATASET WITH 32K VOCABULARY BRIDGE
# =====================================================================
class DistillStreamDataset(IterableDataset):
    """
    Streams text from HuggingFace, tokenizes with the Teacher's tokenizer,
    and provides both Teacher Token IDs (full vocab) and Student Token IDs (clamped/mapped to 32K).
    """
    def __init__(self, tokenizer, dataset_name: str, seq_len: int = 1024, student_vocab: int = 32000):
        self.tokenizer = tokenizer
        self.dataset_name = dataset_name
        self.seq_len = seq_len
        self.student_vocab = student_vocab
        self.unk_id = min(tokenizer.unk_token_id or 0, student_vocab - 1)

    def __iter__(self):
        from datasets import load_dataset

        ds = load_dataset(self.dataset_name, split="train", streaming=True)
        buffer = []

        for row in ds:
            text = row.get("text") or row.get("content") or ""
            if not text:
                continue
            ids = self.tokenizer.encode(text, add_special_tokens=False)
            if self.tokenizer.eos_token_id is not None:
                ids.append(self.tokenizer.eos_token_id)
            buffer.extend(ids)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len :]

                t_seq = torch.tensor(chunk, dtype=torch.long)
                # Map out-of-range teacher token IDs (>= student_vocab) via modulo hashing into reserved tail
                s_seq = torch.where(
                    t_seq < self.student_vocab,
                    t_seq,
                    (t_seq % 1024) + (self.student_vocab - 1024),
                )

                yield t_seq[:-1], s_seq[:-1], s_seq[1:]


# =====================================================================
# 3. TOP-K SPARSE KL-DIVERGENCE LOSS (8GB VRAM SAFE)
# =====================================================================
def compute_topk_kd_loss(
    student_logits: torch.Tensor,
    teacher_topk_logits: torch.Tensor,
    teacher_topk_indices: torch.Tensor,
    temperature: float = 2.0,
) -> torch.Tensor:
    """
    Computes KL(Teacher || Student) over only the Top-K valid tokens (K=64).
    Prevents allocating 2.4GB for full-vocabulary FP32 softmax tensors.
    """
    student_topk = torch.gather(student_logits, dim=-1, index=teacher_topk_indices)
    s_log_probs = F.log_softmax(student_topk.float() / temperature, dim=-1)
    t_probs = F.softmax(teacher_topk_logits.float() / temperature, dim=-1)
    return F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)


# =====================================================================
# 4. 4-BIT NF4 QWEN2.5-3B TEACHER LOADER
# =====================================================================
def load_teacher_4bit(teacher_id: str, device: str = "cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print(f"[Teacher] Loading 4-bit NF4 Teacher '{teacher_id}' onto {device}...")
    tokenizer = AutoTokenizer.from_pretrained(teacher_id)

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id,
        quantization_config=bnb_cfg,
        device_map={"": 0} if device == "cuda" else "cpu",
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    if device == "cuda":
        vram_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        print(f"[Teacher] Ready! Frozen 4-bit footprint: {vram_mb:.0f} MB VRAM")
    return teacher, tokenizer


# =====================================================================
# 5. GALORE / 8-BIT ADAMW OPTIMIZER & COSINE LR SCHEDULER
# =====================================================================
def create_8gb_optimizer(student: nn.Module, projector: nn.Module, t_cfg: dict):
    lr = float(t_cfg.get("learning_rate", 6e-4))
    wd = float(t_cfg.get("weight_decay", 0.05))
    opt_name = t_cfg.get("optimizer", "galore").lower()

    if opt_name == "galore":
        try:
            from galore_torch import GaLoreAdamW8bit

            galore_params, regular_params = [], []
            for name, p in student.named_parameters():
                if not p.requires_grad:
                    continue
                if p.ndim == 2 and "embed" not in name and min(p.shape) >= 128:
                    galore_params.append(p)
                else:
                    regular_params.append(p)
            regular_params.extend(list(projector.parameters()))

            param_groups = [
                {"params": regular_params},
                {
                    "params": galore_params,
                    "rank": t_cfg.get("galore_rank", 64),
                    "update_proj_gap": t_cfg.get("galore_update_proj_gap", 200),
                    "scale": t_cfg.get("galore_scale", 0.25),
                    "proj_type": "std",
                },
            ]
            print(f"[Optimizer] GaLoreAdamW8bit active (rank={t_cfg.get('galore_rank', 64)})")
            return GaLoreAdamW8bit(param_groups, lr=lr, weight_decay=wd)
        except ImportError:
            print("[Optimizer] galore-torch unavailable; trying bitsandbytes 8-bit AdamW...")

    all_params = list(student.parameters()) + list(projector.parameters())
    try:
        import bitsandbytes as bnb
        print("[Optimizer] bitsandbytes AdamW8bit active")
        return bnb.optim.AdamW8bit(all_params, lr=lr, weight_decay=wd)
    except ImportError:
        print("[Optimizer] Standard fused PyTorch AdamW active")
        return torch.optim.AdamW(all_params, lr=lr, weight_decay=wd, fused=torch.cuda.is_available())


def update_schedules(student: nn.Module, optimizer, step: int, max_steps: int, warmup_steps: int, base_lr: float):
    # 1. Cosine LR Schedule with linear warmup
    if step < warmup_steps:
        lr = base_lr * (step / max(1, warmup_steps))
    else:
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        lr = base_lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    for pg in optimizer.param_groups:
        pg["lr"] = lr

    # 2. BitNet b1.58 Warm-Start Temperature Annealing (0.0 -> 1.0 over first 10% steps)
    quant_warmup = max(1, int(0.10 * max_steps))
    q_temp = min(1.0, step / quant_warmup)
    for m in student.modules():
        if isinstance(m, CoreBitLinear) or (ModularBitLinear and isinstance(m, ModularBitLinear)):
            if hasattr(m, "quant_temp"):
                m.quant_temp = q_temp
            if hasattr(m, "temperature"):
                m.temperature = 1.0 - q_temp  # src/layers/bitlinear.py uses temperature: 1.0 -> 0.0

    return lr, q_temp


# =====================================================================
# 6. MAIN DISTILLATION TRAINING ENGINE
# =====================================================================
def run_distillation(
    config_path: str,
    teacher_id: str = "Qwen/Qwen2.5-3B-Instruct",
    top_k: int = 64,
    kd_temp: float = 2.0,
    resume_ckpt: str = None,
):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    m_cfg, t_cfg = cfg["model"], cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1. Load 4-bit Teacher
    teacher, tokenizer = load_teacher_4bit(teacher_id, device=device)
    teacher_hidden_dim = teacher.config.hidden_size
    student_vocab = m_cfg.get("vocab_size", 32000)

    # 2. Build Student Model
    student = build_student_from_yaml(m_cfg, device=device)
    if resume_ckpt and os.path.exists(resume_ckpt):
        print(f"[Resume] Loading student weights from {resume_ckpt}")
        student.load_state_dict(torch.load(resume_ckpt, map_location=device), strict=False)

    # 3. Hidden-State Alignment Projector (Student d_model -> Teacher d_model)
    projector = nn.Linear(m_cfg["d_model"], teacher_hidden_dim, bias=False).to(device, dtype=torch.bfloat16)

    # Hook to capture Student's pre-logit normalized representation
    hidden_hook_cache = {}
    norm_layer = getattr(student, "final_norm", None) or getattr(student, "norm_f", None)
    if norm_layer is not None:
        norm_layer.register_forward_hook(lambda mod, inp, out: hidden_hook_cache.update({"h": out}))

    # 4. Optimizer & Data Stream
    optimizer = create_8gb_optimizer(student, projector, t_cfg)
    seq_len = min(t_cfg.get("max_seq_len", 1024), 1024)  # Cap at 1024 when co-loading 3B teacher on 8GB
    batch_size = min(t_cfg.get("batch_size", 2), 2)
    grad_accum = t_cfg.get("gradient_accumulation_steps", 16)
    max_steps = t_cfg.get("max_steps", 25000)
    warmup_steps = t_cfg.get("warmup_steps", 500)
    base_lr = float(t_cfg.get("learning_rate", 6e-4))

    dataset_name = t_cfg.get("dataset", "roneneldan/TinyStories")
    ds = DistillStreamDataset(tokenizer, dataset_name=dataset_name, seq_len=seq_len, student_vocab=student_vocab)
    loader = DataLoader(ds, batch_size=batch_size)
    data_iter = iter(loader)

    os.makedirs("checkpoints", exist_ok=True)
    student.train()

    print(f"=== Distilling {teacher_id} -> {m_cfg['name']} (Seq={seq_len}, Batch={batch_size}x{grad_accum}) ===")
    for step in range(1, max_steps + 1):
        t0 = time.time()
        optimizer.zero_grad()
        lr, q_temp = update_schedules(student, optimizer, step, max_steps, warmup_steps, base_lr)

        sum_ce, sum_kd, sum_cos = 0.0, 0.0, 0.0

        for _ in range(grad_accum):
            x_teacher, x_student, y_student = next(data_iter)
            x_teacher = x_teacher.to(device, non_blocking=True)
            x_student = x_student.to(device, non_blocking=True)
            y_student = y_student.to(device, non_blocking=True)

            # --- A. Teacher Inference (No Gradients + Immediate 32K Top-K Slice) ---
            with torch.no_grad(), torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
                t_out = teacher(input_ids=x_teacher, output_hidden_states=True, use_cache=False)
                t_hidden = t_out.hidden_states[-1].detach()

                # Slice Teacher logits to Student's 32K vocabulary window before Top-K extraction
                valid_vocab = min(student_vocab, t_out.logits.size(-1))
                t_topk_logits, t_topk_idx = torch.topk(t_out.logits[:, :, :valid_vocab], k=top_k, dim=-1)
                del t_out

            # --- B. Student Forward & Hybrid Loss ---
            with torch.amp.autocast(device_type=device, dtype=torch.bfloat16):
                s_logits, ponder_cost = student(x_student, use_checkpointing=True)

                # 1. Hard Next-Token Cross-Entropy
                ce_loss = F.cross_entropy(s_logits.view(-1, s_logits.size(-1)), y_student.view(-1))

                # 2. Soft Top-64 Logit KL Divergence
                kd_loss = compute_topk_kd_loss(s_logits, t_topk_logits, t_topk_idx, temperature=kd_temp)

                # 3. Hidden-State Cosine Geometry Alignment
                if "h" in hidden_hook_cache:
                    s_proj = projector(hidden_hook_cache["h"])
                    cos_loss = 1.0 - F.cosine_similarity(s_proj, t_hidden, dim=-1).mean()
                else:
                    cos_loss = torch.tensor(0.0, device=device)

                loss = (0.30 * ce_loss + 0.50 * kd_loss + 0.20 * cos_loss + 0.001 * ponder_cost) / grad_accum

            loss.backward()
            sum_ce += ce_loss.item() / grad_accum
            sum_kd += kd_loss.item() / grad_accum
            sum_cos += cos_loss.item() / grad_accum

        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0
            print(
                f"Step {step:05d} | CE: {sum_ce:.3f} | KD: {sum_kd:.3f} | "
                f"CosDist: {sum_cos:.3f} | LR: {lr:.2e} | BitQuant: {q_temp:.2f} | "
                f"Peak VRAM: {vram_mb:.0f} MB | {dt:.2f}s",
                flush=True,
            )

        if step % 500 == 0:
            path = f"checkpoints/{m_cfg['name']}_qwen3b_distill_step{step}.pt"
            torch.save(student.state_dict(), path)
            print(f"[Saved] -> {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tiny_150m_stories.yaml")
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()

    run_distillation(
        config_path=args.config,
        teacher_id=args.teacher,
        top_k=args.topk,
        resume_ckpt=args.resume,
    )

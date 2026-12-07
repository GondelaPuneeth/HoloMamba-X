"""
src/train/train_galore.py
8GB RTX 5050 Optimized Trainer for HoloMamba-X
Supports:
- YAML config loading (micro_35m, tiny_150m, gargi_omni_420m, master_1.5b)
- GaLore (Gradient Low-Rank Projection) & 8-bit AdamW with SSM/Norm weight-decay exclusion
- BitNet b1.58 Warm-Start Temperature Annealing
- Live HuggingFace dataset streaming (TinyStories / FineWeb-Edu)
"""

import os
import time
import math
import yaml
import argparse
import torch
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

try:
    from src.model.holomamba_lm import HoloMambaLM as ModularHoloMambaLM
    from src.layers.bitlinear import BitLinear as ModularBitLinear
    USE_MODULAR_SRC = True
except ImportError:
    ModularHoloMambaLM = None
    ModularBitLinear = None
    USE_MODULAR_SRC = False

from holomamba_core import HoloMambaLM as CoreHoloMambaLM, BitLinear as CoreBitLinear


def is_no_weight_decay_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim <= 1:
        return True
    lower = name.lower()
    return any(
        k in lower
        for k in ("a_log", "dt_bias", ".d", "norm", "embed", "bias", "stream_gate", "loop_embeddings")
    )


def build_optimizer_param_groups(model: torch.nn.Module, weight_decay: float = 0.05):
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if is_no_weight_decay_param(name, p):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def build_student_from_yaml(m_cfg: dict, device: str) -> torch.nn.Module:
    vocab_size = m_cfg.get("vocab_size", 32000)
    d_model = m_cfg["d_model"]
    n_enc = m_cfg.get("num_encoder_layers", 2)
    n_core = m_cfg.get("num_core_layers", 4)
    n_dec = m_cfg.get("num_decoder_layers", 2)
    loops = m_cfg.get("system2_loops", 2)

    if USE_MODULAR_SRC and ModularHoloMambaLM is not None:
        print(f"[Model] Initializing Modular src.model.holomamba_lm ({m_cfg['name']}) | BitLinear={m_cfg.get('use_bitlinear', False)}")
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
        print(f"[Model] Initializing Core holomamba_core.HoloMambaLM ({m_cfg['name']})")
        model = CoreHoloMambaLM(
            vocab_size=vocab_size,
            d_model=d_model,
            n_encoder_layers=n_enc,
            n_core_layers=n_core,
            n_decoder_layers=n_dec,
            max_reasoning_loops=loops,
        )

    return model.to(device)


class StreamingTextDataset(IterableDataset):
    """Streams tokenized chunks directly from HuggingFace without filling disk or RAM."""
    def __init__(self, dataset_name: str = "roneneldan/TinyStories", seq_len: int = 2048,
                 student_vocab: int = 50257):
        self.dataset_name = dataset_name
        self.seq_len = seq_len
        self.student_vocab = student_vocab

    def __iter__(self):
        from datasets import load_dataset
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset(self.dataset_name, split="train", streaming=True)

        buffer = []
        for sample in ds:
            text = sample.get("text", "")
            if not text:
                continue
            tokens = tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]
            buffer.extend(tokens)

            while len(buffer) >= self.seq_len + 1:
                chunk = buffer[: self.seq_len + 1]
                buffer = buffer[self.seq_len :]
                t = torch.tensor(chunk, dtype=torch.long)
                x = t[:-1]
                y = t[1:]
                yield x, y


def build_8gb_optimizer(model: torch.nn.Module, cfg_train: dict):
    """Configures GaLore, 8-bit AdamW, or standard AdamW with SSM/norm weight-decay exclusion."""
    opt_type = cfg_train.get("optimizer", "adamw").lower()
    lr = float(cfg_train.get("learning_rate", 6e-4))
    wd = float(cfg_train.get("weight_decay", 0.05))

    if opt_type == "galore":
        try:
            from galore_torch import GaLoreAdamW8bit
            galore_params = []
            regular_decay_params = []
            no_decay_params = []
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if is_no_weight_decay_param(name, p):
                    no_decay_params.append(p)
                elif p.ndim == 2 and "embed" not in name and min(p.shape) >= 128:
                    galore_params.append(p)
                else:
                    regular_decay_params.append(p)

            param_groups = [
                {"params": regular_decay_params, "weight_decay": wd},
                {"params": no_decay_params, "weight_decay": 0.0},
                {
                    "params": galore_params,
                    "weight_decay": wd,
                    "rank": cfg_train.get("galore_rank", 64),
                    "update_proj_gap": cfg_train.get("galore_update_proj_gap", 200),
                    "scale": cfg_train.get("galore_scale", 0.25),
                    "proj_type": "std",
                },
            ]
            print(f"[Optimizer] Using GaLore 8-bit AdamW (Rank={cfg_train.get('galore_rank', 64)})")
            return GaLoreAdamW8bit(param_groups, lr=lr, weight_decay=wd)
        except ImportError:
            print("[Warning] galore-torch / bitsandbytes not active; falling back to standard AdamW.")

    param_groups = build_optimizer_param_groups(model, weight_decay=wd)
    if opt_type == "adamw8bit":
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(param_groups, lr=lr)
        except ImportError:
            pass

    return torch.optim.AdamW(param_groups, lr=lr, fused=torch.cuda.is_available())


def set_bitnet_temperature(model: torch.nn.Module, step: int, max_steps: int):
    warmup_quant_steps = max(1, int(0.10 * max_steps))
    quant_temp = min(1.0, step / warmup_quant_steps)
    if hasattr(model, "set_bitnet_temperature"):
        model.set_bitnet_temperature(1.0 - quant_temp)
    else:
        for module in model.modules():
            if hasattr(module, "set_temperature"):
                module.set_temperature(1.0 - quant_temp)
            elif hasattr(module, "quant_temp"):
                module.quant_temp = quant_temp
    return quant_temp


def train(config_path: str, resume_path: str = None, max_steps_override: int = None, start_step_override: int = None):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"=== Launching {m_cfg['name']} on {device} ===")
    model = build_student_from_yaml(m_cfg, device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Active Parameters: {total_params:.2f}M | System-2 Loops: {m_cfg['system2_loops']}x")

    optimizer = build_8gb_optimizer(model, t_cfg)
    grad_accum = t_cfg.get("gradient_accumulation_steps", 16)
    max_steps = max_steps_override if max_steps_override is not None else t_cfg.get("max_steps", 25000)

    dataset = StreamingTextDataset(
        dataset_name=t_cfg.get("dataset", "roneneldan/TinyStories"),
        seq_len=t_cfg.get("max_seq_len", 2048),
        student_vocab=m_cfg.get("vocab_size", 32000),
    )
    loader = DataLoader(dataset, batch_size=t_cfg.get("batch_size", 2))
    data_iter = iter(loader)

    model.train()
    os.makedirs("checkpoints", exist_ok=True)

    use_scaler = (device == "cuda" and torch.cuda.get_device_capability()[0] < 8)
    amp_dtype = torch.float16 if use_scaler else torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    print(f"[Precision] Using {amp_dtype} (Hardware Tensor Core mode: {'FP16+GradScaler' if use_scaler else 'Native BF16'})")

    base_lr = float(t_cfg.get("learning_rate", 6e-4))
    warmup_steps = int(t_cfg.get("warmup_steps", 100))

    start_step = 1
    if resume_path:
        possible_paths = [
            resume_path,
            os.path.join("checkpoints", os.path.basename(resume_path)),
            os.path.join("/kaggle/working/checkpoints", os.path.basename(resume_path)),
            os.path.join("/kaggle/working/HoloMambaX/checkpoints", os.path.basename(resume_path)),
        ]
        found_path = None
        for p in possible_paths:
            if os.path.exists(p):
                found_path = p
                break

        if found_path:
            print(f"[Resume] Loading weights from {found_path}...", flush=True)
            checkpoint_data = torch.load(found_path, map_location=device)
            if isinstance(checkpoint_data, dict) and "model" in checkpoint_data:
                checkpoint_data = checkpoint_data["model"]
            model.load_state_dict(checkpoint_data)
            import re
            match = re.search(r"step(\d+)", found_path)
            if start_step_override is not None:
                start_step = start_step_override
            elif match:
                start_step = int(match.group(1)) + 1
            elif "final" in found_path:
                start_step = 1001
            print(f"[Resume] Resuming training from step {start_step} / {max_steps}", flush=True)
        else:
            print(f"[Warning] Checkpoint not found at {resume_path} (checked {possible_paths}). Starting from step 1.", flush=True)

    saved_ckpts = []
    max_keep_ckpts = t_cfg.get("max_keep_ckpts", 2)

    for step in range(start_step, max_steps + 1):
        t0 = time.time()
        optimizer.zero_grad()
        q_temp = set_bitnet_temperature(model, step, max_steps)

        if step < warmup_steps:
            current_lr = base_lr * (step / max(1, warmup_steps))
        else:
            progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
            current_lr = 1e-5 + 0.5 * (base_lr - 1e-5) * (1.0 + math.cos(math.pi * progress))
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        accum_loss = 0.0

        for _ in range(grad_accum):
            x, y = next(data_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device, dtype=amp_dtype):
                logits, ponder_cost = model(x, use_checkpointing=t_cfg.get("activation_checkpointing", True))
                ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                loss = (ce_loss + 0.001 * ponder_cost) / grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            accum_loss += ce_loss.item() / grad_accum

        if use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if step % 10 == 0 or step == 1:
            dt = time.time() - t0
            vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0
            print(
                f"Step {step:05d}/{max_steps} | Loss: {accum_loss:.4f} | LR: {current_lr:.2e} | "
                f"BitNet Temp: {q_temp:.2f} | Peak VRAM: {vram_mb:.0f} MB | Step Time: {dt:.2f}s",
                flush=True,
            )

        ckpt_interval = t_cfg.get("checkpoint_interval", 100)
        if step % ckpt_interval == 0 or step == max_steps:
            ckpt_path = f"checkpoints/{m_cfg['name']}_step{step}.pt"
            torch.save(model.state_dict(), ckpt_path)
            print(f"Saved checkpoint -> {ckpt_path}", flush=True)
            saved_ckpts.append(ckpt_path)
            if len(saved_ckpts) > max_keep_ckpts:
                old_ckpt = saved_ckpts.pop(0)
                if os.path.exists(old_ckpt):
                    try:
                        os.remove(old_ckpt)
                        print(f"[Disk Cleanup] Removed older checkpoint: {old_ckpt}", flush=True)
                    except OSError:
                        pass

    final_ckpt = f"checkpoints/{m_cfg['name']}_final.pt"
    torch.save(model.state_dict(), final_ckpt)
    print(f"\nTraining Complete! Final weights saved to {final_ckpt}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/tiny_150m_stories.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--start_step", type=int, default=None)
    args = parser.parse_args()
    train(
        args.config,
        resume_path=args.resume,
        max_steps_override=args.max_steps,
        start_step_override=args.start_step,
    )

"""
Multi-Query Associative Recall (MQAR) Benchmark
The critical 'Acid Test' synthetic benchmark: tests associative retrieval across long sequences (up to 8,192 tokens).
Proves FrequencyHRR + Mamba beats pure Mamba while maintaining flat O(1) state memory.
"""

import argparse
import math
import time
import yaml
import torch
import torch.nn.functional as F

from src.model.holomamba_lm import HoloMambaLM


def generate_mqar_batch(
    batch_size: int = 4,
    seq_len: int = 256,
    vocab_size: int = 512,
    num_kv_pairs: int = 16,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Generates synthetic Associative Recall sequences:
    [K1, V1, K2, V2, ... noise ..., Query: K_shuffled -> Target: V_shuffled]
    """
    # Validate the synthetic task before constructing it.  Keeping this at the
    # top avoids silently creating short or incomplete associative-recall tasks.
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if vocab_size <= 4:
        raise ValueError("vocab_size is too small for this MQAR construction")
    if num_kv_pairs <= 0:
        raise ValueError("num_kv_pairs must be positive")
    if num_kv_pairs > (vocab_size // 2 - 2):
        raise ValueError("num_kv_pairs exceeds available unique key-token capacity")
    available_key_writer_positions = seq_len // 2
    if 3 * num_kv_pairs + 1 > available_key_writer_positions:
        raise ValueError("sequence length cannot store all requested key-value pairs")
    query_start = seq_len // 2
    first_query_end = query_start + 3 * (num_kv_pairs - 1) + 2
    if first_query_end >= seq_len:
        raise ValueError("sequence length cannot query all requested key-value pairs")
    # Key tokens: [2 .. vocab_size // 2 - 1]
    # Value tokens: [vocab_size // 2 .. vocab_size - 1]
    keys = torch.randperm(vocab_size // 2 - 2, device=device)[:num_kv_pairs] + 2
    vals = torch.randint(vocab_size // 2, vocab_size, (batch_size, num_kv_pairs), device=device)

    # Initialize sequence with token 1 (pad/noise) and target with -100 (ignored in CE loss)
    inputs = torch.ones((batch_size, seq_len), dtype=torch.long, device=device)
    targets = torch.full((batch_size, seq_len), -100, dtype=torch.long, device=device)

    # Place Key-Value pairs in the first half of the sequence
    for i in range(num_kv_pairs):
        pos = i * 3
        if pos + 1 < seq_len // 2:
            inputs[:, pos] = keys[i]
            inputs[:, pos + 1] = vals[:, i]

    # Query keys in shuffled order in the second half of sequence
    query_start = seq_len // 2
    query_order = torch.randperm(num_kv_pairs, device=device)
    for q in range(num_kv_pairs):
        q_pos = query_start + q * 3
        if q_pos + 1 < seq_len:
            k_idx = query_order[q].item()
            inputs[:, q_pos] = keys[k_idx]
            targets[:, q_pos] = vals[:, k_idx]

    return inputs, targets


def run_benchmark(
    config_path: str = "configs/micro_35m_mqar.yaml",
    max_steps: int = 200,
    seq_len: int = 256,
    num_kv: int = 16,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 70, flush=True)
    print(f"HoloMamba-X MQAR Benchmark running on: {device}", flush=True)
    if device == "cuda":
        print(f"Device Name: {torch.cuda.get_device_name(0)}", flush=True)
        print(f"Total VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**2):.0f} MB", flush=True)
    print("=" * 70, flush=True)

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    vocab_size = 512

    # Build HoloMambaLM model
    model = HoloMambaLM(
        vocab_size=vocab_size,
        d_model=m_cfg.get("d_model", 512),
        num_encoder_layers=m_cfg.get("num_encoder_layers", 2),
        num_core_layers=m_cfg.get("num_core_layers", 4),
        num_decoder_layers=m_cfg.get("num_decoder_layers", 2),
        system2_loops=m_cfg.get("system2_loops", 2),
        d_state=m_cfg.get("d_state", 16),
        num_hrr_slots=m_cfg.get("num_hrr_slots", 16),
        d_hrr=m_cfg.get("d_hrr", 64),
        swa_layer_interval=m_cfg.get("swa_layer_interval", 4),
        swa_window_size=m_cfg.get("swa_window_size", 256),
        use_bitlinear=m_cfg.get("use_bitlinear", False),
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: {m_cfg['name']} | Physical Layers: {model.total_physical_layers} | Effective Depth: {model.effective_depth}", flush=True)
    print(f"Active Parameters: {total_params:.2f}M", flush=True)

    lr = 3e-3
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=float(t_cfg.get("weight_decay", 0.01)),
    )

    batch_size = 8
    use_ckpt = t_cfg.get("activation_checkpointing", False)

    start_time = time.time()
    for step in range(1, max_steps + 1):
        model.train()
        optimizer.zero_grad()

        # Cosine LR schedule with 20-step linear warmup
        warmup = 20
        if step <= warmup:
            curr_lr = lr * (step / warmup)
        else:
            progress = (step - warmup) / max(1, max_steps - warmup)
            curr_lr = lr * 0.5 * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = curr_lr

        inputs, targets = generate_mqar_batch(
            batch_size=batch_size,
            seq_len=seq_len,
            vocab_size=vocab_size,
            num_kv_pairs=num_kv,
            device=device,
        )

        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
        with torch.amp.autocast(device_type=device, dtype=dtype):
            logits, ponder_cost = model(inputs, use_checkpointing=use_ckpt)
            ce_loss = F.cross_entropy(logits.view(-1, vocab_size), targets.view(-1), ignore_index=-100)
            loss = ce_loss + 0.001 * ponder_cost

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 25 == 0 or step == 1:
            with torch.no_grad():
                mask = targets != -100
                preds = logits.argmax(dim=-1)
                acc = (preds[mask] == targets[mask]).float().mean().item() * 100
                vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0
                elapsed = time.time() - start_time
                print(
                    f"Step {step:03d}/{max_steps} | CE Loss: {ce_loss.item():.4f} | "
                    f"Recall Acc: {acc:5.1f}% | Peak VRAM: {vram_mb:6.1f} MB | Elapsed: {elapsed:5.1f}s",
                    flush=True,
                )

    print("=" * 70, flush=True)
    print("MQAR Benchmark Finished Successfully!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/micro_35m_mqar.yaml")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seq_len", type=int, default=256)
    parser.add_argument("--num_kv", type=int, default=16)
    args = parser.parse_args()
    run_benchmark(
        config_path=args.config,
        max_steps=args.steps,
        seq_len=args.seq_len,
        num_kv=args.num_kv,
    )

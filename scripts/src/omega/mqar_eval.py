"""Held-out evaluation utilities for the MQAR benchmark."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import torch

from src.train.mqar_benchmark import generate_mqar_batch


@dataclass
class MQARResult:
    recall_at_1: float
    recall_at_5: float
    recall_at_10: float
    exact_match: float
    query_count: int


def evaluate_mqar(
    model,
    batch_size: int = 8,
    seq_len: int = 128,
    vocab_size: int = 512,
    num_kv_pairs: int = 16,
    seeds: Sequence[int] = (1001, 2002, 3003),
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
) -> MQARResult:
    """Evaluate MQAR without consuming generated target tokens as conditioning."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if seq_len < 2:
        raise ValueError("seq_len must be at least 2")
    if vocab_size <= 4:
        raise ValueError("vocab_size is too small for this MQAR construction")
    if num_kv_pairs <= 0:
        raise ValueError("num_kv_pairs must be positive")

    resolved_device = torch.device(device)
    requested_device = resolved_device.type
    model_device = next(model.parameters(), None)
    if model_device is not None and model_device.device != resolved_device:
        raise ValueError(
            f"model is on {model_device.device}, but evaluation requested {resolved_device}"
        )

    model_was_training = model.training
    model.eval()
    total_queries = 0
    top1_hits = 0
    top5_hits = 0
    top10_hits = 0
    exact_items = 0
    total_items = 0

    try:
        with torch.random.fork_rng(devices=[resolved_device] if resolved_device.type == "cuda" else []):
            for seed in seeds:
                previous_global_state = torch.get_rng_state()
                previous_cuda_state = torch.cuda.get_rng_state_all() if resolved_device.type == "cuda" else None
                torch.manual_seed(int(seed))
                if resolved_device.type == "cuda":
                    torch.cuda.manual_seed_all(int(seed))

                # generate_mqar_batch currently takes device as a string.
                inputs, targets = generate_mqar_batch(
                    batch_size=batch_size,
                    seq_len=seq_len,
                    vocab_size=vocab_size,
                    num_kv_pairs=num_kv_pairs,
                    device=resolved_device.type,
                )

                with torch.no_grad():
                    if dtype is None:
                        logits, _ = model(inputs)
                    else:
                        device_type = "cuda" if requested_device.startswith("cuda") else "cpu"
                        with torch.amp.autocast(device_type=device_type, dtype=dtype):
                            logits, _ = model(inputs)

                query_mask = targets != -100
                query_logits = logits[query_mask]
                query_targets = targets[query_mask]
                if query_logits.numel() == 0:
                    torch.set_rng_state(previous_global_state)
                    if previous_cuda_state is not None:
                        torch.cuda.set_rng_state_all(previous_cuda_state)
                    continue

                topk = min(10, logits.size(-1))
                top_indices = torch.topk(query_logits, k=topk, dim=-1).indices
                targets_expanded = query_targets.unsqueeze(-1)
                top1_hits += int((top_indices[:, 0] == query_targets).sum().item())
                top5_hits += int((top_indices[:, :5] == targets_expanded).any(dim=-1).sum().item())
                top10_hits += int((top_indices[:, :10] == targets_expanded).any(dim=-1).sum().item())
                total_queries += int(query_targets.numel())

                for row in range(inputs.size(0)):
                    row_queries = query_mask[row]
                    if not bool(row_queries.any().item()):
                        continue
                    row_targets = targets[row][row_queries]
                    row_predictions = logits[row][row_queries].argmax(dim=-1)
                    exact_items += int(bool(torch.equal(row_predictions, row_targets)))
                    total_items += 1

                torch.set_rng_state(previous_global_state)
                if previous_cuda_state is not None:
                    torch.cuda.set_rng_state_all(previous_cuda_state)
    finally:
        if model_was_training:
            model.train()

    if total_queries == 0:
        return MQARResult(0.0, 0.0, 0.0, 0.0, 0)
    return MQARResult(
        recall_at_1=top1_hits / total_queries,
        recall_at_5=top5_hits / total_queries,
        recall_at_10=top10_hits / total_queries,
        exact_match=exact_items / max(total_items, 1),
        query_count=total_queries,
    )

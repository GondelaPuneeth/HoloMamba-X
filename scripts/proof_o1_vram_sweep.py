"""
Proof #3: Empirical O(1) VRAM Context Length Sweep on RTX 5050
Uses CudaGraphStepRunner from run_packed_inference.py (~25 tok/s Mode A, ~5.4 tok/s Mode B)
to continuously stream tokens and measure allocated VRAM, peak VRAM, and recurrent cache bytes
at context checkpoints, comparing against Transformer KV cache scaling.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import torch

sys.stdout.reconfigure(line_buffering=True)
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_packed_inference import CudaGraphStepRunner, load_model_and_tokenizer


def gpu_alloc_mb(device: torch.device) -> float:
    return torch.cuda.memory_allocated(device) / (1024**2)


def gpu_peak_mb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / (1024**2)


def measure_cache_bytes(cache_obj) -> int:
    total = 0

    def _walk(obj):
        nonlocal total
        if isinstance(obj, torch.Tensor):
            total += obj.nelement() * obj.element_size()
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                _walk(v)

    _walk(cache_obj)
    return total


def qwen3b_gqa2_kv_mb(seq_len: int) -> float:
    """KV cache (BF16) for cached Qwen2.5-3B-Instruct config: 36L, 2 KV heads, head_dim=128."""
    return (2 * 36 * 2 * 128 * seq_len * 2) / (1024**2)


def matched_depth_gqa8_kv_mb(seq_len: int) -> float:
    """KV cache (BF16) for a 40-layer GQA-8 Transformer (head_dim=128) matching HoloMamba effective depth."""
    return (2 * 40 * 8 * 128 * seq_len * 2) / (1024**2)


def run_mode(
    ckpt_path: Path,
    tokenizer_id: str,
    keep_packed: bool,
    checkpoints: List[int],
    device: torch.device,
) -> Dict:
    mode_name = "Packed-2bit (LUT/Triton)" if keep_packed else "Unpacked-BF16"
    print(f"\n{'=' * 98}")
    print(f"  Mode: {mode_name} | CUDA Graph O(1) Stream | Checkpoints: {checkpoints}")
    print(f"{'=' * 98}")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    model, tok, meta, eval_dtype = load_model_and_tokenizer(ckpt_path, tokenizer_id, device, keep_packed)
    baseline_weights_mb = gpu_alloc_mb(device)

    runner = CudaGraphStepRunner(model, device)
    cap_dt = runner.capture()
    torch.cuda.synchronize(device)
    capture_peak_mb = gpu_peak_mb(device)

    # Zero all leaf tensors in static_cache so stream starts cleanly at t=0.
    def _zero_tensors(obj):
        if isinstance(obj, torch.Tensor):
            obj.zero_()
        elif isinstance(obj, dict):
            for v in obj.values():
                _zero_tensors(v)
        elif isinstance(obj, list):
            for v in obj:
                _zero_tensors(v)

    _zero_tensors(runner.static_cache)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    cache_mb = measure_cache_bytes(runner.static_cache) / (1024**2)
    print(
        f"Loaded ({eval_dtype}) | Weights+Buffers={baseline_weights_mb:.1f} MB | "
        f"Static Cache={cache_mb:.2f} MB | Capture Peak={capture_peak_mb:.1f} MB ({cap_dt:.2f}s)"
    )

    vocab_size = int(getattr(model, "vocab_size", 151936))
    max_ctx = max(checkpoints)
    ckpt_set = set(checkpoints)

    torch.manual_seed(42)
    token_stream = torch.randint(10, min(vocab_size, 50000), (max_ctx,)).tolist()

    header = (
        f"{'Context':>8} | {'Alloc VRAM':>11} | {'Peak VRAM':>11} | {'Recurrent':>10} | "
        f"{'Qwen3B KV':>10} | {'40L GQA8 KV':>11} | {'Seg tok/s':>9}"
    )
    print(f"\n{header}")
    print("-" * len(header))

    rows = []
    seg_start_t = time.perf_counter()
    seg_start_step = 0

    for t in range(1, max_ctx + 1):
        runner.step(token_stream[t - 1])
        if t in ckpt_set:
            torch.cuda.synchronize(device)
            dt = max(time.perf_counter() - seg_start_t, 1e-6)
            seg_toks = t - seg_start_step
            tok_s = seg_toks / dt

            alloc_mb = gpu_alloc_mb(device)
            peak_mb = gpu_peak_mb(device)
            c_bytes = measure_cache_bytes(runner.static_cache)
            c_mb = c_bytes / (1024**2)
            q3b_kv = qwen3b_gqa2_kv_mb(t)
            g8_kv = matched_depth_gqa8_kv_mb(t)

            row = {
                "context_len": t,
                "alloc_mb": round(alloc_mb, 3),
                "peak_mb": round(peak_mb, 3),
                "cache_mb": round(c_mb, 4),
                "cache_bytes": c_bytes,
                "qwen3b_kv_mb": round(q3b_kv, 2),
                "gqa8_40l_kv_mb": round(g8_kv, 2),
                "seg_tok_s": round(tok_s, 2),
            }
            rows.append(row)
            print(
                f"{t:>8} | {alloc_mb:>8.1f} MB | {peak_mb:>8.1f} MB | {c_mb:>7.2f} MB | "
                f"{q3b_kv:>7.1f} MB | {g8_kv:>8.1f} MB | {tok_s:>9.2f}"
            )
            seg_start_t = time.perf_counter()
            seg_start_step = t

    alloc_vals = [r["alloc_mb"] for r in rows]
    peak_vals = [r["peak_mb"] for r in rows]
    cache_bytes_set = {r["cache_bytes"] for r in rows}

    summary = {
        "mode": mode_name,
        "keep_packed": keep_packed,
        "weights_mb": round(baseline_weights_mb, 3),
        "capture_peak_mb": round(capture_peak_mb, 3),
        "alloc_min_mb": min(alloc_vals),
        "alloc_max_mb": max(alloc_vals),
        "alloc_delta_mb": round(max(alloc_vals) - min(alloc_vals), 4),
        "peak_min_mb": min(peak_vals),
        "peak_max_mb": max(peak_vals),
        "peak_delta_mb": round(max(peak_vals) - min(peak_vals), 4),
        "cache_bytes_invariant": len(cache_bytes_set) == 1,
        "rows": rows,
    }

    print(
        f"\n[Summary: {mode_name}] "
        f"Alloc delta={summary['alloc_delta_mb']:.4f} MB | "
        f"Peak delta={summary['peak_delta_mb']:.4f} MB | "
        f"Cache byte-invariant={summary['cache_bytes_invariant']}"
    )

    del runner, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description="HoloMamba-X 1.5B Empirical O(1) VRAM Sweep")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/holomamba_1_5b_pol_latest.bitnet"))
    p.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--mode", choices=["bf16", "packed", "both"], default="both")
    p.add_argument("--bf16-checkpoints", type=str, default="512,1024,2048,4096,8192,16384")
    p.add_argument("--packed-checkpoints", type=str, default="512,1024")
    p.add_argument("--out-json", type=Path, default=Path("checkpoints/proof_o1_vram_results.json"))
    args = p.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for VRAM sweep.")

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(device)
    gpu_total_mb = torch.cuda.get_device_properties(device).total_memory / (1024**2)
    print("=" * 98)
    print("  HoloMamba-X 1.5B — Proof #3: O(1) VRAM Context-Length Sweep (Zero Extra Training)")
    print(f"  GPU: {gpu_name} ({gpu_total_mb:.0f} MB VRAM) | Checkpoint: {args.checkpoint}")
    print("=" * 98)

    results = {"gpu_name": gpu_name, "gpu_total_mb": round(gpu_total_mb, 1), "runs": []}

    if args.mode in ("bf16", "both"):
        ckpts_bf16 = sorted({int(x.strip()) for x in args.bf16_checkpoints.split(",") if x.strip()})
        results["runs"].append(run_mode(args.checkpoint, args.tokenizer, False, ckpts_bf16, device))

    if args.mode in ("packed", "both"):
        ckpts_packed = sorted({int(x.strip()) for x in args.packed_checkpoints.split(",") if x.strip()})
        results["runs"].append(run_mode(args.checkpoint, args.tokenizer, True, ckpts_packed, device))

    # Project 32K & 64K comparison cleanly from measured static cache bytes
    last_cache_mb = results["runs"][0]["rows"][-1]["cache_mb"]
    print(f"\n{'=' * 98}")
    print(f"  32K / 64K PROJECTION (Verified Static CUDA Graph Cache = {last_cache_mb:.2f} MB)")
    print(f"{'=' * 98}")
    for seq_len in [16384, 32768, 65536]:
        q3b = qwen3b_gqa2_kv_mb(seq_len)
        g8 = matched_depth_gqa8_kv_mb(seq_len)
        print(
            f"  {seq_len:>6} tok | HoloMamba cache={last_cache_mb:>5.2f} MB | "
            f"Qwen2.5-3B KV={q3b:>7.1f} MB ({q3b/last_cache_mb:>5.0f}x) | "
            f"40L GQA-8 KV={g8:>8.1f} MB ({g8/last_cache_mb:>5.0f}x)"
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full sweep metrics -> {args.out_json}")


if __name__ == "__main__":
    main()

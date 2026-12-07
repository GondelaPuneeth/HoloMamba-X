"""
run_packed_inference.py
Fast local inference, CUDA-Graph decode acceleration, and benchmark runner for
packed HoloMamba-X 1.5B (.bitnet) on 8 GB GPUs (RTX 5050 Laptop GPU) or CPU.

Usage:
  # Fast BF16 + CUDA Graph (default: ~2.73 GB VRAM, eliminates ~750 Python launches/token)
  python run_packed_inference.py --checkpoint checkpoints/holomamba_1_5b_pol_latest.bitnet

  # Ultra-low VRAM (<1.0 GB) + Fused Triton/LUT 2-bit GEMV + CUDA Graph
  python run_packed_inference.py --checkpoint checkpoints/holomamba_1_5b_pol_latest.bitnet --packed

  # Side-by-side speed benchmark (Eager vs CUDA Graph)
  python run_packed_inference.py --checkpoint checkpoints/holomamba_1_5b_pol_latest.bitnet --bench
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, List, Optional

import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.layers.bitnet_packed_reader import load_packed_bitnet_model
from src.layers.bitnet_triton_kernel import HAS_TRITON
from src.model.holomamba_lm import HoloMambaLM


def _copy_cache_inplace(dst: Any, src: Any) -> None:
    """Copies every tensor in nested model_cache (dict/list) in-place for static CUDA Graph addresses."""
    if isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor):
        dst.copy_(src)
    elif isinstance(dst, dict) and isinstance(src, dict):
        for k in dst:
            if dst[k] is not None and src[k] is not None:
                _copy_cache_inplace(dst[k], src[k])
    elif isinstance(dst, list) and isinstance(src, list):
        for d_item, s_item in zip(dst, src):
            _copy_cache_inplace(d_item, s_item)


def _clone_cache(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, dict):
        return {k: _clone_cache(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_cache(v) for v in obj]
    return obj


def _clone_containers(obj: Any) -> Any:
    """Clones nested dict/list wrappers while keeping exact leaf Tensor object references."""
    if isinstance(obj, dict):
        return {k: _clone_containers(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clone_containers(v) for v in obj]
    return obj


class CudaGraphStepRunner:
    """
    Captures model.step_token() into a single CUDA Graph so all 40 effective layers
    (~750 GPU ops) replay in ONE launch per token with zero Python/WDDM overhead.
    """

    def __init__(self, model: HoloMambaLM, device: torch.device) -> None:
        self.model = model
        self.device = device
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_tok: Optional[torch.Tensor] = None
        self.static_cache: Optional[dict] = None
        self.static_logits: Optional[torch.Tensor] = None

    @torch.no_grad()
    def capture(self) -> float:
        t0 = time.perf_counter()
        # Disable dynamic CPU-sync early exit inside System-2 core so graph is 100% static
        if hasattr(self.model, "system2_core"):
            self.model.system2_core.adaptive_halt = False
            self.model.system2_core.halt_threshold = 1.0

        self.static_tok = torch.zeros((1, 1), dtype=torch.long, device=self.device)

        # Warmup on a side stream so all cache tensors & cuFFT/Triton plans allocate before capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(device=self.device))
        with torch.cuda.stream(s):
            _, cache0 = self.model.step_token(self.static_tok, model_cache=None)
            self.static_cache = _clone_cache(cache0)
            for _ in range(2):
                logits_w, new_c = self.model.step_token(
                    self.static_tok, model_cache=_clone_containers(self.static_cache)
                )
                _copy_cache_inplace(self.static_cache, new_c)
            self.static_logits = logits_w.detach().clone()
        torch.cuda.current_stream(device=self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        # Capture with fresh container wrappers so step_token() leaves self.static_cache pointing to inputs
        self.graph = torch.cuda.CUDAGraph()
        capture_cache_arg = _clone_containers(self.static_cache)
        with torch.cuda.graph(self.graph):
            out_logits, new_cache = self.model.step_token(self.static_tok, model_cache=capture_cache_arg)
            self.static_logits.copy_(out_logits)
            _copy_cache_inplace(self.static_cache, new_cache)

        torch.cuda.synchronize(self.device)
        return time.perf_counter() - t0

    @torch.no_grad()
    def load_prefill_cache(self, prefill_cache: dict) -> None:
        _copy_cache_inplace(self.static_cache, prefill_cache)

    @torch.no_grad()
    def step(self, tok_id: int) -> torch.Tensor:
        self.static_tok.fill_(tok_id)
        self.graph.replay()
        return self.static_logits


def _ban_repeated_ngrams(logits: torch.Tensor, seq: List[int], n: int) -> None:
    if n <= 1 or len(seq) < n - 1:
        return
    prefix = tuple(seq[-(n - 1) :])
    banned = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i : i + n - 1]) == prefix:
            banned.add(seq[i + n - 1])
    if banned:
        logits[:, list(banned)] = -float("inf")


@torch.no_grad()
def stream_generate(
    model: HoloMambaLM,
    prompt_ids: List[int],
    decode_fn,
    eos_id: int,
    device: torch.device,
    graph_runner: Optional[CudaGraphStepRunner] = None,
    max_new_tokens: int = 128,
    temperature: float = 0.6,
    top_k: int = 40,
    top_p: float = 0.9,
    repetition_penalty: float = 1.35,
    no_repeat_ngram_size: int = 2,
    silent: bool = False,
) -> tuple[str, int, float, float]:
    """O(1)-memory token-by-token generation with optional CUDA Graph acceleration."""
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    t_pre = time.perf_counter()
    logits, cache = model.prefill(inp)
    if graph_runner is not None:
        graph_runner.load_prefill_cache(cache)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_dt = max(time.perf_counter() - t_pre, 1e-6)

    generated: List[int] = []
    printed_len = 0
    stop_strings = ("\nUser:", "</tool_call>")
    t_dec = time.perf_counter()

    for step in range(max_new_tokens):
        if step > 0:
            if graph_runner is not None:
                logits = graph_runner.step(generated[-1])
            else:
                curr = torch.tensor([[generated[-1]]], dtype=torch.long, device=device)
                logits, cache = model.step_token(curr, model_cache=cache)

        next_logits = logits[:, -1, :].float().clone()

        if repetition_penalty != 1.0 and generated:
            window = list(set(generated[-64:]))
            idx = torch.tensor([window], dtype=torch.long, device=device)
            vals = torch.gather(next_logits, 1, idx)
            vals = torch.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
            next_logits.scatter_(1, idx, vals)

        _ban_repeated_ngrams(next_logits, generated, no_repeat_ngram_size)

        if temperature <= 1e-5 or top_k == 1:
            tok_id = int(torch.argmax(next_logits, dim=-1).item())
        else:
            next_logits = next_logits / temperature
            if top_k > 0:
                kth = torch.topk(next_logits, min(top_k, next_logits.size(-1)))[0][:, [-1]]
                next_logits[next_logits < kth] = -float("inf")
            probs = torch.softmax(next_logits, dim=-1)
            if 0.0 < top_p < 1.0:
                sp, si = torch.sort(probs, descending=True)
                mask = torch.cumsum(sp, dim=-1) > top_p
                mask[:, 1:] = mask[:, :-1].clone()
                mask[:, 0] = False
                probs[mask.scatter(1, si, mask)] = 0.0
                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            tok_id = int(torch.multinomial(probs, num_samples=1).item())

        if tok_id == eos_id:
            break

        generated.append(tok_id)
        if not silent:
            text = decode_fn(generated)
            if any(s in text for s in stop_strings):
                for s in stop_strings:
                    if s in text:
                        text = text.split(s, 1)[0]
                if len(text) > printed_len:
                    print(text[printed_len:], end="", flush=True)
                break
            if len(text) > printed_len:
                print(text[printed_len:], end="", flush=True)
                printed_len = len(text)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_dt = max(time.perf_counter() - t_dec, 1e-6)
    if not silent:
        print()
    return decode_fn(generated), len(generated), prefill_dt, decode_dt


def load_model_and_tokenizer(ckpt_path: Path, tokenizer_id: str, device: torch.device, keep_packed: bool):
    from transformers import AutoTokenizer

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = payload.get("arch") or {
        "vocab_size": 151936,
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
        "swa_window_size": 256,
        "swa_num_heads": 8,
        "use_bitlinear": True,
    }
    meta = payload.get("metadata", {})
    del payload

    if device.type == "cuda":
        eval_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        eval_dtype = torch.float32

    torch.set_default_dtype(eval_dtype)
    try:
        with torch.device(device):
            model = HoloMambaLM(**arch)
    finally:
        torch.set_default_dtype(torch.float32)

    model = load_packed_bitnet_model(ckpt_path, model, device=device, keep_packed_in_vram=keep_packed)
    tok = AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)
    return model, tok, meta, eval_dtype


def main() -> None:
    p = argparse.ArgumentParser(description="Fast CUDA-Graph + Fused-Ternary inference for HoloMamba-X 1.5B (.bitnet)")
    p.add_argument("--checkpoint", type=Path, default=Path("checkpoints/holomamba_1_5b_pol_latest.bitnet"))
    p.add_argument("--tokenizer", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--packed", action="store_true", help="Keep weights 2-bit packed (<1 GB VRAM, Triton/LUT)")
    p.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph decode capture")
    p.add_argument("--bench", action="store_true", help="Benchmark Eager vs CUDA Graph decode speed")
    p.add_argument("--prompt", type=str, default=None, help="Single prompt (omit for interactive chat)")
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--rep-penalty", type=float, default=1.35)
    p.add_argument("--no-repeat-ngram", type=int, default=2)
    args = p.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint.resolve()}")

    device = torch.device(args.device)
    backend = ("Triton-2bit-GEMV" if HAS_TRITON else "PyTorch-256LUT") if args.packed else "Unpacked-BF16"
    print(f"Loading {args.checkpoint} on {device} | mode={backend}...")
    model, tok, meta, dtype = load_model_and_tokenizer(args.checkpoint, args.tokenizer, device, args.packed)

    graph_runner: Optional[CudaGraphStepRunner] = None
    if device.type == "cuda" and not args.no_cuda_graph:
        try:
            runner = CudaGraphStepRunner(model, device)
            cap_dt = runner.capture()
            graph_runner = runner
            print(f"[CUDA Graph] Captured 40-layer step_token in {cap_dt:.2f}s (1 GPU launch/token)")
        except Exception as e:
            print(f"[CUDA Graph] Capture skipped ({type(e).__name__}: {e}); falling back to eager mode.")

    vram_str = f" | VRAM={torch.cuda.memory_allocated(device) / (1024**3):.2f} GB" if device.type == "cuda" else ""
    print(f"Ready | dtype={dtype} | backend={backend} | cuda_graph={graph_runner is not None}{vram_str}")

    encode = lambda t: tok.encode(t, add_special_tokens=False)
    decode = lambda ids: tok.decode(ids, skip_special_tokens=True)
    eos_id = int(tok.eos_token_id or 0)

    if args.bench:
        prompt_ids = encode("User: Who are you?\nAssistant:")
        print("\n[Benchmark] Running 48-token decode (Eager vs CUDA Graph)...")
        txt_e, n_e, pre_e, dec_e = stream_generate(
            model, prompt_ids, decode, eos_id, device, graph_runner=None,
            max_new_tokens=48, temperature=0.0, no_repeat_ngram_size=args.no_repeat_ngram, silent=True,
        )
        print(f"  Eager      : {n_e} tok in {dec_e:.2f}s = {n_e / dec_e:.2f} tok/s (prefill {pre_e:.2f}s)")
        if graph_runner is not None:
            txt_g, n_g, pre_g, dec_g = stream_generate(
                model, prompt_ids, decode, eos_id, device, graph_runner=graph_runner,
                max_new_tokens=48, temperature=0.0, no_repeat_ngram_size=args.no_repeat_ngram, silent=True,
            )
            speedup = (n_g / dec_g) / max(n_e / dec_e, 1e-6)
            parity = "EXACT" if txt_e == txt_g else f"DIFF(e={len(txt_e)}, g={len(txt_g)})"
            print(f"  CUDA Graph : {n_g} tok in {dec_g:.2f}s = {n_g / dec_g:.2f} tok/s ({speedup:.2f}x speedup | greedy parity={parity})")
        return

    def ask(user_text: str) -> None:
        formatted = f"User: {user_text.strip()}\nAssistant:"
        print("\nHoloMamba-X: ", end="", flush=True)
        _, n_tok, pre_dt, dec_dt = stream_generate(
            model, encode(formatted), decode, eos_id, device, graph_runner=graph_runner,
            max_new_tokens=args.max_tokens, temperature=args.temperature,
            repetition_penalty=args.rep_penalty, no_repeat_ngram_size=args.no_repeat_ngram,
        )
        print(f"  [decode: {n_tok} tok in {dec_dt:.2f}s = {n_tok / dec_dt:.1f} tok/s | prefill: {pre_dt:.2f}s]")

    if args.prompt:
        ask(args.prompt)
        return

    print("\nInteractive chat (type 'exit' to quit):")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit", "q"}:
            break
        ask(q)


if __name__ == "__main__":
    main()
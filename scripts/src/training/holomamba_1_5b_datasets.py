"""
src/training/holomamba_1_5b_datasets.py
Streaming 3-Stage Curriculum Dataset for HoloMamba-X 1.5B BitNet (4.5B Effective):
  - Stage 1 (primary_english):    Primary (Grades 1-5) English, basic word meanings, elementary science
  - Stage 2 (secondary_graduate): Secondary (Grades 6-12) & Entry-Level Graduate STEM/Humanities textbooks
  - Stage 3 (qwen_reasoning):     Qwen-distilled inch-by-inch CoT explanations, OpenThoughts, OpenHermes, GSM8K, MMLU

Uses HuggingFace streaming mode (minimal disk footprint) with subword BPE tokenization
(vocab aligned to 50,304) and automatic offline smoke fallback.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple
import torch
from torch.utils.data import IterableDataset


STAGE_CURRICULUM: Dict[str, List[Tuple[str, Optional[str], str]]] = {
    "primary_english": [
        ("roneneldan/TinyStories", None, "train"),
        ("HuggingFaceTB/cosmopedia", "stories", "train"),
        ("HuggingFaceTB/cosmopedia", "khanacademy", "train"),
        ("wikimedia/wikipedia", "20231101.simple", "train"),
    ],
    "secondary_graduate": [
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train"),
        ("wikimedia/wikipedia", "20231101.en", "train"),
        ("open-phi/textbooks", None, "train"),
        ("allenai/sciq", None, "train"),
        ("camel-ai/math", None, "train"),
        ("camel-ai/physics", None, "train"),
        ("camel-ai/chemistry", None, "train"),
        ("camel-ai/biology", None, "train"),
    ],
    "qwen_reasoning": [
        ("open-thoughts/OpenThoughts-114k", None, "train"),
        ("teknium/OpenHermes-2.5", None, "train"),
        ("openai/gsm8k", "main", "train"),
        ("cais/mmlu", "all", "auxiliary_train"),
    ],
}

_OFFLINE_SAMPLES: Dict[str, List[str]] = {
    "primary_english": [
        "Word: Photosynthesis. Meaning: The process by which green plants use sunlight, water, and carbon dioxide to make food and release oxygen.",
        "Basic Arithmetic: Multiplication is repeated addition. For example, 4 times 3 equals 4 + 4 + 4 = 12.",
    ],
    "secondary_graduate": [
        "Physics (Kinematics): Under constant acceleration a, velocity satisfies v = u + a*t and displacement satisfies s = u*t + 0.5*a*t^2.",
        "Linear Algebra (Eigenvalues): A scalar lambda is an eigenvalue of square matrix A if there exists a non-zero vector v such that A*v = lambda*v.",
    ],
    "qwen_reasoning": [
        "Question: Explain why a right triangle with sides 3 and 4 has hypotenuse 5.\n"
        "Step 1 (Intuition): The hypotenuse is the longest side opposite the 90-degree angle.\n"
        "Step 2 (Formula): By Pythagoras' theorem, c^2 = a^2 + b^2.\n"
        "Step 3 (Calculation): c^2 = 3^2 + 4^2 = 9 + 16 = 25, so c = sqrt(25) = 5.",
    ],
}


def build_subword_tokenizer(vocab_limit: int = 50304) -> Tuple[Callable[[str], List[int]], int]:
    """
    Loads GPT-2 / tiktoken BPE subword tokenizer (50,257 tokens, aligned cleanly inside 50,304).
    Falls back gracefully to UTF-8 byte encoding if tiktoken/transformers are unavailable offline.
    """
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        eos_id = enc.eot_token
        return (lambda text: [t for t in enc.encode_ordinary(text) if t < vocab_limit]), eos_id
    except Exception:
        pass
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        eos_id = int(tok.eos_token_id or 50256)
        return (lambda text: [t for t in tok.encode(text, add_special_tokens=False) if t < vocab_limit]), eos_id
    except Exception:
        # Pure stdlib UTF-8 byte fallback for offline smoke tests
        return (lambda text: list(text.encode("utf-8", errors="ignore"))), 0


def _format_record(stage: str, row: Dict[str, Any]) -> Optional[str]:
    """Normalizes diverse HuggingFace educational & Qwen-distilled schemas into clean tutor prose."""
    # Camel-AI / OpenHermes / OpenThoughts conversation format
    if "conversations" in row and isinstance(row["conversations"], list):
        parts = []
        for turn in row["conversations"]:
            role = "Student" if turn.get("from") in ("human", "user") else "Tutor"
            val = str(turn.get("value", "")).strip()
            if val:
                parts.append(f"{role}: {val}")
        return "\n".join(parts) if parts else None

    if "message_1" in row and "message_2" in row:
        return f"Student: {row['message_1']}\nTutor: {row['message_2']}"

    # GSM8K / SciQ / Qwen distilled JSONL
    if "question" in row and ("answer" in row or "correct_answer" in row):
        q = str(row["question"]).strip()
        ans = str(row.get("answer") or f"{row.get('correct_answer', '')}. {row.get('support', '')}").strip()
        return f"Question: {q}\nStep-by-Step Explanation:\n{ans}"

    # MMLU multiple choice
    if "question" in row and "choices" in row and "answer" in row:
        choices = row["choices"]
        ans_idx = int(row["answer"])
        ans_text = choices[ans_idx] if 0 <= ans_idx < len(choices) else str(ans_idx)
        return f"Question: {row['question']}\nCorrect Answer: {ans_text}"

    # Textbooks / Wikipedia / FineWeb-Edu / Cosmopedia
    title = str(row.get("title", "")).strip()
    text = str(row.get("text") or row.get("content") or row.get("markdown") or "").strip()
    if not text:
        return None
    return f"Topic: {title}\n{text}" if title else text


class HoloMamba15BCurriculumDataset(IterableDataset):
    """
    Token-packed streaming IterableDataset for HoloMamba-X 1.5B BitNet.
    Interleaves curated Primary, Secondary, Entry-Graduate, and Qwen-distilled sources.
    """

    def __init__(
        self,
        encode_fn: Callable[[str], List[int]],
        eos_id: int,
        stage: str = "primary_english",
        seq_len: int = 512,
        qwen_jsonl_path: Optional[str] = None,
        offline_smoke: bool = False,
        max_samples: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.encode_fn = encode_fn
        self.eos_id = eos_id
        self.stage = stage
        self.seq_len = seq_len
        self.qwen_jsonl_path = Path(qwen_jsonl_path) if qwen_jsonl_path else None
        self.offline_smoke = offline_smoke
        self.max_samples = max_samples

    def _iter_texts(self) -> Iterator[str]:
        # Optional local Qwen2.5-7B/14B distilled JSONL stream
        if self.qwen_jsonl_path and self.qwen_jsonl_path.exists():
            with self.qwen_jsonl_path.open("r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.strip():
                        continue
                    formatted = _format_record(self.stage, json.loads(line))
                    if formatted:
                        yield formatted
            return

        if self.offline_smoke:
            pool = _OFFLINE_SAMPLES.get(self.stage, _OFFLINE_SAMPLES["primary_english"])
            for i in range(self.max_samples or 64):
                yield pool[i % len(pool)]
            return

        try:
            from datasets import load_dataset
            streams = []
            for ds_name, cfg, split in STAGE_CURRICULUM.get(self.stage, []):
                try:
                    ds = (
                        load_dataset(ds_name, cfg, split=split, streaming=True)
                        if cfg
                        else load_dataset(ds_name, split=split, streaming=True)
                    )
                    streams.append(iter(ds))
                except Exception as exc:
                    print(f"[HoloMamba15BCurriculum] Skipping {ds_name}: {exc}")

            if not streams:
                raise RuntimeError("No HuggingFace streams opened.")

            yielded = 0
            while streams:
                active = []
                for it in streams:
                    try:
                        row = next(it)
                        formatted = _format_record(self.stage, row)
                        if formatted:
                            yield formatted
                            yielded += 1
                            if self.max_samples and yielded >= self.max_samples:
                                return
                        active.append(it)
                    except StopIteration:
                        continue
                streams = active
        except Exception as exc:
            print(f"[HoloMamba15BCurriculum] Offline fallback ({exc})")
            pool = _OFFLINE_SAMPLES.get(self.stage, _OFFLINE_SAMPLES["primary_english"])
            for i in range(self.max_samples or 32):
                yield pool[i % len(pool)]

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor]]:
        buf: List[int] = []
        block = self.seq_len + 1
        for text in self._iter_texts():
            ids = self.encode_fn(text)
            if not ids:
                continue
            buf.extend(ids)
            buf.append(self.eos_id)
            while len(buf) >= block:
                chunk = buf[:block]
                buf = buf[block:]
                yield (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )
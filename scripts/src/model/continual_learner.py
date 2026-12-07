"""
src/model/continual_learner.py
On-Demand Continual Self-Learning Engine for Mirage-Omni.
Instead of re-reading uploaded documents on every query:
  1. When a user asks about a passage, Mirage-Omni locates the relevant chunk.
  2. Fast Tier (HRR Brain Absorption): Streams the passage through HoloMambaLM
     using build_knowledge_cartridge() + merge_cartridges() into a persistent
     on-disk HRR brain state (learned_brain.hkc) so it never needs to re-read it.
  3. Deep Tier (Micro-TTT Consolidation): Runs 3-5 low-LR gradient steps on the
     newly discovered passage (with replay protection) so the model itself learns
     the concept permanently in its weights, then teaches the user.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.hrr_cartridge import build_knowledge_cartridge, merge_cartridges


class OnDemandContinualLearner:
    """
    Just-in-time continual learner that consumes user document passages once
    (HRR phase absorption + optional micro-TTT weight consolidation) and recalls
    them directly from the model's own learned state on future queries.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        storage_dir: Path | str = "checkpoints/mirage_omni/continual_brain",
        device: Optional[torch.device] = None,
        enable_weight_ttt: bool = True,
        ttt_steps: int = 3,
        ttt_lr: float = 1e-4,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.enable_weight_ttt = enable_weight_ttt
        self.ttt_steps = ttt_steps
        self.ttt_lr = ttt_lr

        self.brain_path = self.storage_dir / "learned_brain.hkc"
        self.weights_path = self.storage_dir / "learned_ttt_weights.pt"
        self.ledger_path = self.storage_dir / "consumed_ledger.json"

        self.brain_cartridge: Optional[dict] = None
        self.consumed_chunks: Dict[str, Dict[str, Any]] = {}
        self.replay_buffer: List[str] = []

        self._load_state()

    def _load_state(self) -> None:
        if self.ledger_path.exists():
            try:
                data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
                self.consumed_chunks = data.get("consumed_chunks", {})
                self.replay_buffer = data.get("replay_buffer", [])[-32:]
            except Exception:
                self.consumed_chunks = {}

        if self.brain_path.exists():
            try:
                self.brain_cartridge = torch.load(self.brain_path, map_location=self.device, weights_only=False)
            except Exception:
                self.brain_cartridge = None

        if self.enable_weight_ttt and self.weights_path.exists():
            try:
                sd = torch.load(self.weights_path, map_location=self.device, weights_only=True)
                self.model.backbone.load_state_dict(sd, strict=False)
            except Exception:
                pass

    def _save_state(self) -> None:
        self.ledger_path.write_text(
            json.dumps(
                {
                    "consumed_chunks": self.consumed_chunks,
                    "replay_buffer": self.replay_buffer[-32:],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        if self.brain_cartridge is not None:
            torch.save(self.brain_cartridge, self.brain_path)
        if self.enable_weight_ttt:
            torch.save(self.model.backbone.state_dict(), self.weights_path)

    def is_consumed(self, chunk_key: str) -> bool:
        return str(chunk_key) in self.consumed_chunks

    def _micro_ttt_consolidate(self, training_text: str) -> float:
        """
        Surgical 3-step Test-Time Training (TTT) update on the newly found passage
        mixed with 1 replay passage from prior learning to prevent catastrophic forgetting.
        """
        texts = [training_text]
        if self.replay_buffer:
            texts.append(self.replay_buffer[-1])

        seqs = []
        for t in texts:
            ids = [self.tokenizer.bos_id] + self.tokenizer.encode(t, register_new=False)[:190] + [self.tokenizer.eos_id]
            if len(ids) >= 6:
                seqs.append(ids)
        if not seqs:
            return 0.0

        max_len = max(len(s) for s in seqs)
        pad_id = self.tokenizer.pad_id
        batch = torch.tensor(
            [s + [pad_id] * (max_len - len(s)) for s in seqs],
            dtype=torch.long,
            device=self.device,
        )
        x, y = batch[:, :-1], batch[:, 1:]

        # Update only lightweight decoder + final_norm parameters for fast, safe consolidation
        trainable = list(self.model.backbone.decoder.parameters()) + list(self.model.backbone.final_norm.parameters())
        optimizer = torch.optim.AdamW(trainable, lr=self.ttt_lr, weight_decay=0.01)

        self.model.backbone.train()
        last_loss = 0.0
        for _ in range(self.ttt_steps):
            optimizer.zero_grad(set_to_none=True)
            logits, ponder_cost = self.model.backbone(x, use_checkpointing=False)
            ce = F.cross_entropy(
                logits.reshape(-1, self.model.vocab_size),
                y.reshape(-1),
                ignore_index=pad_id,
            )
            loss = ce + 0.01 * ponder_cost
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            last_loss = float(loss.item())

        self.model.backbone.eval()
        return last_loss

    def absorb_passage(
        self,
        chunk_key: str,
        text: str,
        query: str = "",
        source_title: str = "User Document",
        page: int = 1,
    ) -> Dict[str, Any]:
        """
        Consumes a newly retrieved passage ONCE:
          - Merges its complex phase state into the model's persistent HRR brain cartridge
          - Runs micro-TTT weight consolidation so the model learns the concept itself
          - Logs the passage so future queries recall from memory instead of re-reading
        """
        key = str(chunk_key)
        if key in self.consumed_chunks:
            return {
                "already_learned": True,
                "hrr_merged": False,
                "ttt_loss": None,
                "total_consumed": len(self.consumed_chunks),
            }

        formatted = f"Fact ({source_title}, p.{page}): {text.strip()}"
        ids = self.tokenizer.encode(formatted, register_new=False)[:128] or [self.tokenizer.unk_id]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)

        # 1. Fast Tier: HRR Phase Absorption (O(1) complex state merge)
        new_cart = build_knowledge_cartridge(self.model.backbone, input_ids, max_tokens=128)
        n = len(self.consumed_chunks) + 1
        if self.brain_cartridge is None:
            self.brain_cartridge = new_cart
        else:
            self.brain_cartridge = merge_cartridges(self.brain_cartridge, new_cart, weight_b=1.0 / n)

        # 2. Deep Tier: Micro-TTT Weight Consolidation
        ttt_loss: Optional[float] = None
        if self.enable_weight_ttt:
            qa_sample = (
                f"Question: {query}\nLearned Fact ({source_title}, Page {page}): {text.strip()}"
                if query
                else formatted
            )
            ttt_loss = self._micro_ttt_consolidate(qa_sample)

        # 3. Record in persistent ledger & replay buffer
        self.consumed_chunks[key] = {
            "source_title": source_title,
            "page": page,
            "summary": text.strip()[:280],
        }
        self.replay_buffer.append(formatted)
        self._save_state()

        return {
            "already_learned": False,
            "hrr_merged": True,
            "ttt_loss": ttt_loss,
            "total_consumed": len(self.consumed_chunks),
        }

    @torch.no_grad()
    def recall_from_brain(self, prompt: str, max_new_tokens: int = 160) -> str:
        """
        Generates an answer directly from Mirage-Omni's absorbed HRR brain state
        + consolidated weights without re-stuffing the raw document every time.
        """
        prompt_ids = self.tokenizer.encode(prompt, register_new=False)[-256:]
        if not prompt_ids:
            return ""
        inp = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out_ids = self.model.backbone.generate(
            inp,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            external_hrr_cartridge=self.brain_cartridge,
        )
        new_ids = out_ids[0, len(prompt_ids):].tolist()
        return self.tokenizer.decode(new_ids, skip_special=True).strip()
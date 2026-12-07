"""
src/model/holomamba_omni.py
Mirage-Omni: Unified <= 25 MB Pure Neuro-Symbolic Vision-Language Architecture
(Zero Transformers / Zero Self-Attention / Zero KV Caches).
Training-first core fusing:
  - IndicAksharaTokenizer (4,096 atomic tokens)
  - VisionMamba2DEncoder (2D Bidirectional Mamba-2, <= 5.0M params)
  - IndicHandwrittenOCRHead (Vertical Mamba pooling + BitLinear CTC)
  - HoloMambaLM (BitNet b1.58 ternary, Mamba-2 SSM, Frequency HRR, System-2 ACT)
  - LosslessHRRCartridgeEngine (Bochner carriers + Resonator cleanup)
"""

from __future__ import annotations

from typing import Any, Dict, Optional
import torch
import torch.nn as nn

from src.layers.bitlinear import BitLinear
from src.model.holomamba_lm import HoloMambaLM
from src.model.lossless_hrr_cartridge import LosslessHRRCartridgeEngine
from src.tokenizer.indic_akshara_tokenizer import IndicAksharaTokenizer
from src.vision.indic_ocr_head import IndicHandwrittenOCRHead
from src.vision.vision_mamba_2d import VisionMamba2DEncoder


class HoloMambaOmni(nn.Module):
    """
    Unified <= 25 MB Neuro-Symbolic VLM core ready for 3-stage training
    (LM Pretraining -> Indic OCR CTC -> Joint Multimodal Alignment).
    """

    def __init__(
        self,
        vocab_size: int = 4096,
        d_model: int = 256,
        num_encoder_layers: int = 2,
        num_core_layers: int = 4,
        num_decoder_layers: int = 2,
        system2_loops: int = 2,
        d_hrr: int = 256,
        num_hrr_slots: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model

        # 1. Native Indic Akshara Tokenizer (4,096 atomic tokens)
        self.tokenizer = IndicAksharaTokenizer(vocab_size=vocab_size)

        # 2. Zero-Transformer 2D Bidirectional Vision-Mamba Encoder (<= 5.0M params)
        self.vision_encoder = VisionMamba2DEncoder(
            in_channels=3,
            dims=(64, 128, 256, 384),
            depths=(2, 2, 4, 2),
            patch_size=4,
            d_state=8,
            use_bitlinear=True,
        )

        # 3. 2D Bidirectional Mamba Indic Handwritten OCR Head (CTC)
        self.ocr_head = IndicHandwrittenOCRHead(
            in_channels=256,
            d_model=d_model,
            num_akshara_tokens=vocab_size,
            blank_id=self.tokenizer.blank_id,
            use_bitlinear=True,
            tokenizer=self.tokenizer,
        )

        # 4. Shared HoloMamba-X Backbone (swa_layer_interval=999 => ZERO attention / ZERO KV cache)
        self.backbone = HoloMambaLM(
            vocab_size=vocab_size,
            d_model=d_model,
            num_encoder_layers=num_encoder_layers,
            num_core_layers=num_core_layers,
            num_decoder_layers=num_decoder_layers,
            system2_loops=system2_loops,
            d_state=16,
            d_conv=4,
            expand=2,
            num_hrr_slots=num_hrr_slots,
            d_hrr=d_hrr,
            swa_layer_interval=999,
            use_bitlinear=True,
        )

        # Visual-to-Language BitLinear projector (s4: 384 -> d_model)
        self.vision_proj = BitLinear(384, d_model, bias=False)

        # 5. Non-parametric Lossless HRR Cartridge Engine
        self.cartridge_engine = LosslessHRRCartridgeEngine(d_hrr=d_hrr)

    def set_bitnet_temperature(self, temp: float) -> None:
        """Sets BitNet b1.58 annealing temperature tau in [0.0, 1.0] across ALL BitLinear layers."""
        for m in self.modules():
            if isinstance(m, BitLinear) and hasattr(m, "set_temperature"):
                m.set_temperature(temp)

    def forward(
        self,
        images: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        task: str = "auto",
        use_checkpointing: bool = False,
    ) -> Dict[str, Any]:
        """
        Unified forward pass:
          - task='lm':    Causal LM logits + System-2 ponder_cost
          - task='ocr':   2D Vision-Mamba + Indic OCR CTC log_probs [B, W, V]
          - task='joint': Visual prefix token fused with text embeddings -> LM logits
          - task='auto':  Runs available branches based on provided inputs
        """
        out: Dict[str, Any] = {"task": task}
        visual_embed: Optional[torch.Tensor] = None

        if images is not None:
            feats = self.vision_encoder(images)
            out["vision_features"] = feats
            if task in ("auto", "ocr", "joint"):
                out["ocr_log_probs"] = self.ocr_head(feats["s3"])
            pooled = feats["s4"].mean(dim=(2, 3))
            visual_embed = self.vision_proj(pooled)  # [B, d_model]
            out["visual_embedding"] = visual_embed

        if input_ids is not None:
            if task == "joint" and visual_embed is not None:
                # Inject projected visual embedding into the first token representation
                x = self.backbone.embed(input_ids) * (self.d_model ** 0.5)
                x = x + visual_embed.unsqueeze(1)
                for block in self.backbone.encoder:
                    x = block(x)
                x, ponder_cost = self.backbone.system2_core(x, use_checkpointing=use_checkpointing)
                for block in self.backbone.decoder:
                    x = block(x)
                logits = self.backbone.lm_head(self.backbone.final_norm(x))
            else:
                logits, ponder_cost = self.backbone(input_ids, use_checkpointing=use_checkpointing)
            out["logits"] = logits
            out["ponder_cost"] = ponder_cost

        return out

    def parameter_budget_check(self, max_mb: float = 25.0) -> Dict[str, Any]:
        """Computes exact BitNet 1.58-bit ternary + FP16 weight footprint and verifies <= max_mb."""
        bitlinear_params = 0
        fp16_params = 0
        seen: set[int] = set()

        for module in self.modules():
            for name, param in module.named_parameters(recurse=False):
                pid = id(param)
                if pid in seen:
                    continue
                seen.add(pid)
                n = param.numel()
                if isinstance(module, BitLinear) and name == "weight":
                    bitlinear_params += n
                else:
                    fp16_params += n

        bitlinear_mb = (bitlinear_params * 1.58) / (8.0 * 1024.0 * 1024.0)
        fp16_mb = (fp16_params * 2.0) / (1024.0 * 1024.0)
        total_mb = bitlinear_mb + fp16_mb
        vision_params = sum(p.numel() for p in self.vision_encoder.parameters())

        return {
            "total_params": bitlinear_params + fp16_params,
            "vision_params": vision_params,
            "bitlinear_params": bitlinear_params,
            "fp16_params": fp16_params,
            "bitlinear_mb": round(bitlinear_mb, 3),
            "fp16_mb": round(fp16_mb, 3),
            "total_mb": round(total_mb, 3),
            "max_mb": max_mb,
            "within_budget": total_mb <= max_mb,
        }

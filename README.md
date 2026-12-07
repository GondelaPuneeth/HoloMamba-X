# HoloMamba-X: Multi-Timescale Frequency-Domain Holographic State Space Models for Constant-Size Associative Memory

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24947248.svg)](https://doi.org/10.5281/zenodo.24947248)

Official code, notebooks, LaTeX source, and verified experimental logs for **HoloMamba-X** (Gondela Puneeth, 2026).

> **Paper PDF:** [`paper/holomambax_research_paper_final.pdf`](paper/holomambax_research_paper_final.pdf)  
> **LaTeX Source:** [`paper/main.tex`](paper/main.tex)  
> **Zenodo DOI:** [`10.5281/zenodo.24947248`](https://doi.org/10.5281/zenodo.24947248)

---

## Architecture Overview

`HoloMambaBlock` pairs a Mamba-2 SSM mixer with a parallel zero-FFT frequency-domain Holographic Reduced Representation (`FrequencyHRRMemory`) stream, local Sliding-Window Attention ($W=128$ on layers $3$ and $7$), and a SwiGLU MLP:

$$x_{\text{out}} = x + g \odot \text{SSM}(x) + (1 - g)\,\alpha_{\text{hrr}}\,\text{HRR}(x)$$

- **Unit-Modulus Phase Bindings ($24 \times 48$, `72.00 KB` `complex64` state across 8 layers):** Role and query phases lie strictly on $|z| = 1$ with Bochner phase initialization ($\sigma = 2.5/\sqrt{d_{\text{model}}}$).
- **Write-Coupled Multi-Timescale Decay:** Novelty-gated forgetting $\lambda_{t,k} = \max(0.10, \exp(-w_{t,k}\,r_{t,k}))$ across 6 fast working-memory slots and 18 slow associative slots prevents passive exponential decay across long distractor gaps while allowing active slot updates.
- **Fast Single-Token Decode (`if s == 1:`):** Unpadded recurrent step with $< 1.8 \times 10^{-6}$ forward/step parity across all 4 `v3` variants ($1.07 \times 10^{-6}$ on untied $\mathbf{B}^*$).

---

## Verified Benchmark Results

### 1. Controlled ~25M Suite (`Table 1` of Paper)

`v3` models (**A–D**) use 2 seeds `{42, 1337}` on Kaggle Tesla T4 (FP16 AMP, `bs=4` serving at $S=8{,}192$).  
Untied MQAR baselines (**A\*<sub>25M</sub>**, **A\*<sub>d256</sub>**, **B\*<sub>8L</sub>**, **B\*<sub>2L</sub>**) use 3 seeds `{42, 1337, 2025}` on RTX 5050 Laptop GPU (BF16 AMP, exact `AdamW(lr=5e-4, betas=(0.9,0.98), wd=0)`, `embed_scale=1.0`, $0.02/\sqrt{2L}$ residual init, 5-stage curriculum).  
MQAR columns report means across $KV \in \{16, 32, 64, 128\}$ (note: $S=512$ evaluates $KV \in \{16, 32, 64\}$ since $4 \cdot 128 + 160 > 512$).

| Model Variant | Params | MQAR 1024 | MQAR 2048 | MQAR 4096 | Overwrite (`S=2048, KV=32`) | v3 PPL | Passkey 8K | Cache (8K) | Decode (tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **A\*<sub>25M</sub>: RoPE 2L untied** (3s, RTX 5050) | 24.81M | **99.80 ± 0.15%** | 20.92 ± 4.19% | 2.57 ± 1.50% | 16.87 ± 4.96% | — | — | — | — |
| **A\*<sub>d256</sub>: RoPE 2L untied** (3s, RTX 5050) | 27.83M | 99.76 ± 0.13% | 34.02 ± 2.77% | 2.29 ± 0.61% | 29.06 ± 4.19% | — | — | — | — |
| **B\*<sub>8L</sub>: Mamba-2+SWA 8L untied** (3s, RTX 5050) | 25.05M | 1.61 ± 1.41% | 1.61 ± 1.42% | 1.38 ± 0.96% | 1.41 ± 1.36% | — | — | — | — |
| **B\*<sub>2L</sub>: Mamba-2+SWA 2L untied** (3s, RTX 5050) | 24.98M | 0.84 ± 0.07% | 0.84 ± 0.15% | 0.84 ± 0.03% | 0.78 ± 0.27% | — | — | — | — |
| **A: Transformer 12L tied** (v3 T4, failed MQAR) | 25.46M | 2.96 ± 0.15% | 2.71 ± 0.13% | 2.73 ± 0.24% | 3.28 ± 0.44% | **9.03 ± 0.07** | 0.0 ± 0.0% | 384.00 MB | 244.7 |
| **B: Pure Mamba-2 + SWA** (v3 T4 tied) | 24.98M | 0.86 ± 0.19% | 1.05 ± 0.22% | 0.86 ± 0.03% | 0.63 ± 0.22% | 9.24 ± 0.01 | 2.0 ± 2.8% | **2.28 MB** | **253.8** |
| **C: HoloMamba (No Decay)** (v3 T4) | 25.13M | 87.03 ± 0.28% | **86.77 ± 0.54%** | **86.35 ± 0.04%** | **29.77 ± 0.55%** | 9.69 ± 0.07 | 0.0 ± 0.0% | 2.88 MB | 140.2 |
| **D: HoloMamba (Decay)** (v3 T4) | 25.18M | 84.09 ± 0.51% | 83.50 ± 0.41% | 83.59 ± 0.81% | 25.00 ± 1.54% | 9.72 ± 0.08 | **34.0 ± 36.8%** | 2.88 MB | 132.4 |

- **Like-for-like $KV \in \{16, 32, 64\}$ means ($S = 512 \rightarrow 1024 \rightarrow 2048 \rightarrow 4096$):**
  - **C (No Decay):** `95.26% → 95.32% → 95.14% → 94.94%`
  - **D (Decay):** `93.47% → 93.65% → 93.20% → 93.03%`
- **Separate `v2` pure TinyStories PPL (100% LM, wider $d_{\text{ff}}=896$, uncoupled decay, 2 seeds):** `D = 8.580 ± 0.071`, `A = 8.625 ± 0.050`, `C = 8.650 ± 0.057`, `B = 8.880 ± 0.071` (that uncoupled `v2` variant scored `0.8%` on 4K MQAR).
- **Passkey seed variance note:** Across $1{,}024{-}8{,}192$, Model D averages `51.0 ± 49.5%` vs. `25.5 ± 2.1%` for 12L Transformer (`86.0%` vs `27.0%` on seed `1337`; `16.0%` vs `24.0%` on seed `42`).

### 2. Preliminary Unseen `72.00 KB` Zero-Prompt Cartridges (`Table 2`, single seed `1337`)

RTX 5050 FP32 and Kaggle T4 AMP-FP16 are reported strictly separately (20+20 strictly unseen GPT-2 entities; latency excludes one-time cartridge encoding):

| Condition (`72.0 KB`) | Prompt Tokens | RTX 5050 FP32 Acc | RTX 5050 ms | Tesla T4 FP16 Acc | T4 ms (186.31 MB VRAM) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot (No Cartridge) | 0 | 0.0% | 280.12 | 0.0% | 37.03 |
| In-Context Baseline (40 facts) | 120 | 82.5% | 321.26 | 37.5% | 47.47 |
| **Single Cartridge A** (20 facts) | **0** | **100.0%** | **241.34** | **50.0%** | **36.04** |
| **Single Cartridge B** (20 facts) | **0** | **100.0%** | 259.07 | 30.0% | 36.10 |
| **Merged A+B by Addition** (40 facts) | **0** | **85.0%** | 253.35 | 35.0% | 37.17 |

### 3. 1.47B Edge Memory & Decode Speed Benchmark (`Table 3`, RTX 5050 CUDA-Graph)

> **Scope note:** Evaluates **memory footprint and decode speed only, not language quality.**  
> Model: 1.466B zero-attention BitNet b1.58 prototype ($d_{\text{model}}=2048$, 40 effective layers, 64 HRR slots, `578.93 MB` packed size).

| Mode / Context Length | Allocated VRAM | Recurrent State Cache | Throughput (tok/s) | Equivalent 40L GQA-8 KV Cache |
| :--- | :---: | :---: | :---: | :---: |
| BF16 (`512`) | 2,830.2 MB | **14.53 MB** | 31.73 | 80.0 MB |
| BF16 (`2,048`) | 2,830.2 MB | **14.53 MB** | 31.97 | 320.0 MB |
| BF16 (`8,192`) | 2,830.2 MB | **14.53 MB** | 32.29 | 1,280.0 MB |
| BF16 (`16,384`) | 2,830.2 MB | **14.53 MB** | 32.76 | 2,560.0 MB |
| Packed 2-bit LUT (`512–1,024` only) | **924.3 MB** | **14.53 MB** | 6.21 | — |

---

## Repository Structure

```text
├── paper/
│   ├── holomambax_research_paper_final.pdf   # Final 5-page paper PDF
│   ├── main.tex                              # arXiv LaTeX source
│   └── figures/plot1..4*.png                 # Publication figures (300 DPI)
├── notebooks/
│   ├── hmv3_main_25m_benchmark.ipynb         # Executed Kaggle T4 v3 run (Exp 1 & Exp 2, 2 seeds)
│   ├── exp3_cartridge_t4.ipynb               # Executed Kaggle T4 AMP-FP16 Exp 3 cartridge run
│   ├── hmv2_ablation_pure_tinystories.ipynb  # Executed Kaggle T4 v2 ablation (pure TinyStories PPL)
│   ├── holomamba_research_proof_v3_fixed.ipynb
│   └── standalone_exp3_cell.py
├── scripts/
│   ├── fix_transformer_mqar.py               # Untied 2L RoPE baseline & diagnosis (A*25M, A*d256)
│   ├── unblock_mamba2_mqar.py                # Untied 8L/2L Mamba-2+SWA unblock test (B*8L, B*2L)
│   ├── diag_fp32_exp3.py                     # RTX 5050 FP32 cartridge verification (seed=1337)
│   ├── proof_o1_vram_sweep.py                # 1.47B CUDA-Graph O(1) memory sweep runner
│   ├── run_packed_inference.py               # Packed 2-bit LUT + BF16 inference runner
│   └── src/                                  # Core HoloMamba-X / BitNet b1.58 layers & LM
└── results/
    ├── v3/                                   # Kaggle T4 JSON/CSV logs & param counts
    └── rtx5050/                              # RTX 5050 JSON summaries, Exp 3 FP32 log, verified metrics
```

---

## Reproduction Commands

Requirements: Python 3.10+, PyTorch 2.x (CUDA), `tiktoken`, `datasets`, `numpy`, `matplotlib`.

```bash
# 1. Reproduce untied RoPE Transformer baselines (A*25M and A*d256 across 3 seeds)
python scripts/fix_transformer_mqar.py --arch 2L_25M --seeds 42,1337,2025 --out_json diag_2L_25M.json
python scripts/fix_transformer_mqar.py --arch 2L_d256 --seeds 42,1337,2025 --out_json diag_2L_d256.json

# 2. Reproduce untied Pure Mamba-2+SWA baselines (B*8L and B*2L across 3 seeds)
python scripts/unblock_mamba2_mqar.py --archs B_untied_8L_25M,B_untied_2L_25M --seeds 42,1337,2025

# 3. Reproduce Exp 3 RTX 5050 FP32 72 KB cartridge recall verification (seed 1337)
python scripts/diag_fp32_exp3.py
```

Kaggle T4 notebooks can be opened and re-run end-to-end from [`notebooks/hmv3_main_25m_benchmark.ipynb`](notebooks/hmv3_main_25m_benchmark.ipynb), [`notebooks/exp3_cartridge_t4.ipynb`](notebooks/exp3_cartridge_t4.ipynb), and [`notebooks/hmv2_ablation_pure_tinystories.ipynb`](notebooks/hmv2_ablation_pure_tinystories.ipynb).

---

## Citation

```bibtex
@misc{gondela2026holomambax,
  author       = {Gondela, Puneeth},
  title        = {{HoloMamba-X: Multi-Timescale Frequency-Domain Holographic State Space Models for Constant-Size Associative Memory}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0},
  doi          = {10.5281/zenodo.24947248},
  url          = {https://doi.org/10.5281/zenodo.24947248}
}
```

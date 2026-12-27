# llm-weight-gen

Research repository for **generative modeling of neural network weights** ("MusicGen / Suno for Weights") and **audio-channel weight transport / analog degradation**.

## Core Architecture (3-Stage WeightGen)
Modern audio generation models (MusicGen, Suno, Stable Audio) do not model raw 44.1 kHz waveforms directly; they pair a **latent tokenizer/codec** with a **prompt-conditioned generative backbone** and a **decoder**. `llm-weight-gen` applies the same 3-stage pipeline to shared-base **LoRA adapter weights** (eliminating neuron permutation symmetry):

1. **Stage 1 — Canonical SVD Gauge + Weight Codec (`src/weightgen/canonical_svd.py`):**
   - Eliminates LoRA rotational/scaling gauge ambiguity (`B @ A = (B R)(R^-1 A)`) in `O((d_out + d_in) * r^2)` via thin QR + small `r x r` SVD + deterministic sign convention (never materializes `d_out x d_in`).
   - Compresses canonical LoRA slices into continuous/RVQ weight tokens trained with **functional logit-matching loss** on calibration prompts.
2. **Stage 2 — Conditional Prompt-to-Weights Generator:**
   - Input: natural-language task description + optional few-shot unlabeled prompts (combining *Text-to-LoRA* + *Drag-and-Drop LLMs*).
   - Backbone: discrete AR / MTP-3 over RVQ weight tokens (*IGPG*) or Recurrent Diffusion / Flow Matching (*RPG* / *DeepWeightFlow*) synthesizing full task-specific LoRAs in `< 1s` without backpropagation.
3. **Stage 3 — Strict Anti-Memorization Evaluation (`arXiv:2506.07998` & CC `#958`):**
   - Strictly held-out unseen styles/tasks, authors, lineages, and `ΔW` near-duplicates (`splits.json` verified via `src/weightgen/manifest.py`).
   - Mandatory baselines (all evaluated on identical seeds/prompts):
     1. Base model (no LoRA)
     2. Nearest training LoRA in **`ΔW = BA`** space (computed via exact trace distance without materializing `d_out x d_in`)
     3. Nearest training LoRA by prompt/description embedding cosine
     4. **Nearest training LoRA + Gaussian noise** (key killer baseline from `arXiv:2506.07998`)
     5. Mean / interpolation of top-k training LoRAs
     6. **Retraining ruler** (`R >= 3` independent oracle LoRAs trained on each held-out style/task to calibrate genuine solution-to-solution distance vs. memorization distance to train)
   - **Win criterion (CC `#964`):** strictly **FUNCTIONAL** on held-out unseen styles/tasks (identical-seed CLIP/DINO + visual grid, or held-out LLM task accuracy/ROUGE), beating base/`zero_lora`, `train_mean`, `ΔW`-NN, prompt-NN, **equal-novelty calibrated noisy copy**, and top-k mean. The `ΔW` Retraining Ruler (`explained_gain = 1 - d(c,o)/d(0,o)`, `norm_ratio`, separate `collapse_alarm` and `memorization_alarm`) is strictly an anti-memorization & anti-collapse audit, never sufficient by itself.

## Parallel Track — Neural-to-Audio
See [docs/CONCEPT_NEURAL_TO_AUDIO.md](docs/CONCEPT_NEURAL_TO_AUDIO.md) for the exact-delivery audio modem (`FileJack` / `ggwave`) and analog channel degradation (HPF, phase/group delay, clock drift, clipping, lossy codecs vs. INT4/INT8 quantization) tracks.

## Repository Layout
```text
llm-weight-gen/
├── docs/
│   ├── PREREG_WEIGHTGEN.md                          # Pre-freeze preregistration, Stage S0-S3 & stopping rules
│   ├── CONCEPT_NEURAL_TO_AUDIO.md                   # Original concept spec (Sections 1-16)
│   ├── LITERATURE_SURVEY.md                         # Concise 2023-2026 verified bibliography
│   ├── HF_CORPUS_AUDIT.md                           # Live HF LoRA ecosystem metadata audit (0 downloads)
│   ├── hf_lora_audit.json                           # Raw HF API metadata snapshot
│   ├── reports/
│   │   └── Генеративные модели весов нейросетей.md  # Full 30-page Russian literature review (CC)
│   └── research_notes/                              # 4 detailed source-verified research notes (CC)
├── scripts/
│   └── audit_hf_loras.py                            # Reproducible metadata-only HF LoRA scanner
├── src/weightgen/
│   ├── canonical_svd.py                             # Gauge-invariant QR+SVD canonicalizer & trace ΔW metrics
│   ├── io_safetensors.py                            # Unified PEFT & Diffusers/Kohya LoRA loader/saver
│   ├── baselines.py                                 # ΔW-NN, prompt-NN, noisy copy, Frobenius-optimal top-k mean
│   ├── ruler.py                                     # Retraining Ruler (R >= 3 oracles) anti-memorization audit
│   └── manifest.py                                  # Artifact manifest & 6-way cross-split leak checks
├── stages/
│   ├── s0_bench/run_stage0_audit.py                 # Executable Stage 0 harness (--synthetic-smoke ready)
│   ├── s1_sd15_styles/README.md                     # Stage 1: SD1.5/SDXL SFW styles (Model A vs Model B)
│   ├── s2_t2l_audit/README.md                       # Stage 2: Zeng-style audit of SakanaAI/text-to-lora
│   └── s3_qwen_lora/README.md                       # Stage 3: Clean SNI Qwen2.5-0.5B/1.5B + wild HF test
└── tests/
    ├── test_canonical_svd.py                        # Gauge invariance, trace ΔW, SVD gaps, leak checks
    └── test_baselines_and_ruler.py                  # PEFT/Kohya IO, top-k mean optimality, Retraining Ruler
```

## Quick Verification (CPU, < 2s, Zero Downloads)
```bash
PYTHONPATH=src uv run --with numpy python tests/test_canonical_svd.py
PYTHONPATH=src uv run --with numpy python tests/test_baselines_and_ruler.py
uv run --with numpy python stages/s0_bench/run_stage0_audit.py --synthetic-smoke
```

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
3. **Stage 3 — Strict Anti-Memorization Evaluation (`arXiv:2506.07998`):**
   - Strictly held-out unseen tasks & authors (`splits.json` separated by task family/lineage).
   - Mandatory baselines: **(a)** base model (no LoRA), **(b)** nearest training LoRA by prompt embedding cosine (catches retrieval/memorization), **(c)** top-3 training LoRA average/interpolation, **(d)** standard LoRA SFT.
   - **Win criterion:** generated LoRA beats base, nearest training neighbor, and top-3 interpolation on unseen held-out tasks.

## Parallel Track — Neural-to-Audio
See [docs/CONCEPT_NEURAL_TO_AUDIO.md](docs/CONCEPT_NEURAL_TO_AUDIO.md) for the exact-delivery audio modem (`FileJack` / `ggwave`) and analog channel degradation (HPF, phase/group delay, clock drift, clipping, lossy codecs vs. INT4/INT8 quantization) tracks.

## Repository Layout
```text
llm-weight-gen/
├── docs/
│   ├── CONCEPT_NEURAL_TO_AUDIO.md   # Full concept specification (Sections 1-16)
│   ├── LITERATURE_SURVEY.md         # Verified 2023-2026 arXiv literature synthesis
│   ├── HF_CORPUS_AUDIT.md           # Live HF LoRA ecosystem metadata audit (0 weights downloaded)
│   └── hf_lora_audit.json           # Raw metadata audit snapshot
├── scripts/
│   └── audit_hf_loras.py            # Reproducible metadata-only HF LoRA scanner
├── src/weightgen/
│   ├── canonical_svd.py             # Gauge-invariant QR+SVD canonicalizer for LoRA (B, A)
│   └── manifest.py                  # Artifact manifest, lineage dedup, and split-leak checks
└── tests/
    └── test_canonical_svd.py        # Gauge invariance & reconstruction precision tests
```

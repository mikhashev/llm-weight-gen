# llm-weight-gen

Research repository for **generative modeling of LoRA weights** on a fixed base model, with separate tracks for weight codecs and audio-channel weight transport.

## Project Status: Implemented vs. Planned

To keep scope unambiguous, the repository distinguishes what is **implemented and verified today** from **planned milestones**:

### Implemented & Verified Today (CPU)
- **Strict LoRA I/O (`src/weightgen/io_safetensors.py`):** unified PEFT (`lora_A`/`lora_B`) and Diffusers/Kohya (`lora_down`/`lora_up`) loader/saver with strict mode by default — rejects empty adapters, incomplete A/B pairs, unsupported tensor keys, and unsupported PEFT config variants (`use_rslora`, `use_dora`, `alpha_pattern`, `rank_pattern`, non-`none` bias, `modules_to_save`), emitting per-adapter `LoadReport` manifests.
- **Canonical SVD & Trace-Exact `ΔW` Geometry (`src/weightgen/canonical_svd.py`):** thin-QR + small `r x r` SVD in `O((d_out + d_in) * r^2)` without materializing `d_out x d_in`, exact trace inner-product / Frobenius / cosine metrics across multi-module adapters, full adjacent singular-value gap logging, and degenerate-subspace block detection (`diag.is_degenerate`, `diag.degenerate_blocks`). Note: `ΔW = B @ A` is exact gauge-invariant; factor uniqueness holds when singular values are simple, while repeated singular values retain an `O(m)` orthogonal freedom within each degenerate block.
- **Zero-Leak Manifest & Split Audit (`src/weightgen/manifest.py`):** enforces unique manifest IDs, unique split items, cross-split disjointness by `repo_id`, `sha256`, `task_family`, `author`, `lineage_group`, and mandatory pairwise `ΔW` near-duplicate cosine gate (`passed / failed / skipped` per check).
- **Anti-Memorization Baselines & Retraining Ruler (`src/weightgen/baselines.py`, `src/weightgen/ruler.py`):** separates **deployable baselines** (`zero_lora`, `train_mean`, validation-scaled `prompt_nn_retrieval` / `prompt_top3_retrieval`) from **oracle diagnostic controls** (`delta_w_oracle_nn`, `memorized_noisy_copy`, equal-novelty `calibrated_noisy_copy`), evaluated against `R >= 2` (recommended `R >= 3`) independent oracle retrainings with `ruler_unresolvable` precondition and scale-invariant `cos_ratio`.
- **Stage 0 Audit Harness (`stages/s0_bench/run_stage0_audit.py`):** executable CLI supporting both `--synthetic-smoke` and real-data runs (`--adapters-dir`, `--manifest`, `--splits`, optional `--prompt-embeddings` and `--candidates-dir`).

### Planned / Next Milestones (Not Yet Implemented)
- **Real-Adapter Round-Trip & GPU Pilot:** train `R >= 3` replicate LoRAs on a single fixed base model, verify loader parity against reference PEFT/Diffusers outputs, measure real single-replica GPU training time (current timing numbers in `docs/PREREG_WEIGHTGEN.md` are pre-measurement estimates), and correlate `ΔW` geometry with functional behavior.
- **Direct Hypernetwork Baseline (before RVQ / AR):** compare a small direct low-rank factor generator against deployable prompt-retrieval, `train_mean`, and adapter-mixing baselines on strictly held-out unseen tasks.
- **Weight Codec (RVQ / functional logit-matching) & Conditional Generator:** only scaled up if the direct pilot beats deployable retrieval/mixing on functional metrics; end-to-end latency (`< 1 s` target) will be measured including prompt encoding, generation, decoding, adapter install, and first response.
- **Audio-Channel Track (`docs/CONCEPT_NEURAL_TO_AUDIO.md`):** kept as an independent track (exact audio modem transport + analog degradation vs. quantization) with its own metrics and go/no-go criteria.

## Three Independent Research Questions
1. **Prompt -> LoRA:** can a model synthesize a useful task/style LoRA from a task description alone, beating deployable prompt-retrieval and training-pool averages on functional held-out metrics?
2. **Weight Codec:** how compactly can a LoRA be represented while preserving model outputs on independent inputs?
3. **Audio Channel:** how well do digital audio modems carry weight files, and how do continuous weights degrade under analog channel distortions?

Primary win criteria for Prompt -> LoRA are **always functional** (held-out task accuracy/ROUGE or identical-seed CLIP/DINO + blind preference). `ΔW` geometry and the Retraining Ruler serve strictly as anti-memorization and anti-collapse diagnostics.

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
│   ├── canonical_svd.py                             # QR+SVD canonicalizer, degenerate-block diagnostics & trace ΔW metrics
│   ├── io_safetensors.py                            # Strict PEFT & Diffusers/Kohya LoRA loader/saver + LoadReport
│   ├── baselines.py                                 # Deployable prompt-retrieval & oracle ΔW-NN / calibrated noisy copy
│   ├── ruler.py                                     # Retraining Ruler (R >= 3 oracles) anti-memorization & collapse audit
│   └── manifest.py                                  # Artifact manifest, JSONL/JSON readers & hard-gate leak checks
├── stages/
│   ├── s0_bench/run_stage0_audit.py                 # Executable Stage 0 CLI (--synthetic-smoke & real-data mode)
│   ├── s1_sd15_styles/README.md                     # Planned Stage 1: SD1.5/SDXL SFW styles
│   ├── s2_t2l_audit/README.md                       # Planned Stage 2: Zeng-style audit of SakanaAI/text-to-lora
│   └── s3_qwen_lora/README.md                       # Planned Stage 3: Clean SNI Qwen2.5-0.5B/1.5B + wild HF test
└── tests/
    ├── test_canonical_svd.py                        # Gauge invariance, degenerate SVD regression, trace ΔW, leak gates
    └── test_baselines_and_ruler.py                  # Strict PEFT/Kohya IO, prompt retrieval, real-data Stage 0 CLI, Ruler
```

## Quick Verification (CPU, < 2s, Zero Downloads)
```bash
PYTHONPATH=src uv run --with numpy python tests/test_canonical_svd.py
PYTHONPATH=src uv run --with numpy python tests/test_baselines_and_ruler.py
uv run --with numpy python stages/s0_bench/run_stage0_audit.py --synthetic-smoke
```

Real-data Stage 0 audit CLI:
```bash
uv run --with numpy python stages/s0_bench/run_stage0_audit.py \
  --adapters-dir <dir> --manifest <manifest.jsonl> --splits <splits.json> \
  --prompt-embeddings <embs.json> --out <out_dir>
```

## License

GNU Affero General Public License v3.0 only (`AGPL-3.0-only`), see [LICENSE](LICENSE).

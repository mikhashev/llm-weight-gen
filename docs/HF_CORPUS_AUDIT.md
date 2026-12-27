# Hugging Face LoRA Ecosystem Metadata Audit

Metadata-only scan via the public Hugging Face Hub REST API (`scripts/audit_hf_loras.py`, snapshot in `docs/hf_lora_audit.json`, **0 bytes of model weights downloaded**).

## 1. Summary Table (16 Small/Medium Bases + Curated Collections)

| Base Model / Collection | Adapters (cap 1000) | Top Licenses (top-100) | `adapter_config.json` / `.safetensors` | Sampled Configs (`n=15`): `(r, target_modules)` | Explicit `dataset:` Tag |
|---|---:|---|---|---|---|
| **`Lots-of-LoRAs` (`Mistral-7B-Instruct-v0.2`)** | **1000+** (+1000 datasets) | **Apache-2.0** | **100%** | **100% uniform `r=16`** (`4b-r16-task*`) | **100%** (Super-NI) |
| **`Qwen/Qwen2.5-0.5B-Instruct`** | **1000+** | **83% Apache-2.0, 8% MIT (91%)** | 38% / 66% | **`14/15` `r=16`**, **`13/15` all 7 modules** | **42%** |
| **`Qwen/Qwen2.5-1.5B-Instruct`** | **1000+** | **74% Apache-2.0** | 36% / 67% | **`13/15` `r=16`**, **`12/15` all 7 modules** | **35%** |
| **`Qwen/Qwen3-0.6B`** | **926** | **78% Apache-2.0** | 34% / 70% | `7/15` `r=16`, **`12/15` all 7 modules** | 28% |
| **`Qwen/Qwen3-1.7B`** | **1000+** | **76% Apache-2.0** | 21% / 69% | `r=8/16/32`, **`15/15` (100%) all 7 modules** | 30% |
| `Qwen/Qwen2.5-3B-Instruct` | 1000+ | 37% other, 31% unspec, 25% Apache-2.0 | 68% / 79% | — | 24% |
| `Qwen/Qwen2.5-7B-Instruct` | 1000+ | 68% Apache-2.0, 7% MIT | 49% / 71% | `7/15` `r=16`, `9/15` all 7 modules | 33% |
| `Qwen/Qwen3-4B` | 1000+ | 51% Apache-2.0 | 56% / 76% | — | 18% |
| `Qwen/Qwen3-8B` | 1000+ | 62% Apache-2.0, 7% MIT | 62% / 85% | — | 30% |
| `meta-llama/Llama-3.2-1B-Instruct` | 706 | 46% unspec, 43% llama3.2 | 91% / 97% | mixed `r=4..64`, `11/15` 7 modules | 31% |
| `meta-llama/Llama-3.2-3B-Instruct` | 956 | 44% llama3.2, 43% MIT | 42% / 91% | — | **66%** |
| `meta-llama/Llama-3.1-8B-Instruct` | 1000+ | 42% llama3.1, 38% unspec | 64% / 82% | mixed `r=8..128`, `12/15` 7 modules | 20% |
| `google/gemma-2-2b-it` | 607 | 46% gemma, 39% unspec | 97% / 99% | — | 39% |
| `HuggingFaceTB/SmolLM2-360M-Instruct` | 90 | 50% Apache-2.0 | 72% / 87% | — | 32% |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 91 | 42% Apache-2.0 | 77% / 91% | — | 22% |
| `lorahub` (`flan_t5_large`) | **337** | Apache-2.0 | 100% | uniform | **100%** (FLAN) |

*Note: "all 7 modules" = `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`.*

## 2. Storage & Hardware Sizing (RTX PRO 4500 32 GB)

- **`Qwen2.5-0.5B-Instruct` (`r=16`, 7 modules, bf16):** ~17 MB / adapter -> **1,000 adapters ~ 17 GB**.
- **`Qwen2.5-1.5B-Instruct` (`r=16`, 7 modules, bf16):** ~37 MB / adapter -> **1,000 adapters ~ 37 GB**.
- **`Lots-of-LoRAs` (`Mistral-7B-Instruct-v0.2`, `r=16`, bf16):** ~84 MB / adapter -> **500 tasks ~ 42 GB**.

## 3. Recommended Corpus Strategy
1. **Clean Benchmark Anchor:** `Lots-of-LoRAs` (500-1000 uniform Apache-2.0 adapters with exact Super-NI prompts and held-out task splits) OR a self-generated clean LoRA zoo on `Qwen2.5-0.5B-Instruct` (fast forward/backward on RTX PRO 4500 for functional logit loss).
2. **Wild HF Expansion:** Filter `Qwen2.5-0.5B-Instruct` / `Qwen2.5-1.5B-Instruct` strictly for permissive license (`apache-2.0` / `mit`), valid `adapter_config.json` + `.safetensors`, non-empty task/dataset metadata, and author/weight deduplication.

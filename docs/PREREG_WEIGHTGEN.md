# PREREG_WEIGHTGEN (Draft — Pre-Freeze)

> **Status:** `exploratory, pre-freeze` — all stage plans, baselines, and stopping rules prepared prior to any weight downloads or GPU runs. Freeze before official Stage 1/2/3 claims.

## 1. Core Hypothesis
Can a generative weight model (3-stage architecture analogous to modern audio models: **Canonical SVD LoRA Codec -> Conditional Prompt-to-Weights Generator -> Decoder**) synthesize functional, task-specific LoRA adapters for **strictly unseen styles/tasks** that genuinely generalize rather than memorizing or linearly interpolating training checkpoints?

## 2. Anti-Memorization & Anti-Collapse Discipline (Zeng et al., arXiv:2506.07998 & CC #958, #964)
- **Primary Win Criterion = Strictly FUNCTIONAL output** on held-out unseen styles/tasks (identical-seed image CLIP/DINO + visual grid, or held-out LLM task accuracy/ROUGE). A zero LoRA or shrunk average can look close in raw `ΔW` L2 without producing the target style/behavior, so **`ΔW` metrics are strictly an anti-memorization & anti-collapse audit — never sufficient for a win on their own.**
- Every generated LoRA `G` for a held-out style/task MUST be evaluated on identical seeds/prompts against all **7 mandatory controls** built in Stage 0 (`src/weightgen/baselines.py` + `src/weightgen/ruler.py`):
  1. **Base model / Zero LoRA (`ΔW = 0`)** — mandatory row in every ruler report (`explained_gain == 0.0`).
  2. **Mean of the entire training pool (`train_mean`)** — mandatory row in every ruler report.
  3. **Nearest training LoRA in `ΔW = BA` space** (global trace Frobenius distance).
  4. **Nearest training LoRA by prompt/description embedding cosine.**
  5. **Calibrated noisy copy (`calibrated_noisy_copy_baseline`)** — `sigma_rel` calibrated so `||ΔW(noisy) - ΔW(train_nn)||_F == cand_to_train_min_dist` (equal-novelty Zeng et al. killer baseline).
  6. **Exact rank-`r` Frobenius-optimal average of top-`k` training LoRAs** (`mean_topk_adapters`).
  7. **Retraining Ruler (`R >= 3` independent oracle LoRAs** trained from independent seeds on the same held-out style/task):
     - Primary scale-invariant metric: **`cos_ratio = mean cos(c, o) / mean cos(o, o')`** (half-norm shrinkage cannot cheat this!), accompanied by `norm_ratio = ||c||_F / ||o||_F` and `explained_gain = 1 - d(c, o) / d(0, o)`.
     - **Resolvability precondition (`CC #966`):** requires `mean cos(o, o') >= 0.05` and `mean cos(o, o') > max cos(o, train) + 0.05`; otherwise emits `ruler_status = "ruler_unresolvable"` without firing false cosine-collapse alarms.
     - **First real Stage 0 GPU probe (before any generator):** train `R = 3` independent SD1.5 LoRAs on 1 SFW style (~20-40 min on RTX PRO 4500) to empirically measure `mean cos(o, o')` in `ΔW` and verify whether the `ΔW` ruler is resolvable across seeds.

## 3. Staged Roadmap (RTX PRO 4500 32 GB)

| Stage | Target | Deliverable | Primary Metric & Win Gate |
|---|---|---|---|
| **S0** (`stages/s0_bench/`) | Benchmark Harness FIRST | Zero-leak `manifest.jsonl`/`splits.json`, trace `ΔW` metrics, 6 baselines, Retraining Ruler (`R >= 3`) | End-to-end smoke passes before any generator trains. |
| **S1** (`stages/s1_sd15_styles/`) | Self-trained SFW styles/objects on **SD1.5** (then SDXL), `R >= 3` repeats per style, ZERO real faces / NSFW | Model **A** (rank-component tokens + Transformer Flow Matching) vs Model **B** (hypernetwork via UNet diffusion loss) | Identical-seed visual grid (`Gen | NN-train | Base`) + CLIP style score + DINO similarity + Retraining Ruler pass (`memorization_alarm=False`, beats noisy copy & top-k mean). |
| **S2** (`stages/s2_t2l_audit/`) | Zeng-style memorization audit of pretrained `SakanaAI/text-to-lora` (`mistral_7b_t2l/hypermod.pt`, 262.6 MB) on `Lots-of-LoRAs` | First published Zeng-style weight+behavior memorization audit of a LoRA hypernetwork | Held-out Super-NI task accuracy vs base, prompt-NN, `ΔW`-NN, noisy copy, and top-k mean. |
| **S3** (`stages/s3_qwen_lora/`) | Clean self-trained SNI corpus on `Qwen2.5-0.5B/1.5B-Instruct`; wild HF LoRAs strictly held-out test | Model A/B + MTP-3 RVQ weight-token generator (`IGPG`-style) | Strictly unseen held-out task accuracy + Retraining Ruler pass. |

## 4. Stopping Rules (Honest Null Reporting)
- **Stage 1 Stop Rule:** If neither Model A nor Model B beats both `noisy_copy_baseline` and `mean_topk_adapters` on held-out styles (CLIP/DINO + Retraining Ruler), publish the full audit honestly as a negative/diagnostic finding rather than tuning on test styles.
- **Zero-Leak Hard Gate:** Any run failing `verify_split_disjointness` (by `repo_id`, `sha256`, `author`, `lineage_group`, `task_family`, or `ΔW` cosine `>= 0.98`) is invalid and discarded immediately.

## 5. Parallel Track A — Neural-to-Audio (Zcode #956 & Concept Sec. 1-8)
- Exact-delivery MVP: `FileJack` WAV round-trip + `SHA-256` + reference inference (separate venv).
- Analog channel degradation (Stage 4): compare naive PCM vs interleaved/carrier coding + **AirNet** (`arXiv:2105.11166`) channel-noise-trained baseline and **NWC / DeepCABAC / ZipNN** bits-per-weight curves.

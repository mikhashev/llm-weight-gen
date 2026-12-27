# Feasibility of training a LoRA-weight generator on 1×RTX 4500 Ada (24 GB) + 1×RTX 3060 (12 GB): corpus, compute, evaluation (as of 2026-12-27)

Method note: the Hugging Face counts below were measured by this researcher on **2026-12-27**. They came from the public read-only HF API (`/api/models?filter=base_model:adapter:<id>`, paginated with limit=1000 and the Link header, plus `filter=base_model:finetune:<id>` for comparison). Ranks and target modules come from `adapter_config.json`, and card quality from `README.md`, for a sample of 180 adapters. No weights were downloaded. Scripts are in the session scratchpad and are not kept. Everything marked **[measured]** comes from that API run. Everything marked **[estimate]** is the researcher's own calculation, not a published figure.

## Q1. Hugging Face corpus: public LoRA/PEFT adapters per popular small base model, card quality, ranks/targets, licensing

### Takeaway
Each popular small base has roughly **400–3,200 public adapters that declare the base in metadata**. Across 29 checked bases the total is about **33k**. Adapters for 0.5B–2B bases alone number about **10k**. But only **~17%** carry a `dataset:` tag and **~32%** of sampled cards are the unfilled PEFT template, so text conditioning from cards is usable for only a minority, perhaps a few hundred to ~2k adapters per family. Ranks and target modules are heterogeneous (r=8/16 dominate, but r ranges from 1 to 256, and both q,v-only and all-linear targets are common). Any HF-scraped corpus therefore needs normalization and filtering.

### Cited Findings
- **Adapter counts per base, measured 2026-12-27 via `base_model:adapter:<id>`** [measured] — [HF API, e.g. https://huggingface.co/api/models?filter=base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/api/models?filter=base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct)

  | Base | adapters | full fine-tunes (`base_model:finetune`) | with `dataset:` tag | no license tag | created 2026 |
  |---|---|---|---|---|---|
  | Qwen/Qwen2.5-0.5B | 568 | 928 | 56 (10%) | 169 | 231 |
  | Qwen/Qwen2.5-0.5B-Instruct | 1,220 | 1,245 | 282 (23%) | 503 | 873 |
  | Qwen/Qwen2.5-1.5B | 509 | 504 | 69 (14%) | 141 | 166 |
  | Qwen/Qwen2.5-1.5B-Instruct | 2,050 | 2,305 | 327 (16%) | 839 | 1,484 |
  | Qwen/Qwen2.5-7B | 881 | 995 | 26 (3%) | 519 | 499 |
  | Qwen/Qwen2.5-7B-Instruct | 3,177 | 3,419 | 641 (20%) | 1,575 | 2,430 |
  | Qwen/Qwen3-0.6B | 926 | 1,637 | 187 (20%) | 442 | 746 |
  | Qwen/Qwen3-1.7B | 1,262 | 1,525 | 218 (17%) | 698 | 1,000 |
  | Qwen/Qwen3-4B | 1,425 | 1,508 | 121 (8%) | 1,066 | 1,314 |
  | Qwen/Qwen3-8B | 2,727 | 2,559 | 291 (11%) | 1,497 | 2,297 |
  | Qwen/Qwen3.5-0.8B | 955 | 1,410 | 165 (17%) | 156 | 955 |
  | Qwen/Qwen3.5-2B | 864 | 1,067 | 330 (38%) | 239 | 864 |
  | Qwen/Qwen3.5-4B | 1,781 | 2,260 | 330 (19%) | 762 | 1,781 |
  | Qwen/Qwen3.5-9B | 1,445 | 2,002 | 287 (20%) | 439 | 1,443 |
  | meta-llama/Llama-3.2-1B | 756 | 997 | 190 (25%) | 218 | 134 |
  | meta-llama/Llama-3.2-1B-Instruct | 706 | 1,900 | 72 (10%) | 399 | 241 |
  | meta-llama/Llama-3.2-3B | 404 | 578 | 66 (16%) | 233 | 168 |
  | meta-llama/Llama-3.2-3B-Instruct | 956 | 2,659 | 168 (18%) | 508 | 376 |
  | meta-llama/Llama-3.1-8B | 1,361 | 1,467 | 140 (10%) | 923 | 842 |
  | meta-llama/Llama-3.1-8B-Instruct | 3,188 | 3,337 | 419 (13%) | 1,533 | 1,879 |
  | meta-llama/Meta-Llama-3-8B-Instruct | 1,231 | 1,253 | 211 (17%) | 474 | 348 |
  | mistralai/Mistral-7B-v0.1 | 2,464 | 940 | 336 (14%) | 692 | 147 |
  | mistralai/Mistral-7B-Instruct-v0.2 | 1,212 | 1,112 | 246 (20%) | 603 | 154 |
  | mistralai/Mistral-7B-Instruct-v0.3 | 919 | 544 | 207 (23%) | 307 | 446 |
  | HuggingFaceTB/SmolLM2-135M | 38 | 1,023 | 15 | 18 | 18 |
  | HuggingFaceTB/SmolLM2-135M-Instruct | 119 | 451 | 40 | 25 | 93 |
  | HuggingFaceTB/SmolLM2-360M-Instruct | 90 | 230 | 32 | 35 | 71 |
  | HuggingFaceTB/SmolLM2-1.7B-Instruct | 91 | 185 | 22 | 40 | 71 |
  | HuggingFaceTB/SmolLM3-3B | 115 | 200 | 38 | 41 | 94 |
  | **Total (29 bases)** | **33,440** | — | **5,532 (16.5%)** | **15,094 (45%)** | — |

- **Mirror bases add more** [measured, 2026-12-27]. Many adapters declare an Unsloth copy as their base rather than the official repo, so the official-id counts above **undercount** each family. Examples: unsloth/Qwen2.5-0.5B-Instruct 401; unsloth/Llama-3.2-1B-Instruct 445; unsloth/llama-3-8b-bnb-4bit 316; unsloth/mistral-7b-instruct-v0.3-bnb-4bit 149; unsloth/Llama-3.2-3B-Instruct-bnb-4bit 78; unsloth/qwen2.5-1.5b-instruct-unsloth-bnb-4bit 75; unsloth/Qwen3-1.7B-unsloth-bnb-4bit 32; unsloth/Qwen3-0.6B 33. Adapters trained on a bnb-4bit base were trained against quantized weights, which is a distribution shift if the generator targets the bf16 base. — [HF API](https://huggingface.co/api/models?filter=base_model:adapter:unsloth/Llama-3.2-1B-Instruct)
- **Growth is fast.** For most Qwen bases, 60–80% of adapters were created in 2026. The Qwen3.5 small models, released in 2026, already have 864–1,781 adapters each [measured]. Newer Qwen generations (Qwen3.6, Qwen3.8, Qwen4-35B-A3B) appear in the Qwen org listing. They have no small dense sizes in the most recent 40 uploads [measured, https://huggingface.co/api/models?author=Qwen&sort=createdAt&direction=-1].
- **The largest single clean, homogeneous public LoRA set is Lots-of-LoRAs**: **1,268 repos** under the `Lots-of-LoRAs` org [measured 2026-12-27]. They are Mistral-7B-Instruct-v0.2, rank 16, one per Super-NaturalInstructions task. These repos carry **no `base_model` tag** (checked on task083), so they are *not* in the Mistral-7B-Instruct-v0.2 count above. Their model cards are mostly unfilled templates. — [HF Lots-of-LoRAs task083](https://huggingface.co/Lots-of-LoRAs/Mistral-7B-Instruct-v0.2-4b-r16-task083); [Compress then Serve, arXiv 2407.00066](https://arxiv.org/html/2407.00066v4)
- **Ranks and targets, from a sample of 180 adapters across 12 bases (15 each, drawn from the top-40 by trending score, so biased toward popular repos); 147 configs parsed** [measured]:
  - Ranks: r=16: 44; r=8: 40; r=64: 20; r=32: 16; r=256: 11; r=4: 6; r=128: 4; r=2: 2; r=1, r=3: 1 each.
  - Types: 145 of 147 were LoRA (1 prompt-tuning).
  - Targets: 64 all-linear (q,k,v,o,gate,up,down); 36 q,v only; 8 q,k,v,o; 5 MLP-only; 3 including lm_head. Six Qwen3.5 adapters also target the linear-attention/SSM projections (`in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj`), so Qwen3.5 adapters have a **different module set** from Qwen2.5/Qwen3.
- **Card quality, same sample** [measured]: 57 of 180 (32%) READMEs contain the PEFT/HF auto-template placeholder "[More Information Needed]"; 8 have under 300 characters of body. A `dataset:` metadata tag appears on 16.5% of all adapters (table above).
- **Ecosystem-wide documentation (published):**
  - Model Atlas (Horwitz et al., arXiv 2503.10633, June 2025): HF hosted more than 1.5M models with more than 100k added per month; **over 60% of HF models have no documentation at all** (elsewhere the paper says "over 50% lack model cards"; the paper is internally inconsistent); **fewer than 30% specify their parent model**; fewer than 15% report accuracy; only 8% include license details. — [arXiv 2503.10633](https://arxiv.org/html/2503.10633)
  - Laufer, Oderinwale & Kleinberg, "Anatomy of a ML Ecosystem: 2 Million Models on HF" (arXiv 2508.06811, Aug 2025, NeurIPS 2025): 1.86M models; **67.04% have a model card**; median card 2,073 characters; **about 30% of derivative models contain "automatically generated" text**; child cards are roughly half as long as their parents'. — [arXiv 2508.06811](https://arxiv.org/html/2508.06811v1)
- **Licensing:**
  - **45%** of the 33,440 adapters have **no license tag** [measured].
  - Laufer et al.: 14.98% of 320,065 parent→child inheritances change the license, and drift tends toward permissive or copyleft terms, sometimes against upstream terms. — [arXiv 2508.06811](https://arxiv.org/html/2508.06811v1)
  - Qwen2.5 0.5B, 1.5B and 7B are Apache-2.0, but **Qwen2.5-3B (and 72B) use the restrictive `qwen-research` license** (research/evaluation only). — [Qwen2.5 blog](https://qwenlm.github.io/blog/qwen2.5-llm); [Qwen2.5-3B card](https://huggingface.co/Qwen/Qwen2.5-3B)
  - Llama adapters inherit the Llama 3.x community license (tags `llama3.1` and `llama3.2` are common in the table).

### Inferences
- A **single-family, metadata-declared corpus of about 1–3k adapters per base** is available for Qwen2.5-1.5B-Instruct, Qwen3.5-4B and Llama-3.1-8B-Instruct. Counting all Qwen 0.5–2B variants together gives **about 7–9k** adapters [estimate, from the table]. That is still small next to the 2.1M→20.4M checkpoint counts G.pt needed to reduce memorization (see Q4). An "in-the-wild" corpus is useful mainly as a held-out test of realism or diversity, not as the main training set.
- Heterogeneity (rank 1–256; q,v vs all-linear; adapters on 4-bit mirrors) means the generator must either (a) canonicalize everything to ΔW = BA per module, or a fixed rank via truncated SVD, or (b) filter to a single config. In the sample, "r ∈ {8,16}, all-linear" or "q,v" each cover only about 25–45% of adapters [estimate].
- Usable text conditioning: about 17% have a dataset tag, and about 68% of cards are not the default template. So roughly **10–25% of adapters** have enough text to condition on [estimate]. Synthetic descriptions, as in T2L's GPT-4o-mini descriptions, are needed for the rest.
- For a clean training corpus, **self-generated LoRAs** (Q2) are far more controllable. Use only Apache-2.0 bases (Qwen2.5 0.5B/1.5B, Qwen3, Qwen3.5, SmolLM). Avoid Qwen2.5-3B.

### Gaps
- Counts cover only adapters that declare `base_model` metadata. Adapters without it, and private or deleted repos, are not counted. Model Atlas says fewer than 30% of models declare a parent, so true counts may be several times higher. This could not be measured.
- Rank and target stats come from a popularity-biased sample of 147 configs, not a full crawl. A full crawl of `adapter_config.json` (small JSON, no weights) is feasible at about 33k requests but was not done.
- "Mentions dataset" in the README is a weak signal and was not reported as a fraction. Card *task description* quality was not judged semantically.
- No published per-base adapter statistics were found for 2026. The HF ecosystem papers report global, not per-base, numbers.

## Q2. Self-generated corpora: recipes and cost per LoRA on a 24 GB GPU

### Takeaway
The established recipe is **one LoRA per Super-NaturalInstructions task**: Lots-of-LoRAs had 500, later 1,000+ tasks (r=16, 80/10/10 split, 5 epochs, best epoch by validation loss), and T2L used 479 training tasks. DnD instead generates many checkpoints per dataset by saving every step of a short fine-tune. Training a single 0.5B–1.5B LoRA on one SNI task takes minutes on a 24 GB GPU [estimate], so **hundreds to a few thousand LoRAs in days** is feasible on the 4500 Ada + 3060.

### Cited Findings
- **Lots-of-LoRAs / Compress-then-Serve** (Brüel-Gabrielsson et al., ICML 2025):
  - Base Mistral-7B-Instruct-v0.2, all LoRA ranks 16.
  - Tasks from SNI, randomly sampled except 10 chosen manually.
  - Each task split 80-10-10; "train for five epochs and take the best-performing epoch-checkpoint per validation loss".
  - Over 1,000 tasks, Rouge-L rose from 20.62±18.21 (base) to 67.80±30.15 (LoRA).
  - The paper is inconsistent: Section 5.1 says 1,000 tasks, Appendix C says 500.
  - Training hardware and time are **not reported**. — [arXiv 2407.00066v4](https://arxiv.org/html/2407.00066v4)
- **Text-to-LoRA training set** (Charakorn et al., Sakana, ICML 2025):
  - Starts from the 500-task SNI subset of Lots-of-LoRAs; 11 tasks held out for validation, 10 removed for benchmark contamination, **479 used for training**.
  - LoRA rank 8 on q,v of every block (about 3.4M params), alpha 16, dropout 0.05, rsLoRA.
  - 200 GPT-4o-mini task descriptions per task (128 used in SFT); embeddings from gte-large-en-v1.5. — [arXiv 2506.06105](https://arxiv.org/html/2506.06105)
- **DnD checkpoint recipe** (Liang et al., NeurIPS 2025):
  - Base Qwen2.5-0.5B (commonsense) and 1.5B (code/math).
  - Each dataset: "pretrain" a LoRA, then fine-tune further while **saving a checkpoint every step**.
  - Commonsense: 75 steps at lr 1e-4, batch 32, 5k samples, then 50 steps at lr 1e-5.
  - Code/math: 4,000 steps at lr 1e-4, batch 64, then 100 steps at lr 1e-6.
  - LoRA rank, target modules and checkpoint counts are not stated in the main text. — [arXiv 2506.16406](https://arxiv.org/html/2506.16406)
- **RPG unseen-task set**: 1,022 CIFAR-10 binary-classification tasks with ViT-Tiny, 3 models saved per task; 1,002 tasks for training, the rest held out. This is a template for "many cheap tasks". — [RPG, arXiv 2501.11587](https://huggingface.co/papers/2501.11587)
- **p-diff**: 300 checkpoints saved at consecutive steps of one extra epoch. "Data collection and training … within 1 to 3 hours" on one A100-40GB. — [arXiv 2402.13144](https://arxiv.org/html/2402.13144)

### Inferences
- **Cost per LoRA** [estimate, not published]:
  - Formula: training FLOPs ≈ 6·N·tokens. With LoRA, backward through frozen weights still costs about 4N per token, so this is an upper bound.
  - Typical SNI task: about 5k examples × about 200 tokens ≈ 1M tokens per epoch, 5 epochs ≈ 5M tokens.
  - Qwen2.5-0.5B: 6 × 0.5e9 × 5e6 ≈ 1.5e16 FLOPs. At an assumed sustained 20–30 TFLOPS bf16 on the RTX 4500 Ada, that is about **8–12 minutes per LoRA**.
  - 1.5B: about **25–40 minutes**.
  - With 1 epoch or capped steps, as in DnD's 75+50-step recipe, **about 1–3 minutes** per LoRA.
  - So **1,000 SNI LoRAs on 0.5B ≈ 1–8 GPU-days**, and on 1.5B ≈ 4–25 GPU-days.
  - The RTX 3060 at 12 GB fits 0.5B LoRA training in bf16. It is likely 2–3× slower, so it adds about 30–50% throughput.
- Memory: a 0.5B or 1.5B model in bf16 (about 1 GB or 3 GB) plus activations fits comfortably in 24 GB, and 0.5B in 12 GB. Several 0.5B jobs could even run concurrently on the 4500 Ada [estimate].
- Diversity lever: Zeng et al. flag p-diff's single-run checkpoints as the root of "novelty" ambiguity. To get **many independent runs** per task, vary seed, data order, lr and rank, rather than many steps of one run. This costs more LoRA trainings but is what makes the memorization test meaningful.

### Gaps
- No paper reports measured GPU-hours per LoRA for SNI tasks on consumer GPUs. All per-LoRA costs above are estimates.
- DnD's LoRA rank, targets and number of checkpoints per dataset were not found in the fetched text. They may be in the GitHub config.

## Q3. Compute budgets of published weight-generation methods; which fit in 24 GB

### Takeaway
Most published generators are **small (about 5–55M params for T2L)** and trained on **one GPU**: H100-80GB for T2L and RPG, A100-40GB for p-diff, Titan RTX 24GB for D2NWG. T2L "reconstruction" mode, p-diff-scale and D2NWG-scale experiments fit a 24 GB card. T2L SFT mode on a 7B base, and RPG training on its larger targets, need more than 24 GB unless the base is shrunk to 0.5–1.5B or quantized.

### Cited Findings
- **Text-to-LoRA**:
  - Hypernetwork sizes: L ≈ 55.3M, M ≈ 34.3M, S ≈ 4.9M params.
  - "All models fit on a single H100 (80GB)".
  - Reconstruction training is about **10 min for 9 LoRAs and about 10 h for 479 SNI LoRAs**.
  - SFT is about **10 h wall-clock per run**, up to 1M SGD steps, and needs much more memory because gradients pass through the base LLM (Mistral-7B).
  - Results: reconstruction avg 73.4 vs 73.3 for task-specific LoRAs. Zero-shot SFT T2L-L avg 67.7 vs multi-task LoRA 66.3, Hyperdecoders 67.3, 3-shot ICL 61.0, base 55.8.
  - Also tested on Llama-3.1-8B-Instruct and Gemma-2-2B-Instruct. — [arXiv 2506.06105](https://arxiv.org/html/2506.06105)
- **Drag-and-Drop LLMs**:
  - Generator: a cascaded hyper-convolutional decoder with Sentence-BERT (all-MiniLM-L6-v2) prompt encoding. Parameter count not stated.
  - Training: MSE loss, AdamW lr 3e-5, **5,000 steps**, batch 128 (0.5B/1.5B) or 48 (7B).
  - **Training GPU and hours are not stated.**
  - Inference on one A100-80G: **0.11–0.73 s per model, 9.6–20.5 GB**.
  - Claimed "up to 12,000×" lower overhead than full fine-tuning; the paper gives a 2.5K–12K× range elsewhere.
  - Results: average +21.0 points over training LoRAs on held-out commonsense datasets; GSM8K 42.9→66.3; HumanEval pass@1 17.6→32.7. — [arXiv 2506.16406](https://arxiv.org/html/2506.16406)
- **RPG** (Recurrent Diffusion for Large-Scale Parameter Generation):
  - Generates up to about 198M params (ConvNeXt-L), and DoRA rank-64 for LLaMA-7B (113.1M).
  - Inference: about 1.3 min per ConvNeXt-L on H100-80GB, peak 20–22 GB; the authors say sequential inference runs in under 8 GB or on an RTX 3090.
  - Training ViT-Tiny with Mamba: **about 4.1 h, about 27.8 GB**, which is just over 24 GB. — [RPG](https://huggingface.co/papers/2501.11587)
- **p-diff**:
  - One A100-40GB; data plus training in 1–3 h.
  - Memory at batch 50: autoencoder 13.4 GB at 100k generated params, **44.9 GB at 300k params**, which exceeds 40 GB. The authors note that more than 300k params "usually exceeds" an A100-40GB.
  - Generates only 2k–81k params by default. — [arXiv 2402.13144](https://arxiv.org/html/2402.13144)
- **D2NWG** (ICLR 2025):
  - Main experiments on "a single Titan RTX GPU with 24GB".
  - Encodes architectures up to about 1B params on a single GPU under 80 GB; maximum generated about 872M params via chunking (2,097,152-element chunks for Llama-3.2-1B).
  - LoRA experiment on RoBERTa-base, GLUE: 85.3 vs 85.2 for LoRA.
  - LLM gains on Llama-3.2-1B, Llama-3.1-8B and Mistral-7B are small: +0.03 to +0.81 points per task, +0.08 to +0.59 Open-LLM-v2 average.
  - Diffusion and VAE training hours not found in the fetched text. — [arXiv 2402.18153v2](https://arxiv.org/html/2402.18153v2)

### Inferences
- **Fits in 24 GB (RTX 4500 Ada)** [estimate, from model sizes]:
  - T2L-S/M/L in reconstruction mode: the base LLM is not needed in training, and the target is 3.4M params.
  - T2L SFT mode with a **0.5B–1.5B base** in bf16: about 1–3 GB of weights plus activations.
  - DnD-style decoder on a Qwen2.5-0.5B/1.5B LoRA: its inference peak is 9.6–20.5 GB on A100, and training at a reduced batch is plausible.
  - D2NWG-scale latent diffusion: run natively on a 24 GB Titan RTX.
  - p-diff on at most about 100k params.
- **Tight or too big**:
  - T2L SFT on Mistral-7B in bf16 (about 14.5 GB of weights plus backprop activations) needs a 4-bit base or gradient checkpointing.
  - RPG training at its reported 27.8 GB for ViT-Tiny needs a smaller batch or checkpointing.
  - p-diff's flat autoencoder on more than 300k params will not fit, so any generator for a full all-linear LoRA (about 4–9M params for a 0.5B base at r=8–16, estimate) must be **per-layer or chunked**, as in RPG, D2NWG and T2L, not flat.
- GPU-hours: T2L's largest runs are about 10 H100-hours. An RTX 4500 Ada has very roughly ¼–⅓ of H100 bf16 throughput [estimate], so about **30–40 h per comparable run on a 0.5–1.5B base**. That is a feasible weekly cadence.

### Gaps
- DnD and D2NWG training GPU-hours were not found in fetched text (appendices partly truncated). The DnD GitHub README was not checked.
- No exact RTX 4500 Ada bf16 TFLOPS spec was retrieved. Throughput ratios are rough estimates.

## Q4. Evaluation and anti-memorization protocols; standard benchmarks

### Takeaway
The reference protocol is Zeng, Yin, Xu & Liu, "Generative Modeling of Weights: Generalization or Memorization?" (arXiv 2506.07998, CVPR 2026). It reports, for each generated model:
- nearest-training-checkpoint distance in **weight space**, symmetry-aware (L2 over permutations);
- **behavior-space** similarity: IoU of wrong predictions, or prediction overlap;
- comparison against **noise-added** and **interpolation/ensemble** baselines at matched novelty.

Its finding: four prior methods (Hyper-Representations, G.pt, HyperDiffusion, p-diff) mostly replicate or interpolate their training checkpoints. LoRA generators (T2L, DnD) report held-out-task benchmarks but **no quantitative memorization analysis**, so this is an open gap a small team can fill.

### Cited Findings
- **Zeng et al. metrics** — [arXiv 2506.07998](https://arxiv.org/html/2506.07998v1); [project page](https://boyazeng.github.io/weight_memorization/); [CVPR 2026](https://cvpr.thecvf.com/virtual/2026/poster/40002):
  - Weight space: L2 to the nearest training checkpoint; for G.pt, enumerating all weight permutations.
  - Behavior: IoU of incorrect test predictions (after Wang et al.). Novelty = max similarity to any training checkpoint.
  - Alternative: prediction overlap, which is bounded below by max(2x−1, 0) at accuracy x, so it must be read against accuracy.
- **Zeng et al. numbers**:
  - HyperDiffusion: **94.4% of generated checkpoints lie within L2 = 10 of a training checkpoint**, while training pairs are all more than 50 apart.
  - p-diff: train→nearest-train 0.3; generated→nearest-train 5.4; independently trained (from-scratch) models→nearest 44.1.
  - Prediction overlap, generated vs nearest training: 98.5 (Hyper-Rep), 98.2 (G.pt), 93.5 (p-diff).
  - Gaussian-noise baselines matched or beat the generators on the accuracy–novelty trade-off. p-diff outputs resemble averaging (interpolation).
  - Image-diffusion fixes (model size, epochs, dropout, noise) and permutation augmentation did not help.
  - Expanding G.pt's training set from 2.1M to 20.4M checkpoints eased memorization (reported in a secondary summary of the paper).
  - Recommendations: evaluate memorization explicitly; compare to noise and interpolation baselines at matched novelty; ensure training checkpoints are diverse (independent runs); build in weight symmetries architecturally. — [arXiv 2506.07998](https://arxiv.org/html/2506.07998v1); [search summary incl. 2.1M→20.4M](https://medium.com/p/b690a7042d75)
- **p-diff's own protocol** (the earlier version of the same test): IoU of wrong predictions, max similarity to originals, and Gaussian-noise baselines at scales 0.001, 0.05 and 0.15. It found p-diff in the high-accuracy, lower-similarity region, a conclusion Zeng et al. later dispute. — [arXiv 2402.13144](https://arxiv.org/html/2402.13144)
- **T2L protocol**:
  - Held-out SNI tasks plus **10 benchmarks: ARC-e, ARC-c, BoolQ, GSM8K, HellaSwag, OpenBookQA, PIQA, Winogrande, HumanEval, MBPP**, averaged over 3 descriptions.
  - Baselines: base model, multi-task LoRA, Hyperdecoders, 3-shot ICL, oracle task LoRAs.
  - 10 SNI tasks removed for benchmark contamination (e.g. ARC vs SNI task 47).
  - **No memorization analysis.** — [arXiv 2506.06105](https://arxiv.org/html/2506.06105)
- **DnD protocol**:
  - Leave-one-dataset-out over 7 commonsense sets (ARC-e/c, BoolQ, OBQA, HellaSwag, PIQA, WinoGrande), with 6-1, 4-3, 3-4 and 2-5 split ablations.
  - Code (HumanEval, LiveCodeBench), math (GSM8K, MATH), multimodal (MathVista, Math-Vision), cross-domain science.
  - Weight similarity shown only **visually** (Fig. 7: generated weights "close to the original ones"). **No quantitative novelty metric.** — [arXiv 2506.16406](https://arxiv.org/html/2506.16406)
- **Lots-of-LoRAs metric**: Rouge-L (plus Rouge-1, exact match, loss, agreement) on held-out 10% splits of SNI tasks. — [arXiv 2407.00066v4](https://arxiv.org/html/2407.00066v4)
- **RPG**: held out 20 of 1,022 binary CIFAR-10 tasks as unseen-task generalization. — [RPG](https://huggingface.co/papers/2501.11587)
- **2026 related work** (from search; not read in full): Code2LoRA has an appendix probing answer-level memorization by training exposure. "Reading Documents out of Weight Updates" shows hypernetwork-written LoRAs linearly encode their source document, a privacy and memorization angle. — [Code2LoRA arXiv 2606.06492](https://arxiv.org/pdf/2606.06492); [readable-lora](https://readable-lora.github.io/)

### Inferences
Proposed protocol for a LoRA generator, synthesized from the above [inference]:
1. **Weight-space NN.** Compare in **ΔW = BA space** per module, which is invariant to the LoRA GL(r) gauge (A→MA, B→BM⁻¹). Raw A/B L2 is not meaningful. Report generated→nearest-train vs train→nearest-train vs independent-seed→nearest distances, as in Zeng's Table 4.
2. **Behavior-space NN.** Use IoU of errors or output agreement on a fixed probe set, versus nearest training LoRA.
3. **Baselines at matched novelty**:
   - nearest training LoRA plus Gaussian noise;
   - average or interpolation of the k nearest training LoRAs (by task-description embedding);
   - multi-task LoRA;
   - retrieval: pick the training LoRA whose description is closest. This is the key "is it just retrieval?" control for text-conditioned generators.
4. **Held-out levels**: held-out SNI tasks (T2L split); held-out *datasets* (DnD leave-one-out); held-out task *categories* (e.g. no code tasks in training, as T2L notes for MBPP/HumanEval); and the most ambitious, a held-out base family (e.g. train on Qwen2.5-0.5B, test on Qwen3-0.6B). No published LoRA generator was found that does cross-base transfer with a memorization check.
5. **Training set diversity**: multiple independent seeds or hyperparameters per task, so that "train→nearest-train" is not near zero, which was the p-diff pathology.

Benchmarks with precedent for 0.5–1.5B bases: SNI held-out Rouge-L; ARC-e/c, BoolQ, OBQA, HellaSwag, PIQA, WinoGrande (DnD on Qwen2.5-0.5B); GSM8K, MATH, HumanEval, MBPP and LiveCodeBench (DnD on Qwen2.5-1.5B).

### Gaps
- No published paper (found here) applies Zeng et al.'s memorization protocol to **LLM LoRA generators** (T2L, DnD, ORAL, etc.). This appears to be an open gap. It could not be confirmed exhaustively.
- G.pt's 2.1M→20.4M data-scaling result comes from a secondary summary, not verified in the paper text fetched.
- The CVPR 2026 camera-ready of Zeng et al. may contain additional experiments (e.g. on LoRA). The supplement was not read.

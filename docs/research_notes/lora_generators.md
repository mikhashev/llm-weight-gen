# Generative models and hypernetworks that produce LoRA / adapter weights (state as of late 2026)

Scope: methods that output adapter parameters (LoRA A/B factors or ΔW) from a condition such as a task description, a few prompts, a document or a reference image. Full-network generators (p-diff, G.pt) are left out apart from a pointer. Research date: 2026-12-27. About 17 tool calls were used, so several items were taken from arXiv abstract or HTML pages and not from full PDFs. Each item says how it was checked.

---

## Q1. The main methods: what they generate, from what, and how well it works

### Takeaway
Two families have the most evidence behind them. (a) Deterministic hypernetworks trained end-to-end through the base LLM's loss: HyperFormer → HyperTuning → Text-to-LoRA → Doc-to-LoRA. (b) Generators trained on collections of LoRA checkpoints, using diffusion or a convolutional decoder: COND P-DIFF, ORAL, Drag-and-Drop LLMs, LoRA Diffusion, DiffLoRA. The best-documented LLM result is Text-to-LoRA (T2L) on Mistral-7B. Zero-shot on 10 unseen benchmarks it scores 67.7 avg, against 66.3 for multi-task LoRA, 67.3 for Hyperdecoders and 61.0 for 3-shot ICL. On 8 tasks it reaches 73.9, against 75.8 for oracle task LoRAs and 70.7 for Arrow routing. So it beats the generic baselines by a small margin and still trails a LoRA trained on the task.

### Cited Findings

**Text-to-LoRA (T2L)**: Charakorn, Cetin, Tang, Lange (Sakana AI), ICML 2025, arXiv 2506.06105
- Hypernetwork that builds a LoRA "in a single inexpensive forward pass" from a natural-language task description. Accepted at ICML 2025. — [arXiv abs](https://arxiv.org/abs/2506.06105)
- Base model: Mistral-7B-Instruct, with appendix runs on Llama-3.1-8B-Instruct and Gemma-2-2B-Instruct. LoRA rank 8 on q_proj and v_proj only, about 3.4M parameters per generated adapter. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Three generator sizes. **L** outputs A and B together (~55M parameters). **M** uses one shared output head for A and B (~34M). **S** outputs one rank slice at a time using rank embeddings (~5M). Input = task-description embedding from gte-large-en-v1.5 (1024-d) plus learned module-type and layer-depth embeddings. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Two training modes. *Reconstruction*: distil 9 existing benchmark LoRAs, about 10 min. *SFT*: train end-to-end through the frozen LLM on 479 Super-NaturalInstructions (SNI) tasks from the Lots-of-LoRAs collection (11 held out for validation, contaminated tasks removed), about 10 h on one H100 80GB. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Reconstruction (9 tasks): T2L L/M ≈ 73.4 avg vs task-specific LoRAs 73.3 vs base 55.8. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Zero-shot, 10 unseen benchmarks: base 55.8; 3-shot ICL 61.0; multi-task LoRA 66.3; Hyperdecoders 67.3; T2L-SFT S/M/L 65.9 / 67.5 / 67.7. On an 8-task subset: Arrow Routing 70.7, T2L-L 73.9, oracle task-specific LoRAs 75.8. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Other base models. Llama-3.1-8B: T2L-L 76.9 vs multi-task LoRA 76.5 vs base 73.2. Gemma-2-2B: 66.4 vs 65.2. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Averaged over architectures, SFT training scores 66.3 and reconstruction training 61.8. Sakana's project page states that "Reproducing known LoRA weights (reconstruction) does not guarantee generalization to new task descriptions." — [arXiv HTML](https://arxiv.org/html/2506.06105); [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- Inference cost: ~0.86 TFLOPs per instance for T2L, gte encoder included, vs ~4.18 TFLOPs for the base model with 3-shot ICL. The hypernetwork's own cost is negligible. — [arXiv HTML](https://arxiv.org/html/2506.06105)
- Sakana describes meta-training of T2L and D2L as expensive, "days to weeks on multiple GPUs". — [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- Repository: SakanaAI/text-to-lora. I did not open it in this session.

**Doc-to-LoRA (D2L)**: Charakorn, Cetin, Uesaka, Lange (Sakana AI), Feb 2026, arXiv 2602.15902 (knowledge injection)
- A Perceiver-based hypernetwork (8 cross-attention blocks, ~309M parameters) reads activations of a frozen LLM over a document and outputs rank-8 LoRA on the MLP layers. Long documents are cut into K chunks. Each chunk gets its own rank-r LoRA, and the LoRAs are concatenated to effective rank r·K. Base model: Gemma-2-2b-it. — [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- Training is context distillation. A teacher sees the full document; a student with only the generated LoRA is trained to match it. Training contexts were 32–256 tokens in 1–8 chunks, and the longest long-QA training example was 2,344 tokens. — [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- Results:
  - Needle-in-a-haystack accuracy is near-perfect up to ~40K tokens; the base model's window is 8K.
  - The internalized document takes under 50 MB, against 12+ GB of extra memory for a 128K haystack in context.
  - SQuAD: 83.5% of the full-context upper bound.
  - Long-context QA up to 32K: 85% relative accuracy vs 90% for per-document oracle context distillation.
  - Generation takes under 1 s and ~1 GB, against ~40 s per document for oracle context distillation (more than 7 GB VRAM on long QA). Generated-query CD on SQuAD takes over 100 s and more than 40 GB.

  — [Sakana page](https://pub.sakana.ai/doc-to-lora/)
- A community port, neopolita/doc-to-lora-ministral-3b-2512, targets Ministral-3-3B MLP down_proj with a KL loss between teacher and student. — [HF model](https://huggingface.co/neopolita/doc-to-lora-ministral-3b-2512); [GitHub](https://github.com/Neopolita/doc-to-lora)

**Drag-and-Drop LLMs (DnD), "Zero-Shot Prompt-to-Weights"**: Zhiyuan Liang, Dongwen Tang, … Zhangyang Wang, Yang You, Kai Wang (14 authors), arXiv 2506.16406, June 2025
- Input is a batch of unlabeled task prompts, *with no answers*. A text encoder turns them into condition embeddings, and a "cascaded hyper-convolutional decoder" outputs the full set of LoRA matrices. — [arXiv abs](https://arxiv.org/abs/2506.16406)
- Base models: Qwen2.5-0.5B (commonsense), 1.5B (code, math), 7B (scaling run), Qwen2.5-VL-3B (multimodal). Default encoder: Sentence-BERT all-MiniLM-L6-v2; with Qwen2.5-7B as the encoder the method "fails". Prompts per condition: 128/64/64/32 in §3.1 but 128/32/16/16 in Table 7, which is an internal inconsistency. The HTML does not state LoRA rank, target modules or generator size. — [arXiv HTML](https://arxiv.org/html/2506.16406)
- Training corpus is self-trained, not collected from Hugging Face. The authors trained LoRAs on 7 commonsense, 7 code and 6 math datasets plus MathV360K, saving a checkpoint at every fine-tuning step. For commonsense that is 75 pretraining steps, then 50 steps that each produce a checkpoint. The total checkpoint count is not reported. — [arXiv HTML](https://arxiv.org/html/2506.16406)
- Reported zero-shot gains on held-out datasets, as DnD vs "training LoRAs":

  | Task | Model | DnD | Training LoRAs |
  |---|---|---|---|
  | ARC-e | 0.5B | 68.6 | 37.5 |
  | PIQA | 0.5B | 87.9 | 40.5 |
  | HumanEval pass@1 | 1.5B | 32.7 | 17.6 |
  | LiveCodeBench pass@1 | 7B | 33.4 | 13.0 |
  | GSM8K | 1.5B | 66.3 | 42.9 |
  | GSM8K | 7B | 83.1 | 65.9 |
  | MathVista | VL-3B | 62.3 | 61.5 |

  Against the *base model*, the margin is small on some tasks: GSM8K 66.3 vs 64.4, Math-Vision 24.3 vs 22.7. — [arXiv HTML](https://arxiv.org/html/2506.16406)
- Generation cost (A100 80GB): 0.11–0.73 s and 9.6–20.5 GB. The intro gives ~half a day on 4×A100 to fine-tune a LoRA on the 0.5B model. The "up to 12,000×" lower overhead claim is in the abstract. — [arXiv HTML](https://arxiv.org/html/2506.16406); [abs](https://arxiv.org/abs/2506.16406)
- The paper says DnD beats few-shot tuning and ICL up to ~256 shots. The exact numbers are only in Fig. 5c. — [arXiv HTML](https://arxiv.org/html/2506.16406)
- I did not confirm a peer-reviewed venue. The abs page lists none.

**COND P-DIFF (Conditional LoRA Parameter Generation)**: Xiaolong Jin, Kai Wang, Dongwen Tang, Wangbo Zhao, Yukun Zhou, Junshu Tang, Yang You, arXiv 2408.01415, Aug 2024
- An autoencoder compresses LoRA parameters to a latent, and a conditional latent diffusion model generates latents from noise given a task condition. Tested on CV and NLP. The abstract says the generated parameter distribution "differs from normal optimization", which the authors read as "a certain level of generalization". The abstract gives no numbers or base models. — [arXiv abs](https://arxiv.org/abs/2408.01415)

**ORAL (Conditional Recurrent Diffusion for large-scale LoRAs)**: R. M. Shahroz Khan, Dongwen Tang, Pingzhi Li, Kai Wang, Tianlong Chen, arXiv 2503.24354, Mar 2025
- Recurrent conditional diffusion. The condition combines the base-model architecture with a text task specification. Tested on five pretrained LLMs that "scale to billions of parameters", across 7 language, 4 vision and 3 multimodal tasks. The abstract claims LoRAs "comparable or superior" to trained ones and transfer "across evolving foundation models", meaning a LoRA can be generated for an updated base model. I saw no per-task numbers (abstract only). — [arXiv abs](https://arxiv.org/abs/2503.24354)

**HyperTuning / HyperT5**: Phang et al. (NYU, EleutherAI, Microsoft), arXiv 2211.12485
- A T5-based hypermodel reads few-shot examples and generates soft prefixes or LoRA parameters for a frozen downstream T5. The authors call it a first step, limited by how many examples the hypermodel can take as input. — [arXiv PDF](https://www.arxiv.org/pdf/2211.12485)
- I did not verify the venue (I believe ICML 2023) or the numbers in this session.

**HyperFormer / HyperFormer++**: Karimi Mahabadi et al., ACL 2021, arXiv 2106.04489
- Shared hypernetworks generate task-specific adapter layers for T5, with conditioning on task and layer embeddings. Reported gains over T5-Base and standard adapters in multi-task GLUE-style training. HyperFormer++ shares one hypernetwork across all layers and tasks. — [arXiv PDF](https://arxiv.org/pdf/2106.04489)
- Related: **Hyperdecoders** (Ivison & Peters, arXiv 2203.08304) produce instance-conditioned decoder adapters and serve as a T2L baseline. **HyperPELT** is arXiv 2203.03878. — [Hyperdecoders](https://ar5iv.labs.arxiv.org/html/2203.08304); [HyperPELT](https://ar5iv.labs.arxiv.org/html/2203.03878)

**Diffusion models (image personalization)**
- **HyperLoRA**: Mengtian Li et al. (ByteDance), CVPR 2025, arXiv 2503.16944. Trained end-to-end on SDXL, which stays frozen. A Hyper ID-LoRA carries identity and a Hyper Base-LoRA carries background and clothing. The full LoRA is a linear combination of learned *LoRA bases*, and the hypernetwork predicts only the coefficients. Only rank 8 fit in GPU memory. Preprocessing takes 1143 ms (IP-Adapter 2996, InstantID 758, PuLID 236 ms). After merging, inference costs the same as the base model. Weights are on bytedance-research/HyperLoRA. — [CVPR page](https://cvpr.thecvf.com/virtual/2025/poster/33321); [arXiv](https://arxiv.org/abs/2503.16944v1); [CVF supplement](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Li_HyperLoRA_Parameter-Efficient_Adaptive_CVPR_2025_supplemental.pdf)
- **LoRA Diffusion: Zero-shot LoRA Synthesis**: Ethan Smith, Rami Seid, Alberto Hojel, Paramita Mishra, Jianbo Wu, arXiv 2412.02352.
  - Corpus: ~64,000 identity LoRAs from the weights2weights dataset, ~99k parameters each.
  - Each LoRA is re-factored by SVD and flattened, a VAE maps it to a 512-d latent, and diffusion runs in that latent conditioned on ArcFace embeddings.
  - Base model: Stable Diffusion, version not stated.
  - The denoiser is called an MLP in Fig. 2 and a U-Net in §4.3, which is inconsistent.
  - There are no head-to-head comparisons with DreamBooth, IP-Adapter or HyperDreamBooth, and no timings.

  — [arXiv HTML](https://arxiv.org/html/2412.02352v1)
- **DiffLoRA** (arXiv 2408.06740): a diffusion model used as a hypernetwork that predicts personalized LoRA for SDXL from reference images, giving zero-shot personalization. — [arXiv](https://arxiv.org/abs/2408.06740)
- 2026 follow-ups (titles and ids from search results only, not read):
  - **Video2LoRA** (arXiv 2603.08210): a hypernetwork predicts per-input LoRA for video generation.
  - **CLASP** (arXiv 2610.01331): one fixed-size hypernetwork generates parameters for spatially placed concepts from a concept embedding plus a bounding box.

  — [Video2LoRA](https://arxiv.org/pdf/2603.08210.pdf); [CLASP](https://arxiv.org/pdf/2610.01331)

**Other 2026 LLM follow-ups (seen in search results, not read)**
- **MoEGen** (arXiv 2608.03275): sparse mixture-of-experts routing on top of a shared LoRA hypernetwork for instance-adaptive LoRA generation. — [arXiv](https://arxiv.org/pdf/2608.03275)
- **LatentSkill** (arXiv 2606.06087): turns textual agent skills into in-weight latent skills. It critiques T2L's shared MLP for not modelling interactions between target layers. — [arXiv](https://arxiv.org/pdf/2606.06087)
- **LoRA-generating hypernetworks for on-device LLM personalization** (arXiv 2609.24979). — [arXiv](https://arxiv.org/pdf/2609.24979)
- **Doc2LoRA Provides Decodable Representations of Scientific Ideas** (arXiv 2609.38374): uses a D2L hypernetwork as a document embedder. — [arXiv](https://arxiv.org/pdf/2609.38374)

**Pointer only (out of scope):** p-diff and G.pt generate full networks. RPG (recurrent parameter generation, same group as DnD and ORAL) is mentioned in DnD as doing well on seen tasks and failing on unseen datasets. — [DnD HTML](https://arxiv.org/html/2506.16406)

### Inferences
- **Two lineages.** One is the Kai Wang / Yang You (NUS) group: p-diff → COND P-DIFF → RPG → ORAL → DnD. It trains generators on *collections of checkpoints*, often many checkpoints from one fine-tuning trajectory. The other is the Sakana / hypernetwork lineage: HyperFormer → HyperTuning → T2L → D2L. It trains *through the base model's loss* and needs no LoRA corpus. The second lineage has cleaner baselines: oracle LoRA, multi-task LoRA, ICL, Arrow, Hyperdecoders.
- **What the DnD comparison measures.** In DnD, "training LoRAs" appears to mean the LoRAs trained on the *other* (seen) datasets, scored on the held-out dataset. It is not a LoRA trained on the target. This follows from how low those numbers are (PIQA 40.5, BoolQ 13.5 for a 0.5B model) and from the paper's framing. So the headline "+30% over trained LoRAs" should not be read as "beats a LoRA fine-tuned on the target". The fairer reference is the base model, where gains on GSM8K and Math-Vision are 1–2 points.
- **Model sizes.** The largest models with LoRA generated from a condition and with numbers I could check are 7–8B: T2L on Mistral-7B and Llama-3.1-8B, DnD on Qwen2.5-7B. I found no evidence of conditional LoRA generation for 30B+ models. DnD's authors list scaling to 7B–70B as future work.

### Gaps
- I did not read the full papers for COND P-DIFF, ORAL, HyperTuning or HyperFormer. Their base models, ranks and numeric results are missing here.
- DnD's LoRA rank, target modules, generator size and total checkpoint count are not in the HTML text I read.
- I did not confirm peer-reviewed venues for DnD, ORAL or COND P-DIFF.
- I did not read **HyperDreamBooth** (Ruiz et al., arXiv 2307.06949, a hypernetwork predicting an initial LightweightDreamBooth weight that is then fine-tuned briefly). It belongs in the diffusion row, but its numbers need checking.

---

## Q2. Corpora of LoRAs ("LoRA zoos")

### Takeaway
For LLMs, the main public conditional corpus is Lots-of-LoRAs: ~500 rank-limited LoRAs on Mistral-7B-Instruct-v0.2, one per SNI task, with task descriptions available as conditioning text. T2L trained on 479 of them. For diffusion, the largest is weights2weights: ~64k identity LoRAs, which LoRA Diffusion used. I found no curated, documented, generator-ready Civitai corpus. Most generators (DnD, COND P-DIFF) train their own checkpoints.

### Cited Findings
- **Lots-of-LoRAs / Compress then Serve**: Brüel-Gabrielsson et al. (MIT CSAIL, MIT-IBM), ICML 2025 (PMLR v267), arXiv 2407.00066. 500 LoRAs trained on Mistral-7B-Instruct-v0.2 over 500 Natural-Instructions tasks. Joint compression into a shared basis plus per-LoRA scaling matrices. v3 reports 1.6× throughput over uncompressed vLLM multi-LoRA serving at more than 1,000 LoRAs, at 80% of base-model throughput. — [arXiv](https://arxiv.org/abs/2407.00066); [PMLR](https://proceedings.mlr.press/v267/gabrielsson25a.html)
- T2L took 479 SNI tasks from Lots-of-LoRAs after filtering contaminated tasks. — [T2L HTML](https://arxiv.org/html/2506.06105)
- **weights2weights**: Snap Research (Dravid et al.). A Hugging Face release of LoRA weights encoding human identities and dog breeds. LoRA Diffusion used ~64k identity LoRAs from it, ~99k parameters each. — [HF snap-research/weights2weights](https://huggingface.co/snap-research/weights2weights); [LoRA Diffusion](https://arxiv.org/html/2412.02352v1)
- **Learning on LoRAs (LoL)** datasets: the authors fine-tuned "thousands" of text-to-image diffusion models and language models to build LoRA datasets for GL-equivariant weight-space learning. — [arXiv 2410.04207](https://arxiv.org/abs/2410.04207v2)
- **LoRA-WiSE**: more than 25,000 checkpoints from more than 2,000 independent Stable Diffusion LoRA models, built for recovering dataset size from LoRA weights (arXiv 2406.19395). **LoWRA Bench**: 544 source layers and more than 8,000 LoRA layers, for recovering pre-fine-tuning weights (arXiv 2402.10208). — [2406.19395](https://arxiv.org/pdf/2406.19395); [2402.10208](https://arxiv.org/pdf/2402.10208)
- An ICCS 2025 paper on classifying LoRAs from weights names Civitai and Hugging Face as the community sources. It describes dataset versions of 1K–100K adapters with training metadata, but the snippet does not say where they come from. A Civitai LoRA metadata dump exists on HF (bigdata-pw/LoRA-Metadata). I did not inspect it. — [ICCS 2025 PDF](https://www.iccs-meeting.org/archive/iccs2025/papers/159030108.pdf); [HF bigdata-pw/LoRA-Metadata](https://huggingface.co/datasets/bigdata-pw/LoRA-Metadata/viewer/default/train?p=2022)
- A 2026 survey of weight-space learning (arXiv 2603.10090) covers model zoos as benchmarks. — [arXiv](https://arxiv.org/pdf/2603.10090)

### Inferences
- **Conditioning metadata.** SNI-based Lots-of-LoRAs is the only LLM LoRA corpus I found that pairs each adapter with a clean natural-language task definition. That pairing is exactly what T2L conditions on, which likely explains why T2L used it. Civitai LoRAs come with trigger words, tags and preview images, but they mix base models (SD1.5, SDXL, Pony, Flux), ranks and target modules. They would need normalization before a generator could train on them. This is my inference; I found no paper that does it at scale for generation.

### Gaps
- Licenses: I did not verify the licenses of Lots-of-LoRAs, weights2weights or the Civitai metadata dump.
- **LoRA Land** (Predibase, arXiv 2405.00732, reportedly 310 LoRAs over 31 tasks) and **LoraHub** (Huang et al., arXiv 2307.13269, a gradient-free composition of LoRAs trained on Flan tasks) are not verified here. The figures above are from prior knowledge. Both are relevant as retrieval and merging baselines. T2L's reported retrieval/routing baseline is Arrow, not LoraHub.

---

## Q3. Does generation generalize, or does it interpolate or retrieve training LoRAs?

### Takeaway
The evidence is mixed and mostly indirect. The strongest data point: training only to *reconstruct* a LoRA corpus generalizes poorly. T2L's reconstruction-trained hypernetworks average 61.8 against 66.3 for SFT-trained ones, and Sakana says so explicitly. T2L's own analysis finds that LoRAs for similar tasks are *not* close in weight space, so nearest-neighbour interpolation in factor space has little to work with. Gains over a multi-task LoRA are small (+1.4 points) and depend on the description being aligned with the task. DnD and RPG show checkpoint-trained generators failing on unseen data or needing many training datasets. I found no published nearest-neighbour or memorization audit of any LoRA generator.

### Cited Findings
- T2L: LoRAs for similar tasks are not necessarily close in weight space, with near-zero correlation between task similarity and LoRA-factor similarity. The authors cite this as a reason reconstruction training generalizes poorly. Using the full ΔW gives a small positive correlation but did not improve zero-shot results. — [T2L HTML](https://arxiv.org/html/2506.06105)
- T2L: t-SNE of *activations* from T2L-generated adapters clusters by benchmark, with MBPP and HumanEval together. — [T2L HTML](https://arxiv.org/html/2506.06105)
- T2L: description quality matters. Aligned descriptions, for a training task or an unseen task that matches, reach oracle level. Unaligned descriptions (a random training description or random strings) drop to ~51–64 avg. LLM-generated descriptions beat SNI crowd-sourced ones (67.7 vs 66.5). — [T2L HTML](https://arxiv.org/html/2506.06105)
- T2L: zero-shot improves with more SFT training tasks for L and M. S plateaus. Training budget must grow with the number of tasks. — [T2L HTML](https://arxiv.org/html/2506.06105)
- DnD ablation: with 6 training datasets and 1 test the gain is +12.1. With 2 training and 5 test it is −1.4, so the method needs enough training-task diversity. Fig. 7 qualitatively places generated weights "near the originals" in weight space, without a distance metric. Conditioning on training LoRAs scores 39.5 against 51.6 for prompts. — [DnD HTML](https://arxiv.org/html/2506.16406)
- DnD reports that RPG performs well on seen tasks but fails on unseen datasets. — [DnD HTML](https://arxiv.org/html/2506.16406)
- COND P-DIFF argues for generalization from the fact that its generated parameter distribution differs from that of normal optimization. — [arXiv abs](https://arxiv.org/abs/2408.01415)
- Search for a memorization or nearest-neighbour audit of T2L-style generators turned up nothing. — [search result list incl. MoEGen, LatentSkill](https://arxiv.org/pdf/2608.03275)

### Inferences
- **What T2L does in practice.** Its zero-shot adapter behaves somewhat like a "description-routed multi-task LoRA". It is +1.4 over multi-task LoRA and +0.4 over Hyperdecoders on unseen benchmarks, and it is still 1.9 below oracle task LoRAs on the 8-task subset. That is consistent with the generator interpolating smoothly among the training tasks' functional behaviours, not synthesizing new skills. It is better than discrete retrieval or routing, since T2L beats Arrow by 3.2 on 8 tasks. This is an inference; the paper does not frame it this way.
- **DnD's headline gains.** DnD's large gains over "training LoRAs" are measured against cross-dataset LoRAs, not target LoRAs (see Q1). Its "near the originals" figure supports interpolation over extrapolation. Its claims of a generalization leap therefore remain weakly supported.
- **D2L is a different kind of generalization.** It is factual internalization, not skills, and it has a clear oracle: per-document context distillation. It reaches 85–94% of that oracle (85% vs 90% on long QA) at a cost that is ~40× lower or better. This is the most convincing "generation beats per-instance training on cost-adjusted terms" result I found.
- **A cleaner test that nobody has published.** Measure the generated LoRA's distance, in ΔW or function space, to the nearest training LoRA, and how performance correlates with it on held-out tasks. I found no such audit.

### Gaps
- There is no published nearest-training-neighbour or memorization analysis for T2L, DnD, ORAL or COND P-DIFF.
- I did not read ORAL's claim of transfer across base-model versions in detail.

---

## Q4. Representation: LoRA A/B gauge ambiguity, factors vs ΔW, normalization

### Takeaway
A LoRA (B, A) is functionally equivalent to (B·R, R⁻¹·A) for any invertible R ∈ GL(r), so raw factors are a non-unique target. Methods handle this in four ways:
- Avoid it by training through the task loss, as T2L, D2L and HyperLoRA do. Gauge choice is then irrelevant to the loss.
- Canonicalize by SVD before training a generator on a corpus, as LoRA Diffusion does.
- Use GL-equivariant or invariant architectures, as Learning on LoRAs does.
- Predict coefficients over a fixed basis, as HyperLoRA does, which pins the gauge.

### Cited Findings
- Putterman, Lim, Gelberg, Jegelka, Maron, "Learning on LoRAs: GL-Equivariant Processing of Low-Rank Weight Spaces" (arXiv 2410.04207; ICLR 2025 weight-space workshop; LoG 2025 oral per NVIDIA). (U, V) and (UR, VR⁻ᵀ) are functionally equivalent for R ∈ GL(r). Prior weight-space work covered O(n) and similar groups, none containing GL(n). They study canonicalization, invariant featurization and equivariant linear layers. Simple GL-invariant models do some tasks well, and equivariant-layer models do well on most. They predict CLIP score and ARC-C accuracy over 50,000× faster than evaluation. — [arXiv](https://arxiv.org/abs/2410.04207v2); [NVIDIA](https://research.nvidia.com/labs/par/publication/gl_equivariant_weight_spaces.html)
- LoRA Diffusion: A and B have different L2 norms across LoRAs. The authors standardize by forming W = AB, taking the SVD and setting A = U√S, B = V√S before flattening. High per-layer variability in LoRA matrices caused conditioning failures. — [arXiv HTML](https://arxiv.org/html/2412.02352v1)
- T2L: similarity measured on raw factors shows ~0 correlation with task similarity. Similarity on full ΔW shows a small positive correlation, which suggests the gauge or factor parameterization hides functional similarity. — [T2L HTML](https://arxiv.org/html/2506.06105)
- T2L generates factors directly. Variant S generates per-rank slices using a rank embedding, so the rank index gets an explicit learned position. — [T2L HTML](https://arxiv.org/html/2506.06105)
- HyperLoRA writes the full LoRA as a linear combination of learned LoRA bases and predicts only the coefficients. — [CVPR page](https://cvpr.thecvf.com/virtual/2025/poster/33321)
- D2L concatenates per-chunk rank-r LoRAs to rank r·K, which is well-defined for factor outputs. — [Sakana page](https://pub.sakana.ai/doc-to-lora/)

### Inferences
- **Gauge freedom in end-to-end training.** In loss-driven training (T2L-SFT, D2L, HyperLoRA), gauge freedom is harmless and may even help, because the generator can pick any convenient gauge. It only matters when training by regression or diffusion on a LoRA corpus (reconstruction T2L, COND P-DIFF, LoRA Diffusion, DnD). There, independently trained LoRAs sit in arbitrary gauges and the target distribution is artificially multimodal. That may partly explain why reconstruction-trained T2L generalizes worse.
- **SVD canonicalization.** SVD canonicalization (A = U√S, B = V√S) fixes the GL(r) gauge only up to sign and permutation, and leaves an O(k) ambiguity when singular values are degenerate. Corpus-trained generators would still face sign flips unless the sign convention is fixed. This is a standard linear-algebra point, not something taken from the papers.
- **Factors vs ΔW.** Generating ΔW directly removes the gauge but costs d_out×d_in per layer, versus r(d_in+d_out). No method I read generates full ΔW for 7B models. All generate factors or coefficients.

### Gaps
- I found no head-to-head ablation of "generate factors vs generate canonicalized factors vs generate ΔW" inside a single LoRA generator.
- I could not check whether ORAL, DnD or COND P-DIFF apply any canonicalization; the abstracts and the HTML portions I read do not say.

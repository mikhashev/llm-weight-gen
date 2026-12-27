# Generative models that produce full neural-network weights (state as of Dec 2026)

Scope: generators trained on a corpus of trained checkpoints that sample new weights. That means whole small nets, subsets of layers, INR/NeRF MLPs, CNN/ViT, and LLM weights. LoRA/adapter generators and equivariant weight-space encoders are mentioned only as pointers. Notes were compiled 2026-12-27. Numbers marked "reported" come from the cited paper. Lines marked "Inference" are mine.

Summary table (details and sources in the sections below):

| Method (year, venue) | arXiv | What is generated | Representation | Generator | Conditioning | Largest per-sample size reported | Corpus |
|---|---|---|---|---|---|---|---|
| G.pt (2022, arXiv only) | 2209.12892 | Parameter *update* for small MLP/CNN (MNIST, CIFAR-10, Cartpole) | Parameter sequence (layer tokens) | Diffusion transformer | Start params, start loss/error/return, target loss/error/return | small MLP/CNN (count not on project page) | ~23M checkpoints from 100k+ runs |
| Hyper-representations generative (NeurIPS 2022) | 2209.14733 | Whole small CNN (model zoos) | AE latent | Transformer AE + latent sampling (KDE etc.) | none (sample from latent density) | small CNNs (~2.5k–12k params, zoo) | Model-zoo populations (e.g. 2,896 SVHN ckpts per Zeng et al.) |
| SANE (ICML 2024) | 2406.09997 | Whole ResNet-18/-34, small CNNs | Layer-wise tokens (288/289 values), sequential AE | Transformer AE + per-token KDE, prompt-model bootstrapping | prompt models | ResNet-18 (~12M) | Model Zoos (140 ResNet per zoo used) |
| HyperDiffusion (2023; ICCV 2023 per my knowledge, not verified here) | 2303.17015 | INR MLPs (3D shapes, 4D animations) | Flattened MLP weights | Transformer diffusion on weights | none (unconditional) | small MLPs; diffusion model 1.4B params per Zeng et al. | 2,749 airplane MLPs (ShapeNet) |
| p-diff "Neural Network Diffusion" (2024, arXiv v3 Dec 2024) | 2402.13144 | Subset: e.g. last 2 BN layers of ResNet-18 | AE latent of flattened subset | Latent DDPM (1D conv) | none | subset only | 300 ckpts saved consecutively in one extra epoch |
| Tina / Text-to-Model (2024; ICLR 2025 workshop) | 2405.14132 | Small CNN (~5K, all params) or classifier head (ResNet-20 ~640 params, ViT-B/32 head) | Flattened params | DiT (GPT-2 backbone, 152M–789M) | CLIP text (or image) of class set | ~5K full / head only | 1,000 fine-tuned "p-Models" by default |
| D2NWG (ICLR 2025) | 2402.18153 | Task-specific weights incl. LLM layers | VAE latent | Latent diffusion | Dataset/task description | 872M params (4 transformer layers of Llama-3.1-8B) | Weights pretrained on many datasets |
| RPG (2025; venue unclear, see below) | 2501.11587 | Full ResNet/ViT/ConvNeXt; DoRA for LLaMA-7B | Layer-wise normalized tokens (8,192 values) + one-hot permutation state + 2D pos-emb | Mamba recurrent model → prototypes → 1D-conv diffusion | Permutation state; binary task embedding for unseen tasks | 197.8M (ConvNeXt-L) | 50 fine-tuned ckpts per architecture |
| NNiT (Feb/Jun 2026, arXiv) | 2603.00180 | Width-agnostic MLP weights + architecture | Weight-matrix patches + architecture tokens | Diffusion transformer | architecture tokens | MLPs (robot policies, MNIST) | GHN-aligned weights |
| Perm-Equivariant Flow Matching (Sep 2026, arXiv) | 2609.32833 | Parameter vectors of independently trained nets | Raw weights as graph | Flow matching, Graph Meta Network velocity | task (conditional) | not stated in abstract | Independently trained collections, no alignment |
| IGPG autoregressive (TMLR 2026) | 2611.25538 | Pretrained weights, multiple archs | VQ-VAE discrete tokens | Prefix-conditioned AR transformer | Instruction/prefix | not stated | not stated |
| Policy Network Diffusion / DPPG (Nov 2026) | 2611.04614 | RL policy nets | Transformer AE latent | Task-conditioned diffusion | task | not stated | Classic Control, Atari, MuJoCo |
| LLM Zoo flow matching (Nov 2026) | 2611.07103 | Complete pretrained GPT-2 weights (51M/124M/355M) | Gram-PCA compressed weight space | Flow matching | Data-mixture embedding | 355M (complete LLM) | 300 GPT-2 models trained from scratch, 100 per size |

---

## Q1. Core methods (G.pt, hyper-representations/SANE, HyperDiffusion, p-diff, D2NWG, RPG, Tina, DiT/transformer generators)

### Takeaway
The lineage runs from G.pt (2022, diffusion transformer over small-net checkpoints, prompted by loss) and hyper-representations (2022, autoencoder + latent sampling) to latent diffusion over parameter subsets (p-diff 2024, D2NWG 2024/ICLR 2025) and then to tokenized, sequential generators that scale (SANE 2024 to ResNet-18 ≈12M; RPG 2025 to ≈198M full-network parameters). The biggest *full-network* generations reported are RPG's ConvNeXt-L (197.8M). D2NWG's 872M LLM-layer case covers 4 transformer layers, not a whole model.

### Cited Findings
**G.pt** — Peebles, Radosavovic, Brooks, Efros, Malik. "Learning to Learn with Generative Models of Neural Network Checkpoints", arXiv 2209.12892 (Sep 2022). The arXiv page lists no venue.
- Conditional diffusion transformer. It takes an initial parameter vector and a target loss/error/return and outputs a distribution over parameter updates, so it can "train" unseen nets in one step — [arXiv](https://arxiv.org/abs/2209.12892)
- Dataset: ~23M checkpoints from 100,000+ training runs of MLPs/CNNs on MNIST and CIFAR-10, plus Cartpole RL. A separate G.pt is trained per (dataset, metric, architecture) — [project page](https://www.wpeebles.com/Gpt)
- Can optimize non-differentiable metrics (error, RL return) and can sample distinct local minima. The project page gives no numeric comparison to Adam beyond qualitative claims — [project page](https://www.wpeebles.com/Gpt)
- Code: github.com/wpeebles/G.pt — [arXiv comments](https://arxiv.org/abs/2209.12892)

**Hyper-representations as generative models** — Schürholt, Knyazev, Giró-i-Nieto, Borth. NeurIPS 2022, arXiv 2209.14733.
- Extends an autoencoder trained on a model zoo to sampling new weights. Layer-wise loss normalization is "essential" for high-performing samples. Several sampling methods are based on the latent-space topology. Reported to beat baselines on initialization, ensemble sampling and transfer learning — [arXiv](https://arxiv.org/abs/2209.14733)
- In the Zeng et al. reproduction: SVHN classifiers, 2,896 same-architecture checkpoints, with KDE sampling over latents of the top-30% most accurate checkpoints — [Zeng et al. 2506.07998](https://arxiv.org/html/2506.07998v2)

**SANE** — Schürholt, Mahoney, Borth. "Towards Scalable and Versatile Weight Space Learning", ICML 2024, arXiv 2406.09997.
- Representation: each layer is reshaped to 2D, sliced row-wise per output channel, and split/zero-padded into fixed tokens (289 for CNNs, 288 for ResNet-18) with a 3D position (global, layer, in-layer). Sequences are ~50 tokens for CNNs and ~50k for ResNet-18 — [arXiv HTML](https://arxiv.org/html/2406.09997)
- Transformer encoder/decoder trained on random token windows (32, or 256/512 for ResNet-18), with a 128-d latent, masked reconstruction and an NT-Xent contrastive loss. Augmentations: noise and permutation — [arXiv HTML](https://arxiv.org/html/2406.09997)
- Sampling: per-token-position KDE fitted on embeddings of "prompt models", then decode, then recalibrate BN statistics. Variants include subsampling (keep the best), bootstrapping, and "SANE GAUSS" (Gaussian prior, small models only) — [arXiv HTML](https://arxiv.org/html/2406.09997)
- Largest generated: ResNet-18 (~12M params), plus ResNet-34 in transfer. Reported: CIFAR-10 ResNet-18 zero-shot sample 68.1% at epoch 0 vs ~10% from scratch (earlier hyper-representations: 64.8%). After 1 epoch of fine-tuning, 83.6% vs 43.7%; after 5 epochs, 85.4% vs 64.4%. Tiny-ImageNet 11.1% vs ~0.5% at epoch 0 — [arXiv HTML](https://arxiv.org/html/2406.09997)
- Zoo: from the Model Zoos dataset. Small CNNs have 2.5k–12k params; ResNet zoos (CIFAR-10/100, Tiny-ImageNet) use 140 models per zoo with a 70:15:15 split — [arXiv HTML](https://arxiv.org/html/2406.09997)

**HyperDiffusion** — Erkoç, Ma, Shan, Nießner, Dai. arXiv 2303.17015 (Mar 2023). The ICCV 2023 venue is from my own knowledge; the arXiv page lists none.
- Fits one MLP neural field per shape, then trains unconditional diffusion directly in MLP weight space. Covers 3D shapes and 4D mesh animations — [arXiv](https://arxiv.org/abs/2303.17015)
- Per Zeng et al.: 2,749 airplane MLPs from ShapeNet, and the generator has 1.4B parameters — [Zeng et al.](https://arxiv.org/html/2506.07998v2)

**p-diff** — Wang K., Tang, Zeng, Yin, Xu, Zhou, Zang, Darrell, Liu Z., You. "Neural Network Diffusion", arXiv 2402.13144 (v1 Feb 2024, v3 Dec 2024). The arXiv page lists no venue.
- Autoencoder on a *subset* of trained parameters plus a standard latent diffusion model. The authors claim generated models match or beat trained ones and are "not memorizing" — [arXiv](https://arxiv.org/abs/2402.13144)
- The main analyzed setting is the last two BatchNorm layers of a CIFAR-100 ResNet-18, with 300 checkpoints saved consecutively during one extra training epoch — [Zeng et al.](https://arxiv.org/html/2506.07998v2); [CVPR 2026 supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zeng_Generative_Modeling_of_CVPR_2026_supplemental.pdf)

**Tina / "Text-to-Model: Text-Conditioned Neural Network Diffusion for Train-Once-for-All Personalization"** — Zexi Li, Lingzhi Gao, Chao Wu. arXiv 2405.14132, ICLR 2025 (workshop listing).
- DiT with a GPT-2-style backbone, conditioned on the frozen CLIP ViT-B/32 text embedding of each class description (one token per class). Image prompts also work via CLIP — [arXiv HTML v2](https://arxiv.org/html/2405.14132v2); [ICLR 2025 page](https://iclr.cc/virtual/2025/33081)
- Generates all params of a small CNN (~5K), but only the classifier layers (~640 params) for ResNet-20 (~272K total), and the classifier layers of ViT-B/32 — [arXiv HTML](https://arxiv.org/html/2405.14132v2)
- Corpus: by default 1,000 "p-Models", each fine-tuned (10 epochs) from one generic model on a random 10-class subset of CIFAR-100, Mini-ImageNet or Caltech-101 — [arXiv HTML](https://arxiv.org/html/2405.14132v2)
- Generator scaling: 152M–789M params. Generalization "emerges" only at hidden size 1024–2048. Reported ID average 79.94 vs Classifier Selection 76.75. OOD on ResNet: 80.55 vs 77.48 (Classifier Selection) and 72.99 (TAPER). With 100% unseen CIFAR-100 classes: 30.93. No p-diff comparison — [arXiv HTML](https://arxiv.org/html/2405.14132v2)

**D2NWG** — Soro, Andreis, Lee, Jeong, Chong, Hutter, Hwang. "Diffusion-based Neural Network Weights Generation", ICLR 2025, arXiv 2402.18153.
- VAE plus latent diffusion over weights of models pretrained on many datasets, conditioned on the target dataset or task description. Extends generative hyper-representations. Claims to beat meta-learning and pretrained baselines on seen and unseen tasks — [arXiv](https://arxiv.org/abs/2402.18153); [ICLR proceedings](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f74d79573d71078848973009d0e99bdb-Abstract-Conference.html)
- LLM claims: +3% for LLaMA-3.2-1B-Instruct on math reasoning and +0.36% averaged across benchmarks. The largest experiment covers 872M parameters (4 transformer layers of Llama-3.1-8B) — [ICLR proceedings / search summary](https://proceedings.iclr.cc/paper_files/paper/2025/file/f74d79573d71078848973009d0e99bdb-Paper-Conference.pdf) (numbers come via a search-engine summary of the PDF; I did not read them directly)

**RPG** — Kai Wang, Dongwen Tang, Wangbo Zhao, Konstantin Schürholt, Zhangyang Wang, Yang You. "Recurrent Diffusion for Large-Scale Parameter Generation" (v2 title "Scaling Up Parameter Generation: A Recurrent Diffusion Approach"), arXiv 2501.11587 (Jan/Feb 2025).
- Parameters are split per layer, layer-normalized, and cut into uniform non-overlapping tokens (default 8,192). Each checkpoint gets a one-hot "permutation state" and 2D sinusoidal position embeddings (layer, in-layer index). A recurrent model (2 Mamba layers by default; LSTM and Transformer are similar but slower) produces prototypes that condition a 1D-conv diffusion model (following p-diff) — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Corpus: 50 checkpoints per architecture, from full fine-tuning of timm models on ImageNet-1K. Unseen-task experiment: 1,022 binary CIFAR-10 ViT-Tiny classifiers with 3 checkpoints each — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Largest: ConvNeXt-L 197.8M. Also ViT-B (UperNet/ADE20K) 176.5M, ViTDet/COCO 110.9M, and DoRA for LLaMA-7B at 113.1M (rank 64). ConvNeXt-L takes ~1.3 min (60 DDIM steps), ~21.6 GB, on one H100. The authors claim 34–960× more generated params than prior methods at equal GPU memory — [arXiv HTML](https://arxiv.org/html/2501.11587)
- ImageNet top-1, original vs generated best/avg/min: ResNet-18 70.0 vs 69.9/69.5/69.0; ResNet-50 79.8 vs 79.6/79.5/79.4; ViT-T 74.9 vs 75.4/75.3/75.2; ViT-S 81.4 vs 80.6/80.5/80.1; ViT-B 84.4 vs 84.6/84.4/84.2; ConvNeXt-A 75.2 vs 74.6/74.4/74.2; ConvNeXt-L 85.8 vs 85.8/85.5/85.2. ADE20K mIoU 47.6 vs 47.1; COCO box mAP 43.6 vs 44.5 — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Unseen binary tasks: generated weights are ~1–5 points below originals (e.g. 97.3 vs 94.4). As an initialization, an unseen task gives 94.4% at epoch 0 vs 50.0% from scratch. Without the recurrent model, accuracy is random-chance — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Venue: an iclr.cc 2025 page exists ([iclr.cc/virtual/2025/33071](https://iclr.cc/virtual/2025/33071)), and its ID range matches the workshop pages (Tina's is 33081). An OpenReview forum exists ([65llKR17s4](https://openreview.net/forum?id=65llKR17s4)), but I could not load it. Main-conference acceptance is **unverified**.

### Inferences
- Inference: "generated weights match trained ones" results from p-diff, RPG and Tina are measured against checkpoints that come from one base model or one short fine-tuning run (p-diff: one epoch; RPG: 50 fine-tuned checkpoints of one timm model; Tina: fine-tunes of one generic model). Matching accuracy is therefore expected even from near-copies (see Q3).
- Inference: the architecture trend is flattened vector → AE latent (p-diff, hyper-reps) → fixed-size token sequences with layer/position embeddings (SANE, RPG, NNiT, IGPG). That makes the problem look like long-sequence audio/video generation, with token = chunk of a layer.

### Gaps
- Exact parameter counts of G.pt-generated nets and G.pt compute were not on the pages I read.
- D2NWG's dataset-encoder architecture and corpus size were not verified from the full paper.
- I could not read OpenReview reviews for p-diff or RPG (bot-check wall). Their final venues are unverified.
- HyperDiffusion's transformer details and its handling of MLP permutation (it reportedly fits all MLPs from a shared init) were not confirmed from the paper text in this session.

---

## Q2. 2025–2026 work, including LLM-scale / billion-parameter generation

### Takeaway
As of Dec 2026, no paper I found generates a complete billion-parameter network from a learned distribution. The largest complete-model generators are RPG (~198M vision nets, 2025) and "A Night at the LLM Zoo" (complete GPT-2 up to 355M, Nov 2026, flow matching conditioned on data mixture). D2NWG reaches 872M but only for 4 layers of Llama-3.1-8B. The ICML 2026 position paper itself says "unrestricted frontier-scale checkpoint synthesis remains open." New 2026 directions: autoregressive generation over VQ tokens (IGPG), width-agnostic patch DiTs (NNiT), permutation-equivariant flow matching without alignment, RL-policy diffusion, and a benchmark (ParaGen-Bench).

### Cited Findings
- **A Night at the LLM Zoo: Data Conditioned Flow Matching for Generating Pretrained LLM Weights** — Biggs, Soro, Gupta, Andreis, Hwang. arXiv 2611.07103 (4 Nov 2026), preprint. It generates *complete* pretrained GPT-2 weights (zoo sizes 51M, 124M, 355M) in a Gram-PCA-compressed weight space, using a flow-matching model conditioned on a training-data-mixture embedding (web, books, math, code, French). The corpus is 300 GPT-2 models trained by varying the mixture (100 per size). Reported: zero-shot generalization to held-out mixtures (CRPS skill), and generated models' perplexity and benchmark scores are close to zoo models. The abstract does not address memorization — [arXiv](https://arxiv.org/abs/2611.07103)
- **Towards Autoregressive Neural Network Parameter Generation (IGPG)** — Soro, Andreis, Chong, Hwang. arXiv 2611.25538, listed as TMLR 2026. A VQ-VAE turns pretrained weights into discrete tokens, and a prefix/instruction-conditioned autoregressive generator models them. Evaluated in-distribution and on cross-dataset and cross-architecture transfer. Reported to be "competitive" in-distribution and a better initialization than random after adaptation on held-out data and architectures. The abstract gives no numbers — [arXiv](https://arxiv.org/abs/2611.25538)
- **NNiT: Width-Agnostic Neural Network Generation with Structurally Aligned Weight Spaces** — Kim, Mehta, Hsu, Ryu, Liu, Pajic. arXiv 2603.00180 (Feb 2026, v2 Jun 2026). Weight matrices are cut into patches, and the space is made locally correlated by generating the training weights with Graph HyperNetworks plus a CNN decoder. One diffusion transformer jointly models architecture tokens and weight patches (MLPs). Reported: >85% success on ManiSkill3 for unseen architectures, while baselines "fail to generalize"; also works on MNIST — [arXiv](https://arxiv.org/abs/2603.00180)
- **Permutation-Equivariant Flow Matching for Alignment-Free Neural Weight Generation** — Piven, Eitan, Bar-Shalom, Frasca, Cremers, Dagès, Kimmel, Maron. arXiv 2609.32833 (Sep 2026). The flow-matching velocity field is a permutation-equivariant Graph Meta Network, so it trains on *independently trained* nets without alignment or a common base model. Reported: it reproduces the joint statistics of accuracy, functional similarity and weight similarity of independent collections. A single conditional model covers heterogeneous architectures and generalizes to unseen hidden widths. On tabular domain shift it matches logit ensembles. The authors claim "generation beyond checkpoint memorization" — [arXiv](https://arxiv.org/abs/2609.32833)
- **Policy Network Diffusion (DPPG)** — arXiv 2611.04614 (Nov 2026). A Transformer autoencoder plus task-conditioned diffusion generates RL policy parameters across Classic Control, Atari and MuJoCo with one model. Reported to converge faster on unseen environments — [arXiv](https://arxiv.org/abs/2611.04614) (from a search summary; I did not read the paper)
- **ParaGen-Bench** — C. Li, R. Huang, Y. Zhang, X. Li, J. Wang. arXiv 2612.31592 (18 Dec 2026, ICLR 2027 submission per comments). 44,000 trained checkpoints across 41 architectures and 29 datasets in 7 task areas (image and text classification, segmentation, reasoning, coding, multimodal, RL). Each checkpoint has 50 paraphrased prompts plus trajectory and hyperparameter metadata. Ten methods (diffusion, hypernetwork, LLM-conditioned) are evaluated, and the paper proposes an LPG baseline (structure-aware weight tokenization plus prompt-conditioned latent generation). Findings: the gap grows with target size and structural complexity, parameter errors hurt segmentation and RL most, and generated LoRAs still trail trained ones on reasoning, coding and multimodal tasks — [arXiv](https://arxiv.org/abs/2612.31592)
- **Position: Weight Space Should Be a First-Class Generative AI Modality** — Zhangyang Wang, Peihao Wang, Kai Wang. ICML 2026 (PMLR v306), arXiv 2605.18632. Proposes a five-stage pipeline. States that adapter-scale and conditional generation are advancing fast, while "unrestricted frontier-scale checkpoint synthesis remains open" — [ICML 2026](https://icml.cc/virtual/2026/poster/67057); [PMLR](https://proceedings.mlr.press/v306/wang26mc.html)
- **Survey:** "A Survey of Weight Space Learning: Understanding, Representation, and Generation", arXiv 2603.10090 (Mar 2026). Splits the field into understanding, representation and generation (hypernetworks / generative models). Companion list: github.com/Zehong-Wang/Awesome-Weight-Space-Learning — [arXiv](https://arxiv.org/abs/2603.10090); [GitHub](https://github.com/Zehong-Wang/Awesome-Weight-Space-Learning)
- Pointer only (adapters, covered elsewhere): RPG's DoRA for LLaMA-7B (113.1M) — [RPG](https://arxiv.org/html/2501.11587); D2NWG LLM layers — [ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/f74d79573d71078848973009d0e99bdb-Abstract-Conference.html); NeuronGen (LLM-based parameter generation, arXiv 2505.12470) — [arXiv](https://arxiv.org/pdf/2505.12470) (not read).

### Inferences
- Inference: "LLM-scale" in 2025–2026 means either adapters (LoRA/DoRA, ≤ ~100M), a few layers (D2NWG), or a complete *small* LM (GPT-2 ≤355M) in a compressed (Gram-PCA) space. Nothing I found samples a full ≥1B model end-to-end.
- Inference: the 2026 shift is toward (a) symmetry-correct generators (equivariant velocity fields, GHN-aligned spaces) and (b) discrete/autoregressive tokenizations borrowed from LLMs/audio codecs (VQ-VAE + AR in IGPG). That is directly analogous to the codec-token approach in music generation.

### Gaps
- None of the 2026 papers (LLM Zoo, IGPG, NNiT, Perm-Equivariant FM, DPPG) were read beyond the abstract. Their corpus details, compute and memorization tests are unverified.
- ParaGen-Bench does not name its ten methods in the abstract and does not report memorization.
- I found no peer-reviewed 2026 work reporting billion-parameter full-model synthesis.

---

## Q3. The memorization critique: tests used and which methods survive

### Takeaway
Zeng, Yin, Xu, Liu ("Generative Modeling of Weights: Generalization or Memorization?", arXiv 2506.07998, CVPR 2026) show that hyper-representations, G.pt and HyperDiffusion mostly output near-replicas of training checkpoints. At equal novelty they are matched or beaten by simply adding Gaussian noise to training weights. p-diff gets a better trade-off than noise, but it is matched by plain checkpoint averaging or a per-parameter Gaussian fit, because its 300 training checkpoints come from one epoch of one run. In short, no method studied there shows genuine generalization. Methods that explicitly claim to survive similar tests are later ones: RPG (better accuracy-diversity than noise/interpolation by IoU), permutation-equivariant flow matching (2026), and data-scaled G.pt.

### Cited Findings
- Paper: Boya Zeng, Yida Yin, Zhiqiu Xu, Zhuang Liu. arXiv 2506.07998 (v1 Jun 2025, v2 Oct 2025). Earlier a CVPR 2025 workshop paper, then CVPR 2026 main (pp. 41974–41984). Code: github.com/boyazeng/weight_memorization — [arXiv](https://arxiv.org/abs/2506.07998); [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Zeng_Generative_Modeling_of_Weights_Generalization_or_Memorization_CVPR_2026_paper.html); [project](https://boyazeng.github.io/weight_memorization/)
- **Tests:**
  - Weight space: L2 to the nearest training checkpoint vs training-to-training distances. For G.pt this is taken over all permutations of the training weights; for hyper-reps, against AE reconstructions. Also parameter heatmaps.
  - Behaviour: 2D-PCA decision boundaries; for HyperDiffusion, the reconstructed shapes.
  - Novelty metric: max IoU of *incorrect* test predictions with any training model (lower means more novel); for shapes, Chamfer distance.
  - Prediction overlap is used only as a secondary metric, because it is inflated by accuracy (≥ max(2x−1, 0)).
  - Meehan et al. (2020) Z_U data-copying test.
  - Baselines: Gaussian noise added to training weights, calibrated to the same max-similarity; for p-diff, averaging 16 random training checkpoints and a per-parameter Gaussian fit — [arXiv HTML](https://arxiv.org/html/2506.07998v2)
- **Numbers:**
  - HyperDiffusion: 94.4% of generated MLPs are within L2 10 of a training MLP, while all training pairs are >50 apart.
  - Z_U: hyper-reps −13.6, G.pt −8.5, HyperDiffusion −30.8 (the minimum possible).
  - Prediction overlap with the nearest training model: hyper-reps 98.5% (training-to-nearest-training 75.6%), G.pt 98.2% (97.9%), p-diff 93.5% (91.4%) — [arXiv HTML](https://arxiv.org/html/2506.07998v2)
- **p-diff specifics:**
  - Mean pairwise L2 between training checkpoints is 6.9 vs 46.1 for from-scratch models, and generated checkpoints sit 5.4 from their nearest training checkpoint.
  - Its accuracy and similarity match the averaging and Gaussian-fit baselines.
  - 20 from-scratch models reach 75.4±0.3% vs 76.8±0.2% for p-diff's training checkpoints — [arXiv HTML](https://arxiv.org/html/2506.07998v2)
  - The workshop version attributes the near-identity to checkpoints saved consecutively from the same run — [CVPR-W 2025 PDF](https://generative-vision.github.io/workshop-CVPR-25/papers/66.pdf)
- **Mitigations tried:**
  - Scaling G.pt data from 2.1M to 20.4M checkpoints raised Z_U from −8.5 to +3.5 at the same accuracy (94.0 → 94.1%). Hyper-reps did not benefit.
  - HyperDiffusion memorizes even when trained MLP layers are replaced by random weights (generated-to-nearest-training 0.8 vs training-to-training 16.0).
  - Smaller models, different training length or regularization did not yield generalization and often hurt quality.
  - Conclusion: standard image-diffusion memorization mitigations and augmentations do not fix it — [arXiv HTML](https://arxiv.org/html/2506.07998v2)
- **Original claims contested:** p-diff's abstract claims "the generated models are not memorizing the trained ones" — [arXiv](https://arxiv.org/abs/2402.13144). RPG reports an IoU-based comparison against noise addition and interpolation, claiming a better accuracy-diversity trade-off — [RPG HTML](https://arxiv.org/html/2501.11587)
- **Later claims of non-memorization:** Perm-Equivariant FM (2026) claims "evidence of generation beyond checkpoint memorization" and matches the joint accuracy/functional-similarity/weight-similarity statistics of independent collections — [arXiv](https://arxiv.org/abs/2609.32833). Its abstract cites the Zeng et al. critique as motivation — [search result](https://arxiv.org/pdf/2609.32833)

### Inferences
- Inference: the de facto evaluation protocol as of late 2026 has four parts: (1) nearest-neighbor distance in weight space, modulo permutations; (2) error-IoU / prediction similarity to the nearest training model; (3) the Z_U data-copying score; (4) accuracy-vs-novelty curves against *noise-added copies* and *checkpoint averaging/ensembles*. A method that reports only "accuracy ≈ trained" should be treated as unproven.
- Inference: "surviving" methods are those trained on *independent* runs with symmetry built into the architecture (equivariant FM), or with very large corpora (G.pt at 20M checkpoints). RPG's survival claim rests on the authors' own IoU test on single-base-model fine-tunes, which Zeng et al. did not independently re-test.
- Inference: the four 2026 newcomers (LLM Zoo, IGPG, NNiT, DPPG) do not report Zeng-style tests in their abstracts, so their novelty is unestablished.

### Gaps
- Zeng et al. did not evaluate RPG, D2NWG, Tina, SANE or the 2026 methods. I found no independent memorization audit of them.
- The details of the perm-equivariant FM memorization metrics were not read.
- The second half of the Zeng et al. HTML (appendix beyond 100k characters) was not read.

---

## Q4. What the training corpus looks like; handling of permutation symmetry

### Takeaway
Corpora range from single-trajectory snapshots (p-diff: 300 checkpoints from one epoch) and fine-tunes of one base model (RPG: 50 checkpoints; Tina: 1,000 fine-tunes of one generic model), through model zoos of independent seeds (hyper-reps/SANE, 140–~3k models), to massive multi-run corpora (G.pt: 23M checkpoints from 100k+ runs) and, in 2026, controlled independent pretraining zoos (300 GPT-2s; ParaGen-Bench 44k checkpoints). Symmetry handling ranges from none (p-diff, HyperDiffusion), to augmentation (G.pt, hyper-reps), Git-Re-Basin-style alignment (SANE), a one-hot "permutation state" label (RPG), structurally aligned spaces via a GHN (NNiT), and finally an equivariant generator (Perm-Equivariant FM, 2026).

### Cited Findings
- p-diff: 300 checkpoints saved consecutively during one extra epoch, with no symmetry handling. Training checkpoints are nearly identical (pairwise L2 6.9 vs 46.1 for independent runs) — [Zeng et al.](https://arxiv.org/html/2506.07998v2)
- G.pt: ~23M checkpoints from 100k+ runs — [project page](https://www.wpeebles.com/Gpt). It uses permutation augmentation (one of only two of the four studied methods to use symmetry) — [Zeng et al. via search summary](https://arxiv.org/pdf/2506.07998)
- Hyper-reps: augmentation alone is insufficient. Reconstructions of permuted models differ in accuracy by 6.01% (sign-flipped 5.82%), and error similarity between reconstructions of an original and its permuted version is only 0.62 (sign-flip 0.19) — [Zeng et al.](https://arxiv.org/html/2506.07998v2)
- HyperDiffusion: adding even 1 permutation per training MLP made generation fail, and 3 permutations made training not converge — [Zeng et al.](https://arxiv.org/html/2506.07998v2)
- SANE: aligns all models to a reference with Git-Re-Basin-style permutation matching and also augments with permutations. Alignment roughly halved reconstruction loss — [arXiv HTML](https://arxiv.org/html/2406.09997)
- RPG: 50 fine-tuned checkpoints per architecture, each tagged with a one-hot permutation state. The ablation uses 1/3/10 independent runs — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Tina: 1,000 p-Models fine-tuned from one generic model on random 10-class subsets — [arXiv HTML](https://arxiv.org/html/2405.14132v2)
- NNiT: argues that permutation symmetry makes similar nets look different, and uses GHN + CNN decoder to make the weight space locally aligned — [arXiv](https://arxiv.org/abs/2603.00180)
- Perm-Equivariant FM: contrasts itself with methods using "networks derived from a common base model or costly approximate neuron alignment". Its equivariant GMN velocity field trains on independent nets directly — [arXiv](https://arxiv.org/abs/2609.32833)
- LLM Zoo: 300 GPT-2 models trained with systematically varied data mixtures. The variation is "structured by training mixture composition" — [arXiv](https://arxiv.org/abs/2611.07103)
- ParaGen-Bench: 44k checkpoints, 41 architectures, 29 datasets, with trajectory and hyperparameter metadata — [arXiv](https://arxiv.org/abs/2612.31592)

### Inferences
- Inference: there is a strong inverse relation between corpus diversity and reported "accuracy parity". Single-trajectory or single-base corpora make it easy to hit trained-model accuracy (the samples live in one basin), but the outputs are then near-interpolations. Independent-seed corpora expose the symmetry problem, which needs alignment or equivariance.
- Inference (for the neural2audio analogy): an audio model is trained on many independent recordings. The weight-space analogue requires many independent runs plus symmetry canonicalization. Snapshots along one SGD trajectory are closer to "many crops of one song".

### Gaps
- RPG's ImageNet checkpoints: the page did not clearly say whether they come from one trajectory or several seeds.
- D2NWG and IGPG corpus sizes were not verified.

---

## Q5. Open problems stated by the authors

### Takeaway
Authors consistently list: scaling to large/novel architectures and across tasks (RPG, Tina, SANE), the input-dimension bottleneck (Tina), symmetry-aware architectures instead of augmentation (Zeng et al.), more diverse/independent data and memorization-aware evaluation (Zeng et al.), and frontier-scale synthesis (ICML 2026 position).

### Cited Findings
- RPG: cannot generate parameters for novel architectures and models relations only within one task. Future work should span architectures and tasks; "true 'AI generating AI'" remains distant — [arXiv HTML](https://arxiv.org/html/2501.11587)
- Tina: the input dimension is the bottleneck and large models need far more data and compute. A VAE for compressing parameters did not generalize. One Tina cannot produce models of different sizes or modalities. Image classification only — [arXiv HTML](https://arxiv.org/html/2405.14132v2)
- SANE: homogeneous single-architecture zoos. Large-model sampling depends on prompt models because a Gaussian prior is too costly. CV only — [arXiv HTML](https://arxiv.org/html/2406.09997)
- G.pt: one model per dataset/metric/architecture — [project page](https://www.wpeebles.com/Gpt)
- Zeng et al.:
  - Memorization stems from limited data, overparameterized generators, and underused weight-specific structural priors.
  - Recommendations: symmetry-invariant architectures (e.g. GNNs over network graphs), direct memorization evaluation, and diverse independent checkpoints.
  - Open: how to get real generalization without losing accuracy — [arXiv HTML](https://arxiv.org/html/2506.07998v2)
- Position (ICML 2026): "unrestricted frontier-scale checkpoint synthesis remains open" — [ICML 2026](https://icml.cc/virtual/2026/poster/67057)
- ParaGen-Bench: performance gaps grow with target size and complexity. Segmentation and RL are fragile to parameter errors. Generated LoRAs lag on reasoning, coding and multimodal tasks — [arXiv](https://arxiv.org/abs/2612.31592)
- IGPG: existing generators struggle with diverse model distributions, heterogeneous architectures and OOD generalization — [arXiv](https://arxiv.org/abs/2611.25538)

### Inferences
- Inference: the field's main unsolved pair is (generalization beyond the training checkpoints) × (scale beyond ~200M parameters for full nets). 2026 papers attack each separately: equivariance and independent zoos for the first, compression (Gram-PCA, VQ tokens, patches) for the second. None demonstrably solves both at once.

### Gaps
- Limitations sections of the 2026 papers (LLM Zoo, IGPG, NNiT, perm-equivariant FM) were not read.

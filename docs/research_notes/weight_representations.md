# Weight representations for weight-space learning (state of the art, late 2026) — what matters for a generative model of weights

Scope note: generative weight models themselves (p-diff, G.pt, LoRA generators) are covered by other researchers; they appear here only for how they *represent* weights.

Verification legend:
- **[V]** = abstract/HTML fetched or the search snippet was checked in this session (Dec 27 2026).
- **[BG]** = cited from background knowledge with the arXiv id I believe is correct; **not re-fetched this session**. The report writer should treat these numbers and ids as needing a check before final publication.

Survey anchor: "A Survey of Weight Space Learning: Understanding, Representation, and Generation", Han, Wang, Zhao, Zhang, Li, Borth, Yu, Maron, Ye, Yin, Neri, arXiv 2603.10090 (Mar 10 2026). It proposes a three-part taxonomy: Weight Space Understanding (geometry and symmetries), Weight Space Representation (embeddings over weights), and Weight Space Generation (hypernetworks and generative models) [V] — [arXiv 2603.10090](https://arxiv.org/abs/2603.10090). The community venue is the ICLR 2025 workshop "Weight Space Learning / Neural Network Weights as a New Data Modality" (Apr 27 2025). Its topics include weight-space symmetries, scaling laws and model zoo datasets [V] — [workshop site](https://weight-space-learning.github.io/).

---

## 1. Symmetry-aware (equivariant) weight-space architectures: what exists, whether they handle transformers/attention, and how far they scale

### Takeaway
The field has moved through several stages. It started with permutation-equivariant layers for MLPs and CNNs: DWSNets, NFN/NFT and UNF. It then moved to graph metanetworks (GMN, Kofinas et al.'s neural graphs), which handle heterogeneous architectures. Next came scale- and sign-aware variants (ScaleGMN), and since 2025 there are explicit transformer-equivariant designs (Transformer-NFN, quasi-equivariant metanetworks) plus expressivity theory. Most of these are still evaluated on zoos of small networks (thousands to about a million parameters). The 2026 equivariant generative model (permutation-equivariant flow matching) is also demonstrated on small networks, not LLM-scale weights.

### Cited Findings
**Foundational permutation-equivariant layers**
- [BG] DWSNets (Navon et al., ICML 2023). These are linear layers equivariant to the neuron-permutation symmetry of MLPs. They are designed for MLP weight spaces and evaluated on small MLPs and INRs — [arXiv 2301.12780](https://arxiv.org/abs/2301.12780).
- [BG] Permutation-Equivariant Neural Functionals, "NFN" (Zhou et al., NeurIPS 2023). They are equivariant to the neuron-permutation symmetry of MLPs and CNNs, with an NP variant (all neurons permutable) and an HNP variant (hidden neurons only) — [arXiv 2302.14040](https://arxiv.org/abs/2302.14040).
- [BG] Neural Functional Transformers, "NFT" (Zhou et al., NeurIPS 2023). They add attention layers that are permutation-equivariant over weights. They introduce "Inr2Array" for INR weight-space embedding. The networks being processed are still MLPs/CNNs, not transformers — [arXiv 2305.13546](https://arxiv.org/abs/2305.13546).
- [BG] Universal Neural Functionals, "UNF" (Zhou et al., 2024). They automatically construct permutation-equivariant layers for arbitrary weight spaces, including RNN/LSTM-style weight sharing — [arXiv 2402.05232](https://arxiv.org/abs/2402.05232). The id was not confirmed in this session's search.

**Graph metanetworks (handle heterogeneous architectures)**
- [BG] Graph Metanetworks, "GMN" (Lim, Maron, Law, Lorraine, Lucas, ICLR 2024). They convert networks into "parameter graphs" (edges = parameters) and process them with GNNs. The paper claims coverage of convolution, normalization, residual connections and multi-head attention — [arXiv 2312.04501](https://arxiv.org/abs/2312.04501).
- [BG] "Graph Neural Networks for Learning Equivariant Representations of Neural Networks" (Kofinas et al., ICLR 2024 oral). They represent networks as "neural graphs": neurons = nodes with bias features, and weights = edge features. A GNN or transformer runs over this graph and handles diverse architectures, including CNNs with varying kernel sizes — [arXiv 2403.12143](https://arxiv.org/abs/2403.12143).

**Scale/sign symmetries**
- [V] ScaleGMN, "Scale Equivariant Graph Metanetworks" (Kalogeropoulos, Bouritsas, Panagakis, NeurIPS 2024 oral). It extends GMNs to be equivariant to the scaling symmetries induced by activations: positive scaling for ReLU, sign flips for tanh/sine. The authors report state-of-the-art results on several datasets and activations. Code: github.com/jkalogero/scalegmn — [arXiv 2406.10685](https://arxiv.org/abs/2406.10685); [NeurIPS oral](https://neurips.cc/virtual/2024/oral/97993).
- [V] Follow-up: "Symmetry-Aware Fully-Amortized Optimization with Scale Equivariant Graph Metanetworks" (Oct 2025) uses ScaleGMNs — [arXiv 2510.08300](https://arxiv.org/html/2510.08300).

**Transformers/attention specifically**
- [V] Transformer-NFN, "Equivariant Neural Functional Networks for Transformers" (Tran et al., ICLR 2025). It is an NFN that is equivariant under the maximal symmetry group of multi-head attention. It releases the "Small Transformer Zoo" of more than 125,000 transformer checkpoints — [arXiv 2410.04209](https://arxiv.org/pdf/2410.04209). [BG] As I recall, the group includes head permutations and the GL(d) invariances of the W_Q·W_Kᵀ and W_V·W_O products; this detail was not re-fetched.
- [V] "Quasi-Equivariant Metanetworks" (arXiv 2604.23720, 2026) builds on the Transformer-NFN backbone. It is evaluated on predicting CNN generalization, classifying image INRs, and predicting transformer generalization from parameters — [arXiv 2604.23720](https://arxiv.org/html/2604.23720).
- [V] "On the Expressive Power of Permutation-Equivariant Weight-Space Networks" (arXiv 2602.01083, 2026) proves universality, invariant and equivariant, for graph metanetworks on transformer weight spaces under a general-position assumption — [arXiv 2602.01083](https://arxiv.org/pdf/2602.01083).
- [V] "Hierarchical Graph Metanetworks" (arXiv 2611.34726, Nov 2026) adds symmetry-respecting pooling and un-pooling layers. Predictions are invariant and edits are equivariant to neuron permutations — [arXiv 2611.34726](https://arxiv.org/html/2611.34726). Search snippet only.
- [V] "On the Internal Representations of Graph Metanetworks" (arXiv 2503.09120) — [link](https://arxiv.org/pdf/2503.09120). Title only, not read.

**Equivariant generation (relevant to representation choice)**
- [V] "Permutation-Equivariant Flow Matching for Alignment-Free Neural Weight Generation" (Piven, Eitan, Bar-Shalom, Frasca, Cremers, Dagès, Kimmel, Maron; arXiv 2609.32833, Sep 26 2026). The velocity field is parameterized by a permutation-equivariant Graph Meta Network, so the model trains directly on independently trained, unaligned networks. Qualitative claims from the abstract:
  - it "closely reproduces" the joint statistics of accuracy, functional similarity and weight similarity;
  - one conditional model generalizes across heterogeneous architectures and to unseen hidden widths.
  The abstract gives no numbers — [arXiv 2609.32833](https://arxiv.org/abs/2609.32833).

### Inferences
- Transformer weights are now handled in two ways. Some architectures do it explicitly (Transformer-NFN and its successors; GMN-style parameter graphs). For GMNs, theory now exists (2602.01083). However, none of the papers I saw processes LLM-scale transformer weights (billions of parameters) with an equivariant network. The Small Transformer Zoo name and the 125k count suggest small models. Exact sizes were not verified.
- Scale limit (inference from design): graph metanetworks have one edge per parameter. Memory and compute therefore grow linearly with parameter count, with message passing on top. That makes direct application to more than about 10⁸ parameters impractical without hierarchical pooling, which is exactly what Hierarchical GMN (2611.34726) targets. A generative model of LLM-sized weights would need a chunked or latent representation (sections 3–4) on top of, or instead of, a full equivariant graph.
- Symmetry groups that matter for a weight generator are:
  - hidden-neuron permutations (all architectures);
  - per-neuron positive scaling (ReLU), which ScaleGMN covers;
  - sign flips (odd activations);
  - for attention, head permutation plus GL(d_head) on the QK and VO factorizations;
  - for normalized transformers (RMSNorm/LayerNorm), residual-stream rotations are a further known symmetry (exploited by rotation-based quantizers). This last point is inference and was not cited in this session.

### Gaps
- I could not verify exact parameter counts of the Small Transformer Zoo or the largest networks processed by Transformer-NFN or Quasi-Equivariant Metanetworks.
- No source found in this session benchmarks an equivariant metanetwork on billion-parameter LLM weights.
- The UNF arXiv id, the GMN attention-support claim and the Kofinas et al. transformer support were not re-verified.

---

## 2. Canonicalization and alignment (Git Re-Basin, weight matching, etc.) to remove permutation symmetry before generation, and its effect on generative modeling

### Takeaway
There are three practical strategies:
- **Align to a reference** with Git Re-Basin-style weight matching. SANE and DeepWeightFlow do this.
- **Sidestep symmetry by construction:** fine-tune all checkpoints from one base model (p-diff, LoRA generators), or give each checkpoint a "permutation state" token (RPG).
- **Use an equivariant generator** that needs no alignment (2609.32833).

Where it is measured, alignment substantially lowers autoencoder reconstruction loss (SANE: test loss roughly halved). DeepWeightFlow reports the benefit is concentrated in high-dimensional networks and limited at moderate dimension.

### Cited Findings
- [V] Git Re-Basin (Ainsworth, Hayase, Srinivasa) proposes activation matching, weight matching and straight-through estimation to permute one model's hidden units onto another's. It is the standard alignment tool — [arXiv 2209.04836](https://arxiv.org/pdf/2209.04836v2).
- [V] Re-basin via implicit Sinkhorn differentiation is a differentiable variant — [arXiv 2212.12042](https://arxiv.org/pdf/2212.12042).
- [V] 2026 alignment variants also appear: "Spectral Re-Basin for Aligning Neural Weights" (arXiv 2612.10330) and "Progressive Permutation Alignment with Temperature-Controlled Spectral Sharpening" (arXiv 2610.29396) — [2612.10330](https://arxiv.org/pdf/2612.10330); [2610.29396](https://arxiv.org/pdf/2610.29396). Titles only, not read.
- [V] SANE does two things before tokenization:
  - standardizes weights per layer;
  - permutes each model to a fixed reference with a Git Re-Basin-style method, using each model's last epoch to decide its permutation.

  In SANE's ablation, alignment combined with permutation-augmentation "views" reduced test reconstruction loss from about 0.167 to about 0.082 — [arXiv 2406.09997 (HTML)](https://arxiv.org/html/2406.09997).
- [V] DeepWeightFlow (Gupta, Biggs, Laber, Shafi, Walters, Paul; ICLR 2026; arXiv 2601.05052) is flow matching directly in weight space. It uses Git Re-Basin and TransFusion (a transformer-oriented re-basin) to canonicalize before training. The authors claim:
  - full-weight generation without fine-tuning, scaling to ResNet/ViT-class models;
  - hundreds of networks generated in minutes.

  A search snippet of the paper states canonicalization helps for large networks but gives limited benefit at moderate weight dimension. Exact numbers were not extracted — [arXiv 2601.05052](https://arxiv.org/abs/2601.05052); [HTML v2](https://arxiv.org/html/2601.05052v2).
- [V] RPG uses a one-hot "permutation state" per checkpoint, fed to a recurrent model, to handle symmetry when pooling checkpoints from different runs. It does not align them — [arXiv 2501.11587](https://arxiv.org/html/2501.11587v2).
- [V] The equivariant flow-matching paper frames existing approaches as either "building networks from a common base model" or "costly approximate neuron alignment", and proposes alignment-free generation instead — [arXiv 2609.32833](https://arxiv.org/abs/2609.32833).
- [BG] "Equivariant Deep Weight Space Alignment" (Navon et al., ICML 2024) learns to predict alignments with an equivariant network ("Deep-Align") instead of solving the matching per pair — [arXiv 2310.13397](https://arxiv.org/abs/2310.13397).
- [BG] Weight-space data augmentation, including permutation and scaling augmentations, as an alternative to canonicalization: Shamsian et al. "Data Augmentations in Deep Weight Spaces" — [arXiv 2311.08851](https://arxiv.org/abs/2311.08851); "Improved Generalization of Weight Space Networks via Augmentations" — [arXiv 2402.04081](https://arxiv.org/abs/2402.04081).

### Inferences
- For fine-tunes of one base model, such as LLM fine-tunes or LoRAs on a fixed base, permutation symmetry is effectively already broken by the shared initialization, so alignment is unnecessary. This is why p-diff/LoRA-style generators work without it. The equivariant flow paper's framing supports this.
- For independently trained models, alignment is (a) approximate, (b) costly (pairwise matching that scales with width³ per layer for Hungarian matching — inference), and (c) a source of bias: the reference model defines the "canonical" mode. The 2026 trend is toward equivariant generators that avoid alignment.
- For a codec- or tokenizer-style representation of weights, canonicalization also matters for compressibility. A canonical ordering, such as sorting neurons by norm or by a spectral criterion, could create artificial local smoothness along the permuted axis. I found no paper that measures this effect on codec rate. This is a hypothesis, flagged as inference.

### Gaps
- I found no quantitative head-to-head in this session of aligned vs unaligned training for the same generator, beyond SANE's reconstruction ablation and DeepWeightFlow's qualitative statement.
- I could not verify the TransFusion citation details.

---

## 3. Weights as tokens or 1D/2D signals (SANE, p-diff/RPG chunking, VQ tokens, autoregressive LMs over weights, weights-as-image/video/audio) and the local correlation structure of weights

### Takeaway
The dominant representation is **layer-wise normalization followed by flattening into fixed-size chunks or tokens**:
- SANE uses per-output-channel rows padded or split to d_t ≈ 288.
- RPG uses per-layer normalized fixed-size chunks.
- NWC uses 16-element column chunks.

Discrete tokenization by VQ-VAE codebooks with an autoregressive prior now exists (IGPG 2025; Gumbel-VQ AR generation, arXiv 2611.25538). Treating weight matrices as images or video for standard codecs exists too: LLMCodec on VVC/H.266, 2026. I found **no work treating weights as audio**. On local correlation, the evidence is indirect but consistent:
- the useful structure is per-row and per-column scale and outliers (heavy tails, outlier channels) and spectral (heavy-tailed singular-value spectra);
- fine-grained neighbour correlation along a row-major scan is not a reported exploitable property.

### Cited Findings
**SANE (sequential autoencoder of neural embeddings)** [V] — [arXiv 2406.09997](https://arxiv.org/html/2406.09997)
- Each weight tensor is reshaped to 2D with **one row per outgoing channel**, with other dimensions flattened into columns. Rows longer than token size d_t are split; shorter rows are zero-padded. A layer gives n_l = c_out·ceil(c_r/d_t) tokens. Layers are concatenated into T ∈ R^{N×d_t}, and a mask excludes padding from the loss.
- d_t = 289 (small CNNs) and 288 (ResNet-18). Sequence length is about 50 tokens for small CNNs and **about 50k tokens for ResNet-18**, which has about 12M parameters.
- Each token gets a 3D positional encoding [global index n, layer l, position-in-layer k].
- Training uses random windows of consecutive tokens: 32 for CNNs, 256/512 for ResNet-18, with ablations from 32 to 2048. Smaller windows barely changed loss. Encoding with windows different from the training size raised reconstruction error, roughly doubling it at the full 50k length. "Haloing" adds context tokens at window edges.
- Generation results (ResNet-18 sampled at epoch 0, no training):
  - CIFAR-10: 68.1% (subsampling) and 68.6% (bootstrapping), vs about 10% from scratch;
  - CIFAR-100: about 20% vs about 1%;
  - Tiny-ImageNet: about 11–12% vs about 0.5%;
  - CIFAR-10 after 1 epoch: 83.6% vs 43.7% from scratch.

  Transfer from ResNet-18 to ResNet-34 on CIFAR-100 reaches 16.8% vs 12.4% after 1 epoch. Gains shrink as the target architecture moves away from the pretraining one.
- Predecessor: Hyper-Representations [BG] (Schürholt et al., NeurIPS 2021) is an autoencoder over whole flattened small-CNN weight vectors — [arXiv 2110.15288](https://arxiv.org/abs/2110.15288).

**Chunk tokenization in parameter diffusion**
- [V] RPG ("Recurrent Diffusion for Large-Scale Parameter Generation", later retitled "Scaling Up Parameter Generation: A Recurrent Diffusion Approach"; Wang, Tang, Zhao, You; NeurIPS 2025):
  - weights are split **by layer**, **normalized per layer**, and cut into **fixed-size chunks (tokens)**, with padding excluded from the loss;
  - a recurrent model over tokens, with position embeddings and the permutation state, outputs prototypes that condition a diffusion model;
  - reported results: networks with up to hundreds of millions of weights generated on one GPU, including ConvNeXt-L and LLaMA-7B LoRA parameters.

  Sources: [arXiv 2501.11587](https://arxiv.org/html/2501.11587v2); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/119814).
- [BG] p-diff (Wang et al. 2024) uses a 1D-conv autoencoder over flattened parameters of a subset of layers (e.g. the last BN layers), then latent diffusion — [arXiv 2402.13144](https://arxiv.org/abs/2402.13144). [BG] G.pt (Peebles et al. 2022) uses per-layer tokens with a transformer diffusion model over checkpoints — [arXiv 2209.12892](https://arxiv.org/abs/2209.12892).

**Discrete (VQ) tokens and autoregressive models over weight tokens**
- [V] IGPG, "Instruction-Guided Autoregressive Neural Network Parameter Generation" (arXiv 2504.02012):
  - a **VQ-VAE** maps fixed-size parameter chunks to short sequences of codebook indices;
  - an **autoregressive** model generates them, conditioned on task instruction, dataset and architecture;
  - generation switches to chunk-wise AR when the token count exceeds the maximum context;
  - the authors claim the AR prior keeps layers coherent with one another.

  Source: [arXiv 2504.02012](https://arxiv.org/html/2504.02012).
- [V] "Towards Autoregressive Neural Network Parameter Generation" (arXiv 2611.25538, KAIST, late 2026) uses a **Gumbel-Softmax VQ** autoencoder, with serialized parameter vectors padded or split into fixed-size chunks and an AR prior. The authors report competitive in-distribution results and useful initializations for held-out datasets and architectures. Its relation to IGPG is unclear — it may be the same line of work — [arXiv 2611.25538](https://arxiv.org/pdf/2611.25538); [KAIST record](https://pure.kaist.ac.kr/en/publications/towards-autoregressive-neural-network-parameter-generation/).

**Weights as image/video signals**
- [V] LLMCodec (Wang, Zhao, Song, Cheng; arXiv 2606.05861, v3 Nov 2026):
  - pipeline: affine quantization of LLM weights to 8-bit integers, then a standard **VVC/H.266 video codec**;
  - compared codecs: JPEG, WebP, HEVC/H.265 and VVC/H.266; the **intra profile works best** (snippet);
  - pre-processing borrows FlatQuant-style outlier elimination;
  - reported: on LLaMA-3-8B at 2-bit, more than 1.5× lower perplexity and +21% downstream accuracy vs "an existing method". The baseline is not named in the abstract.

  Source: [arXiv 2606.05861](https://arxiv.org/abs/2606.05861).
- I found no paper treating weights as an audio or 1D waveform for an audio codec (EnCodec, DAC, SoundStream-style). One search found nothing.

**Local correlation and spectral structure**
- [V] NWC (2510.11234): in Llama-3-8B a q_proj matrix has kurtosis 20.48, max 43.57σ and 1.94% of values beyond 3σ, i.e. heavy-tailed with outliers. The learned transform brings this to kurtosis 0.00 and max 2.70σ. Random rotation/RHT leaves kurtosis around 5.4. Statistics differ across layers and channels. NWC normalizes **per column** to unit std and chunks **columns** into 16-element vectors. Chunk size 4/16/64 changed WikiText-2 perplexity only marginally at 4.0 bits (6.34/6.35/6.37) — [arXiv 2510.11234](https://arxiv.org/html/2510.11234).
- [V] Heavy-Tailed Self-Regularization (Martin & Mahoney). For each layer's weight matrix W, the empirical spectral density (ESD) of the correlation matrix WᵀW is heavy-tailed and fits a power law ρ(λ) ~ λ^-α. Well-trained state-of-the-art DNNs show HT-SR, while older or smaller nets show a signal-plus-noise "size scale" (MP bulk with spikes). Layer α values, combined across layers (weighted α̂), correlate with generalization; smaller α means a heavier tail. Sources: [arXiv 1810.01075](https://web3.arxiv.org/pdf/1810.01075.pdf); [JMLR 2021 vol. 22 paper 20-410](https://jmlr2020.csail.mit.edu/papers/volume22/20-410/20-410.pdf); [arXiv 1901.08276](https://arxiv.org/abs/1901.08276); [SDM 2020 paper](https://www.stat.berkeley.edu/~mmahoney/pubs/sdm20-ht-accuracies.pdf). [BG] The Nature Communications 2021 paper "Predicting trends in the quality of state-of-the-art neural networks without access to training or testing data" — [arXiv 2002.06716](https://arxiv.org/abs/2002.06716).
- [V] Lossless compression work: ECF8 (arXiv 2510.02676) Huffman-codes FP8 **exponents**, exploiting "exponent concentration". This implies the redundancy in raw weights is in the marginal distribution (exponent bits), not in spatial neighbours — [arXiv 2510.02676](https://arxiv.org/html/2510.02676v1).

### Inferences
- In row-major order, the input-dimension axis of a row indexes the previous layer's hidden units. These units are permutation-symmetric up to training history, so in general **no smooth neighbour correlation along a row is expected**, unlike audio or images.
- What *is* structured:
  - per-row and per-column scales and outlier channels (the reason NWC normalizes per column and LLMCodec removes outliers);
  - low-rank / heavy-tailed spectral structure across the whole matrix (HT-SR);
  - layer-type statistics (q/k vs v/o vs MLP).
- Supporting evidence:
  - NWC's insensitivity to chunk size;
  - LLMCodec's finding that intra-frame coding beats inter-frame prediction (snippet);
  - lossless coders finding redundancy mainly in exponents.

  All of this suggests that codecs relying on temporal or spatial prediction (audio or video codecs) have little local structure to exploit. Gains come from transform + entropy coding of the marginal and from per-channel normalization. This is inference; I found no direct measurement of lag-1 autocorrelation of LLM weights in row-major order.
- Token granularity in practice ranges from 16-element chunks (NWC) through about 288-element row slices (SANE) to layer-sized chunks (RPG/p-diff). Per-output-row tokens (SANE) are the natural granularity that respects the output-neuron permutation: permuting neurons permutes tokens. They do not respect the input-side permutation.

### Gaps
- No measured statistics were found on adjacent-element correlation of trained weights in row-major order. A researcher could measure this cheaply: lag-k autocorrelation along rows vs columns, before and after re-basin or sorting.
- No audio-codec-on-weights work was found.
- LLMCodec's frame layout, bits per weight and named baselines were not extracted.
- The details of IGPG's chunk size and codebook size were not extracted.

---

## 4. Learned weight compression and codecs (NeRN, neural weight compression with entropy coding, latent representations of LLM weights) vs quantization at equal bits

### Takeaway
The 2025–2026 state of the art for learned codecs on LLM weights is **Neural Weight Compression (NWC, arXiv 2510.11234)**. It is a nonlinear transform codec (residual-MLP analysis and synthesis) with a factorized entropy model and arithmetic coding, trained once on Llama-3-8B weights and applied across Llama-2, Qwen3 (incl. MoE), Mixtral, GPT-OSS and vision encoders. At about 4 bits it is near-lossless and beats QTIP and PocketLLM at matched bits. Its advantage over fixed-rate quantizers grows **above** 4 bits, where entropy coding of heavy-tailed sources helps. Video-codec reuse (LLMCodec) and entropy-coded quantization (CERWU, EntroPack, MINE) form a parallel track. Decoding cost (ms per matrix) is the main practical drawback relative to GPTQ.

### Cited Findings
- [V] **NWC** (Ryu, Kim, Lee [POSTECH]; Shin, Choi, Oh [Samsung]; arXiv 2510.11234 v3) — [arXiv 2510.11234](https://arxiv.org/html/2510.11234):
  - Representation: columns normalized to unit std (FP16 scale ≈ 0.004 bits per parameter overhead), then 16-element chunks.
  - Codec: analysis and synthesis transforms are residual MLPs (4 blocks, width 512). A fully factorized entropy model drives arithmetic coding. Training uses a rate-distortion Lagrangian.
  - Importance-aware loss: Hessian-diagonal importance from calibration activations, discretized into K=4 levels and passed per column at inference, so one codec covers several rate-distortion tradeoffs.
  - Inference compensation: GPTQ/LDL-style intra-layer error feedback plus inter-layer recovery fine-tuning.
  - Training: about 11.45 h on one A6000 Ada (60 epochs), on Llama-3-8B weights only.
  - Reported numbers:
    - **Llama-2-7B vs PocketLLM**, WikiText-2/C4 perplexity at ctx 4096: NWC 3.96 bits → 5.17/6.70; PocketLLM 3.98 bits → 5.27/6.86; FP16 5.12/6.63.
    - **Qwen3-8B**, 4-bit reasoning average: QTIP 67.7, NWC (3.94 bits) 69.0, base 70.0.
    - **Qwen3-4B**: QTIP 63.5, NWC 63.7, base 64.5.
    - **Llama-3-8B vs SVD-LLM V2**: NWC at 25% ratio → WikiText-2 6.32; SVD-LLM V2 → 8.01; base 6.14.
  - Ablations:
    - identity transform + entropy coding only, at about 2.1 bits: WikiText-2 27.8, vs 14.5 with the learned transform at 2.13 bits;
    - Hessian importance vs random: 10.27 vs 19.26 at 2.3 bits.
  - Latency (4096² tensor), encode / decode:
    - NWC: 1.64 s / 1.17 ms;
    - GPTQ: 0.69 s / 0.08 ms;
    - QTIP: 19.84 s / 0.52 ms;
    - QuIP#: 21.71 s / 1.33 ms.
  - Caveats: exact GPTQ/AWQ numbers at matched bits appear only in figures and were not extracted. QuIP# and QTIP were run without end-to-end fine-tuning. The paper says NWC "consistently outperforms most baselines", with a larger margin above 4 bits.
  - Section 5.1: entropy-constrained scalar quantization stays near the Shannon limit on heavy-tailed sources at 4+ bits, where fixed-rate methods fall behind. Section 5.2: the learned transform slightly *raises* MSE but lowers perplexity.
- [V] **LLMCodec** (arXiv 2606.05861): affine 8-bit quantization followed by VVC/H.266. On LLaMA-3-8B at 2-bit it reports more than 1.5× lower perplexity and +21% downstream accuracy vs an unnamed existing method — [arXiv 2606.05861](https://arxiv.org/abs/2606.05861).
- [V] **CERWU** (arXiv 2505.18758, May 2025): rate-constrained, layer-wise post-training quantization with entropy-regularized weight updates and entropy coding. It is related to learned codecs but is not a neural codec — [arXiv 2505.18758](https://arxiv.org/pdf/2505.18758).
- [V] The following 2026 entropy-coding papers were seen as titles or snippets only:
  - EntroPack (arXiv 2609.34185), "entropy-coded weight compression at arbitrary bitrates";
  - MINE (arXiv 2611.09424), entropy-coded memory-efficient LLM inference;
  - "Approaching Shannon Bound with Lossless LLM Weight Compression" (arXiv 2606.15789).

  Sources: [2609.34185](https://arxiv.org/pdf/2609.34185); [2611.09424](https://arxiv.org/pdf/2611.09424); [2606.15789](https://arxiv.org/pdf/2606.15789).
- [V] Lossless: ECF8 (arXiv 2510.02676) Huffman-codes exponents of FP8 weights — [arXiv 2510.02676](https://arxiv.org/html/2510.02676v1).
- [BG] **NeRN** (Ashkenazi et al., ICLR 2023) is a coordinate-based implicit neural representation: an MLP maps (layer, filter, channel) coordinates to kernel weights, used to reconstruct and compress CNNs. It is evaluated on CNNs (ResNets), not LLMs — [arXiv 2212.13554](https://arxiv.org/abs/2212.13554). This session's search returned nothing on NeRN, so the details are from background knowledge.
- [BG] ReALLM (Leconte et al. 2024) represents LLM weight matrices through a small neural decoder plus latent codes (VQ) combined with low-rank residuals. It is an early "latent representation of LLM weights" compression approach — [arXiv 2405.13155](https://arxiv.org/abs/2405.13155).
- [BG] SeedLM (Apple, 2024) encodes weight blocks as seeds of a pseudo-random generator plus a few coefficients, a non-learned generative "codec" — [arXiv 2410.10714](https://arxiv.org/abs/2410.10714).
- [BG] ZipNN (2024) is lossless compression of model weights exploiting exponent skew. DFloat11 (2025) achieves about 70% of original size losslessly for BF16 via Huffman-coded exponents — [ZipNN arXiv 2411.05239](https://arxiv.org/abs/2411.05239); [DFloat11 arXiv 2504.11651](https://arxiv.org/abs/2504.11651).

### Inferences
- For a generative model of weights, NWC's design is the most transferable "weight tokenizer":
  - per-column normalization plus small fixed chunks;
  - a learned nonlinear latent;
  - an explicit entropy model.

  It demonstrates that one codec trained on one model's weights generalizes across architectures (Llama → Qwen3, Mixtral, GPT-OSS, CLIP/DINOv2). This suggests weight chunks from different LLMs share a common marginal distribution once normalized. Its latent is continuous and quantized for entropy coding, which makes it suitable as a VQ-like token space for an AR or diffusion prior. That use is untested in the papers found.
- At equal bits (about 4 bpw), learned codecs are now at or slightly above the strongest fixed-rate vector quantizers (QTIP). The gap is small below 4 bits. Decode cost is about 15× GPTQ per matrix, from the reported 1.17 vs 0.08 ms.
- The local-correlation findings in section 3 explain why the NWC entropy model is *fully factorized* and why chunk size barely matters: there is little inter-chunk context to exploit.

### Gaps
- Exact GPTQ/AWQ numbers at matched bpw from NWC (figures only) were not extracted.
- The LLMCodec baseline identity and bpw are unknown.
- No equal-bit comparison between NeRN-style INR compression and quantization on transformers was found.
- The EntroPack and MINE methods are unread.

---

## 5. Model zoo datasets (Schürholt Model Zoos, HF-derived model trees and atlases, others): sizes and licensing

### Takeaway
Curated zoos remain small-network populations:
- Schürholt et al.'s Model Zoos: 27 zoos, 50,360 models, CC-BY 4.0;
- Small Transformer Zoo: more than 125k transformers;
- a ViT model zoo (2025);
- SANE's ResNet-18 zoos.

The frontier has shifted to **Hugging Face as an uncurated zoo**:
- Model Atlas: about 400k connected models out of 1.3M+, with base_model edges;
- MoTHer: heritage recovery;
- Falk et al. 2025: weight-space backbones trained on HF models outperform those trained on lab zoos.

Licensing for HF-derived sets is inherited per model and heterogeneous; graph metadata datasets are public.

### Cited Findings
- [V] **Model Zoos** (Schürholt, Taskiran, Knyazev, Giró-i-Nieto, Borth; NeurIPS 2022 Datasets & Benchmarks; arXiv 2209.14764): 27 zoos, **50,360 models**, trained with varying hyperparameters. The paper says eight image datasets; the GitHub README says six, a discrepancy left unresolved. License **CC-BY 4.0** per the GitHub repo. Hosted on Zenodo; site modelzoos.cc — [NeurIPS poster](https://nips.cc/virtual/2022/poster/55727); [GitHub](https://github.com/ModelZoos/ModelZooDataset); [Zenodo](https://zenodo.org/records/6631784); [arXiv 2209.14764](https://export.arxiv.org/abs/2209.14764).
- [V] **Small Transformer Zoo**: more than 125,000 transformer checkpoints, released with Transformer-NFN (ICLR 2025) — [arXiv 2410.04209](https://arxiv.org/pdf/2410.04209).
- [V] **A Model Zoo of Vision Transformers** (arXiv 2504.10231, 2025): a population of ViT checkpoints across epochs and fine-tunes, intended for lineage and training-dynamics research — [arXiv 2504.10231](https://arxiv.org/html/2504.10231v1).
- [V] **Zoo composition matters**: "how model zoo size and composition affect weight space learning", ICLR 2025 WSL workshop (arXiv 2504.10141) — [arXiv 2504.10141](https://arxiv.org/pdf/2504.10141). Title only.
- [V] **Model Atlas** ("Charting and Navigating Hugging Face's Model Atlas", Horwitz et al., arXiv 2503.10633). It charts the documented part of the HF Hub (over 63,000 models in the visualized portion) and finds the structure is a **DAG**, not a tree, with base_model as ground truth. Removing parentless and childless nodes reduces about 1.3M models to about 400k. The dataset, code and interactive atlas are public — [arXiv 2503.10633](https://arxiv.org/html/2503.10633v1). The graph export "hf_model_tree" on Netzschleuder (snapshot Mar 11 2025) uses base models from model cards, regex extraction and more than 1,000 manual annotations. Its upstream is the HF dataset `Eliahu/ModelAtlasData` — [Netzschleuder](https://networks.skewed.de/net/hf_model_tree).
- [V] **MoTHer, "Unsupervised Model Tree Heritage Recovery"** (Horwitz et al., ICLR 2025, arXiv 2405.18432): over 60% of HF models lack heritage information. The MoTHer dataset contains five trees rooted in unrelated pretrained ViTs. Heritage is recovered from the weights themselves — [arXiv 2405.18432](https://arxiv.org/pdf/2405.18432).
- [V] **Learning Model Representations Using Publicly Available Model Hubs** (Falk, Schürholt, Tzevelekakis, Meynent, Borth; arXiv 2510.02096, Oct 2025). A weight-space backbone trained on heterogeneous HF models, varying in architecture and dataset, often outperforms backbones trained on lab-generated zoos and generalizes to unseen modalities. The abstract gives no model count — [arXiv 2510.02096](https://arxiv.org/abs/2510.02096).
- [V] A community "Open Model Family Tree" (GitHub h9-tec), rebuilt nightly, reports 3,169,657 HF models with 899,263 declaring a base model. This is a non-peer-reviewed snapshot — [GitHub](https://github.com/h9-tec/model-family-tree).
- [BG] Other zoos are commonly used in the metanetwork literature:
  - the "Small CNN Zoo" (Unterthiner et al. 2020, "Predicting Neural Network Accuracy from Weights", about 30k small CNNs per dataset) — [arXiv 2002.11448](https://arxiv.org/abs/2002.11448);
  - INR datasets of MNIST/FashionMNIST/CIFAR SIRENs used by DWSNets/NFN;
  - ProbeX / Model-J (Horwitz et al., "Learning on Model Weights using Tree Experts", CVPR 2025) — [arXiv 2410.13569](https://arxiv.org/abs/2410.13569).

### Inferences
- For LLM-weight generation, HF fine-tune trees offer large numbers of checkpoints sharing a base model. The Model Atlas DAG with about 400k connected nodes provides that population, and its shared base removes permutation ambiguity. Licenses are per model (Llama community license, Apache-2.0, etc.), so a derived training set must track each model's license. Curated zoos (CC-BY 4.0) are license-clean but small-scale.
- The evidence that HF-trained backbones beat lab zoos (2510.02096) suggests diversity outweighs curation for representation learning.

### Gaps
- Exact sizes and parameter ranges of the Small Transformer Zoo and the ViT zoo were not verified.
- No consolidated license audit of HF-derived checkpoint datasets was found.
- The number of HF models used in 2510.02096 is unknown.
- Model-J size was not verified.

# Literature Survey: Generative Modeling of Neural Network Weights (2023-2026)

Verified references collected for the **llm-weight-gen** ("MusicGen / Suno for Weights") architecture and anti-memorization evaluation protocol.

## 1. Core Generative Weight Models (Codec + Conditional Generator)

| Model / Paper | Date / Venue | Link | Core Mechanism | Key Takeaway for `llm-weight-gen` |
|---|---|---|---|---|
| **IGPG** (*Towards Autoregressive Neural Network Parameter Generation*) | Nov 2026 | https://arxiv.org/abs/2611.25538 | VQ-VAE weight tokenizer + prefix-conditioned AR transformer | Closest direct analogue to MusicGen/Suno: discrete weight tokens + causal sequence generation. |
| **DeepWeightFlow** (*Re-Basined Flow Matching for Generating Neural Network Weights*) | Jan 2026 | https://arxiv.org/abs/2601.05052 | Git Re-Basin canonicalization + continuous-time Flow Matching | Faster/cleaner sampling trajectories than multi-step diffusion; shows canonicalization is essential. |
| **Drag-and-Drop LLMs (DnD)** (*Zero-Shot Prompt-to-Weights*) | Jun 2025 | https://arxiv.org/abs/2506.16406 | Text encoder over unlabeled task prompts + cascaded hyper-conv decoder -> LoRA | Generates task-specific LoRAs in seconds from unlabeled prompts with zero backprop and cross-domain generalization. |
| **Text-to-LoRA (T2L)** (*Instant Transformer Adaption*, Sakana AI) | ICML 2025 | https://arxiv.org/abs/2506.06105 | Hypernetwork mapping natural-language task descriptions -> LoRA weights in 1 forward pass | Proves functional SFT/distillation loss through base logits beats pure weight-MSE; open repo `SakanaAI/text-to-lora`. |
| **RPG** (*Scaling Up Parameter Generation: A Recurrent Diffusion Approach*) | Jan 2025 | https://arxiv.org/abs/2501.11587 | Non-overlapping weight tokens + Mamba/recurrent prototype sequence + local diffusion | Scales weight synthesis to hundreds of millions of parameters (ConvNeXt, ViT, LLaMA LoRAs) on a single GPU. |
| **SANE** (*Towards Scalable and Versatile Weight Space Learning*) | ICML 2024 | https://arxiv.org/abs/2406.09997 | Sequential Autoencoder treating weight slices/layers as tokens | Scalable weight tokenization without giant monolithic autoencoders. |
| **D2NWG** (*Diffusion-Based Neural Network Weights Generation*) | Feb 2024 | https://arxiv.org/abs/2402.18153 | Dataset-conditioned diffusion generating neural weights | Early task-conditioned weight diffusion baseline. |
| **HyperDiffusion** (*Generating Implicit Neural Fields with Weight-Space Diffusion*) | ICCV 2023 | https://arxiv.org/abs/2303.17015 | Transformer diffusion directly on MLP/INR weights | Demonstrates weight-space diffusion on fixed-layout MLPs. |

## 2. Public LoRA Corpora & Composition Benchmarks

| Dataset / Paper | Date | Link | Scale & Structure | Relevance |
|---|---|---|---|---|
| **Lots-of-LoRAs** (*Compress then Serve*) | Jul 2024 | https://arxiv.org/abs/2407.00066 | 1000+ uniform `r=16` `Mistral-7B-Instruct-v0.2` LoRAs + paired Super-NaturalInstructions task prompts & eval splits (Apache-2.0) | Gold-standard clean corpus with exact task descriptions & held-out task evaluation. |
| **LoRAHub** | Jul 2023 | https://arxiv.org/abs/2307.13269 | 337 uniform `flan_t5_large` task LoRAs (Apache-2.0) | Small, fast benchmark for cross-task LoRA composition & baseline comparison. |

## 3. Critical Reality Check: Generalization vs. Memorization

- **Zeng et al. (2025), *Generative Modeling of Weights: Generalization or Memorization?*** (https://arxiv.org/abs/2506.07998):
  - Audited *Hyper-Representations*, *G.pt*, *HyperDiffusion*, and *p-diff*.
  - Found that unconditional weight generators trained on small zoos predominantly **memorize or linearly interpolate** training checkpoints and often fail to beat simple Gaussian-noise / ensemble baselines.
  - **Mandatory design countermeasures adopted in `llm-weight-gen`:**
    1. Operate in a **shared-base LoRA subspace** (zero neuron permutation symmetry).
    2. Enforce **canonical SVD gauge** on `(B, A)` (`src/weightgen/canonical_svd.py`) so equivalent adapters share identical coordinates.
    3. Condition explicitly on **task descriptions / few-shot prompts** and evaluate strictly on **held-out unseen tasks**.
    4. Compare every generated LoRA against **(i) base model**, **(ii) nearest training LoRA by prompt similarity**, and **(iii) top-3 training LoRA average**.

# Stage 3 — Clean SNI Corpus on `Qwen2.5-0.5B/1.5B-Instruct` + Wild HF Hold-Out

- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, ~17 MB per `r=16` 7-module LoRA) or `Qwen2.5-1.5B-Instruct` (~37 MB).
- **Training set:** Self-trained clean Super-NI task LoRAs with `R >= 3` independent repeats on held-out tasks.
- **Wild HF test set:** Filtered permissive (`apache-2.0`/`mit`) adapters from HF audit (`docs/HF_CORPUS_AUDIT.md`) used **strictly** as out-of-distribution test after author/lineage/SHA256/`ΔW`-cosine deduplication.
- **Architectures:** Model A (Transformer Flow Matching) + Model B (functional logit-loss hypernetwork) + discrete RVQ + MTP-3 weight-token generator (`IGPG` `arXiv:2611.25538`).

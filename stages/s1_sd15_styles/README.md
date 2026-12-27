# Stage 1 — Visual Style & Object LoRAs on SD1.5 (then SDXL)

- **Corpus policy:** Self-trained SFW styles & objects ONLY (**zero real human faces, zero NSFW**).
- **Retraining Ruler:** Train `R >= 3` independent seeds per held-out style (`author=""`, disjoint `lineage_group` and `task_family`).
- **Two architectures compared head-to-head on Stage 0 harness:**
  - **Model A (Corpus-based):** canonical SVD rank-component tokens (`src/weightgen/canonical_svd.py`) + Transformer Flow Matching conditioned on style description.
  - **Model B (Functional hypernetwork):** hypernetwork trained directly through frozen SD1.5 UNet diffusion loss.
- **Required outputs:**
  - Identical-seed visual grid: `Base | Generated LoRA | Nearest Train LoRA (ΔW) | Noisy Copy | Top-k Mean | Oracle`.
  - Quantitative table: CLIP style score, DINO similarity to held-out style images, and `RulerReport` (`ruler_dist_ratio`, `train_proximity_ratio`, `memorization_alarm`).

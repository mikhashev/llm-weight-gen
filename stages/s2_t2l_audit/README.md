# Stage 2 — Zeng-Style Memorization Audit of Pretrained `Text-to-LoRA`

- **Target checkpoint (verified on HF, not yet downloaded):** `SakanaAI/text-to-lora` -> `trained_t2l/mistral_7b_t2l/hypermod.pt` (`262.6 MB`).
- **Paired corpus:** `Lots-of-LoRAs` (`Mistral-7B-Instruct-v0.2`, `r=16`, Apache-2.0, Super-NaturalInstructions task prompts + held-out eval splits).
- **Audit protocol:**
  1. Generate LoRAs for strictly held-out Super-NI tasks via `hypermod.pt`.
  2. Run `src/weightgen/ruler.py` + `src/weightgen/baselines.py` in `ΔW = BA` space against the full training task LoRA pool.
  3. Compare held-out task accuracy against Base, Prompt-NN, `ΔW`-NN, Noisy Copy, Top-k Mean, and Oracle SFT LoRAs.
- **Goal:** Produce the first rigorous Zeng-style (`arXiv:2506.07998`) weight+behavioral memorization audit of a pretrained LLM LoRA hypernetwork.

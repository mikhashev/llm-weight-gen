import tempfile
from pathlib import Path
import numpy as np
from weightgen.baselines import (
    calibrated_noisy_copy_baseline,
    mean_topk_adapters,
    nearest_neighbor_delta_w,
    nearest_neighbor_prompt,
    noisy_copy_baseline,
)
from weightgen.canonical_svd import adapter_delta_w_frobenius_distance
from weightgen.io_safetensors import load_lora_from_tensors, load_lora_npz, save_lora_npz
from weightgen.ruler import evaluate_retraining_ruler, evaluate_ruler_suite, zero_like_adapter


def test_io_peft_and_kohya_loaders():
    rng = np.random.default_rng(1)
    B = rng.standard_normal((32, 8)).astype(np.float32)
    A = rng.standard_normal((8, 24)).astype(np.float32)

    peft_ad = load_lora_from_tensors({"layer0.q.lora_B.weight": B, "layer0.q.lora_A.weight": A}, default_alpha=16.0)
    kohya_ad = load_lora_from_tensors({"layer0.q.lora_up.weight": B, "layer0.q.lora_down.weight": A, "layer0.q.alpha": np.array(16.0)})
    assert "layer0.q" in peft_ad and "layer0.q" in kohya_ad
    assert peft_ad["layer0.q"][2] == 2.0 and kohya_ad["layer0.q"][2] == 2.0
    assert adapter_delta_w_frobenius_distance(peft_ad, kohya_ad) < 1e-6

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "ad.npz"
        save_lora_npz(peft_ad, p)
        reloaded = load_lora_npz(p)
        assert adapter_delta_w_frobenius_distance(peft_ad, reloaded) < 1e-6


def test_mean_topk_exact_frobenius_average():
    rng = np.random.default_rng(2)
    ads = [
        {"m": (rng.standard_normal((32, 4)).astype(np.float32), rng.standard_normal((4, 24)).astype(np.float32), 2.0)}
        for _ in range(3)
    ]
    # Sum of 3 rank-4 adapters has rank <= 12, so target_rank=12 must reconstruct the exact mean!
    avg_exact = mean_topk_adapters(ads, target_rank=12)
    dW_ref = sum(ad["m"][2] * (ad["m"][0].astype(np.float64) @ ad["m"][1].astype(np.float64)) for ad in ads) / 3.0
    dW_got = avg_exact["m"][2] * (avg_exact["m"][0].astype(np.float64) @ avg_exact["m"][1].astype(np.float64))
    rel_err = np.linalg.norm(dW_got - dW_ref) / np.linalg.norm(dW_ref)
    assert rel_err < 1e-5, f"Exact rank-12 mean error: {rel_err}"

    # Truncated rank-4 must match numpy SVD best rank-4 approximation
    avg_r4 = mean_topk_adapters(ads, target_rank=4)
    U, S, Vt = np.linalg.svd(dW_ref, full_matrices=False)
    dW_best4 = (U[:, :4] * S[:4]) @ Vt[:4, :]
    dW_got4 = avg_r4["m"][0].astype(np.float64) @ avg_r4["m"][1].astype(np.float64)
    assert np.linalg.norm(dW_got4 - dW_best4) / np.linalg.norm(dW_best4) < 1e-5


def test_ruler_distinguishes_memorization_from_generalization():
    rng = np.random.default_rng(9)
    def proto():
        return {"m": (rng.standard_normal((48, 8)) * 0.05, rng.standard_normal((8, 48)) * 0.05)}
    def sample(p, s):
        return {"m": ((p["m"][0] + rng.normal(0, s, p["m"][0].shape)).astype(np.float32),
                      (p["m"][1] + rng.normal(0, s, p["m"][1].shape)).astype(np.float32), 1.0)}

    train_pool = {f"tr_{i}": sample(proto(), 0.002) for i in range(6)}
    held = proto()
    oracles = [sample(held, 0.008) for _ in range(3)]

    genuine = sample(held, 0.009)
    memorized = noisy_copy_baseline(train_pool["tr_0"], sigma_rel=0.04, rng=rng)

    rep_gen = evaluate_retraining_ruler("t_held", genuine, oracles, train_pool)
    rep_mem = evaluate_retraining_ruler("t_held", memorized, oracles, train_pool)

    assert rep_gen.memorization_alarm is False and rep_gen.collapse_alarm is False, rep_gen
    assert rep_gen.explained_gain > 0.5, rep_gen
    assert rep_mem.memorization_alarm is True and rep_mem.collapse_alarm is False, rep_mem
    assert rep_mem.cand_nearest_train_id == "tr_0"

    nn_p = nearest_neighbor_prompt(np.array([1.0, 0.0]), {"a": np.array([0.9, 0.1]), "b": np.array([0.0, 1.0])}, top_k=1)
    assert nn_p[0][0] == "a"
    nn_w = nearest_neighbor_delta_w(memorized, train_pool)
    assert nn_w[0] == "tr_0"


def test_cc_964_zero_lora_and_large_train_norm_stress():
    """Exact CC #964 stress test: d=256, r=8, 3 nearly-orthogonal oracles, 50 train LoRAs with 2x larger norms."""
    rng = np.random.default_rng(964)
    def rand_ad(scale_mult: float):
        return {"m": (
            (rng.standard_normal((256, 8)) * 0.05 * scale_mult).astype(np.float32),
            (rng.standard_normal((8, 256)) * 0.05).astype(np.float32),
            1.0,
        )}

    train_pool = {f"tr_{i}": rand_ad(2.0) for i in range(50)}  # 2x larger norm than oracles!
    oracles = [rand_ad(1.0) for _ in range(3)]
    mean8 = mean_topk_adapters([train_pool[f"tr_{i}"] for i in range(8)], target_rank=8)

    suite = evaluate_ruler_suite("cc964_stress", {"mean_8_train": mean8}, oracles, train_pool, train_mean_rank=8)

    # Zero LoRA: explained_gain == 0.0, collapse_alarm == True, memorization_alarm == False (even with 2x train norms!)
    z = suite["zero_lora"]
    assert z.explained_gain == 0.0 and z.norm_ratio == 0.0, z
    assert z.collapse_alarm is True and z.memorization_alarm is False, z
    assert z.ruler_resolvable is False and z.ruler_status == "ruler_unresolvable" and z.cos_ratio is None, z

    # Orthogonal oracles => ruler_unresolvable: an independent full-norm oracle must NOT trigger a false collapse alarm (CC #966)
    fresh_oracle = rand_ad(1.0)
    rep_unres = evaluate_retraining_ruler("cc966_unres", fresh_oracle, oracles, train_pool)
    assert rep_unres.ruler_status == "ruler_unresolvable" and rep_unres.collapse_alarm is False, rep_unres

    # Medium-agreement oracles (w=0.6): cos_ratio is scale-invariant (0.5x norm cannot beat honest oracle!) (CC #966)
    shared_B = rng.standard_normal((256, 8)).astype(np.float32) * 0.05
    shared_A = rng.standard_normal((8, 256)).astype(np.float32) * 0.05
    def mixed_ad(w: float, scale: float = 1.0):
        s_noise = float(np.sqrt(max(0.0, 1.0 - w * w)))
        B = (w * shared_B + s_noise * rng.standard_normal((256, 8)).astype(np.float32) * 0.05) * scale
        A = (w * shared_A + s_noise * rng.standard_normal((8, 256)).astype(np.float32) * 0.05)
        return {"m": (B, A, 1.0)}
    oracles_med = [mixed_ad(0.7) for _ in range(3)]
    honest_med = mixed_ad(0.7, scale=1.0)
    half_med = {"m": (honest_med["m"][0] * 0.5, honest_med["m"][1], 1.0)}
    r_hon = evaluate_retraining_ruler("cc966_med", honest_med, oracles_med, train_pool)
    r_hlf = evaluate_retraining_ruler("cc966_med", half_med, oracles_med, train_pool)
    assert r_hon.ruler_resolvable is True and r_hon.cos_ratio is not None and r_hlf.cos_ratio is not None
    assert abs(r_hon.cos_ratio - r_hlf.cos_ratio) < 1e-3, (r_hon.cos_ratio, r_hlf.cos_ratio)
    assert r_hlf.norm_ratio < 0.6 and r_hon.norm_ratio > 0.8

    # Calibrated Zeng noisy copy matches target ΔW distance within 1%
    target_d = 0.25
    cal_ad, sig, achieved_d = calibrated_noisy_copy_baseline(train_pool["tr_0"], target_d, rng)
    assert sig > 0.0 and abs(achieved_d - target_d) / target_d < 0.01, (sig, achieved_d, target_d)


if __name__ == "__main__":
    test_io_peft_and_kohya_loaders()
    test_mean_topk_exact_frobenius_average()
    test_ruler_distinguishes_memorization_from_generalization()
    test_cc_964_zero_lora_and_large_train_norm_stress()
    print("ALL_BASELINES_AND_RULER_TESTS_PASSED")

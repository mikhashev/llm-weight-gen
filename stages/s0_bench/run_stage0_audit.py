#!/usr/bin/env python3
"""Stage 0 Evaluation Harness: zero-leak audit + 6 anti-memorization baselines + Retraining Ruler.

Run `--synthetic-smoke` on CPU to verify the entire Stage 0 pipeline in <2s with zero downloads.
Run with `--adapters-dir` + `--manifest` + `--splits` on real SD1.5 / Lots-of-LoRAs / Qwen LoRAs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from weightgen.baselines import calibrated_noisy_copy_baseline, mean_topk_adapters, nearest_neighbor_delta_w, noisy_copy_baseline
from weightgen.canonical_svd import canonicalize_lora
from weightgen.io_safetensors import AdapterDict, load_lora_npz, load_lora_safetensors
from weightgen.manifest import AdapterRecord, verify_split_disjointness
from weightgen.ruler import evaluate_ruler_suite


def _make_synthetic_adapter(base_vec: dict[str, tuple[np.ndarray, np.ndarray]], noise: float, rng: np.random.Generator) -> AdapterDict:
    out: AdapterDict = {}
    for mod, (B0, A0) in base_vec.items():
        B = (B0 + rng.normal(0.0, noise, size=B0.shape)).astype(np.float32)
        A = (A0 + rng.normal(0.0, noise, size=A0.shape)).astype(np.float32)
        out[mod] = (B, A, 1.0)
    return out


def run_synthetic_smoke(out_dir: Path, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    mods = {"to_q": (64, 64, 8), "to_v": (64, 64, 8)}

    def _rand_proto():
        return {m: (rng.standard_normal((do, r)) * 0.05, rng.standard_normal((r, di)) * 0.05) for m, (do, di, r) in mods.items()}

    # 8 distinct training styles + 1 held-out style with R=3 independent oracle retrainings
    train_pool: dict[str, AdapterDict] = {}
    records: list[AdapterRecord] = []
    for i in range(8):
        rid = f"self/train_style_{i}"
        train_pool[rid] = _make_synthetic_adapter(_rand_proto(), 0.002, rng)
        records.append(AdapterRecord(rid, "smoke", "sd15", "mit", "", f"style_{i}", 8, 8.0, list(mods), f"sha_tr_{i}", [], f"lin_tr_{i}"))

    held_proto = _rand_proto()
    oracles = [_make_synthetic_adapter(held_proto, 0.008, rng) for _ in range(3)]
    for j in range(3):
        rid = f"self/heldout_oracle_{j}"
        records.append(AdapterRecord(rid, "smoke", "sd15", "mit", "", "heldout_style", 8, 8.0, list(mods), f"sha_te_{j}", [], "lin_heldout"))

    splits = {"train": list(train_pool.keys()), "test": [f"self/heldout_oracle_{j}" for j in range(3)]}
    split_counts = verify_split_disjointness(records, splits)

    cand_genuine = _make_synthetic_adapter(held_proto, 0.009, rng)
    cand_memorized = noisy_copy_baseline(train_pool["self/train_style_0"], sigma_rel=0.05, rng=rng)
    cand_mean3 = mean_topk_adapters([train_pool[f"self/train_style_{i}"] for i in range(3)], target_rank=8)
    # Zeng equal-novelty calibrated noisy copy matched to cand_genuine's distance from train (CC #964)
    nn_id, target_d, _ = nearest_neighbor_delta_w(cand_genuine, train_pool)
    cand_cal_noisy, cal_sig, cal_dist = calibrated_noisy_copy_baseline(train_pool[nn_id], target_d, rng)

    suite = evaluate_ruler_suite(
        "heldout_style",
        {
            "genuine_candidate": cand_genuine,
            "memorized_noisy_copy": cand_memorized,
            "calibrated_noisy_copy": cand_cal_noisy,
            "mean_top3_train": cand_mean3,
        },
        oracles,
        train_pool,
        train_mean_rank=8,
    )
    reports = {k: v.to_dict() for k, v in suite.items()}

    _, _, _, diag = canonicalize_lora(cand_genuine["to_q"][0], cand_genuine["to_q"][1], return_diag=True)

    summary = {
        "mode": "synthetic_smoke",
        "split_counts": split_counts,
        "sample_svd_min_rel_gap": round(diag.min_rel_gap, 5),
        "calibrated_noisy_copy_meta": {"sigma_rel": round(cal_sig, 5), "target_dist": round(target_d, 6), "achieved_dist": round(cal_dist, 6)},
        "reports": reports,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for name, rep in reports.items():
            f.write(json.dumps({"candidate": name, **rep}) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run CPU synthetic smoke verifying ruler & baselines")
    ap.add_argument("--out", default="stages/s0_bench/smoke_out")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.synthetic_smoke:
        res = run_synthetic_smoke(Path(a.out), seed=a.seed)
        print(json.dumps(res, indent=2))
        r = res["reports"]
        assert r["zero_lora"]["explained_gain"] == 0.0 and r["zero_lora"]["collapse_alarm"] is True and r["zero_lora"]["memorization_alarm"] is False
        assert r["train_mean"]["collapse_alarm"] is True
        assert r["genuine_candidate"]["collapse_alarm"] is False and r["genuine_candidate"]["memorization_alarm"] is False
        assert r["genuine_candidate"]["explained_gain"] > r["zero_lora"]["explained_gain"]
        assert r["genuine_candidate"]["explained_gain"] > r["train_mean"]["explained_gain"]
        assert r["memorized_noisy_copy"]["memorization_alarm"] is True and r["memorized_noisy_copy"]["collapse_alarm"] is False
        print("STAGE0_SMOKE_PASS")
        return

    raise SystemExit("Pass --synthetic-smoke for dry-run verification, or wire real Stage 1/2 adapters once approved.")


if __name__ == "__main__":
    main()

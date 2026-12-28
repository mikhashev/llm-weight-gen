#!/usr/bin/env python3
"""Stage 0 Evaluation Harness: zero-leak audit + deployable/oracle baselines + Retraining Ruler.

Modes:
1. `--synthetic-smoke`: CPU dry-run verifying the entire Stage 0 pipeline in <2s with zero downloads.
2. `--adapters-dir <DIR> --manifest <manifest.jsonl> --splits <splits.json>`: real-data audit with
   strict LoRA loading, mandatory ΔW near-duplicate leak gate, deployable vs oracle baseline separation,
   and machine-readable summary.json + metrics.jsonl reports.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from weightgen.baselines import (
    calibrated_noisy_copy_baseline,
    mean_topk_adapters,
    nearest_neighbor_delta_w,
    noisy_copy_baseline,
    prompt_retrieval_baseline,
)
from weightgen.canonical_svd import adapter_delta_w_cosine, canonicalize_lora
from weightgen.io_safetensors import AdapterDict, load_adapter_file
from weightgen.manifest import (
    AdapterRecord,
    read_manifest_jsonl,
    read_splits_json,
    verify_split_disjointness,
)
from weightgen.ruler import evaluate_ruler_suite

BASELINE_ROLES: dict[str, str] = {
    "zero_lora": "deployable_baseline",
    "train_mean": "deployable_baseline",
    "prompt_nn_retrieval": "deployable_baseline",
    "prompt_top3_retrieval": "deployable_baseline",
    "mean_top3_train": "deployable_baseline",
    "memorized_noisy_copy": "oracle_diagnostic",
    "calibrated_noisy_copy": "oracle_diagnostic",
    "delta_w_oracle_nn": "oracle_diagnostic",
}


def _role_for(name: str) -> str:
    return BASELINE_ROLES.get(name, "candidate")


def _make_synthetic_adapter(base_vec: dict[str, tuple[np.ndarray, np.ndarray]], noise: float, rng: np.random.Generator) -> AdapterDict:
    out: AdapterDict = {}
    for mod, (B0, A0) in base_vec.items():
        B = (B0 + rng.normal(0.0, noise, size=B0.shape)).astype(np.float32)
        A = (A0 + rng.normal(0.0, noise, size=A0.shape)).astype(np.float32)
        out[mod] = (B, A, 1.0)
    return out


def _resolve_adapter_path(adapters_dir: Path, rec: AdapterRecord) -> Path:
    if rec.local_path:
        p = adapters_dir / rec.local_path
        if p.exists():
            return p
        raise FileNotFoundError(f"Adapter local_path not found for {rec.repo_id}: {p}")
    safe_id = rec.repo_id.replace("/", "__")
    for candidate in (
        adapters_dir / rec.repo_id,
        adapters_dir / f"{rec.repo_id}.safetensors",
        adapters_dir / f"{rec.repo_id}.npz",
        adapters_dir / safe_id,
        adapters_dir / f"{safe_id}.safetensors",
        adapters_dir / f"{safe_id}.npz",
    ):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Could not resolve adapter weights for {rec.repo_id} under {adapters_dir}")


def run_synthetic_smoke(out_dir: Path, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    mods = {"to_q": (64, 64, 8), "to_v": (64, 64, 8)}

    def _rand_proto():
        return {m: (rng.standard_normal((do, r)) * 0.05, rng.standard_normal((r, di)) * 0.05) for m, (do, di, r) in mods.items()}

    # 8 distinct training styles + 1 held-out style with R=3 independent oracle retrainings
    train_pool: dict[str, AdapterDict] = {}
    all_adapters: dict[str, AdapterDict] = {}
    records: list[AdapterRecord] = []
    train_embs: dict[str, np.ndarray] = {}
    for i in range(8):
        rid = f"self/train_style_{i}"
        ad = _make_synthetic_adapter(_rand_proto(), 0.002, rng)
        train_pool[rid] = ad
        all_adapters[rid] = ad
        train_embs[rid] = rng.standard_normal(16).astype(np.float32)
        records.append(AdapterRecord(rid, "smoke", "sd15", "mit", "", f"style_{i}", 8, 8.0, list(mods), f"sha_tr_{i}", [], f"lin_tr_{i}"))

    held_proto = _rand_proto()
    oracles = [_make_synthetic_adapter(held_proto, 0.008, rng) for _ in range(3)]
    for j in range(3):
        rid = f"self/heldout_oracle_{j}"
        all_adapters[rid] = oracles[j]
        records.append(AdapterRecord(rid, "smoke", "sd15", "mit", "", "heldout_style", 8, 8.0, list(mods), f"sha_te_{j}", [], "lin_heldout"))

    splits = {"train": list(train_pool.keys()), "test": [f"self/heldout_oracle_{j}" for j in range(3)]}
    split_counts, leak_audit = verify_split_disjointness(
        records,
        splits,
        delta_w_cos_fn=lambda a, b: adapter_delta_w_cosine(all_adapters[a], all_adapters[b]),
        require_delta_w_check=True,
        return_audit=True,
    )

    cand_genuine = _make_synthetic_adapter(held_proto, 0.009, rng)
    cand_memorized = noisy_copy_baseline(train_pool["self/train_style_0"], sigma_rel=0.05, rng=rng)
    cand_mean3 = mean_topk_adapters([train_pool[f"self/train_style_{i}"] for i in range(3)], target_rank=8)
    cand_prompt_nn, prompt_neighbors = prompt_retrieval_baseline(
        rng.standard_normal(16).astype(np.float32), train_embs, train_pool, top_k=1, scale=1.0
    )
    # Zeng equal-novelty calibrated noisy copy matched to cand_genuine's distance from train (CC #964)
    nn_id, target_d, _ = nearest_neighbor_delta_w(cand_genuine, train_pool)
    cand_cal_noisy, cal_sig, cal_dist = calibrated_noisy_copy_baseline(train_pool[nn_id], target_d, rng)

    suite = evaluate_ruler_suite(
        "heldout_style",
        {
            "genuine_candidate": cand_genuine,
            "prompt_nn_retrieval": cand_prompt_nn,
            "memorized_noisy_copy": cand_memorized,
            "calibrated_noisy_copy": cand_cal_noisy,
            "mean_top3_train": cand_mean3,
        },
        oracles,
        train_pool,
        train_mean_rank=8,
    )
    reports = {k: {"baseline_role": _role_for(k), **v.to_dict()} for k, v in suite.items()}

    _, _, _, diag = canonicalize_lora(cand_genuine["to_q"][0], cand_genuine["to_q"][1], return_diag=True)

    summary = {
        "mode": "synthetic_smoke",
        "split_counts": split_counts,
        "leak_audit": leak_audit,
        "sample_svd_min_rel_gap": round(diag.min_rel_gap, 5),
        "sample_svd_is_degenerate": diag.is_degenerate,
        "prompt_retrieval_meta": {"top1": prompt_neighbors[0][0], "cosine": round(prompt_neighbors[0][1], 5)},
        "calibrated_noisy_copy_meta": {"sigma_rel": round(cal_sig, 5), "target_dist": round(target_d, 6), "achieved_dist": round(cal_dist, 6)},
        "reports": reports,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for name, rep in reports.items():
            f.write(json.dumps({"candidate": name, **rep}) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_real_data_audit(
    adapters_dir: Path,
    manifest_path: Path,
    splits_path: Path,
    out_dir: Path,
    seed: int = 42,
    near_dup_cos_thresh: float = 0.98,
    candidates_dir: Path | None = None,
    prompt_embeddings_path: Path | None = None,
    retrieval_scale: float = 1.0,
) -> dict:
    """Execute strict real-data Stage 0 audit on real LoRA files (.safetensors or .npz)."""
    rng = np.random.default_rng(seed)
    records = read_manifest_jsonl(manifest_path)
    splits = read_splits_json(splits_path)
    by_id = {r.repo_id: r for r in records}

    referenced_ids = [rid for ids in splits.values() for rid in ids]
    loaded_adapters: dict[str, AdapterDict] = {}
    load_reports: dict[str, dict] = {}
    svd_diagnostics: dict[str, dict] = {}

    for rid in dict.fromkeys(referenced_ids):
        if rid not in by_id:
            raise KeyError(f"Split references repo_id absent from manifest: {rid}")
        rec = by_id[rid]
        path = _resolve_adapter_path(adapters_dir, rec)
        ad, rep = load_adapter_file(path, strict=True, return_report=True)
        loaded_adapters[rid] = ad
        load_reports[rid] = rep.to_dict()

        # Check SVD degeneracy on the first module for diagnostics
        first_mod = sorted(ad.keys())[0]
        B0, A0, sc0 = ad[first_mod]
        _, _, _, diag = canonicalize_lora(B0 * sc0, A0, return_diag=True)
        svd_diagnostics[rid] = {
            "module": first_mod,
            "effective_rank": diag.effective_rank,
            "min_rel_gap": diag.min_rel_gap if np.isfinite(diag.min_rel_gap) else None,
            "degenerate_blocks": diag.degenerate_blocks,
            "is_degenerate": diag.is_degenerate,
        }

    # Hard-gate zero-leak audit including mandatory pairwise ΔW near-duplicate check
    split_counts, leak_audit = verify_split_disjointness(
        records,
        splits,
        delta_w_cos_fn=lambda a, b: adapter_delta_w_cosine(loaded_adapters[a], loaded_adapters[b]),
        near_dup_cos_thresh=near_dup_cos_thresh,
        require_delta_w_check=True,
        return_audit=True,
    )

    if "train" not in splits or not splits["train"]:
        raise ValueError("Real-data Stage 0 audit requires a non-empty 'train' split")
    train_pool = {rid: loaded_adapters[rid] for rid in splits["train"]}

    prompt_embs: dict[str, np.ndarray] = {}
    if prompt_embeddings_path is not None:
        raw_emb = json.loads(prompt_embeddings_path.read_text(encoding="utf-8"))
        prompt_embs = {k: np.asarray(v, dtype=np.float32) for k, v in raw_emb.items()}

    # Group held-out test adapters by task_family so R >= 2 replicates form the Retraining Ruler
    test_ids = splits.get("test", [])
    by_family: dict[str, list[str]] = {}
    for rid in test_ids:
        fam = by_id[rid].task_family or rid
        by_family.setdefault(fam, []).append(rid)

    task_reports: dict[str, dict] = {}
    all_metric_rows: list[dict] = []

    for fam, rids in sorted(by_family.items()):
        if len(rids) < 2:
            task_reports[fam] = {
                "status": "skipped",
                "reason": f"Retraining ruler requires >= 2 independent oracle replicates, found {len(rids)}",
                "oracle_ids": rids,
            }
            continue

        oracles = [loaded_adapters[rid] for rid in rids]
        extra_cands: dict[str, AdapterDict] = {}

        # Optional deployable prompt-retrieval baseline if embeddings cover train + task_family (or first oracle)
        train_embs = {rid: prompt_embs[rid] for rid in train_pool if rid in prompt_embs}
        q_emb = prompt_embs.get(fam, prompt_embs.get(rids[0]))
        if q_emb is not None and len(train_embs) == len(train_pool):
            cand_pnn, _ = prompt_retrieval_baseline(q_emb, train_embs, train_pool, top_k=1, scale=retrieval_scale)
            extra_cands["prompt_nn_retrieval"] = cand_pnn
            if len(train_embs) >= 3:
                cand_p3, _ = prompt_retrieval_baseline(q_emb, train_embs, train_pool, top_k=3, scale=retrieval_scale)
                extra_cands["prompt_top3_retrieval"] = cand_p3

        # Oracle diagnostic: ΔW-NN to first oracle + calibrated noisy copy
        nn_id, target_d, _ = nearest_neighbor_delta_w(oracles[0], train_pool)
        extra_cands["delta_w_oracle_nn"] = train_pool[nn_id]
        cand_cal, _, _ = calibrated_noisy_copy_baseline(train_pool[nn_id], target_d, rng)
        extra_cands["calibrated_noisy_copy"] = cand_cal

        # Optional external candidate adapters named <task_family>.safetensors / .npz / dir under --candidates-dir
        if candidates_dir is not None and candidates_dir.exists():
            for p in sorted(candidates_dir.iterdir()):
                if p.stem == fam or p.name == fam:
                    cand_ad, cand_rep = load_adapter_file(p, strict=True, return_report=True)
                    extra_cands[f"candidate:{p.name}"] = cand_ad
                    load_reports[f"candidate:{p.name}"] = cand_rep.to_dict()

        suite = evaluate_ruler_suite(fam, extra_cands, oracles, train_pool)
        fam_rows = {k: {"baseline_role": _role_for(k), **v.to_dict()} for k, v in suite.items()}
        task_reports[fam] = {
            "status": "passed",
            "oracle_ids": rids,
            "reports": fam_rows,
        }
        for name, rep in fam_rows.items():
            all_metric_rows.append({"task_family": fam, "candidate": name, **rep})

    summary = {
        "mode": "real_data",
        "adapters_dir": str(adapters_dir),
        "manifest": str(manifest_path),
        "splits": str(splits_path),
        "split_counts": split_counts,
        "leak_audit": leak_audit,
        "near_dup_cos_thresh": near_dup_cos_thresh,
        "load_reports": load_reports,
        "svd_diagnostics": svd_diagnostics,
        "tasks": task_reports,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "metrics.jsonl").open("w", encoding="utf-8") as f:
        for row in all_metric_rows:
            f.write(json.dumps(row) + "\n")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Stage 0 zero-leak audit and Retraining Ruler harness")
    ap.add_argument("--synthetic-smoke", action="store_true", help="Run CPU synthetic smoke verifying ruler & baselines")
    ap.add_argument("--adapters-dir", type=Path, help="Directory containing real LoRA adapters (.safetensors, .npz, or PEFT dirs)")
    ap.add_argument("--manifest", type=Path, help="Path to manifest.jsonl (AdapterRecord JSON lines)")
    ap.add_argument("--splits", type=Path, help="Path to splits.json ({train: [...], val: [...], test: [...]})")
    ap.add_argument("--candidates-dir", type=Path, default=None, help="Optional directory with candidate adapters to evaluate")
    ap.add_argument("--prompt-embeddings", type=Path, default=None, help="Optional JSON mapping repo_id/task_family -> embedding list")
    ap.add_argument("--retrieval-scale", type=float, default=1.0, help="Validation-tuned scale multiplier for prompt-retrieval baseline")
    ap.add_argument("--near-dup-cos-thresh", type=float, default=0.98, help="Cross-split ΔW cosine threshold for near-duplicate rejection")
    ap.add_argument("--out", default="stages/s0_bench/smoke_out", help="Output directory for summary.json and metrics.jsonl")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.synthetic_smoke:
        res = run_synthetic_smoke(Path(a.out), seed=a.seed)
        print(json.dumps(res, indent=2))
        r = res["reports"]
        assert all(v == "passed" for v in res["leak_audit"].values()), res["leak_audit"]
        assert r["zero_lora"]["explained_gain"] == 0.0 and r["zero_lora"]["collapse_alarm"] is True and r["zero_lora"]["memorization_alarm"] is False
        assert r["zero_lora"]["baseline_role"] == "deployable_baseline"
        assert r["prompt_nn_retrieval"]["baseline_role"] == "deployable_baseline"
        assert r["calibrated_noisy_copy"]["baseline_role"] == "oracle_diagnostic"
        assert r["train_mean"]["collapse_alarm"] is True
        assert r["genuine_candidate"]["collapse_alarm"] is False and r["genuine_candidate"]["memorization_alarm"] is False
        assert r["genuine_candidate"]["explained_gain"] > r["zero_lora"]["explained_gain"]
        assert r["genuine_candidate"]["explained_gain"] > r["train_mean"]["explained_gain"]
        assert r["memorized_noisy_copy"]["memorization_alarm"] is True and r["memorized_noisy_copy"]["collapse_alarm"] is False
        print("STAGE0_SMOKE_PASS")
        return

    if a.adapters_dir is not None or a.manifest is not None or a.splits is not None:
        if not (a.adapters_dir and a.manifest and a.splits):
            ap.error("Real-data mode requires all three flags: --adapters-dir, --manifest, and --splits")
        res = run_real_data_audit(
            adapters_dir=a.adapters_dir,
            manifest_path=a.manifest,
            splits_path=a.splits,
            out_dir=Path(a.out),
            seed=a.seed,
            near_dup_cos_thresh=a.near_dup_cos_thresh,
            candidates_dir=a.candidates_dir,
            prompt_embeddings_path=a.prompt_embeddings,
            retrieval_scale=a.retrieval_scale,
        )
        print(json.dumps(res, indent=2))
        print("STAGE0_REAL_AUDIT_PASS")
        return

    ap.error("Pass either --synthetic-smoke or --adapters-dir + --manifest + --splits")


if __name__ == "__main__":
    main()

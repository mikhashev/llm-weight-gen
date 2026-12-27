"""Retraining Ruler ('линейка повторного обучения', CC #958, #964) for anti-memorization & anti-collapse auditing.

NOTE: The ΔW ruler is strictly an anti-memorization / anti-collapse audit. Primary win
criteria are ALWAYS functional (held-out CLIP/DINO images or held-out task accuracy/ROUGE).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from .baselines import mean_topk_adapters, nearest_neighbor_delta_w
from .canonical_svd import adapter_delta_w_cosine, adapter_delta_w_frobenius_distance, adapter_delta_w_inner_product
from .io_safetensors import AdapterDict


def adapter_delta_w_norm(adapter: AdapterDict) -> float:
    return float(np.sqrt(max(0.0, adapter_delta_w_inner_product(adapter, adapter))))


def zero_like_adapter(template: AdapterDict) -> AdapterDict:
    return {
        m: (np.zeros_like(B, dtype=np.float32), np.zeros_like(A, dtype=np.float32), 1.0)
        for m, (B, A, _) in template.items()
    }


@dataclass
class RulerReport:
    task_id: str
    n_oracles: int
    oracle_norm_mean: float
    cand_norm: float
    norm_ratio: float                 # ||cand||_F / mean(||oracle||_F)
    oracle_pairwise_dist_mean: float
    oracle_pairwise_cos_mean: float
    oracle_to_train_min_dist_mean: float
    oracle_to_train_max_cos_mean: float
    cand_to_oracle_dist_mean: float
    cand_to_oracle_dist_min: float
    cand_to_oracle_cos_mean: float
    cos_ratio: float | None           # scale-invariant mean cos(c,o) / mean cos(o,o'); None if ruler_unresolvable (CC #966)
    ruler_resolvable: bool            # True iff mean cos(o,o') clearly exceeds max cos(o, train) and >= 0.05
    ruler_status: str                 # "ok" | "ruler_unresolvable"
    explained_gain: float             # 1 - d(cand, oracle) / d(0, oracle); exactly 0.0 for zero LoRA (CC #964)
    cand_to_train_min_dist: float
    cand_to_train_max_cos: float
    cand_nearest_train_id: str
    ruler_dist_ratio: float           # raw d(c,o)/d(o1,o2); diagnostic only (shrinkage lowers this!)
    train_proximity_ratio: float      # d(c,tr)/d(o,tr)
    collapse_alarm: bool              # norm shrinkage or near-zero cosine with held-out oracles
    memorization_alarm: bool          # non-collapsed candidate suspiciously closer/aligned to train than oracles

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_retraining_ruler(
    task_id: str,
    candidate: AdapterDict,
    oracles: list[AdapterDict],
    train_pool: dict[str, AdapterDict],
    collapse_norm_thresh: float = 0.35,
    resolvable_cos_min: float = 0.05,
    resolvable_margin: float = 0.05,
    mem_ratio_thresh: float = 0.85,
    mem_cos_margin: float = 0.20,
    mem_cos_abs: float = 0.80,
) -> RulerReport:
    """Audit candidate against R >= 2 (recommended R >= 3) independent oracles and train pool in ΔW."""
    if len(oracles) < 2:
        raise ValueError(f"Retraining ruler requires at least 2 independent oracles (recommended R >= 3), got {len(oracles)}")

    o_norms = [adapter_delta_w_norm(o) for o in oracles]
    o_norm_mean = float(np.mean(o_norms))
    c_norm = adapter_delta_w_norm(candidate)
    norm_ratio = c_norm / max(o_norm_mean, 1e-12)

    o_dists, o_coss = [], []
    for i in range(len(oracles)):
        for j in range(i + 1, len(oracles)):
            o_dists.append(adapter_delta_w_frobenius_distance(oracles[i], oracles[j]))
            o_coss.append(adapter_delta_w_cosine(oracles[i], oracles[j]))

    o_tr_dists, o_tr_coss = [], []
    for o in oracles:
        _, d_tr, c_tr = nearest_neighbor_delta_w(o, train_pool)
        o_tr_dists.append(d_tr)
        o_tr_coss.append(c_tr)

    c_o_dists = [adapter_delta_w_frobenius_distance(candidate, o) for o in oracles]
    c_o_coss = [adapter_delta_w_cosine(candidate, o) for o in oracles]
    nn_id, c_tr_dist, c_tr_cos = nearest_neighbor_delta_w(candidate, train_pool)

    o_pair_mean = float(np.mean(o_dists))
    o_pair_cos_mean = float(np.mean(o_coss))
    o_tr_mean = float(np.mean(o_tr_dists))
    o_tr_cos_mean = float(np.mean(o_tr_coss))
    c_o_mean = float(np.mean(c_o_dists))
    c_o_cos_mean = float(np.mean(c_o_coss))

    # Scale-invariant primary ruler ratio + resolvability precondition (CC #966)
    ruler_resolvable = bool(
        o_pair_cos_mean >= resolvable_cos_min
        and o_pair_cos_mean > (o_tr_cos_mean + resolvable_margin)
    )
    ruler_status = "ok" if ruler_resolvable else "ruler_unresolvable"
    cos_ratio = round(c_o_cos_mean / o_pair_cos_mean, 4) if ruler_resolvable else None

    # Scale-honest explained gain: 1 - d(c, o) / d(0, o) == 0.0 for ΔW=0 (CC #964)
    explained_gain = 1.0 - (c_o_mean / max(o_norm_mean, 1e-12))
    ruler_ratio = c_o_mean / max(o_pair_mean, 1e-12)
    train_prox = c_tr_dist / max(o_tr_mean, 1e-12)

    # Evaluate memorization on non-zero candidates first so full-norm train copies aren't mislabeled as collapse (CC #964)
    norm_shrunk = bool(norm_ratio < collapse_norm_thresh)
    mem_by_cos = bool(
        c_tr_cos >= max(mem_cos_abs, o_tr_cos_mean + mem_cos_margin)
        and c_tr_cos > max(c_o_coss)
    )
    mem_by_dist = bool(
        train_prox < mem_ratio_thresh
        and c_tr_dist < min(c_o_dists)
        and c_tr_cos > max(0.50, o_tr_cos_mean + mem_cos_margin)
    )
    mem_alarm = bool((not norm_shrunk) and (mem_by_cos or mem_by_dist))
    # Only flag cosine-collapse when the ruler itself is resolvable (avoid false alarms on orthogonal oracles, CC #966)
    collapse_alarm = bool(
        norm_shrunk
        or (ruler_resolvable and (not mem_alarm) and c_o_cos_mean <= 0.05 and explained_gain <= 0.02)
    )

    return RulerReport(
        task_id=task_id,
        n_oracles=len(oracles),
        oracle_norm_mean=round(o_norm_mean, 6),
        cand_norm=round(c_norm, 6),
        norm_ratio=round(norm_ratio, 4),
        oracle_pairwise_dist_mean=round(o_pair_mean, 6),
        oracle_pairwise_cos_mean=round(o_pair_cos_mean, 6),
        oracle_to_train_min_dist_mean=round(o_tr_mean, 6),
        oracle_to_train_max_cos_mean=round(o_tr_cos_mean, 6),
        cand_to_oracle_dist_mean=round(c_o_mean, 6),
        cand_to_oracle_dist_min=round(float(np.min(c_o_dists)), 6),
        cand_to_oracle_cos_mean=round(c_o_cos_mean, 6),
        cos_ratio=cos_ratio,
        ruler_resolvable=ruler_resolvable,
        ruler_status=ruler_status,
        explained_gain=round(explained_gain, 4),
        cand_to_train_min_dist=round(c_tr_dist, 6),
        cand_to_train_max_cos=round(c_tr_cos, 6),
        cand_nearest_train_id=nn_id,
        ruler_dist_ratio=round(ruler_ratio, 4),
        train_proximity_ratio=round(train_prox, 4),
        collapse_alarm=collapse_alarm,
        memorization_alarm=mem_alarm,
    )


def evaluate_ruler_suite(
    task_id: str,
    candidates: dict[str, AdapterDict],
    oracles: list[AdapterDict],
    train_pool: dict[str, AdapterDict],
    train_mean_rank: int | None = None,
) -> dict[str, RulerReport]:
    """Always include mandatory zero_lora and train_mean reference rows alongside candidates (CC #964)."""
    zero_ad = zero_like_adapter(oracles[0])
    tr_mean = mean_topk_adapters(list(train_pool.values()), target_rank=train_mean_rank)
    all_cands: dict[str, AdapterDict] = {"zero_lora": zero_ad, "train_mean": tr_mean}
    all_cands.update(candidates)
    return {
        name: evaluate_retraining_ruler(task_id, ad, oracles, train_pool)
        for name, ad in all_cands.items()
    }

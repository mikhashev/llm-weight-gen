"""Retraining Ruler ('линейка повторного обучения', CC #958) for anti-memorization auditing."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
from .baselines import nearest_neighbor_delta_w
from .canonical_svd import adapter_delta_w_cosine, adapter_delta_w_frobenius_distance
from .io_safetensors import AdapterDict


@dataclass
class RulerReport:
    task_id: str
    n_oracles: int
    oracle_pairwise_dist_mean: float
    oracle_pairwise_dist_min: float
    oracle_pairwise_cos_mean: float
    oracle_to_train_min_dist_mean: float
    oracle_to_train_max_cos_mean: float
    cand_to_oracle_dist_mean: float
    cand_to_oracle_dist_min: float
    cand_to_oracle_cos_mean: float
    cand_to_train_min_dist: float
    cand_to_train_max_cos: float
    cand_nearest_train_id: str
    ruler_dist_ratio: float           # cand_to_oracle_mean / oracle_pairwise_mean (<= ~1.0 is oracle-grade)
    train_proximity_ratio: float      # cand_to_train_min / oracle_to_train_min_mean (< 0.85 flags memorization)
    memorization_alarm: bool

    def to_dict(self) -> dict:
        return asdict(self)


def evaluate_retraining_ruler(
    task_id: str,
    candidate: AdapterDict,
    oracles: list[AdapterDict],
    train_pool: dict[str, AdapterDict],
    mem_ratio_thresh: float = 0.85,
    mem_cos_thresh: float = 0.90,
) -> RulerReport:
    """Compare candidate against R >= 3 independent held-out oracle LoRAs and the full train pool in ΔW."""
    if len(oracles) < 2:
        raise ValueError(f"Retraining ruler requires at least 2 independent oracles (recommended R >= 3), got {len(oracles)}")

    # 1. Natural solution-to-solution distance among independent retrainings of the SAME held-out style/task
    o_dists, o_coss = [], []
    for i in range(len(oracles)):
        for j in range(i + 1, len(oracles)):
            o_dists.append(adapter_delta_w_frobenius_distance(oracles[i], oracles[j]))
            o_coss.append(adapter_delta_w_cosine(oracles[i], oracles[j]))

    # 2. Natural distance of genuine held-out oracles to the training pool
    o_tr_dists, o_tr_coss = [], []
    for o in oracles:
        _, d_tr, c_tr = nearest_neighbor_delta_w(o, train_pool)
        o_tr_dists.append(d_tr)
        o_tr_coss.append(c_tr)

    # 3. Candidate distance to held-out oracles vs training pool
    c_o_dists = [adapter_delta_w_frobenius_distance(candidate, o) for o in oracles]
    c_o_coss = [adapter_delta_w_cosine(candidate, o) for o in oracles]
    nn_id, c_tr_dist, c_tr_cos = nearest_neighbor_delta_w(candidate, train_pool)

    o_pair_mean = float(np.mean(o_dists))
    o_tr_mean = float(np.mean(o_tr_dists))
    c_o_mean = float(np.mean(c_o_dists))

    ruler_ratio = c_o_mean / max(o_pair_mean, 1e-12)
    train_prox = c_tr_dist / max(o_tr_mean, 1e-12)
    mem_alarm = bool(
        (train_prox < mem_ratio_thresh and c_tr_dist < min(c_o_dists))
        or (c_tr_cos >= mem_cos_thresh and c_tr_cos > max(c_o_coss))
    )

    return RulerReport(
        task_id=task_id,
        n_oracles=len(oracles),
        oracle_pairwise_dist_mean=round(o_pair_mean, 6),
        oracle_pairwise_dist_min=round(float(np.min(o_dists)), 6),
        oracle_pairwise_cos_mean=round(float(np.mean(o_coss)), 6),
        oracle_to_train_min_dist_mean=round(o_tr_mean, 6),
        oracle_to_train_max_cos_mean=round(float(np.mean(o_tr_coss)), 6),
        cand_to_oracle_dist_mean=round(c_o_mean, 6),
        cand_to_oracle_dist_min=round(float(np.min(c_o_dists)), 6),
        cand_to_oracle_cos_mean=round(float(np.mean(c_o_coss)), 6),
        cand_to_train_min_dist=round(c_tr_dist, 6),
        cand_to_train_max_cos=round(c_tr_cos, 6),
        cand_nearest_train_id=nn_id,
        ruler_dist_ratio=round(ruler_ratio, 4),
        train_proximity_ratio=round(train_prox, 4),
        memorization_alarm=mem_alarm,
    )

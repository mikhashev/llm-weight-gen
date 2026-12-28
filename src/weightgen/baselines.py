"""Stage 0 anti-memorization baselines (Zeng et al. arXiv:2506.07998 & CC #958)."""
from __future__ import annotations

import numpy as np
from .canonical_svd import (
    adapter_delta_w_cosine,
    adapter_delta_w_frobenius_distance,
    canonicalize_lora,
)
from .io_safetensors import AdapterDict


def scale_adapter(adapter: AdapterDict, factor: float) -> AdapterDict:
    """Return a copy of adapter with ΔW scaled by factor (for validation-tuned retrieval strength)."""
    f = float(factor)
    return {mod: (B, A, float(scale) * f) for mod, (B, A, scale) in adapter.items()}


def prompt_retrieval_baseline(
    query_emb: np.ndarray,
    train_embs: dict[str, np.ndarray],
    train_pool: dict[str, AdapterDict],
    top_k: int = 1,
    scale: float = 1.0,
    target_rank: int | None = None,
) -> tuple[AdapterDict, list[tuple[str, float]]]:
    """Deployable prompt-retrieval baseline (uses ONLY query description + training pool, zero oracle access).

    Retrieves top_k training adapters by prompt embedding cosine, averages them (for top_k > 1),
    and scales the resulting ΔW by validation-tuned `scale`.
    """
    neighbors = nearest_neighbor_prompt(query_emb, train_embs, top_k=top_k)
    if not neighbors:
        raise ValueError("train_embs must be non-empty for prompt_retrieval_baseline")
    if len(neighbors) == 1:
        ad = scale_adapter(train_pool[neighbors[0][0]], scale)
    else:
        ad = scale_adapter(
            mean_topk_adapters([train_pool[rid] for rid, _ in neighbors], target_rank=target_rank),
            scale,
        )
    return ad, neighbors


def nearest_neighbor_delta_w(
    query: AdapterDict,
    train_pool: dict[str, AdapterDict],
) -> tuple[str, float, float]:
    """Return (best_id, min_frob_dist, max_cos) in global ΔW = BA space without materializing matrices."""
    best_id = ""
    best_dist = float("inf")
    best_cos = -1.0
    for rid, ad in train_pool.items():
        d = adapter_delta_w_frobenius_distance(query, ad)
        if d < best_dist:
            best_dist = d
            best_id = rid
            best_cos = adapter_delta_w_cosine(query, ad)
    return best_id, best_dist, best_cos


def nearest_neighbor_prompt(
    query_emb: np.ndarray,
    train_embs: dict[str, np.ndarray],
    top_k: int = 1,
) -> list[tuple[str, float]]:
    """Return top_k (repo_id, cosine_sim) sorted descending by prompt/description embedding cosine."""
    q = np.asarray(query_emb, dtype=np.float64)
    qn = float(np.linalg.norm(q))
    scored: list[tuple[str, float]] = []
    for rid, emb in train_embs.items():
        v = np.asarray(emb, dtype=np.float64)
        vn = float(np.linalg.norm(v))
        cos = float(np.dot(q, v) / (qn * vn)) if (qn > 1e-12 and vn > 1e-12) else 0.0
        scored.append((rid, cos))
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


def noisy_copy_baseline(
    adapter: AdapterDict,
    sigma_rel: float,
    rng: np.random.Generator,
) -> AdapterDict:
    """Perturb a training LoRA with relative Gaussian noise (Zeng et al. killer baseline)."""
    out: AdapterDict = {}
    for mod, (B, A, scale) in adapter.items():
        B_f = np.asarray(B, dtype=np.float32)
        A_f = np.asarray(A, dtype=np.float32)
        std_b = float(np.std(B_f)) if B_f.size else 0.0
        std_a = float(np.std(A_f)) if A_f.size else 0.0
        Bn = B_f + rng.normal(0.0, sigma_rel * max(std_b, 1e-8), size=B_f.shape).astype(np.float32)
        An = A_f + rng.normal(0.0, sigma_rel * max(std_a, 1e-8), size=A_f.shape).astype(np.float32)
        out[mod] = (Bn, An, scale)
    return out


def calibrated_noisy_copy_baseline(
    adapter: AdapterDict,
    target_delta_w_dist: float,
    rng: np.random.Generator,
    n_iters: int = 22,
) -> tuple[AdapterDict, float, float]:
    """Calibrate sigma_rel by binary search so ||ΔW(noisy) - ΔW(adapter)||_F == target_delta_w_dist (CC #964, Zeng et al.).

    Returns (noisy_adapter, calibrated_sigma_rel, achieved_dist).
    """
    if target_delta_w_dist <= 0.0:
        return adapter, 0.0, 0.0
    # Fix unit noise draws so distance is strictly monotonic in sigma_rel
    noise_draws = {
        mod: (
            rng.standard_normal(B.shape).astype(np.float32),
            rng.standard_normal(A.shape).astype(np.float32),
            max(float(np.std(B)), 1e-8),
            max(float(np.std(A)), 1e-8),
        )
        for mod, (B, A, _) in adapter.items()
    }

    def _build(sig: float) -> AdapterDict:
        return {
            mod: (
                np.asarray(B, dtype=np.float32) + (sig * sb) * nb,
                np.asarray(A, dtype=np.float32) + (sig * sa) * na,
                scale,
            )
            for mod, (B, A, scale) in adapter.items()
            for nb, na, sb, sa in (noise_draws[mod],)
        }

    lo, hi = 0.0, 0.1
    while adapter_delta_w_frobenius_distance(_build(hi), adapter) < target_delta_w_dist and hi < 1e4:
        hi *= 2.0
    for _ in range(n_iters):
        mid = 0.5 * (lo + hi)
        if adapter_delta_w_frobenius_distance(_build(mid), adapter) < target_delta_w_dist:
            lo = mid
        else:
            hi = mid
    sig = 0.5 * (lo + hi)
    cand = _build(sig)
    return cand, float(sig), adapter_delta_w_frobenius_distance(cand, adapter)


def mean_topk_adapters(
    adapters: list[AdapterDict],
    weights: list[float] | None = None,
    target_rank: int | None = None,
) -> AdapterDict:
    """Exact rank-r Frobenius-optimal average of sum_i w_i * ΔW_i via block-concat + thin-QR SVD."""
    if not adapters:
        raise ValueError("adapters must be non-empty")
    ws = [1.0 / len(adapters)] * len(adapters) if weights is None else list(weights)
    if len(ws) != len(adapters):
        raise ValueError("weights length mismatch")

    common_mods = sorted(set.intersection(*(set(a.keys()) for a in adapters)))
    out: AdapterDict = {}
    for mod in common_mods:
        r0 = adapters[0][mod][0].shape[1]
        r_out = r0 if target_rank is None else int(target_rank)
        B_parts, A_parts = [], []
        for ad, w in zip(adapters, ws):
            B, A, sc = ad[mod]
            eff = float(w) * float(sc)
            if abs(eff) < 1e-15:
                continue
            sgn = 1.0 if eff >= 0.0 else -1.0
            mag = np.sqrt(abs(eff))
            B_parts.append((sgn * mag) * np.asarray(B, dtype=np.float64))
            A_parts.append(mag * np.asarray(A, dtype=np.float64))
        if not B_parts:
            d_out, _ = adapters[0][mod][0].shape
            _, d_in = adapters[0][mod][1].shape
            out[mod] = (np.zeros((d_out, r_out), np.float32), np.zeros((r_out, d_in), np.float32), 1.0)
            continue
        B_cat = np.concatenate(B_parts, axis=1)
        A_cat = np.concatenate(A_parts, axis=0)
        B_can, A_can, _ = canonicalize_lora(B_cat, A_cat, alpha=None, target_rank=r_out)
        out[mod] = (B_can, A_can, 1.0)
    return out

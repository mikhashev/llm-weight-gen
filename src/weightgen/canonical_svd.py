"""Thin-QR + SVD canonicalization and trace-exact ΔW metrics for LoRA (B, A).

Gauge invariance properties:
- Exact on ΔW = scale * B @ A (up to float32 rounding ~1e-7) for any invertible R in GL(r).
- Unique in factor space (B_can, A_can) whenever all active singular values are simple (distinct).
- When singular values are repeated or nearly equal within a block (diag.is_degenerate == True,
  diag.degenerate_blocks non-empty), the singular subspace retains an intrinsic O(m) orthogonal
  rotation freedom; downstream codecs should therefore evaluate/train in ΔW or functional space.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class CanonicalDiagnostics:
    effective_rank: int
    min_rel_gap: float
    rel_gaps: list[float]
    degenerate_blocks: list[tuple[int, int]] = field(default_factory=list)
    is_degenerate: bool = False


def canonicalize_lora(
    B: np.ndarray,
    A: np.ndarray,
    alpha: float | None = None,
    target_rank: int | None = None,
    eps: float = 1e-12,
    degen_tol: float = 1e-5,
    return_diag: bool = False,
):
    """Return canonical (B_can, A_can, S[, diag]) with B_can @ A_can == (alpha/r) * B @ A.

    Factor uniqueness holds when singular values are simple; repeated/near-repeated singular
    values are reported via diag.degenerate_blocks and diag.is_degenerate.
    """
    B64 = np.asarray(B, dtype=np.float64)
    A64 = np.asarray(A, dtype=np.float64)
    if B64.ndim != 2 or A64.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got B={B64.shape}, A={A64.shape}")
    d_out, r = B64.shape
    r_a, d_in = A64.shape
    if r != r_a:
        raise ValueError(f"Rank mismatch: B={B64.shape}, A={A64.shape}")

    scale = 1.0 if alpha is None else float(alpha) / float(r)
    r_out = r if target_rank is None else int(target_rank)

    Q_b, R_b = np.linalg.qr(B64, mode="reduced")
    Q_a, R_a = np.linalg.qr(A64.T, mode="reduced")

    core = scale * (R_b @ R_a.T)
    U_c, S, Vt_c = np.linalg.svd(core, full_matrices=False)
    U = Q_b @ U_c
    V = Q_a @ Vt_c.T

    k = min(len(S), r_out)
    U = U[:, :k].copy()
    V = V[:, :k].copy()
    S = S[:k].copy()

    eff_rank = 0
    for j in range(k):
        if S[j] <= eps:
            S[j] = 0.0
            U[:, j] = 0.0
            V[:, j] = 0.0
            continue
        eff_rank += 1
        idx = int(np.argmax(np.abs(U[:, j])))
        if U[idx, j] < 0.0:
            U[:, j] = -U[:, j]
            V[:, j] = -V[:, j]

    # Log full adjacent relative singular-value gaps (s_i - s_{i+1}) / s_i without hardcoded cutoff (CC #960)
    rel_gaps: list[float] = []
    for j in range(eff_rank - 1):
        rel_gaps.append(float((S[j] - S[j + 1]) / max(S[j], eps)))
    min_rel_gap = min(rel_gaps) if rel_gaps else float("inf")

    # Identify contiguous degenerate/near-degenerate blocks where O(m) rotational freedom remains
    degenerate_blocks: list[tuple[int, int]] = []
    j = 0
    while j < eff_rank - 1:
        if rel_gaps[j] < degen_tol:
            start = j
            while j < eff_rank - 1 and rel_gaps[j] < degen_tol:
                j += 1
            degenerate_blocks.append((start, j + 1))
        else:
            j += 1
    is_degenerate = len(degenerate_blocks) > 0

    sqrt_s = np.sqrt(np.maximum(S, 0.0))
    B_can = np.zeros((d_out, r_out), dtype=np.float32)
    A_can = np.zeros((r_out, d_in), dtype=np.float32)
    S_out = np.zeros((r_out,), dtype=np.float32)

    B_can[:, :k] = (U * sqrt_s[None, :]).astype(np.float32)
    A_can[:k, :] = (V * sqrt_s[None, :]).T.astype(np.float32)
    S_out[:k] = S.astype(np.float32)

    if return_diag:
        return B_can, A_can, S_out, CanonicalDiagnostics(eff_rank, min_rel_gap, rel_gaps, degenerate_blocks, is_degenerate)
    return B_can, A_can, S_out


def delta_w_inner_product(
    B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray,
    scale1: float = 1.0, scale2: float = 1.0,
) -> float:
    """Exact Frobenius inner product <s1*B1@A1, s2*B2@A2>_F in O((d_out+d_in)*r^2) via trace trick."""
    G_b = np.asarray(B1, dtype=np.float64).T @ np.asarray(B2, dtype=np.float64)
    G_a = np.asarray(A2, dtype=np.float64) @ np.asarray(A1, dtype=np.float64).T
    return float(scale1 * scale2 * np.sum(G_b * G_a.T))


def delta_w_frobenius_distance(
    B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray,
    scale1: float = 1.0, scale2: float = 1.0,
) -> float:
    """Exact ||s1*B1@A1 - s2*B2@A2||_F without materializing d_out x d_in."""
    n1_sq = delta_w_inner_product(B1, A1, B1, A1, scale1, scale1)
    n2_sq = delta_w_inner_product(B2, A2, B2, A2, scale2, scale2)
    cross = delta_w_inner_product(B1, A1, B2, A2, scale1, scale2)
    return float(np.sqrt(max(0.0, n1_sq + n2_sq - 2.0 * cross)))


def delta_w_cosine(
    B1: np.ndarray, A1: np.ndarray, B2: np.ndarray, A2: np.ndarray,
    scale1: float = 1.0, scale2: float = 1.0, eps: float = 1e-12,
) -> float:
    """Exact cosine similarity in ΔW = BA space without materializing d_out x d_in."""
    n1 = np.sqrt(max(0.0, delta_w_inner_product(B1, A1, B1, A1, scale1, scale1)))
    n2 = np.sqrt(max(0.0, delta_w_inner_product(B2, A2, B2, A2, scale2, scale2)))
    if n1 <= eps or n2 <= eps:
        return 0.0
    return float(delta_w_inner_product(B1, A1, B2, A2, scale1, scale2) / (n1 * n2))


def adapter_delta_w_inner_product(
    adapter1: dict[str, tuple[np.ndarray, np.ndarray, float]],
    adapter2: dict[str, tuple[np.ndarray, np.ndarray, float]],
) -> float:
    """Global Frobenius inner product summed across all shared LoRA modules (CC #960)."""
    total = 0.0
    for mod in set(adapter1) & set(adapter2):
        B1, A1, s1 = adapter1[mod]
        B2, A2, s2 = adapter2[mod]
        total += delta_w_inner_product(B1, A1, B2, A2, s1, s2)
    return float(total)


def adapter_delta_w_frobenius_distance(
    adapter1: dict[str, tuple[np.ndarray, np.ndarray, float]],
    adapter2: dict[str, tuple[np.ndarray, np.ndarray, float]],
) -> float:
    """Global ||ΔW_1 - ΔW_2||_F across all modules (used by retraining ruler & ΔW-NN)."""
    n1_sq = adapter_delta_w_inner_product(adapter1, adapter1)
    n2_sq = adapter_delta_w_inner_product(adapter2, adapter2)
    cross = adapter_delta_w_inner_product(adapter1, adapter2)
    return float(np.sqrt(max(0.0, n1_sq + n2_sq - 2.0 * cross)))


def adapter_delta_w_cosine(
    adapter1: dict[str, tuple[np.ndarray, np.ndarray, float]],
    adapter2: dict[str, tuple[np.ndarray, np.ndarray, float]],
    eps: float = 1e-12,
) -> float:
    """Global ΔW cosine across all modules: sum_m <ΔW_1m, ΔW_2m> / (||ΔW_1||_F ||ΔW_2||_F)."""
    n1 = np.sqrt(max(0.0, adapter_delta_w_inner_product(adapter1, adapter1)))
    n2 = np.sqrt(max(0.0, adapter_delta_w_inner_product(adapter2, adapter2)))
    if n1 <= eps or n2 <= eps:
        return 0.0
    return float(adapter_delta_w_inner_product(adapter1, adapter2) / (n1 * n2))

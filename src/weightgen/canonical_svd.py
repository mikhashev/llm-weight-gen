"""Gauge-invariant thin-QR + SVD canonicalization and trace-exact ΔW metrics for LoRA (B, A)."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class CanonicalDiagnostics:
    effective_rank: int
    min_rel_gap: float
    degenerate_pairs: list[tuple[int, int, float]]


def canonicalize_lora(
    B: np.ndarray,
    A: np.ndarray,
    alpha: float | None = None,
    target_rank: int | None = None,
    eps: float = 1e-12,
    gap_tol: float = 1e-3,
    return_diag: bool = False,
):
    """Return gauge-invariant (B_can, A_can, S[, diag]) with B_can @ A_can == (alpha/r) * B @ A."""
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

    # Measure singular-value gaps: degenerate s_i ~= s_{i+1} retains residual 2D subspace rotation (CC #958)
    deg_pairs: list[tuple[int, int, float]] = []
    min_rel_gap = float("inf")
    for j in range(eff_rank - 1):
        rel_gap = float((S[j] - S[j + 1]) / max(S[j], eps))
        if rel_gap < min_rel_gap:
            min_rel_gap = rel_gap
        if rel_gap < gap_tol:
            deg_pairs.append((j, j + 1, rel_gap))
    if eff_rank < 2:
        min_rel_gap = float("inf")

    sqrt_s = np.sqrt(np.maximum(S, 0.0))
    B_can = np.zeros((d_out, r_out), dtype=np.float32)
    A_can = np.zeros((r_out, d_in), dtype=np.float32)
    S_out = np.zeros((r_out,), dtype=np.float32)

    B_can[:, :k] = (U * sqrt_s[None, :]).astype(np.float32)
    A_can[:k, :] = (V * sqrt_s[None, :]).T.astype(np.float32)
    S_out[:k] = S.astype(np.float32)

    if return_diag:
        return B_can, A_can, S_out, CanonicalDiagnostics(eff_rank, min_rel_gap, deg_pairs)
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

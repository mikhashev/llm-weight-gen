"""Gauge-invariant thin-QR + SVD canonicalization for LoRA (B, A) adapters."""
from __future__ import annotations

import numpy as np


def canonicalize_lora(
    B: np.ndarray,
    A: np.ndarray,
    alpha: float | None = None,
    target_rank: int | None = None,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return gauge-invariant (B_can, A_can, S) with B_can @ A_can == (alpha/r) * B @ A in O((d_out+d_in)*r^2)."""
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

    for j in range(k):
        if S[j] <= eps:
            S[j] = 0.0
            U[:, j] = 0.0
            V[:, j] = 0.0
            continue
        idx = int(np.argmax(np.abs(U[:, j])))
        if U[idx, j] < 0.0:
            U[:, j] = -U[:, j]
            V[:, j] = -V[:, j]

    sqrt_s = np.sqrt(np.maximum(S, 0.0))
    B_can = np.zeros((d_out, r_out), dtype=np.float32)
    A_can = np.zeros((r_out, d_in), dtype=np.float32)
    S_out = np.zeros((r_out,), dtype=np.float32)

    B_can[:, :k] = (U * sqrt_s[None, :]).astype(np.float32)
    A_can[:k, :] = (V * sqrt_s[None, :]).T.astype(np.float32)
    S_out[:k] = S.astype(np.float32)
    return B_can, A_can, S_out

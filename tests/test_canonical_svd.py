import numpy as np
from weightgen.canonical_svd import (
    canonicalize_lora,
    delta_w_cosine,
    delta_w_frobenius_distance,
    delta_w_inner_product,
)
from weightgen.manifest import AdapterRecord, verify_split_disjointness


def test_canonical_svd_reconstruction_and_gauge_invariance():
    rng = np.random.default_rng(42)
    d_out, d_in, r = 128, 96, 16
    B = rng.standard_normal((d_out, r)).astype(np.float32) * 0.05
    A = rng.standard_normal((r, d_in)).astype(np.float32) * 0.05
    alpha = 32.0

    R = rng.standard_normal((r, r)) + 3.0 * np.eye(r)
    R_inv = np.linalg.inv(R)
    B_rot = (B @ R).astype(np.float64)
    A_rot = (R_inv @ A).astype(np.float64)

    B1, A1, S1, diag1 = canonicalize_lora(B, A, alpha=alpha, return_diag=True)
    B2, A2, S2 = canonicalize_lora(B_rot, A_rot, alpha=alpha)

    dW_ref = (alpha / r) * (B.astype(np.float64) @ A.astype(np.float64))
    dW_1 = B1.astype(np.float64) @ A1.astype(np.float64)
    rel_err = np.linalg.norm(dW_1 - dW_ref) / np.linalg.norm(dW_ref)
    assert rel_err < 1e-5, f"Reconstruction error too large: {rel_err}"
    assert diag1.effective_rank == r and diag1.min_rel_gap > 0.0 and len(diag1.degenerate_pairs) == 0

    assert np.max(np.abs(S1 - S2)) < 1e-5
    assert np.max(np.abs(B1 - B2)) < 1e-4
    assert np.max(np.abs(A1 - A2)) < 1e-4


def test_singular_value_degeneracy_logging():
    # Construct exact repeated singular values s_0 == s_1 == 2.0
    U = np.eye(16, 4)
    V = np.eye(12, 4)
    S_diag = np.diag([2.0, 2.0, 0.8, 0.2])
    B = U @ S_diag
    A = V.T
    _, _, _, diag = canonicalize_lora(B, A, return_diag=True, gap_tol=1e-3)
    assert diag.effective_rank == 4
    assert diag.min_rel_gap < 1e-6
    assert len(diag.degenerate_pairs) == 1 and diag.degenerate_pairs[0][:2] == (0, 1)


def test_trace_delta_w_metrics_match_materialized():
    rng = np.random.default_rng(123)
    B1, A1 = rng.standard_normal((64, 8)), rng.standard_normal((8, 48))
    B2, A2 = rng.standard_normal((64, 16)), rng.standard_normal((16, 48))
    s1, s2 = 2.0, 0.5
    dW1 = s1 * (B1 @ A1)
    dW2 = s2 * (B2 @ A2)

    ip_tr = delta_w_inner_product(B1, A1, B2, A2, s1, s2)
    ip_ref = float(np.sum(dW1 * dW2))
    assert abs(ip_tr - ip_ref) / max(1.0, abs(ip_ref)) < 1e-12

    dist_tr = delta_w_frobenius_distance(B1, A1, B2, A2, s1, s2)
    dist_ref = float(np.linalg.norm(dW1 - dW2))
    assert abs(dist_tr - dist_ref) / dist_ref < 1e-12

    cos_tr = delta_w_cosine(B1, A1, B2, A2, s1, s2)
    cos_ref = float(np.sum(dW1 * dW2) / (np.linalg.norm(dW1) * np.linalg.norm(dW2)))
    assert abs(cos_tr - cos_ref) < 1e-12


def test_rank_padding_and_zero_adapter():
    rng = np.random.default_rng(7)
    B = rng.standard_normal((64, 8)).astype(np.float32)
    A = rng.standard_normal((8, 48)).astype(np.float32)
    Bp, Ap, Sp = canonicalize_lora(B, A, alpha=16.0, target_rank=16)
    assert Bp.shape == (64, 16) and Ap.shape == (16, 48) and Sp.shape == (16,)
    assert np.allclose(Sp[8:], 0.0) and np.allclose(Bp[:, 8:], 0.0) and np.allclose(Ap[8:, :], 0.0)

    Bz, Az, Sz = canonicalize_lora(np.zeros((32, 4)), np.zeros((4, 32)))
    assert np.all(Bz == 0.0) and np.all(Az == 0.0) and np.all(Sz == 0.0)


def test_split_disjointness_catches_all_leaks():
    r1 = AdapterRecord("org1/a", "rev1", "base", "apache-2.0", "org1", "taskA", 16, 32.0, ["q_proj"], "sha1", ["dsA"], lineage_group="lin1")
    r2 = AdapterRecord("org2/b", "rev1", "base", "apache-2.0", "org2", "taskB", 16, 32.0, ["q_proj"], "sha2", ["dsB"], lineage_group="lin2")
    r_fam = AdapterRecord("org3/c", "rev1", "base", "apache-2.0", "org3", "taskA", 16, 32.0, ["q_proj"], "sha3", ["dsA"], lineage_group="lin3")
    r_auth = AdapterRecord("org1/d", "rev1", "base", "apache-2.0", "org1", "taskC", 16, 32.0, ["q_proj"], "sha4", ["dsC"], lineage_group="lin4")
    r_lin = AdapterRecord("org4/e", "rev1", "base", "apache-2.0", "org4", "taskD", 16, 32.0, ["q_proj"], "sha5", ["dsD"], lineage_group="lin1")

    assert verify_split_disjointness([r1, r2], {"train": ["org1/a"], "test": ["org2/b"]}) == {"train": 1, "test": 1}

    for rec, expected_msg in [
        (r_fam, "Task-family leak"),
        (r_auth, "Author leak"),
        (r_lin, "Lineage leak"),
    ]:
        try:
            verify_split_disjointness([r1, rec], {"train": ["org1/a"], "test": [rec.repo_id]})
            raise AssertionError(f"Expected {expected_msg}")
        except AssertionError as e:
            assert expected_msg in str(e), str(e)

    # Near-duplicate ΔW cosine leak
    try:
        verify_split_disjointness(
            [r1, r2], {"train": ["org1/a"], "test": ["org2/b"]},
            delta_w_cos_fn=lambda a, b: 0.992, near_dup_cos_thresh=0.98,
        )
        raise AssertionError("Expected near-duplicate ΔW leak")
    except AssertionError as e:
        assert "Near-duplicate" in str(e)


if __name__ == "__main__":
    test_canonical_svd_reconstruction_and_gauge_invariance()
    test_singular_value_degeneracy_logging()
    test_trace_delta_w_metrics_match_materialized()
    test_rank_padding_and_zero_adapter()
    test_split_disjointness_catches_all_leaks()
    print("ALL_WEIGHTGEN_TESTS_PASSED")

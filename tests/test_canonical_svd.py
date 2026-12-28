import numpy as np
from weightgen.canonical_svd import (
    adapter_delta_w_cosine,
    adapter_delta_w_frobenius_distance,
    adapter_delta_w_inner_product,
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
    assert diag1.effective_rank == r and diag1.min_rel_gap > 0.0 and len(diag1.rel_gaps) == r - 1

    assert np.max(np.abs(S1 - S2)) < 1e-5
    assert np.max(np.abs(B1 - B2)) < 1e-4
    assert np.max(np.abs(A1 - A2)) < 1e-4


def test_singular_value_degeneracy_logging():
    U = np.eye(16, 4)
    V = np.eye(12, 4)
    S_diag = np.diag([2.0, 2.0, 0.8, 0.2])
    B = U @ S_diag
    A = V.T
    _, _, _, diag = canonicalize_lora(B, A, return_diag=True)
    assert diag.effective_rank == 4
    assert len(diag.rel_gaps) == 3
    assert diag.min_rel_gap < 1e-6 and diag.rel_gaps[0] < 1e-6 and diag.rel_gaps[1] > 0.5
    assert diag.is_degenerate is True and diag.degenerate_blocks == [(0, 2)]


def test_degenerate_svd_identity_rotation_regression():
    """Regression test from external review (Section 3.1): identical ΔW = I_r under orthogonal factor
    rotation preserves ΔW exactly (<1e-6) while flagging the degenerate O(r) subspace block.
    """
    r = 4
    B1 = np.eye(16, r, dtype=np.float64)
    A1 = np.eye(r, 12, dtype=np.float64)
    theta = 0.7
    Q = np.eye(r, dtype=np.float64)
    Q[0, 0] = np.cos(theta)
    Q[0, 1] = -np.sin(theta)
    Q[1, 0] = np.sin(theta)
    Q[1, 1] = np.cos(theta)
    B2 = B1 @ Q
    A2 = Q.T @ A1

    Bc1, Ac1, S1, d1 = canonicalize_lora(B1, A1, return_diag=True)
    Bc2, Ac2, S2, d2 = canonicalize_lora(B2, A2, return_diag=True)

    delta_diff = float(np.linalg.norm((Bc1 @ Ac1) - (Bc2 @ Ac2)))
    assert delta_diff < 1e-6, f"ΔW must remain invariant even in degenerate SVD: {delta_diff}"
    assert np.max(np.abs(S1 - S2)) < 1e-6
    assert d1.is_degenerate is True and d1.degenerate_blocks == [(0, r)]
    assert d2.is_degenerate is True and d2.degenerate_blocks == [(0, r)]


def test_adapter_global_delta_w_metrics():
    rng = np.random.default_rng(77)
    ad1 = {
        "q_proj": (rng.standard_normal((32, 8)), rng.standard_normal((8, 32)), 2.0),
        "v_proj": (rng.standard_normal((64, 8)), rng.standard_normal((8, 32)), 2.0),
    }
    ad2 = {
        "q_proj": (rng.standard_normal((32, 16)), rng.standard_normal((16, 32)), 1.0),
        "v_proj": (rng.standard_normal((64, 16)), rng.standard_normal((16, 32)), 1.0),
    }
    vec1 = np.concatenate([(s * (B @ A)).ravel() for _, (B, A, s) in sorted(ad1.items())])
    vec2 = np.concatenate([(s * (B @ A)).ravel() for _, (B, A, s) in sorted(ad2.items())])
    assert abs(adapter_delta_w_inner_product(ad1, ad2) - float(np.dot(vec1, vec2))) < 1e-10
    assert abs(adapter_delta_w_frobenius_distance(ad1, ad2) - float(np.linalg.norm(vec1 - vec2))) < 1e-10
    cos_ref = float(np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2)))
    assert abs(adapter_delta_w_cosine(ad1, ad2) - cos_ref) < 1e-12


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


    # Self-trained LoRAs leave author="" and separate via lineage_group + task_family without false positive (CC #960)
    self_tr = AdapterRecord("self/style1_r0", "local", "sd15", "mit", "", "watercolor", 16, 16.0, ["to_q"], "sha_s1", ["style1"], lineage_group="style1")
    self_te = AdapterRecord("self/style2_r0", "local", "sd15", "mit", "", "woodcut", 16, 16.0, ["to_q"], "sha_s2", ["style2"], lineage_group="style2")
    counts, audit = verify_split_disjointness([self_tr, self_te], {"train": ["self/style1_r0"], "test": ["self/style2_r0"]}, return_audit=True)
    assert counts == {"train": 1, "test": 1}
    assert audit["unique_manifest_ids"] == "passed" and audit["delta_w_near_dup"] == "skipped"

    # Hard gate: duplicate manifest ID, duplicate split item, and missing required ΔW check must fail
    try:
        verify_split_disjointness([r1, r1], {"train": ["org1/a"]})
        raise AssertionError("Expected duplicate manifest repo_id failure")
    except AssertionError as e:
        assert "Duplicate repo_id in manifest" in str(e)

    try:
        verify_split_disjointness([r1, r2], {"train": ["org1/a", "org1/a"], "test": ["org2/b"]})
        raise AssertionError("Expected duplicate split item failure")
    except AssertionError as e:
        assert "Duplicate repo_id within split" in str(e)

    try:
        verify_split_disjointness([r1, r2], {"train": ["org1/a"], "test": ["org2/b"]}, require_delta_w_check=True)
        raise AssertionError("Expected required ΔW check failure")
    except AssertionError as e:
        assert "Required ΔW near-duplicate check" in str(e)


if __name__ == "__main__":
    test_canonical_svd_reconstruction_and_gauge_invariance()
    test_singular_value_degeneracy_logging()
    test_degenerate_svd_identity_rotation_regression()
    test_trace_delta_w_metrics_match_materialized()
    test_adapter_global_delta_w_metrics()
    test_rank_padding_and_zero_adapter()
    test_split_disjointness_catches_all_leaks()
    print("ALL_WEIGHTGEN_TESTS_PASSED")

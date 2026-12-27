import numpy as np
from weightgen.canonical_svd import canonicalize_lora
from weightgen.manifest import AdapterRecord, verify_split_disjointness


def test_canonical_svd_reconstruction_and_gauge_invariance():
    rng = np.random.default_rng(42)
    d_out, d_in, r = 128, 96, 16
    B = rng.standard_normal((d_out, r)).astype(np.float32) * 0.05
    A = rng.standard_normal((r, d_in)).astype(np.float32) * 0.05
    alpha = 32.0

    # Random invertible gauge transformation R in GL(r)
    R = rng.standard_normal((r, r)) + 3.0 * np.eye(r)
    R_inv = np.linalg.inv(R)
    B_rot = (B @ R).astype(np.float64)
    A_rot = (R_inv @ A).astype(np.float64)

    B1, A1, S1 = canonicalize_lora(B, A, alpha=alpha)
    B2, A2, S2 = canonicalize_lora(B_rot, A_rot, alpha=alpha)

    dW_ref = (alpha / r) * (B.astype(np.float64) @ A.astype(np.float64))
    dW_1 = B1.astype(np.float64) @ A1.astype(np.float64)
    rel_err = np.linalg.norm(dW_1 - dW_ref) / np.linalg.norm(dW_ref)
    assert rel_err < 1e-5, f"Reconstruction error too large: {rel_err}"

    # Gauge invariance: B1==B2, A1==A2, S1==S2 despite arbitrary GL(r) mixing
    assert np.max(np.abs(S1 - S2)) < 1e-5
    assert np.max(np.abs(B1 - B2)) < 1e-4
    assert np.max(np.abs(A1 - A2)) < 1e-4


def test_rank_padding_and_zero_adapter():
    rng = np.random.default_rng(7)
    B = rng.standard_normal((64, 8)).astype(np.float32)
    A = rng.standard_normal((8, 48)).astype(np.float32)
    Bp, Ap, Sp = canonicalize_lora(B, A, alpha=16.0, target_rank=16)
    assert Bp.shape == (64, 16) and Ap.shape == (16, 48) and Sp.shape == (16,)
    assert np.allclose(Sp[8:], 0.0)
    assert np.allclose(Bp[:, 8:], 0.0)
    assert np.allclose(Ap[8:, :], 0.0)

    Bz, Az, Sz = canonicalize_lora(np.zeros((32, 4)), np.zeros((4, 32)))
    assert np.all(Bz == 0.0) and np.all(Az == 0.0) and np.all(Sz == 0.0)


def test_split_disjointness_catches_leaks():
    r1 = AdapterRecord("org/a", "rev1", "Qwen/Qwen2.5-0.5B-Instruct", "apache-2.0", "org", "gsm8k", 16, 32.0, ["q_proj"], "sha1", ["gsm8k"])
    r2 = AdapterRecord("org/b", "rev1", "Qwen/Qwen2.5-0.5B-Instruct", "apache-2.0", "org", "arc", 16, 32.0, ["q_proj"], "sha2", ["arc"])
    r3 = AdapterRecord("org/c", "rev1", "Qwen/Qwen2.5-0.5B-Instruct", "apache-2.0", "org", "gsm8k", 16, 32.0, ["q_proj"], "sha3", ["gsm8k"])

    assert verify_split_disjointness([r1, r2], {"train": ["org/a"], "test": ["org/b"]}) == {"train": 1, "test": 1}
    try:
        verify_split_disjointness([r1, r3], {"train": ["org/a"], "test": ["org/c"]})
        raise AssertionError("Expected task-family leak to raise")
    except AssertionError as e:
        assert "Task-family leak" in str(e)


if __name__ == "__main__":
    test_canonical_svd_reconstruction_and_gauge_invariance()
    test_rank_padding_and_zero_adapter()
    test_split_disjointness_catches_leaks()
    print("ALL_WEIGHTGEN_TESTS_PASSED")

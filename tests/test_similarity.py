"""Cosine / CKA math sanity."""

import numpy as np

from loanword_probe.similarity import linear_cka, paired_cosine, similarity_sweep


def test_paired_cosine_identity_and_orthogonal():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    b = np.array([[2.0, 0.0], [3.0, 0.0]])
    cos = paired_cosine(a, b)
    assert np.isclose(cos[0], 1.0)
    assert np.isclose(cos[1], 0.0)


def test_cka_self_is_one():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 16))
    assert np.isclose(linear_cka(x, x), 1.0)


def test_cka_invariant_to_orthogonal_transform():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(60, 12))
    q, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    assert np.isclose(linear_cka(x, x @ q), 1.0, atol=1e-8)


def test_cka_independent_data_is_low():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(200, 10))
    y = rng.normal(size=(200, 10))
    assert linear_cka(x, y) < 0.2


def test_similarity_sweep_shapes():
    rng = np.random.default_rng(3)
    loan = rng.normal(size=(40, 3, 8))
    native = loan + 0.01 * rng.normal(size=(40, 3, 8))
    langs = ["fr"] * 20 + ["de"] * 20
    res = similarity_sweep(loan, native, langs, "mean")
    assert len(res.cosine_mean) == 3 and len(res.cka) == 3
    assert set(res.per_language_cosine) == {"fr", "de"}
    assert all(c > 0.95 for c in res.cosine_mean)  # near-identical inputs

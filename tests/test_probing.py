"""Probe logic on synthetic Gaussian activations."""

import numpy as np
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from loanword_probe.probing import (build_dataset, probe_sweep,
                                    subsample_balanced, language_control_probe)


def _make_synthetic(n_pairs=120, d=32, sep=0.0, seed=0):
    """loan/native [n, 2 layers, d]: layer 0 unseparable, layer 1 separated by
    `sep` along a random direction."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_pairs, d))
    noise = rng.normal(size=(n_pairs, d))
    direction = rng.normal(size=d)
    direction /= np.linalg.norm(direction)
    loan = np.stack([base, base + 0.1 * noise + sep * direction], axis=1)
    native = np.stack([base + 0.1 * rng.normal(size=(n_pairs, d)),
                       base + 0.1 * rng.normal(size=(n_pairs, d))], axis=1)
    langs = ["fr", "de", "es"][:3] * (n_pairs // 3) + ["fr"] * (n_pairs % 3)
    ids = [f"p{i}" for i in range(n_pairs)]
    return loan.astype(np.float32), native.astype(np.float32), langs, ids


def test_separable_layer_scores_high_unseparable_near_chance():
    loan, native, langs, ids = _make_synthetic(sep=3.0)
    res = probe_sweep(loan, native, langs, ids, "mean", n_splits=4,
                      run_shuffled_control=False)
    acc = res.accuracies
    assert acc[1] > 0.9, f"separated layer should probe high, got {acc[1]}"
    assert acc[0] < 0.65, f"unseparated layer should be near chance, got {acc[0]}"


def test_shuffled_control_near_chance():
    loan, native, langs, ids = _make_synthetic(sep=3.0)
    res = probe_sweep(loan, native, langs, ids, "mean", n_splits=4,
                      run_shuffled_control=True, shuffled_layers="peak")
    peak = int(np.argmax(res.accuracies))
    shuffled = res.layers[peak].shuffled_accuracy
    assert shuffled is not None and shuffled < 0.65


def test_pairs_never_split_across_folds():
    loan, native, langs, ids = _make_synthetic()
    X, y, l, groups = build_dataset(loan[:, 0], native[:, 0], langs, ids)
    strat = np.array([f"{a}|{b}" for a, b in zip(l, y)])
    cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=0)
    for tr, te in cv.split(X, strat, groups=groups):
        assert set(groups[tr]).isdisjoint(set(groups[te]))


def test_topk_ablation_reported():
    loan, native, langs, ids = _make_synthetic(sep=3.0)
    res = probe_sweep(loan, native, langs, ids, "mean", n_splits=4,
                      run_shuffled_control=False, topk_dims=(1, 8))
    peak = int(np.argmax(res.accuracies))
    assert set(res.layers[peak].topk_accuracy) == {"1", "8"}


def test_balanced_subsample_equalizes_languages():
    langs = ["de"] * 100 + ["fr"] * 20 + ["es"] * 30
    keep = subsample_balanced(langs, seed=0)
    kept = np.asarray(langs)[keep]
    counts = {l: int((kept == l).sum()) for l in set(langs)}
    assert counts == {"de": 20, "fr": 20, "es": 20}


def test_language_control_single_language_is_nan():
    loan, native, _, ids = _make_synthetic()
    langs = ["de"] * loan.shape[0]
    v = language_control_probe(loan, native, langs, ids, layer=0, n_splits=3)
    assert np.isnan(v)


def test_per_language_accuracy_keys():
    loan, native, langs, ids = _make_synthetic(sep=3.0)
    res = probe_sweep(loan, native, langs, ids, "mean", n_splits=4,
                      run_shuffled_control=False)
    assert set(res.layers[1].per_language_accuracy) == {"fr", "de", "es"}

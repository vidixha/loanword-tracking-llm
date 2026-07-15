"""Scenario classification heuristics."""

import numpy as np

from loanword_probe.analysis import classify_curve, span_length_confound_check


def test_scenario_a_rise_and_plateau():
    acc = np.array([0.52, 0.55, 0.70, 0.88, 0.90, 0.89])
    call = classify_curve(acc)
    assert call.scenario == "A"
    assert call.onset_layer is not None and 1 <= call.onset_layer <= 3
    assert call.peak_layer == 4


def test_scenario_b_null():
    acc = np.array([0.50, 0.52, 0.51, 0.49, 0.53])
    call = classify_curve(acc)
    assert call.scenario == "B"


def test_scenario_c_embedding_artifact():
    acc = np.array([0.85, 0.86, 0.90, 0.91])
    call = classify_curve(acc)
    assert call.scenario == "C"


def test_span_length_check():
    out = span_length_confound_check(np.array([2, 2, 3]), np.array([1, 2, 1]))
    assert out["mean_token_diff"] > 0
    assert 0 <= out["frac_pairs_equal_length"] <= 1

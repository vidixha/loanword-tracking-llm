"""Scenario classification and onset-layer analysis of probe curves.

Maps a layer-wise accuracy curve onto the pre-registered result patterns in
task.md. Heuristic thresholds are stated explicitly in the output so they can
be criticised; classification is a triage aid, not the result itself.

  A: near-chance early -> rise -> high plateau (the hoped-for pattern)
  B: near-chance everywhere (legitimate null)
  C: high accuracy already at the embedding layer (tokenization/frequency
     artifact warning — investigate before claiming anything)
  D: flagged separately per language via the subsampled comparison
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np

CHANCE = 0.5


@dataclass
class ScenarioCall:
    scenario: str
    embedding_accuracy: float
    peak_accuracy: float
    peak_layer: int
    onset_layer: int | None  # first layer at >= chance + 0.5*(peak - chance)
    thresholds: dict

    def to_dict(self) -> dict:
        return asdict(self)


def classify_curve(accuracies: np.ndarray,
                   high_threshold: float = 0.65,
                   embedding_artifact_threshold: float = 0.75) -> ScenarioCall:
    acc = np.asarray(accuracies, dtype=float)
    emb = float(acc[0])
    peak = float(acc.max())
    peak_layer = int(acc.argmax())

    onset = None
    if peak > CHANCE:
        cut = CHANCE + 0.5 * (peak - CHANCE)
        above = np.flatnonzero(acc >= cut)
        if above.size:
            onset = int(above[0])

    if emb >= embedding_artifact_threshold:
        scenario = "C"  # embedding-layer separability: artifact warning first
    elif peak < high_threshold:
        scenario = "B"  # stays near chance everywhere
    else:
        scenario = "A"
    return ScenarioCall(
        scenario=scenario, embedding_accuracy=emb, peak_accuracy=peak,
        peak_layer=peak_layer, onset_layer=onset,
        thresholds={"high": high_threshold,
                    "embedding_artifact": embedding_artifact_threshold},
    )


def span_length_confound_check(loan_n_tokens: np.ndarray,
                               native_n_tokens: np.ndarray) -> dict:
    """Loanwords and native words fragment differently; if span token counts
    are systematically different, part of any probe signal may be a length
    artifact (Scenario C flavour). Report the asymmetry so it lands in the
    results JSON next to the accuracy it contextualises."""
    diff = loan_n_tokens.astype(int) - native_n_tokens.astype(int)
    return {
        "loan_mean_tokens": float(np.mean(loan_n_tokens)),
        "native_mean_tokens": float(np.mean(native_n_tokens)),
        "mean_token_diff": float(diff.mean()),
        "frac_pairs_equal_length": float((diff == 0).mean()),
    }

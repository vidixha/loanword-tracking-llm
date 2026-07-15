"""Companion similarity metrics: paired cosine similarity and linear CKA.

Consistency check for the probe curve: matched loan/native activations should
be highly similar in early layers and diverge roughly where probe accuracy
rises (inverse-ish shape). Divergence here without probe signal, or vice
versa, flags something worth investigating before interpreting either.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np


@dataclass
class SimilarityResult:
    pooling: str
    cosine_mean: list[float] = field(default_factory=list)   # per layer
    cosine_std: list[float] = field(default_factory=list)
    cka: list[float] = field(default_factory=list)            # per layer
    per_language_cosine: dict[str, list[float]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def paired_cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity. a, b: [n, d] -> [n]."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    num = (a * b).sum(axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(den, 1e-12)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear CKA between two activation matrices [n, d] over matched items.

    Feature-space formulation (Kornblith et al. 2019, Eq. 5): centered Gram
    alignment, O(n * d^2) memory-free via cross-covariance norms.
    """
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    num = (xty ** 2).sum()
    den = np.sqrt(((x.T @ x) ** 2).sum() * ((y.T @ y) ** 2).sum())
    if den < 1e-12:
        return float("nan")
    return float(num / den)


def similarity_sweep(loan: np.ndarray, native: np.ndarray,
                     languages: list[str], pooling: str) -> SimilarityResult:
    """loan/native: [n, n_layers+1, d]."""
    res = SimilarityResult(pooling=pooling)
    langs = np.asarray(languages)
    uniq = list(np.unique(langs))
    per_lang: dict[str, list[float]] = {l: [] for l in uniq}
    for layer in range(loan.shape[1]):
        cos = paired_cosine(loan[:, layer], native[:, layer])
        res.cosine_mean.append(float(cos.mean()))
        res.cosine_std.append(float(cos.std()))
        res.cka.append(linear_cka(loan[:, layer], native[:, layer]))
        for l in uniq:
            per_lang[l].append(float(cos[langs == l].mean()))
    res.per_language_cosine = per_lang
    return res

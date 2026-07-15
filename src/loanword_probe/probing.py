"""Layer-wise linear probing of loanword vs. native status.

Design decisions (see task.md):

* Logistic-regression probe per layer on pooled target-span activations.
* The two members of a contrastive pair share almost their entire sentence, so
  they must NEVER be split across train/test — we group by ``pair_id``
  (StratifiedGroupKFold) or leakage would inflate accuracy.
* Folds are stratified by language so the probe cannot substitute "which
  language is this" for "loanword vs. native" through split imbalance; a
  language-prediction control probe quantifies any residual language signal.
* Controls: (a) shuffled-label probe (labels permuted within pair) gives the
  empirical chance floor; (b) top-k-coefficient retraining checks whether
  accuracy is carried by a handful of dimensions (spurious/tokenization
  artifact risk) vs. distributed signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class LayerProbeResult:
    layer: int
    accuracy: float
    accuracy_std: float
    per_language_accuracy: dict[str, float]
    shuffled_accuracy: float | None = None
    topk_accuracy: dict[str, float] = field(default_factory=dict)


@dataclass
class ProbeSweepResult:
    pooling: str
    n_pairs: int
    layers: list[LayerProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def accuracies(self) -> np.ndarray:
        return np.array([l.accuracy for l in self.layers])


def _make_probe(seed: int, C: float = 1.0) -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=2000, random_state=seed),
    )


def build_dataset(loan: np.ndarray, native: np.ndarray, languages: list[str],
                  pair_ids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stack per-layer activations into probe inputs.

    loan/native: [n_pairs, n_layers+1, d]. Returns X [2n, L, d], y [2n],
    langs [2n], groups [2n] (pair ids, so pairs stay together in splits).
    """
    X = np.concatenate([loan, native], axis=0).astype(np.float32)
    n = loan.shape[0]
    y = np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)])
    langs = np.array(list(languages) + list(languages))
    groups = np.array(list(pair_ids) + list(pair_ids))
    return X, y, langs, groups


def _cv_accuracy(X: np.ndarray, y: np.ndarray, langs: np.ndarray,
                 groups: np.ndarray, n_splits: int, seed: int,
                 ) -> tuple[float, float, dict[str, float]]:
    """Grouped, language-stratified CV accuracy with per-language breakdown."""
    # Stratify on language x label jointly so folds stay balanced on both.
    strat = np.array([f"{l}|{t}" for l, t in zip(langs, y)])
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_accs, lang_correct, lang_total = [], {}, {}
    for tr, te in cv.split(X, strat, groups=groups):
        clf = _make_probe(seed)
        clf.fit(X[tr], y[tr])
        pred = clf.predict(X[te])
        fold_accs.append(float((pred == y[te]).mean()))
        for lang in np.unique(langs[te]):
            m = langs[te] == lang
            lang_correct[lang] = lang_correct.get(lang, 0) + int((pred[m] == y[te][m]).sum())
            lang_total[lang] = lang_total.get(lang, 0) + int(m.sum())
    per_lang = {l: lang_correct[l] / lang_total[l] for l in lang_total}
    return float(np.mean(fold_accs)), float(np.std(fold_accs)), per_lang


def _shuffled_labels(y: np.ndarray, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    """Permute loan/native labels coherently within each pair (rows i and
    i+n_pairs are the same pair), preserving one-of-each structure."""
    flip = rng.random(n_pairs) < 0.5
    y_s = y.copy()
    y_s[:n_pairs][flip] = 0
    y_s[n_pairs:][flip] = 1
    return y_s


def probe_sweep(loan: np.ndarray, native: np.ndarray, languages: list[str],
                pair_ids: list[str], pooling: str, n_splits: int = 5,
                seed: int = 0, run_shuffled_control: bool = True,
                topk_dims: tuple[int, ...] = (), shuffled_layers: str = "peak",
                ) -> ProbeSweepResult:
    """Train one probe per layer; return accuracy curve + controls.

    shuffled_layers: 'all' runs the label-shuffle control at every layer,
    'peak' (default) only at the best layer — the control is expensive and its
    value is a global sanity floor.
    """
    X_all, y, langs, groups = build_dataset(loan, native, languages, pair_ids)
    n_layers = X_all.shape[1]
    n_pairs = loan.shape[0]
    rng = np.random.default_rng(seed)
    result = ProbeSweepResult(pooling=pooling, n_pairs=n_pairs)

    for layer in range(n_layers):
        acc, std, per_lang = _cv_accuracy(X_all[:, layer], y, langs, groups,
                                          n_splits, seed)
        result.layers.append(LayerProbeResult(
            layer=layer, accuracy=acc, accuracy_std=std,
            per_language_accuracy=per_lang))

    control_layers: list[int] = []
    if run_shuffled_control:
        if shuffled_layers == "all":
            control_layers = list(range(n_layers))
        else:
            control_layers = [int(np.argmax(result.accuracies))]
    for layer in control_layers:
        y_s = _shuffled_labels(y, n_pairs, rng)
        acc, _, _ = _cv_accuracy(X_all[:, layer], y_s, langs, groups, n_splits, seed)
        result.layers[layer].shuffled_accuracy = acc

    if topk_dims:
        peak = int(np.argmax(result.accuracies))
        Xp = X_all[:, peak]
        full = _make_probe(seed)
        full.fit(Xp, y)
        coefs = np.abs(full.named_steps["logisticregression"].coef_[0])
        order = np.argsort(coefs)[::-1]
        for k in topk_dims:
            keep = order[:k]
            acc, _, _ = _cv_accuracy(Xp[:, keep], y, langs, groups, n_splits, seed)
            result.layers[peak].topk_accuracy[str(k)] = acc
    return result


def language_control_probe(loan: np.ndarray, native: np.ndarray,
                           languages: list[str], pair_ids: list[str],
                           layer: int, n_splits: int = 5, seed: int = 0) -> float:
    """How well the same activations predict LANGUAGE (multiclass). High is
    expected; reported to contextualise the loanword probe, and meaningless
    when only one language is present (returns NaN)."""
    X_all, _, langs, groups = build_dataset(loan, native, languages, pair_ids)
    if len(set(languages)) < 2:
        return float("nan")
    X = X_all[:, layer]
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = []
    for tr, te in cv.split(X, langs, groups=groups):
        clf = _make_probe(seed)
        clf.fit(X[tr], langs[tr])
        accs.append(float((clf.predict(X[te]) == langs[te]).mean()))
    return float(np.mean(accs))


def subsample_balanced(languages: list[str], seed: int = 0,
                       target_n: int | None = None) -> np.ndarray:
    """Pair indices subsampling every language down to the smallest language's
    N (or target_n) — the Scenario-D power control for German's larger pool."""
    languages = np.asarray(languages)
    rng = np.random.default_rng(seed)
    counts = {l: int((languages == l).sum()) for l in np.unique(languages)}
    n = min(counts.values()) if target_n is None else target_n
    keep: list[np.ndarray] = []
    for lang in counts:
        idx = np.flatnonzero(languages == lang)
        keep.append(rng.choice(idx, size=min(n, len(idx)), replace=False))
    return np.sort(np.concatenate(keep))

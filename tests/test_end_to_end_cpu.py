"""Offline end-to-end: real ConLoan pairs through a tiny random Llama on CPU.

Verifies the exact production code path (HF loading, offset alignment, batched
hidden-state extraction, caching round-trip, probing, similarity, figures)
with no network and no GPU. Random weights => accuracy values are not asserted
beyond being valid probabilities.
"""

import numpy as np

from loanword_probe.config import (AblationConfig, DataConfig, ExperimentConfig,
                                   ExtractionConfig, ModelSpec, ProbingConfig)
from loanword_probe.data import parse_language, write_pairs
from loanword_probe.extraction import HFBackend, extract_pairs
from loanword_probe.runner import run_experiment


def test_extraction_shapes_and_batching_consistency(synthetic_model_dir, raw_dir):
    pairs, _ = parse_language(raw_dir / "French.json", "fr")
    pairs = pairs[:6]
    backend = HFBackend(str(synthetic_model_dir), device="cpu", dtype="float32")
    res = extract_pairs(backend, pairs, batch_size=4)
    n_layers = backend.n_layers
    assert res["loan"].mean.shape == (6, n_layers + 1, backend.d_model)
    assert res["native"].last.shape == (6, n_layers + 1, backend.d_model)
    # batching must not change activations (right padding + attention mask)
    res1 = backend.extract([(p.loan_sentence, p.loan_char_start, p.loan_char_end)
                            for p in pairs], batch_size=1)
    np.testing.assert_allclose(res["loan"].mean, res1.mean, rtol=1e-4, atol=1e-5)


def test_full_runner_offline(synthetic_model_dir, raw_dir, tmp_path):
    pairs_fr, _ = parse_language(raw_dir / "French.json", "fr")
    pairs_es, _ = parse_language(raw_dir / "Spanish.json", "es")
    subset = pairs_fr[:24] + pairs_es[:24]
    pairs_path = tmp_path / "pairs.jsonl"
    write_pairs(subset, pairs_path)

    cfg = ExperimentConfig(
        run_name="e2e_test",
        models=[ModelSpec(name=str(synthetic_model_dir), slug="tiny")],
        data=DataConfig(pairs_path=str(pairs_path), languages=["fr", "es"]),
        extraction=ExtractionConfig(backend="hf", device="cpu", dtype="float32",
                                    batch_size=6),
        probing=ProbingConfig(n_splits=3, poolings=["mean", "last"],
                              topk_dims=[1]),
        ablations=AblationConfig(per_language_curves=True,
                                 balanced_subsample=True),
        output_dir=str(tmp_path / "out"),
    )
    results = run_experiment(cfg)
    block = results["models"]["tiny"]["mean"]
    assert len(block["probe"]["layers"]) == 5  # 4 blocks + embeddings
    assert block["scenario"]["scenario"] in {"A", "B", "C"}
    assert (tmp_path / "out" / "results.json").exists()
    assert list((tmp_path / "out" / "figures").glob("*.png"))
    # cache reuse: second run must skip extraction and reproduce accuracies
    results2 = run_experiment(cfg)
    a1 = [l["accuracy"] for l in block["probe"]["layers"]]
    a2 = [l["accuracy"] for l in results2["models"]["tiny"]["mean"]["probe"]["layers"]]
    assert a1 == a2

#!/usr/bin/env python3
"""CPU smoke test — run BEFORE provisioning any GPU.

Two modes:

* --synthetic (default): fully offline. Builds a tiny random Llama-architecture
  model + byte-level BPE tokenizer locally and pushes real ConLoan pairs
  through the ENTIRE pipeline (alignment -> extraction -> probes -> similarity
  -> ablations -> figures -> results.json). Verifies pipeline mechanics; probe
  numbers are meaningless (random weights) by design.

* --model <hf-id>: same pipeline with a real small model from the HF hub
  (needs network), e.g. --model HuggingFaceTB/SmolLM2-135M. Use this on your
  own machine as a second check that hub loading + real tokenizers work.

Usage:
  python scripts/smoke_test_cpu.py                      # offline synthetic
  python scripts/smoke_test_cpu.py --n-pairs 60
  python scripts/smoke_test_cpu.py --model HuggingFaceTB/SmolLM2-135M
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from loanword_probe.config import (AblationConfig, DataConfig,  # noqa: E402
                                   ExperimentConfig, ExtractionConfig,
                                   ModelSpec, ProbingConfig)
from loanword_probe.data import load_pairs  # noqa: E402
from loanword_probe.runner import run_experiment  # noqa: E402
from loanword_probe.synthetic import build_tiny_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="real HF model id to test with (needs network); "
                         "default builds an offline synthetic tiny model")
    ap.add_argument("--n-pairs", type=int, default=60,
                    help="pairs per language to push through")
    ap.add_argument("--out", default="results/smoke_cpu")
    args = ap.parse_args()

    pairs_path = REPO / "data/processed/pairs.jsonl"
    if not pairs_path.exists():
        raise SystemExit("Run scripts/prepare_data.py first.")

    if args.model:
        model_name, slug = args.model, "smoke-" + args.model.split("/")[-1].lower()
    else:
        print("Building offline synthetic tiny model...")
        corpus = []
        for lang in ("fr", "de", "es"):
            for p in load_pairs(pairs_path, languages=[lang], max_pairs=args.n_pairs):
                corpus += [p.loan_sentence, p.native_sentence]
        tmp = Path(tempfile.mkdtemp(prefix="loanword_synth_"))
        model_name = str(build_tiny_model(tmp / "model", corpus))
        slug = "synthetic-tiny-llama"

    # Subset spanning all three languages so language-stratified splits,
    # per-language curves and the balanced-subsample ablation all execute.
    cfg = ExperimentConfig(
        run_name="smoke_cpu",
        models=[ModelSpec(name=model_name, slug=slug)],
        data=DataConfig(pairs_path=str(pairs_path), languages=["fr", "de", "es"],
                        max_pairs=None),
        extraction=ExtractionConfig(backend="hf", device="cpu", dtype="float32",
                                    batch_size=8),
        probing=ProbingConfig(n_splits=4, topk_dims=[1, 8]),
        ablations=AblationConfig(),
        output_dir=args.out,
    )
    # cap pairs per language (load_pairs max_pairs is global, so pre-filter here)
    all_pairs = []
    for lang in cfg.data.languages:
        all_pairs += load_pairs(pairs_path, languages=[lang], max_pairs=args.n_pairs)
    subset_path = Path(cfg.output_dir) / "smoke_pairs.jsonl"
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    with subset_path.open("w", encoding="utf-8") as f:
        for p in all_pairs:
            f.write(p.to_json() + "\n")
    cfg.data.pairs_path = str(subset_path)

    results = run_experiment(cfg)

    # --- assertions: pipeline mechanics, not science ---
    res = results["models"][slug]
    n_layer_rows = len(res["mean"]["probe"]["layers"])
    assert n_layer_rows >= 2, "expected >=2 layer rows (emb + blocks)"
    accs = [l["accuracy"] for l in res["mean"]["probe"]["layers"]]
    assert all(0.0 <= a <= 1.0 for a in accs)
    assert "scenario" in res["mean"] and "similarity" in res["mean"]
    assert len(res["mean"]["similarity"]["cka"]) == n_layer_rows
    assert "per_language" in res["mean"], "per-language ablation did not run"
    assert "balanced_subsample" in res["mean"], "subsample ablation did not run"
    figs = list((Path(cfg.output_dir) / "figures").glob("*.png"))
    assert figs, "no figures produced"
    print("\nSMOKE TEST PASSED")
    print(f"  layers probed: {n_layer_rows}, pairs: {results['n_pairs']} "
          f"({results['pairs_by_language']})")
    print(f"  results: {cfg.output_dir}/results.json, figures: {len(figs)}")
    print(json.dumps(res["mean"]["scenario"], indent=2))


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))


@pytest.fixture(scope="session")
def raw_dir() -> Path:
    return REPO / "data" / "raw" / "conloan"


@pytest.fixture(scope="session")
def synthetic_model_dir(tmp_path_factory):
    """Tiny offline Llama + BPE tokenizer, built once per test session."""
    from loanword_probe.data import parse_language
    from loanword_probe.synthetic import build_tiny_model

    pairs, _ = parse_language(REPO / "data/raw/conloan/French.json", "fr")
    corpus = [p.loan_sentence for p in pairs[:150]] + \
             [p.native_sentence for p in pairs[:150]]
    out = tmp_path_factory.mktemp("synth") / "model"
    return build_tiny_model(out, corpus, vocab_size=1500, seed=0)

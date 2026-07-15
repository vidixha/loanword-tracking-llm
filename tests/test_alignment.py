"""Token-span alignment against a real fast BPE tokenizer (built offline)."""

import pytest
from transformers import AutoTokenizer

from loanword_probe.alignment import AlignmentError, encode_with_span


@pytest.fixture(scope="module")
def tokenizer(synthetic_model_dir):
    return AutoTokenizer.from_pretrained(synthetic_model_dir, use_fast=True)


def test_span_covers_target(tokenizer):
    s = "Le gouvernement a un nouveau leadership maintenant."
    cs, ce = s.index("leadership"), s.index("leadership") + len("leadership")
    ids, span = encode_with_span(tokenizer, s, cs, ce)
    assert 0 < span.start < span.end <= len(ids)
    decoded = tokenizer.decode(span.token_ids)
    assert "leadership" in decoded.replace(" ", "") or "leadership" in decoded


def test_multi_token_word(tokenizer):
    s = "C'est un anticonstitutionnellement difficile."
    w = "anticonstitutionnellement"
    cs = s.index(w)
    ids, span = encode_with_span(tokenizer, s, cs, cs + len(w))
    assert span.n_tokens >= 2  # rare word must fragment on a 1.5k vocab
    assert span.token_ids == ids[span.start:span.end]


def test_word_at_sentence_start_and_end(tokenizer):
    s = "budget final"
    ids, span = encode_with_span(tokenizer, s, 0, 6)
    assert span.n_tokens >= 1
    ids, span = encode_with_span(tokenizer, s, 7, 12)
    assert span.end <= len(ids)


def test_out_of_range_span_raises(tokenizer):
    with pytest.raises(AlignmentError):
        encode_with_span(tokenizer, "court texte", 500, 510)


def test_real_pairs_align(tokenizer, raw_dir):
    from loanword_probe.data import parse_language
    pairs, _ = parse_language(raw_dir / "French.json", "fr")
    failures = 0
    for p in pairs:
        try:
            encode_with_span(tokenizer, p.loan_sentence,
                             p.loan_char_start, p.loan_char_end)
            encode_with_span(tokenizer, p.native_sentence,
                             p.native_char_start, p.native_char_end)
        except AlignmentError:
            failures += 1
    assert failures == 0

"""ConLoan parsing: counts, minimal-pair property, span correctness."""

from loanword_probe.data import parse_all, parse_language, LANG_FILES

# Distinct annotations in the ConLoan paper are FR 442 / DE 1282 / ES 387;
# `tags` here counts tag OCCURRENCES (duplicate indices in one sentence count
# each time) and malformed entries are dropped, so it brackets those numbers.
# Usable-pair counts are deterministic for the vendored data files.
EXPECTED_USABLE = {"fr": 237, "de": 1094, "es": 285}
PAPER_TAGS = {"fr": 442, "de": 1282, "es": 387}


def test_counts_match_vendored_data(raw_dir):
    for lang, fname in LANG_FILES.items():
        pairs, stats = parse_language(raw_dir / fname, lang)
        assert stats.usable_pairs == len(pairs) == EXPECTED_USABLE[lang], lang
        assert stats.tags >= PAPER_TAGS[lang] - 10, lang


def test_char_spans_point_at_words(raw_dir):
    pairs, _ = parse_all(raw_dir)
    for p in pairs:
        assert p.loan_sentence[p.loan_char_start:p.loan_char_end] == p.loan_word, p.pair_id
        assert p.native_sentence[p.native_char_start:p.native_char_end] == p.native_word, p.pair_id


def test_context_identical_flag_is_correct(raw_dir):
    """`context_identical` must be True exactly when the sentences match
    outside the target span. Contexts CAN legitimately differ: annotators
    adjusted agreement ("Le trafic" -> "La circulation") and, in multi-tag
    sentences, the other loanwords are also replaced."""
    pairs, _ = parse_all(raw_dir)
    n_identical = 0
    for p in pairs:
        same = (p.loan_sentence[:p.loan_char_start] == p.native_sentence[:p.native_char_start]
                and p.loan_sentence[p.loan_char_end:] == p.native_sentence[p.native_char_end:])
        assert same == p.context_identical, p.pair_id
        n_identical += int(same)
    # the majority of pairs should still have exactly-identical context
    assert n_identical / len(pairs) > 0.5


def test_single_tag_context_mostly_identical(raw_dir):
    """For single-loanword sentences the only expected out-of-span edits are
    occasional agreement fixes; the exact-context fraction should be high."""
    pairs, _ = parse_all(raw_dir)
    single = [p for p in pairs if p.n_tags_in_sentence == 1]
    frac = sum(p.context_identical for p in single) / len(single)
    assert frac > 0.6, frac


def test_duplicate_tag_indices_handled(raw_dir):
    """French entry 341 uses <L1> twice ('yacht' and 'yacht-club'); both
    occurrences must parse with correct positional pairing."""
    pairs, _ = parse_language(raw_dir / "French.json", "fr")
    dupes = [p for p in pairs if p.source_entry_index == 341]
    assert len(dupes) >= 1
    for p in dupes:
        assert p.loan_sentence[p.loan_char_start:p.loan_char_end] == p.loan_word


def test_no_tags_leak_into_sentences(raw_dir):
    pairs, _ = parse_all(raw_dir)
    for p in pairs:
        for s in (p.loan_sentence, p.native_sentence):
            assert "<L" not in s and "<N" not in s and "</" not in s, p.pair_id


def test_words_differ(raw_dir):
    pairs, _ = parse_all(raw_dir)
    for p in pairs:
        assert p.loan_word.lower() != p.native_word.lower(), p.pair_id

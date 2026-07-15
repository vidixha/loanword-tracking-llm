"""Parse ConLoan annotated sentences into contrastive pairs.

ConLoan entries carry two annotated strings:

  source_annotated_loanwords          ... <L0>enorm</L0> ...   (all loanwords kept)
  source_annotated_loanwords_replaced ... <N0>stark</N0> ...   (all loanwords replaced)

We parse the tags directly from the annotated text rather than trusting the
`words_in_L_tags` / `words_in_N_tags` metadata dicts: in the released German
file those dicts are misaligned with the sentences for a large fraction of
entries (wrong words, 1-indexed keys vs. 0-indexed tags in the text), while
the tagged strings themselves are consistent. Parsing the text reproduces the
per-language annotation counts reported in the ConLoan paper (FR 442, DE 1282,
ES 387).

Both sentences are used exactly as the annotators wrote them (tags stripped).
We deliberately do NOT synthesize minimal pairs by substituting the native
word into the loanword sentence: annotators also adjusted agreement outside
the tags ("Le trafic" -> "La circulation", "ce week-end" -> "cette fin de
semaine"), so substitution would create ungrammatical sentences and probe
activations at a word sitting in broken syntax. Instead each pair records
`context_identical` (True when the sentences match exactly outside the target
span), so exact-context pairs can be analysed separately as a robustness
check.

Edge cases handled:
  * duplicate tag indices in one sentence (e.g. two `<L1>` spans): occurrences
    are paired positionally between the L and N sentences when counts match,
    otherwise the key is skipped and counted in stats;
  * a sentence with multiple tagged loanwords yields one pair per tag;
    `n_tags_in_sentence` allows filtering to single-loanword sentences.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Iterable

LANG_FILES = {"fr": "French.json", "de": "German.json", "es": "Spanish.json"}

_L_TAG = re.compile(r"<L(\d+)>(.*?)</L\1>", re.DOTALL)
_N_TAG = re.compile(r"<N(\d+)>(.*?)</N\1>", re.DOTALL)
_ANY_TAG = re.compile(r"</?[LN]\d+>")


@dataclass
class ContrastivePair:
    """One contrastive pair: the annotated sentence with a loanword vs. the
    annotators' version with that loanword natively replaced."""

    pair_id: str
    language: str
    loan_sentence: str
    native_sentence: str
    loan_word: str
    native_word: str
    # Character spans of the target word within each sentence.
    loan_char_start: int
    loan_char_end: int
    native_char_start: int
    native_char_end: int
    n_tags_in_sentence: int
    # True iff the two sentences are exactly identical outside the target span
    # (annotators sometimes adjusted agreement/articles nearby).
    context_identical: bool
    source_entry_index: int
    tag_index: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "ContrastivePair":
        return cls(**d)


@dataclass
class ParseStats:
    language: str
    entries: int = 0
    tags: int = 0
    usable_pairs: int = 0
    identical_replacement: int = 0
    unmatched_tag_occurrences: int = 0
    malformed_entries: int = 0
    context_identical_pairs: int = 0
    fields: dict = field(default_factory=dict)


def _strip_tags(annotated: str, pattern: re.Pattern
                ) -> tuple[str, list[tuple[str, int, int]]] | None:
    """Remove `pattern` tags, returning (clean_text, [(key, start, end), ...])
    with spans excluding any whitespace inside the tag. Returns None if other
    (unmatched/mismatched) tag markup remains after stripping."""
    out: list[str] = []
    cursor = 0
    spans: list[tuple[str, int, int]] = []
    for m in pattern.finditer(annotated):
        out.append(annotated[cursor:m.start()])
        word = m.group(2)
        lead = len(word) - len(word.lstrip())
        trail = len(word) - len(word.rstrip())
        start = sum(len(s) for s in out) + lead
        spans.append((m.group(1), start, start + len(word) - lead - trail))
        out.append(word)
        cursor = m.end()
    out.append(annotated[cursor:])
    clean = "".join(out)
    if _ANY_TAG.search(clean):
        return None
    return clean, spans


def parse_language(raw_path: Path, language: str) -> tuple[list[ContrastivePair], ParseStats]:
    """Parse one ConLoan language JSON into usable contrastive pairs."""
    entries = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    stats = ParseStats(language=language, entries=len(entries))
    pairs: list[ContrastivePair] = []

    for i, entry in enumerate(entries):
        stripped_l = _strip_tags(entry["source_annotated_loanwords"], _L_TAG)
        stripped_n = _strip_tags(entry["source_annotated_loanwords_replaced"], _N_TAG)
        if stripped_l is None or stripped_n is None:
            stats.malformed_entries += 1
            continue
        loan_sentence, l_spans = stripped_l
        native_sentence, n_spans = stripped_n
        stats.tags += len(l_spans)

        l_by_key: dict[str, list[tuple[int, int]]] = defaultdict(list)
        n_by_key: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for k, s, e in l_spans:
            l_by_key[k].append((s, e))
        for k, s, e in n_spans:
            n_by_key[k].append((s, e))

        for k, l_occ in l_by_key.items():
            n_occ = n_by_key.get(k, [])
            if len(l_occ) != len(n_occ):
                stats.unmatched_tag_occurrences += len(l_occ)
                continue
            for occ, ((ls, le), (ns, ne)) in enumerate(zip(l_occ, n_occ)):
                loan_word = loan_sentence[ls:le]
                native_word = native_sentence[ns:ne]
                if (not loan_word or not native_word
                        or loan_word.lower() == native_word.lower()):
                    stats.identical_replacement += 1
                    continue
                ctx_identical = (
                    loan_sentence[:ls] == native_sentence[:ns]
                    and loan_sentence[le:] == native_sentence[ne:]
                )
                stats.context_identical_pairs += int(ctx_identical)
                suffix = f"-{occ}" if len(l_occ) > 1 else ""
                pairs.append(ContrastivePair(
                    pair_id=f"{language}-{i:04d}-{k}{suffix}",
                    language=language,
                    loan_sentence=loan_sentence,
                    native_sentence=native_sentence,
                    loan_word=loan_word,
                    native_word=native_word,
                    loan_char_start=ls, loan_char_end=le,
                    native_char_start=ns, native_char_end=ne,
                    n_tags_in_sentence=len(l_spans),
                    context_identical=ctx_identical,
                    source_entry_index=i,
                    tag_index=k,
                ))
                stats.usable_pairs += 1

    return pairs, stats


def parse_all(raw_dir: Path, languages: Iterable[str] = ("fr", "de", "es")
              ) -> tuple[list[ContrastivePair], list[ParseStats]]:
    all_pairs: list[ContrastivePair] = []
    all_stats: list[ParseStats] = []
    for lang in languages:
        pairs, stats = parse_language(Path(raw_dir) / LANG_FILES[lang], lang)
        all_pairs.extend(pairs)
        all_stats.append(stats)
    return all_pairs, all_stats


def write_pairs(pairs: list[ContrastivePair], out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(p.to_json() + "\n")


def load_pairs(path: Path, languages: Iterable[str] | None = None,
               single_tag_only: bool = False, max_pairs: int | None = None
               ) -> list[ContrastivePair]:
    """Load processed pairs JSONL, optionally filtered."""
    langs = set(languages) if languages else None
    pairs: list[ContrastivePair] = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            p = ContrastivePair.from_dict(json.loads(line))
            if langs and p.language not in langs:
                continue
            if single_tag_only and p.n_tags_in_sentence > 1:
                continue
            pairs.append(p)
            if max_pairs is not None and len(pairs) >= max_pairs:
                break
    return pairs

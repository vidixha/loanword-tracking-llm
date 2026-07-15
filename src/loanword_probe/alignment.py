"""Character-span -> token-span alignment via fast-tokenizer offset mappings.

Each model (Aya Expanse, Qwen3, Llama-3.1) fragments the target word
differently; we recover the exact token indices covering the annotated word
using `return_offsets_mapping=True`, which requires a fast (Rust) tokenizer —
all three target models ship one.

A token is included in the span if its character range overlaps the target
word's range at all (subword tokens frequently absorb the preceding space, and
the word's first/last subtokens can straddle the annotation boundary).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class TokenSpan:
    start: int  # first token index (inclusive)
    end: int    # last token index (exclusive)
    n_tokens: int
    token_ids: list[int]

    @property
    def indices(self) -> list[int]:
        return list(range(self.start, self.end))


class AlignmentError(ValueError):
    pass


def encode_with_span(tokenizer, sentence: str, char_start: int, char_end: int,
                     max_length: int | None = None) -> tuple[list[int], TokenSpan]:
    """Tokenize `sentence` (with special tokens, as the model will see it) and
    return (input_ids, token span covering [char_start, char_end))."""
    if not getattr(tokenizer, "is_fast", False):
        raise AlignmentError(
            f"Tokenizer {tokenizer.__class__.__name__} is not a fast tokenizer; "
            "offset mappings are unavailable. All three target models provide "
            "fast tokenizers — pass use_fast=True."
        )
    enc = tokenizer(
        sentence,
        return_offsets_mapping=True,
        add_special_tokens=True,
        truncation=max_length is not None,
        max_length=max_length,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]

    token_indices = [
        i for i, (s, e) in enumerate(offsets)
        # Special tokens have (0, 0) offsets; require a real, overlapping range.
        if e > s and s < char_end and e > char_start
    ]
    if not token_indices:
        raise AlignmentError(
            f"No tokens overlap char span [{char_start}, {char_end}) "
            f"({sentence[char_start:char_end]!r}); sentence may have been truncated."
        )
    start, end = token_indices[0], token_indices[-1] + 1
    if token_indices != list(range(start, end)):
        raise AlignmentError(
            f"Non-contiguous token span {token_indices} for char span "
            f"[{char_start}, {char_end}) in {sentence!r}"
        )

    covered = sentence[offsets[start][0]:offsets[end - 1][1]]
    target = sentence[char_start:char_end]
    if target.strip() not in covered:
        raise AlignmentError(
            f"Aligned tokens cover {covered!r}, which does not contain the "
            f"target {target!r}"
        )
    return ids, TokenSpan(start=start, end=end, n_tokens=end - start,
                          token_ids=[ids[i] for i in range(start, end)])

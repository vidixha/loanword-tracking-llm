#!/usr/bin/env python3
"""Parse vendored ConLoan raw JSON (FR/DE/ES) into processed contrastive pairs.

Usage: python scripts/prepare_data.py [--raw-dir data/raw/conloan]
                                      [--out data/processed/pairs.jsonl]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loanword_probe.data import parse_all, write_pairs  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw/conloan")
    ap.add_argument("--out", default="data/processed/pairs.jsonl")
    args = ap.parse_args()

    pairs, stats = parse_all(Path(args.raw_dir))
    write_pairs(pairs, Path(args.out))

    print(f"{'lang':<6}{'entries':>9}{'tags':>7}{'usable':>8}{'identical':>11}"
          f"{'unmatched':>11}{'malformed':>11}{'exact_ctx':>11}")
    for s in stats:
        print(f"{s.language:<6}{s.entries:>9}{s.tags:>7}{s.usable_pairs:>8}"
              f"{s.identical_replacement:>11}{s.unmatched_tag_occurrences:>11}"
              f"{s.malformed_entries:>11}{s.context_identical_pairs:>11}")
    print(f"\ntotal usable pairs: {len(pairs)} -> {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run an experiment from a YAML config.

Usage:
  python scripts/run_experiment.py --config configs/pilot_german_llama.yaml
  python scripts/run_experiment.py --config configs/full_sweep.yaml

Extraction results are cached under <output_dir>/activations/<slug>.npz;
re-running skips extraction for cached models, so probing/ablation changes
never re-touch the GPU.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from loanword_probe.config import load_config  # noqa: E402
from loanword_probe.runner import run_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    run_experiment(load_config(args.config))


if __name__ == "__main__":
    main()

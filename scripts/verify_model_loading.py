#!/usr/bin/env python3
"""Pre-sweep verification — run this FIRST on the GPU box.

For each configured model:
  1. load via TransformerBridge (TL 3.x path) — this is the design doc's
     action item, especially for Aya Expanse, which the legacy
     HookedTransformer loader does not support;
  2. load via plain HF and compare residual-stream activations
     (hidden_states[i+1] vs. blocks.i.hook_resid_post) on a probe sentence;
  3. verify tokenizer offset-mapping alignment on one sentence per language.

Exit code 0 = safe to run the full sweep with either backend.
If TransformerBridge fails for a model, the script says so explicitly and the
sweep can fall back to `backend: hf` (numerically identical residual stream).

Usage: python scripts/verify_model_loading.py --config configs/full_sweep.yaml
       [--device cuda] [--skip-tl] [--tolerance 2e-2]
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from loanword_probe.alignment import encode_with_span  # noqa: E402
from loanword_probe.config import load_config  # noqa: E402
from loanword_probe.data import load_pairs  # noqa: E402
from loanword_probe.extraction import HFBackend, TLBridgeBackend  # noqa: E402

PROBE_SENTENCE = ("Das Team hat einen sehr guten Job gemacht.", 30, 33)  # "Job"


def check_alignment(tokenizer, pairs) -> int:
    bad = 0
    for p in pairs:
        for sent, cs, ce in ((p.loan_sentence, p.loan_char_start, p.loan_char_end),
                             (p.native_sentence, p.native_char_start, p.native_char_end)):
            try:
                encode_with_span(tokenizer, sent, cs, ce)
            except Exception as e:  # noqa: BLE001
                bad += 1
                if bad <= 3:
                    print(f"    ALIGN FAIL {p.pair_id}: {e}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--skip-tl", action="store_true",
                    help="only verify HF loading + alignment")
    ap.add_argument("--tolerance", type=float, default=2e-2,
                    help="max abs diff between TL and HF residual streams (fp16)")
    ap.add_argument("--n-align-pairs", type=int, default=50,
                    help="pairs per language for tokenizer alignment check")
    args = ap.parse_args()

    cfg = load_config(args.config)
    failures = []

    for model in cfg.models:
        print(f"== {model.name} ==")
        print("  [1/3] HF load...", flush=True)
        hf = HFBackend(model.name, device=args.device, dtype="float16"
                       if args.device.startswith("cuda") else "float32")
        print(f"        ok: {hf.n_layers} layers, d_model={hf.d_model}")

        print("  [2/3] tokenizer alignment on real pairs...", flush=True)
        n_bad = 0
        for lang in cfg.data.languages:
            pairs = load_pairs(cfg.data.pairs_path, languages=[lang],
                               max_pairs=args.n_align_pairs)
            n_bad += check_alignment(hf.tokenizer, pairs)
        print(f"        alignment failures: {n_bad}")
        if n_bad:
            failures.append(f"{model.slug}: {n_bad} alignment failures")

        if args.skip_tl:
            del hf
            continue

        print("  [3/3] TransformerBridge load + numeric cross-check...", flush=True)
        try:
            tl = TLBridgeBackend(model.name, device=args.device,
                                 dtype="float16" if args.device.startswith("cuda")
                                 else "float32",
                                 compatibility_mode=cfg.extraction.tl_compatibility_mode)
        except Exception as e:  # noqa: BLE001
            print(f"        BRIDGE FAILED: {e}")
            print("        -> fall back to `backend: hf` for this model "
                  "(identical residual stream), or swap the model per task.md.")
            failures.append(f"{model.slug}: TransformerBridge load failed")
            del hf
            continue

        sent, cs, ce = PROBE_SENTENCE
        res_tl = tl.extract([(sent, cs, ce)])
        res_hf = hf.extract([(sent, cs, ce)])
        diff = float(abs(res_tl.mean - res_hf.mean).max())
        print(f"        max |TL - HF| over layers at target span: {diff:.4g}")
        if cfg.extraction.tl_compatibility_mode:
            print("        (compatibility_mode=true: divergence from HF is "
                  "expected; check magnitudes are sane instead)")
        elif diff > args.tolerance:
            failures.append(f"{model.slug}: TL/HF residual mismatch {diff:.4g}")
        del tl, hf
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    print()
    if failures:
        print("VERIFICATION FAILURES:")
        for f in failures:
            print(f"  - {f}")
        sys.exit(1)
    print("All models verified. Safe to run the sweep.")


if __name__ == "__main__":
    main()

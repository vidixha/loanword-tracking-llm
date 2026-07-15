# Loanword Representation in Small Language Models

Mechanistic interpretability study: does the documented behavioral
loanword-vs-native asymmetry (Ahmadi et al., ConLoan, ACL 2025) have a
measurable **internal representational signature** in ~8B language models?

Design: layer-wise linear probing of residual-stream activations at the target
word's token span, on ConLoan contrastive pairs (French, German, Spanish),
across three ~8B models from three labs. Full experimental rationale,
pre-registered result scenarios, and limitations live in [`task.md`](task.md).

| | |
|---|---|
| **Models** | `CohereForAI/aya-expanse-8b`, `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct` |
| **Data** | ConLoan FR/DE/ES → 1,616 usable contrastive pairs (237 / 1,094 / 285) |
| **Method** | logistic-regression probe per layer + paired cosine / linear CKA |
| **Tooling** | TransformerLens 3.x `TransformerBridge` (uniform across models), plain-HF fallback with identical numerics |

## Repository layout

```
data/raw/conloan/       vendored ConLoan JSON (FR/DE/ES) + license
data/processed/         pairs.jsonl — parsed contrastive pairs (committed)
src/loanword_probe/     the pipeline package
  data.py                 ConLoan parsing -> ContrastivePair records
  alignment.py            char span -> token span via fast-tokenizer offsets
  extraction.py           residual-stream extraction (hf | transformer_lens backends)
  probing.py              per-layer probes, grouped+stratified CV, controls
  similarity.py           paired cosine + linear CKA per layer
  analysis.py             scenario A/B/C/D classification, confound checks
  plotting.py             figures
  runner.py               orchestration (cached, resumable)
  synthetic.py            offline tiny model for CPU smoke tests
scripts/                CLI entry points (see runbook below)
configs/                smoke_cpu / pilot_german_llama / full_sweep
tests/                  30 CPU-only tests, no network needed
```

## Runbook

### Stage 0 — CPU, before provisioning any GPU

```bash
pip install -r requirements.txt
python scripts/prepare_data.py        # regenerates data/processed/pairs.jsonl
python -m pytest tests/ -q            # 30 tests, offline, ~15 s
python scripts/smoke_test_cpu.py      # full pipeline end-to-end, offline, ~1 min
```

The smoke test builds a tiny random Llama-architecture model + local BPE
tokenizer and pushes real ConLoan pairs through the **entire** pipeline
(alignment → extraction → probing → similarity → ablations → figures →
`results/smoke_cpu/results.json`). Probe numbers there are meaningless by
design (random weights); what it certifies is that every code path the GPU run
uses works. Optionally, on a machine with HF access, also run a real small
model on CPU:

```bash
python scripts/smoke_test_cpu.py --model HuggingFaceTB/SmolLM2-135M
# or: python scripts/run_experiment.py --config configs/smoke_cpu.yaml
```

### Stage 1 — GPU box, verification first (~10 min)

L4 24GB (or better) is sufficient: fp16 8B weights ≈ 16GB, activations cached
only at the target span. Gated repo note: `meta-llama/Llama-3.1-8B-Instruct`
requires an approved HF token (`huggingface-cli login`).

```bash
pip install -r requirements.txt -r requirements-gpu.txt
python scripts/verify_model_loading.py --config configs/full_sweep.yaml
```

This loads each model via **TransformerBridge**, cross-checks its residual
stream against plain HF `hidden_states` (they must match: the Bridge preserves
raw HF numerics by default), and validates tokenizer offset alignment on real
pairs from every language. The Cohere/Aya architecture adapter is present in
TransformerLens 3.x (`model_bridge/supported_architectures/cohere.py`) — this
script is the definitive load check the design doc calls for. If the Bridge
fails for any model, set `extraction.backend: hf` in the config (numerically
identical residual stream) rather than mixing backends across models.

### Stage 2 — GPU pilot (task.md recommendation, ~15–20 min)

```bash
python scripts/run_experiment.py --config configs/pilot_german_llama.yaml
```

German only (largest N), Llama only. Inspect
`results/pilot_german_llama/results.json` + `figures/` before committing to
the full sweep. Decision gates:

* `scenario` = **C** (embedding-layer accuracy ≥ 0.75) → stop, investigate the
  tokenization/frequency artifact (`span_length_confound`, `topk_accuracy`)
  before burning GPU time on the sweep.
* shuffled-control accuracy ≫ 0.5 → leakage bug, stop.
* otherwise proceed.

### Stage 3 — GPU full sweep (a few GPU-hours)

```bash
python scripts/run_experiment.py --config configs/full_sweep.yaml
```

3 models × 3 languages. Activations are cached per model under
`results/full_sweep/activations/` — extraction (the only GPU-bound stage) is
skipped on re-run, so probing/ablation/figure changes re-run in minutes on
CPU. If the box dies mid-sweep, re-running resumes from the cache; the
per-model results JSON is written incrementally.

After the sweep, commit `results/full_sweep/results.json` and `figures/`
(activation `.npz` caches are gitignored; copy them off the box if you want to
keep them).

## Method details & decisions

* **Sentences are fed raw** (no chat template): we probe representation of the
  word in natural text, matching ConLoan's own surprisal setup.
* **Both annotated sentences are used exactly as written.** We do not
  substitute the native word into the loanword sentence: ConLoan annotators
  also adjusted agreement outside the tag ("Le trafic" → "La circulation"), so
  substitution would create ungrammatical contexts. Each pair records
  `context_identical`; exact-context pairs can be analysed separately.
* **Pair-grouped, language-stratified CV.** Both members of a pair always land
  in the same fold (else near-duplicate sentences leak); folds stratify on
  language × label. Controls: within-pair label-shuffle (chance floor),
  language-prediction probe (context), top-k-coefficient probes (is accuracy
  carried by a few dimensions?), per-language curves, and German subsampled to
  min-language N (Scenario D power control).
* **Pooling:** mean over the word's subword span (primary) and last-subtoken
  (robustness), both always extracted.
* **Numerics:** `tl_compatibility_mode: false` everywhere — raw HF numerics,
  identical between backends. Never mix modes or backends across models in
  one sweep.
* **Layer indexing:** curve position 0 is the embedding output; position *i*
  is the residual stream after decoder block *i* (`hidden_states[i]` ≡
  `blocks.{i-1}.hook_resid_post`).

## Data provenance

`data/raw/conloan/` vendors three files from
[ZurichNLP/ConLoan](https://github.com/ZurichNLP/ConLoan) (MIT, license
included). Parsing reads tag spans directly from the annotated text because
the released `words_in_*_tags` metadata is misaligned for many German entries;
see `src/loanword_probe/data.py` docstring. Usable-pair counts are asserted in
`tests/test_data.py`.

## Reference

* Ahmadi et al. (2025). *ConLoan: A Contrastive Multilingual Dataset for
  Evaluating Loanwords.* ACL 2025.
* Sousa Silva & Ahmadi (2025). *Are Language Models Borrowing-Blind?*
  arXiv:2510.26254.

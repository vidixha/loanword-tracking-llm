# Loanword Representation in Small Language Models: Mechanistic Interpretability Study

## Problem Statement

Prior work (Ahmadi et al., 2025, ConLoan) shows LLMs and NMT systems systematically
prefer loanwords over native alternatives: lower surprisal, better translation quality,
even when the native word is more frequent in the language overall. This is a
documented *behavioral* asymmetry. Whether it has a mechanistic/representational
counterpart inside the model has not been studied.

This matters beyond curiosity: if a model represents native vocabulary with weaker,
less-separable, or less "credited" internal representation than loanword vocabulary,
the model is not a neutral bystander to language contact dynamics, it is a potential
contributing pressure toward native-vocabulary displacement. This risk is sharpest in
**small language models (SLMs)**, precisely the class of model now deployed on-device
(offline translation, on-device keyboards, voice assistants) in multilingual,
code-switching-heavy regions where this distinction matters most in practice. Frontier
models plausibly have enough capacity to represent both pathways redundantly; SLMs may
not.

**Core question:** Does the documented behavioral loanword/native asymmetry have a
measurable internal representational signature, and is this signature capacity-limited
(i.e., relevant specifically at the scale SLMs are actually shipped at)?

**Framing constraint:** stakes/equity argument is motivation only. Do not overclaim a
causal link from probing results to real-world language shift. Keep results section
narrow: representational separability, not sociolinguistic causation.

---

## Model Choice

Three models, **~8B parameters each** (fixed scale, deliberately not scale-varied — see
Limitations/Future Work), dense (no MoE), three different labs/training philosophies,
no Gemma-based models:

1. **Aya Expanse 8B** (Cohere For AI) — multilingual-first design, 23 languages,
   beats Llama-3.1-Instruct on m-ArenaHard (multilingual instruction-following)
2. **Qwen3-8B** (Alibaba) — massive multilingual breadth, ~119 languages, ~36T
   pretraining tokens, dense variant (not MoE)
3. **Llama-3.1-8B-Instruct** (Meta) — most widely recognized baseline; officially
   documented support for German, French, Spanish among target languages

Rationale for fixed scale: isolates architecture/training-lab effects on loanword
representation independent of model size. Holding scale constant lets any observed
difference be attributed to training philosophy/data composition rather than capacity.

---

## Data Choice

**ConLoan** (Ahmadi et al., ACL 2025) — contrastive multilingual dataset, sentence
pairs with loanwords vs. manually-annotated native replacements, across 10 languages.
MIT licensed, github.com/ZurichNLP/ConLoan.

**Languages selected: French, German, Spanish** (2-way: loanword vs. native only, no
code-switching arm for now).

| Language | Total annotations | Usable pairs (native-replaced) |
|---|---|---|
| French | 442 | 237 |
| German | 1,282 | 1,095 |
| Spanish | 387 | 287 |
| **Total** | **2,111** | **1,619** |

### Justification for language scope
- All three share Latin script → representational differences attributable to
  lexical/etymological status, not script novelty (loanword integration in
  non-Latin-script languages, e.g. Chinese, involves transliteration — a mechanically
  different process; Chinese also has smallest pair count (186) and paper's own
  annotators flagged it as most ambiguous/difficult to annotate)
- 1,619 pairs is well-powered for layer-wise linear probing with reliable train/test
  splits
- Cross-script generalization (e.g. Chinese) explicitly deferred to future work,
  not folded in as a confound

---

## Experiment Design

**Scope: Experiment 1 ONLY (representational separability).** No steering, no
activation patching, no code-switching arm. (Steering was considered and explicitly
ruled out — no clear causal hypothesis it would test at this stage; patching deferred
to future causal-validation phase, not in current scope.)

### Setup
1. For each contrastive pair (loanword sentence, native sentence), run through all 3
   models, extract residual stream activations at the target word's token span, at
   every layer.
2. **Tokenization alignment required per model**: locate exact token index/span for
   target word per model's tokenizer (subword fragmentation differs across
   Aya/Qwen3/Llama tokenizers). Pool multi-token spans (mean pooling primary method;
   last-subtoken as robustness check).
3. Train linear probe (logistic regression) per layer to classify loanword vs. native
   activation. Stratify splits by donor/recipient language to avoid the probe learning
   "which language" instead of "loanword status."
4. Companion metric: cosine similarity / CKA between matched pairs' activations, by
   layer — should show inverse-ish shape to probe accuracy (high similarity early,
   diverging where probe accuracy rises). Used as a consistency/sanity check.

### Expected result patterns (pre-registered reasoning, not yet run)
- **Scenario A (hoped-for):** near-chance accuracy early layers → sharp rise mid-network
  → high plateau. Onset layer may differ by model/training lineage — compare across
  the 3 models.
- **Scenario B (real possible null):** accuracy stays near chance all layers, all
  models → legitimate negative result, mechanistic complement to ConLoan's behavioral
  finding.
- **Scenario C (confound warning):** high accuracy even at embedding layer → likely
  tokenization/frequency artifact, not a real finding — investigate before claiming
  anything.
- **Scenario D:** language-dependent effects (e.g. German only, due to largest N) —
  check by subsampling German down to French/Spanish's N before treating as a real
  per-language effect vs. a power artifact.

### Pilot recommendation
Run German-only (largest pool), single model (Llama-3.1-8B-Instruct) first as a fast
sanity check (~15-20 min) before committing to the full 3-model × 3-language sweep.

### Compute
Local GCP L4 (24GB) or Modal burst (A100/L4 tier) sufficient for all 3 models at fp16
with full activation caching at target-token position (not full attention-pattern
caching — cheaper, sufficient for this experiment). Full sweep estimated at a few
hours of GPU-active time.

---

## Tooling

**Library: TransformerLens**, using **TransformerBridge** (the current 3.0 loading
path), not the legacy `HookedTransformer.from_pretrained` API.

### Why TransformerBridge, not legacy HookedTransformer
- Legacy `HookedTransformer.from_pretrained` only supports a fixed, narrower list of
  officially wired architectures. Confirmed against the actual legacy model list:
  `meta-llama/Llama-3.1-8B-Instruct` and `Qwen/Qwen3-8B` are present; **Aya Expanse is
  not** (Cohere/Aya architecture family isn't in the legacy list at all).
- TransformerBridge covers 9,000+ models across 50+ architecture families and is the
  actively maintained/recommended path going forward (legacy loader is deprecated).
- Decision: use TransformerBridge **uniformly across all three models** for
  consistency, rather than mixing legacy loader (for Qwen3/Llama) with Bridge (for Aya
  Expanse only). Reduces risk of subtle activation inconsistencies between two
  different loading mechanisms.

### Confirmed model identifiers (legacy list, for reference/fallback)
- `meta-llama/Llama-3.1-8B-Instruct` ✅ confirmed in legacy list
- `Qwen/Qwen3-8B` ✅ confirmed in legacy list
- Aya Expanse 8B (`CohereForAI/aya-expanse-8b`) — **not** in legacy list; must load via
  TransformerBridge. **Action item: verify this load string works before building out
  the full pipeline** — if TransformerBridge doesn't support it either, fall back
  options are (a) check `supported_models.json` in the TransformerLens repo directly,
  (b) raw HuggingFace forward hooks for this one model only (manual
  `register_forward_hook` on the relevant decoder layer — not hard to replicate given
  we only need residual-stream activation at a token position), or (c) swap Aya
  Expanse for a confirmed-supported multilingual-first alternative.

### Numerics note
TransformerBridge preserves raw HuggingFace weights by default (logits/activations
match HF exactly). Legacy HookedTransformer instead folds LayerNorm and centers
weights by default. If consistency with legacy-loader-based TransformerLens
tutorials/papers matters, call `bridge.enable_compatibility_mode()` after loading to
get legacy-equivalent numerics. Decide and document which mode is used before running
the full sweep — do not mix modes across models.

---

## Ablations

*(Scoped conservatively given Experiment-1-only focus — expand if results in Scenario
A/D warrant it)*
- Pooling method: mean vs. last-subtoken for multi-token spans
- Layer-wise onset comparison across the 3 models (does divergence-point track
  training lineage?)
- Per-language subsampling to control for German's larger N (see Scenario D above)
- Probe robustness: check whether probe accuracy is driven by a few dimensions
  (potential overfitting / spurious signal) vs. distributed representation

---

## Conclusion

**TBD** — pending Experiment 1 results. Structure to fill in once run:
- State which scenario (A/B/C/D) was observed, per model, per language
- State whether onset layer (if any) correlates with training lineage
- Connect back to equity/capacity framing: does capacity-limited SLM behavior show
  weaker native-word separability than would be expected, and does this differ across
  the 3 labs' training philosophies

---

## Limitations

- Restricted to 3 languages (French, German, Spanish), all Latin-script — findings may
  not generalize to non-Latin-script borrowing (transliteration-based borrowing is
  mechanically different)
- Fixed model scale (~8B) — cannot speak to whether the effect strengthens/weakens at
  smaller (edge-realistic, <3B) or larger scale
- Representational separability (Experiment 1) does not establish causation — no
  activation patching in current scope, so cannot claim the representation is
  *behaviorally* load-bearing, only that it's *present*
- No code-switching arm in current design — cannot yet distinguish "integration"
  (loanwords) from "alternation" (code-switching) mechanistically, though this is the
  natural next comparison given prior code-switching pathway-separation work
- Superposition risk: linear probes/CKA may pick up an entangled bundle of correlated
  features (script novelty, orthographic length, frequency) rather than a clean
  "foreign-origin" feature. SAEs would address this but are costly (no pretrained SAEs
  exist for these 3 models/decoders; would require training from scratch) — not in
  current scope, noted as future work

## Future Work

- Scale sweep: test whether the representational asymmetry (if found) strengthens as
  parameter count shrinks toward genuinely edge-deployed sizes (<3B), which is where
  the equity/capacity argument has the most real-world bite
- Cross-script generalization: repeat design for a non-Latin-script language (e.g.
  Chinese, per ConLoan) as a harder, separately-designed test, not folded into the
  main Latin-script result
- Causal validation: activation patching (clean/corrupted swap at target-token
  position) once Experiment 1 localizes a candidate layer, to test whether the
  representation is causally load-bearing for downstream behavior (e.g. surprisal,
  reusing ConLoan's own surprisal methodology as the outcome metric)
- Three-way design: add a code-switching (unassimilated) arm alongside
  loanword/native to directly compare integration vs. alternation pathways,
  connecting to prior code-switching pathway-separation work
- SAE-based feature-level analysis if linear probing results are ambiguous or
  reviewers question superposition/confound risk
- Path patching for component-level (attention head / MLP) localization, if a causal
  claim is pursued

---

## Reference

- Ahmadi, S., Hess, M.D., Álvarez Mellado, E., et al. (2025). *ConLoan: A Contrastive
  Multilingual Dataset for Evaluating Loanwords.* ACL 2025, pp. 30070-30090.
  github.com/ZurichNLP/ConLoan
- Sousa Silva, M. & Ahmadi, S. (2025). *Are Language Models Borrowing-Blind? A
  Multilingual Evaluation of Loanword Identification across 10 Languages.*
  arxiv.org/abs/2510.26254

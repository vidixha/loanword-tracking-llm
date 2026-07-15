"""Residual-stream activation extraction at the target word's token span.

Two interchangeable backends produce identical tensors of shape
[n_items, n_layers + 1, d_model] (position 0 = embedding output, position i =
residual stream after decoder block i):

* ``hf`` — plain HuggingFace ``AutoModelForCausalLM`` with
  ``output_hidden_states=True``. ``hidden_states[i]`` IS the residual stream
  after block i (index 0 = embeddings), so this matches TransformerLens'
  ``blocks.{i}.hook_resid_post`` exactly when the Bridge preserves raw HF
  weights (its default). Works for any architecture, needs no extra deps —
  used for CPU smoke tests and as the fallback if TransformerBridge cannot
  load a model (the design doc flags Aya Expanse as the risk case).

* ``transformer_lens`` — TransformerLens 3.x ``TransformerBridge`` (the
  non-deprecated loading path), capturing ``hook_embed`` +
  ``blocks.*.hook_resid_post`` via ``run_with_cache``. Compatibility mode is
  OFF by default so numerics match raw HF; enabling it (config
  ``tl_compatibility_mode: true``) folds LayerNorm like the legacy loader.
  Whichever is chosen must be used for ALL models in a sweep — never mix.

``scripts/verify_model_loading.py`` cross-checks the two backends against each
other on the GPU box before the full sweep.

Both pooling strategies over multi-token spans are always computed and stored:
``mean`` (primary) and ``last`` subtoken (robustness check).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .alignment import encode_with_span
from .data import ContrastivePair

POOLINGS = ("mean", "last")


@dataclass
class ExtractionResult:
    """Activations for one side (loan or native) of every pair."""
    mean: np.ndarray  # [n, n_layers+1, d_model]
    last: np.ndarray  # [n, n_layers+1, d_model]
    n_span_tokens: np.ndarray  # [n]


class ActivationBackend:
    """Interface: pooled residual-stream activations for (sentence, span) items."""

    n_layers: int
    d_model: int

    def extract(self, items: list[tuple[str, int, int]], batch_size: int = 8,
                progress: bool = False) -> ExtractionResult:
        raise NotImplementedError


def _pool(hidden: torch.Tensor, start: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
    """hidden: [n_layers+1, T, d] -> (mean over span, last subtoken)."""
    span = hidden[:, start:end, :]
    return span.mean(dim=1), span[:, -1, :]


class HFBackend(ActivationBackend):
    def __init__(self, model_name: str, device: str = "cpu",
                 dtype: str = "auto", hf_kwargs: dict | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch_dtype = {"auto": None, "float32": torch.float32,
                       "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        if torch_dtype is None:
            torch_dtype = torch.float16 if device.startswith("cuda") else torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch_dtype, **(hf_kwargs or {})
        ).to(device).eval()
        self.device = device
        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.d_model = cfg.hidden_size

    @torch.no_grad()
    def extract(self, items, batch_size: int = 8, progress: bool = False) -> ExtractionResult:
        encoded = [encode_with_span(self.tokenizer, s, cs, ce) for s, cs, ce in items]
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        means, lasts, n_tok = [], [], []
        for b0 in range(0, len(encoded), batch_size):
            batch = encoded[b0:b0 + batch_size]
            max_len = max(len(ids) for ids, _ in batch)
            input_ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((len(batch), max_len), dtype=torch.long)
            for j, (ids, _) in enumerate(batch):
                input_ids[j, :len(ids)] = torch.tensor(ids)  # right padding: span indices unchanged
                attn[j, :len(ids)] = 1
            out = self.model(input_ids=input_ids.to(self.device),
                             attention_mask=attn.to(self.device),
                             output_hidden_states=True)
            # [n_layers+1, B, T, d] -> per item pool
            hs = torch.stack(out.hidden_states, dim=0).float()
            for j, (_, span) in enumerate(batch):
                m, l = _pool(hs[:, j], span.start, span.end)
                means.append(m.cpu().numpy())
                lasts.append(l.cpu().numpy())
                n_tok.append(span.n_tokens)
            if progress:
                print(f"    extracted {min(b0 + batch_size, len(encoded))}/{len(encoded)}",
                      flush=True)
        return ExtractionResult(mean=np.stack(means), last=np.stack(lasts),
                                n_span_tokens=np.array(n_tok))


class TLBridgeBackend(ActivationBackend):
    """TransformerLens 3.x TransformerBridge backend (GPU sweep path)."""

    def __init__(self, model_name: str, device: str = "cpu", dtype: str = "auto",
                 compatibility_mode: bool = False, hf_kwargs: dict | None = None):
        try:
            from transformer_lens.model_bridge import TransformerBridge
        except ImportError:
            try:  # alternative export location across 3.x minor versions
                from transformer_lens import TransformerBridge  # type: ignore
            except ImportError as e:
                raise ImportError(
                    "TransformerLens >= 3.0 with TransformerBridge is required for "
                    "backend='transformer_lens'. pip install -r requirements-gpu.txt, "
                    "or use backend='hf'."
                ) from e

        torch_dtype = {"auto": None, "float32": torch.float32,
                       "float16": torch.float16, "bfloat16": torch.bfloat16}[dtype]
        if torch_dtype is None:
            torch_dtype = torch.float16 if device.startswith("cuda") else torch.float32

        # TL 3.x: boot_transformers(model_name, ..., device=..., dtype=...)
        boot = getattr(TransformerBridge, "boot_transformers", None) or getattr(
            TransformerBridge, "boot")
        self.bridge = boot(model_name, device=device, dtype=torch_dtype,
                           **(hf_kwargs or {}))
        if compatibility_mode:
            # Legacy-HookedTransformer-equivalent numerics (folded LayerNorm etc.).
            # Default False: raw HF numerics, matching the hf backend exactly.
            self.bridge.enable_compatibility_mode()
        self.compatibility_mode = compatibility_mode
        self.tokenizer = self.bridge.tokenizer
        self.n_layers = self.bridge.cfg.n_layers
        self.d_model = self.bridge.cfg.d_model
        self.device = device

    @torch.no_grad()
    def extract(self, items, batch_size: int = 8, progress: bool = False) -> ExtractionResult:
        # batch_size is ignored: one sentence per forward keeps hook/padding
        # semantics trivial, and extraction is a tiny fraction of sweep cost.
        hook_names = ["hook_embed"] + [
            f"blocks.{i}.hook_resid_post" for i in range(self.n_layers)]
        name_set = set(hook_names)
        means, lasts, n_tok = [], [], []
        for idx, (sentence, cs, ce) in enumerate(items):
            ids, span = encode_with_span(self.tokenizer, sentence, cs, ce)
            tokens = torch.tensor([ids], device=self.device)
            _, cache = self.bridge.run_with_cache(
                tokens, names_filter=lambda n: n in name_set)
            hidden = torch.stack([cache[h][0] for h in hook_names], dim=0).float()
            m, l = _pool(hidden, span.start, span.end)
            means.append(m.cpu().numpy())
            lasts.append(l.cpu().numpy())
            n_tok.append(span.n_tokens)
            if progress and (idx + 1) % 100 == 0:
                print(f"    extracted {idx + 1}/{len(items)}", flush=True)
        return ExtractionResult(mean=np.stack(means), last=np.stack(lasts),
                                n_span_tokens=np.array(n_tok))


BACKENDS = {"hf": HFBackend, "transformer_lens": TLBridgeBackend}


def make_backend(backend: str, model_name: str, device: str, dtype: str = "auto",
                 tl_compatibility_mode: bool = False,
                 hf_kwargs: dict | None = None) -> ActivationBackend:
    if backend == "transformer_lens":
        return TLBridgeBackend(model_name, device=device, dtype=dtype,
                               compatibility_mode=tl_compatibility_mode,
                               hf_kwargs=hf_kwargs)
    if backend == "hf":
        return HFBackend(model_name, device=device, dtype=dtype, hf_kwargs=hf_kwargs)
    raise ValueError(f"Unknown backend {backend!r}; choose from {sorted(BACKENDS)}")


def extract_pairs(backend: ActivationBackend, pairs: list[ContrastivePair],
                  batch_size: int = 8, progress: bool = False
                  ) -> dict[str, ExtractionResult]:
    loan_items = [(p.loan_sentence, p.loan_char_start, p.loan_char_end) for p in pairs]
    native_items = [(p.native_sentence, p.native_char_start, p.native_char_end)
                    for p in pairs]
    if progress:
        print("  loanword sentences:", flush=True)
    loan = backend.extract(loan_items, batch_size=batch_size, progress=progress)
    if progress:
        print("  native sentences:", flush=True)
    native = backend.extract(native_items, batch_size=batch_size, progress=progress)
    return {"loan": loan, "native": native}


def save_activations(path: Path, results: dict[str, ExtractionResult],
                     pairs: list[ContrastivePair], meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for side, res in results.items():
        arrays[f"{side}_mean"] = res.mean.astype(np.float16)
        arrays[f"{side}_last"] = res.last.astype(np.float16)
        arrays[f"{side}_n_tokens"] = res.n_span_tokens
    np.savez_compressed(path, **arrays)
    meta = dict(meta)
    meta["pair_ids"] = [p.pair_id for p in pairs]
    meta["languages"] = [p.language for p in pairs]
    path.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")


def load_activations(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    path = Path(path)
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    return arrays, meta

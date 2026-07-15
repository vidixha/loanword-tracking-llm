"""End-to-end experiment orchestration.

Per model: extract (or reuse cached) activations -> probe sweep per pooling ->
similarity sweep -> ablations -> scenario call -> results JSON + figures.
Activation caches make the run resumable: extraction (the only GPU-bound
stage) is skipped when its .npz already exists, so probing/ablation reruns are
CPU-cheap after a single GPU pass.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from . import __version__
from .analysis import classify_curve, span_length_confound_check
from .config import ExperimentConfig, ModelSpec
from .data import load_pairs
from .extraction import (extract_pairs, load_activations, make_backend,
                         save_activations)
from .plotting import (plot_pooling_comparison, plot_probe_curves,
                       plot_similarity_curves)
from .probing import (language_control_probe, probe_sweep, subsample_balanced)
from .similarity import similarity_sweep


def activation_cache_path(cfg: ExperimentConfig, model: ModelSpec) -> Path:
    return cfg.out / "activations" / f"{model.slug}.npz"


def ensure_activations(cfg: ExperimentConfig, model: ModelSpec, pairs) -> tuple[dict, dict]:
    cache = activation_cache_path(cfg, model)
    if cache.exists():
        arrays, meta = load_activations(cache)
        if meta.get("pair_ids") == [p.pair_id for p in pairs]:
            print(f"  using cached activations: {cache}", flush=True)
            return arrays, meta
        print(f"  cache {cache} does not match current pair selection; re-extracting",
              flush=True)
    ex = cfg.extraction
    print(f"  loading {model.name} (backend={ex.backend}, device={ex.device}, "
          f"dtype={ex.dtype})", flush=True)
    t0 = time.time()
    backend = make_backend(ex.backend, model.name, device=ex.device, dtype=ex.dtype,
                           tl_compatibility_mode=ex.tl_compatibility_mode,
                           hf_kwargs=ex.hf_kwargs or None)
    results = extract_pairs(backend, pairs, batch_size=ex.batch_size, progress=True)
    meta = {
        "model": model.name, "slug": model.slug, "backend": ex.backend,
        "dtype": ex.dtype, "tl_compatibility_mode": ex.tl_compatibility_mode,
        "n_layers": backend.n_layers, "d_model": backend.d_model,
        "extraction_seconds": round(time.time() - t0, 1),
        "loanword_probe_version": __version__,
        "platform": platform.platform(),
    }
    save_activations(cache, results, pairs, meta)
    print(f"  extracted + cached in {meta['extraction_seconds']}s -> {cache}",
          flush=True)
    # free the model before probing
    del backend
    try:
        import torch
        if ex.device.startswith("cuda"):
            torch.cuda.empty_cache()
    except Exception:
        pass
    arrays, meta = load_activations(cache)
    return arrays, meta


def analyse_model(cfg: ExperimentConfig, model: ModelSpec, pairs,
                  arrays: dict, meta: dict) -> dict:
    languages = [p.language for p in pairs]
    pair_ids = [p.pair_id for p in pairs]
    pr = cfg.probing
    out: dict = {"model": model.name, "slug": model.slug,
                 "n_pairs": len(pairs), "meta": meta}

    out["span_length_confound"] = span_length_confound_check(
        arrays["loan_n_tokens"], arrays["native_n_tokens"])

    fig_dir = cfg.out / "figures"
    pooling_curves: dict[str, np.ndarray] = {}
    for pooling in pr.poolings:
        loan = arrays[f"loan_{pooling}"].astype(np.float32)
        native = arrays[f"native_{pooling}"].astype(np.float32)

        sweep = probe_sweep(loan, native, languages, pair_ids, pooling,
                            n_splits=pr.n_splits, seed=pr.seed,
                            topk_dims=tuple(pr.topk_dims),
                            shuffled_layers=pr.shuffled_layers)
        sim = similarity_sweep(loan, native, languages, pooling)
        scen = classify_curve(sweep.accuracies)
        peak = scen.peak_layer
        lang_ctrl = language_control_probe(loan, native, languages, pair_ids,
                                           layer=peak, n_splits=pr.n_splits,
                                           seed=pr.seed)
        block = {
            "probe": sweep.to_dict(),
            "similarity": sim.to_dict(),
            "scenario": scen.to_dict(),
            "language_control_accuracy_at_peak": lang_ctrl,
        }

        if cfg.ablations.per_language_curves and len(set(languages)) > 1:
            per_lang = {}
            for lang in sorted(set(languages)):
                idx = [i for i, l in enumerate(languages) if l == lang]
                s = probe_sweep(loan[idx], native[idx],
                                [languages[i] for i in idx],
                                [pair_ids[i] for i in idx], pooling,
                                n_splits=pr.n_splits, seed=pr.seed,
                                run_shuffled_control=False)
                per_lang[lang] = s.to_dict()
            block["per_language"] = per_lang
            plot_probe_curves(
                {l: np.array([x["accuracy"] for x in v["layers"]])
                 for l, v in per_lang.items()},
                fig_dir / f"{model.slug}_{pooling}_per_language.png",
                title=f"Per-language probe accuracy — {model.slug} ({pooling})",
                color_by="language")

        if cfg.ablations.balanced_subsample and len(set(languages)) > 1:
            keep = subsample_balanced(languages, seed=pr.seed)
            s = probe_sweep(loan[keep], native[keep],
                            [languages[i] for i in keep],
                            [pair_ids[i] for i in keep], pooling,
                            n_splits=pr.n_splits, seed=pr.seed,
                            run_shuffled_control=False)
            block["balanced_subsample"] = {
                "n_pairs": int(keep.size), "probe": s.to_dict()}

        out[pooling] = block
        pooling_curves[pooling] = sweep.accuracies

        plot_probe_curves(
            {model.slug: sweep.accuracies},
            fig_dir / f"{model.slug}_{pooling}_probe.png",
            stds={model.slug: np.array([l.accuracy_std for l in sweep.layers])},
            title=f"Probe accuracy — {model.slug} ({pooling} pooling)")
        plot_similarity_curves(
            {model.slug: sim.cosine_mean}, {model.slug: sim.cka},
            fig_dir / f"{model.slug}_{pooling}_similarity.png",
            title_prefix=f"{model.slug} ({pooling}):")

    if {"mean", "last"} <= set(pooling_curves):
        plot_pooling_comparison(pooling_curves["mean"], pooling_curves["last"],
                                fig_dir / f"{model.slug}_pooling_comparison.png",
                                model.slug)
    return out


def run_experiment(cfg: ExperimentConfig) -> dict:
    pairs = load_pairs(cfg.data.pairs_path, languages=cfg.data.languages,
                       single_tag_only=cfg.data.single_tag_only,
                       max_pairs=cfg.data.max_pairs)
    if not pairs:
        raise ValueError("No pairs selected — check data config.")
    by_lang: dict[str, int] = {}
    for p in pairs:
        by_lang[p.language] = by_lang.get(p.language, 0) + 1
    print(f"[{cfg.run_name}] {len(pairs)} pairs: {by_lang}", flush=True)

    all_results = {"run_name": cfg.run_name, "n_pairs": len(pairs),
                   "pairs_by_language": by_lang, "models": {}}
    cross_model_curves: dict[str, np.ndarray] = {}
    for model in cfg.models:
        print(f"[{cfg.run_name}] model {model.slug}", flush=True)
        arrays, meta = ensure_activations(cfg, model, pairs)
        res = analyse_model(cfg, model, pairs, arrays, meta)
        all_results["models"][model.slug] = res
        primary = cfg.probing.poolings[0]
        cross_model_curves[model.slug] = np.array(
            [l["accuracy"] for l in res[primary]["probe"]["layers"]])
        # incremental save so a crash mid-sweep keeps finished models
        _write_results(cfg, all_results)

    if len(cross_model_curves) > 1:
        plot_probe_curves(cross_model_curves,
                          cfg.out / "figures" / "cross_model_probe.png",
                          title="Probe accuracy by layer — cross-model "
                                f"({cfg.probing.poolings[0]} pooling)")
    _write_results(cfg, all_results)
    print(f"[{cfg.run_name}] results -> {cfg.out / 'results.json'}", flush=True)
    return all_results


def _write_results(cfg: ExperimentConfig, results: dict) -> None:
    cfg.out.mkdir(parents=True, exist_ok=True)
    (cfg.out / "results.json").write_text(
        json.dumps(results, indent=2, default=_np_default), encoding="utf-8")


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")

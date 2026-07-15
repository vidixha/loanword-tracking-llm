"""Static matplotlib figures for the probe/similarity sweeps.

Conventions (fixed, never cycled): each model and each language keeps one
categorical color slot across every figure, so identity follows the entity.
Palette is a CVD-validated categorical set (worst adjacent pair ΔE 24.2);
lines 2px, recessive hairline grid, direct series labeling via legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# Fixed categorical slots (light mode). Slot order is the CVD-safety mechanism.
_SLOTS = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948"]
MODEL_COLORS: dict[str, str] = {}   # assigned on first sight, in slot order
LANG_COLORS = {"fr": "#2a78d6", "de": "#1baf7a", "es": "#eda100"}

_SURFACE = "#fcfcfb"
_GRID = "#e1e0d9"
_MUTED = "#898781"
_INK = "#0b0b0b"
_CHANCE_COLOR = "#c3c2b7"


def _color_for_model(name: str) -> str:
    if name not in MODEL_COLORS:
        MODEL_COLORS[name] = _SLOTS[len(MODEL_COLORS) % len(_SLOTS)]
    return MODEL_COLORS[name]


def _style_axes(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_facecolor(_SURFACE)
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_MUTED, labelsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel(xlabel, color=_INK, fontsize=10)
    ax.set_ylabel(ylabel, color=_INK, fontsize=10)
    ax.set_title(title, color=_INK, fontsize=11)


def _new_fig(figsize=(7.0, 4.2)):
    fig, ax = plt.subplots(figsize=figsize, facecolor=_SURFACE)
    return fig, ax


def _save(fig, out_path: Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, facecolor=_SURFACE)
    plt.close(fig)


def plot_probe_curves(curves: dict[str, np.ndarray], out_path: Path,
                      stds: dict[str, np.ndarray] | None = None,
                      title: str = "Loanword vs. native probe accuracy by layer",
                      color_by: str = "model") -> None:
    """curves: series name -> per-layer accuracy (layer 0 = embeddings)."""
    fig, ax = _new_fig()
    for name, acc in curves.items():
        layers = np.arange(len(acc))
        color = LANG_COLORS.get(name) if color_by == "language" else None
        color = color or _color_for_model(name)
        ax.plot(layers, acc, color=color, linewidth=2, marker="o",
                markersize=4, label=name)
        if stds and name in stds:
            s = np.asarray(stds[name])
            ax.fill_between(layers, acc - s, acc + s, color=color, alpha=0.15,
                            linewidth=0)
    ax.axhline(0.5, color=_CHANCE_COLOR, linewidth=1.5, linestyle="--")
    ax.annotate("chance", xy=(0.99, 0.5), xycoords=("axes fraction", "data"),
                ha="right", va="bottom", fontsize=8, color=_MUTED)
    ax.set_ylim(0.35, 1.02)
    _style_axes(ax, "layer (0 = embeddings)", "probe accuracy (grouped CV)", title)
    if len(curves) > 1:
        ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    _save(fig, out_path)


def plot_similarity_curves(cosine: dict[str, list[float]],
                           cka: dict[str, list[float]], out_path: Path,
                           title_prefix: str = "") -> None:
    """Two panels sharing the layer axis: paired cosine and linear CKA."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), facecolor=_SURFACE)
    for ax, series, ylabel, sub in (
        (axes[0], cosine, "paired cosine similarity", "cosine(loan, native) by layer"),
        (axes[1], cka, "linear CKA", "CKA(loan set, native set) by layer"),
    ):
        for name, vals in series.items():
            ax.plot(np.arange(len(vals)), vals, color=_color_for_model(name),
                    linewidth=2, marker="o", markersize=4, label=name)
        _style_axes(ax, "layer (0 = embeddings)", ylabel,
                    (title_prefix + " " if title_prefix else "") + sub)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    _save(fig, out_path)


def plot_pooling_comparison(mean_acc: np.ndarray, last_acc: np.ndarray,
                            out_path: Path, model_name: str) -> None:
    """Mean vs. last-subtoken pooling for one model (robustness ablation)."""
    fig, ax = _new_fig()
    layers = np.arange(len(mean_acc))
    color = _color_for_model(model_name)
    ax.plot(layers, mean_acc, color=color, linewidth=2, marker="o",
            markersize=4, label="mean pooling")
    ax.plot(layers, last_acc, color=color, linewidth=2, marker="o",
            markersize=4, linestyle="--", alpha=0.65, label="last subtoken")
    ax.axhline(0.5, color=_CHANCE_COLOR, linewidth=1.5, linestyle="--")
    ax.set_ylim(0.35, 1.02)
    _style_axes(ax, "layer (0 = embeddings)", "probe accuracy (grouped CV)",
                f"Pooling robustness — {model_name}")
    ax.legend(frameon=False, fontsize=9, labelcolor=_INK)
    _save(fig, out_path)

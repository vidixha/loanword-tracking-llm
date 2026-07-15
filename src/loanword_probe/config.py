"""YAML experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModelSpec:
    name: str          # HF hub id or local path
    slug: str          # filesystem-safe short name


@dataclass
class DataConfig:
    pairs_path: str = "data/processed/pairs.jsonl"
    languages: list[str] = field(default_factory=lambda: ["fr", "de", "es"])
    single_tag_only: bool = False
    max_pairs: int | None = None


@dataclass
class ExtractionConfig:
    backend: str = "hf"                # "hf" | "transformer_lens"
    device: str = "cpu"
    dtype: str = "auto"                # auto -> fp16 on cuda, fp32 on cpu
    batch_size: int = 8
    tl_compatibility_mode: bool = False
    hf_kwargs: dict = field(default_factory=dict)


@dataclass
class ProbingConfig:
    n_splits: int = 5
    seed: int = 0
    poolings: list[str] = field(default_factory=lambda: ["mean", "last"])
    topk_dims: list[int] = field(default_factory=lambda: [1, 8, 64])
    shuffled_layers: str = "peak"      # "peak" | "all"


@dataclass
class AblationConfig:
    per_language_curves: bool = True
    balanced_subsample: bool = True


@dataclass
class ExperimentConfig:
    run_name: str
    models: list[ModelSpec]
    data: DataConfig = field(default_factory=DataConfig)
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)
    probing: ProbingConfig = field(default_factory=ProbingConfig)
    ablations: AblationConfig = field(default_factory=AblationConfig)
    output_dir: str = ""

    def __post_init__(self):
        if not self.output_dir:
            self.output_dir = f"results/{self.run_name}"

    @property
    def out(self) -> Path:
        return Path(self.output_dir)


def load_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ExperimentConfig(
        run_name=raw["run_name"],
        models=[ModelSpec(**m) for m in raw["models"]],
        data=DataConfig(**raw.get("data", {})),
        extraction=ExtractionConfig(**raw.get("extraction", {})),
        probing=ProbingConfig(**raw.get("probing", {})),
        ablations=AblationConfig(**raw.get("ablations", {})),
        output_dir=raw.get("output_dir", ""),
    )

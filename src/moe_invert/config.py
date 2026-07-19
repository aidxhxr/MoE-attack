"""Typed configuration for every stage of the pipeline.

One YAML file describes a full experiment: which victim model to instrument, which
corpus to run through it, where the traces land, and how the decoder is trained.
Stages read the same file so that a trace directory and a decoder can never drift
apart in layer count, expert count, or chunk length.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


@dataclass
class ModelConfig:
    """The victim MoE model whose router is observed."""

    # "hf" instruments a real checkpoint; "synthetic" uses the toy router in synth.py.
    source: str = "hf"
    model_id: str = "openai/gpt-oss-20b"
    tokenizer_id: str | None = None  # defaults to model_id
    num_layers: int = 24
    num_experts: int = 32
    top_k: int = 4
    vocab_size: int = 201088
    dtype: str = "bfloat16"
    device: str = "auto"  # auto -> cuda > mps > cpu

    def __post_init__(self) -> None:
        if self.source not in ("hf", "synthetic"):
            raise ConfigError(f"model.source must be 'hf' or 'synthetic', got {self.source!r}")
        if self.top_k > self.num_experts:
            raise ConfigError("model.top_k cannot exceed model.num_experts")
        if self.num_experts > 64:
            # set_key packs an expert set into a 64-bit mask.
            raise ConfigError("model.num_experts > 64 is not supported by the bitmask encoding")

    @property
    def tokenizer(self) -> str:
        return self.tokenizer_id or self.model_id


@dataclass
class DataConfig:
    """The corpus fed through the victim model."""

    dataset: str = "Skylion007/openwebtext"
    split: str = "train"
    text_field: str = "text"
    streaming: bool = True
    # Point at a local .txt/.jsonl to bypass the Hub entirely.
    local_path: str | None = None
    chunk_len: int = 32
    train_tokens: int = 100_000_000
    eval_tokens: int = 10_000_000
    # Documents are consumed in order; the eval split starts after this many docs of
    # training data, so the two splits never share a document.
    split_gap_docs: int = 1000


@dataclass
class ExtractConfig:
    out_dir: str = "data/traces"
    batch_chunks: int = 64  # chunks per forward pass
    chunks_per_shard: int = 65536
    # Recompute top-k from router logits and assert it matches the hooked indices.
    verify_hooks: bool = False


@dataclass
class DecoderConfig:
    kind: str = "seq"  # "mlp" | "seq"
    # --- MLP baseline ---
    mlp_hidden: int = 1024
    mlp_layers: int = 3  # weight layers, i.e. 3 == paper's "3-layer MLP"
    # --- sequence decoder ---
    d_layer: int = 32  # width of the per-layer expert-selection MLP
    d_model: int = 512
    n_blocks: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.0
    # "full" keeps the victim vocabulary (comparable to the paper); "observed"
    # remaps to tokens seen in training, which shrinks the output head for smoke runs.
    vocab_mode: str = "full"

    def __post_init__(self) -> None:
        if self.kind not in ("mlp", "seq"):
            raise ConfigError(f"decoder.kind must be 'mlp' or 'seq', got {self.kind!r}")
        if self.vocab_mode not in ("full", "observed"):
            raise ConfigError(f"decoder.vocab_mode must be 'full' or 'observed'")
        if self.mlp_layers < 2:
            raise ConfigError("decoder.mlp_layers must be >= 2")


@dataclass
class TrainConfig:
    train_dir: str = "data/traces/train"
    eval_dir: str = "data/traces/eval"
    out_dir: str = "runs/default"
    batch_size: int = 256  # in chunks
    steps: int = 20000
    lr: float = 3e-4
    min_lr_frac: float = 0.1
    weight_decay: float = 0.01
    warmup_steps: int = 500
    grad_clip: float = 1.0
    eval_every: int = 1000
    eval_batches: int = 50
    ckpt_every: int = 5000
    amp: bool = True
    num_workers: int = 2
    # Cap on training chunks, used for the Fig. 2 data-scaling sweep.
    max_train_tokens: int | None = None
    # Corruption applied to *training* traces (0.0 = clean, as in the paper).
    train_noise: float = 0.0


@dataclass
class EvalConfig:
    topk: tuple[int, ...] = (1, 5, 10)
    max_eval_tokens: int | None = None
    noise_rates: tuple[float, ...] = tuple(round(0.1 * i, 1) for i in range(11))
    # Fig. 5 is computed on a slice rather than the whole eval split.
    freq_slice_tokens: int = 2_000_000
    freq_bins: int = 18
    # Fig. 3 entropy is streamed over this many tokens (support is bounded, so this
    # can be large); Fig. 4's pairwise MI holds a subsample in memory instead.
    info_tokens: int = 10_000_000
    mi_tokens: int = 1_000_000


@dataclass
class Config:
    name: str = "default"
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def run_dir(self) -> Path:
        return Path(self.train.out_dir)


_SECTIONS = {
    "model": ModelConfig,
    "data": DataConfig,
    "extract": ExtractConfig,
    "decoder": DecoderConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
}


def _build(cls: type, values: dict[str, Any], where: str):
    known = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(values) - set(known)
    if unknown:
        raise ConfigError(f"unknown key(s) in {where}: {sorted(unknown)}")
    coerced = {}
    for key, value in values.items():
        # YAML gives lists where the dataclass wants tuples (topk, noise_rates).
        if isinstance(value, list) and "tuple" in str(known[key].type):
            value = tuple(value)
        coerced[key] = value
    return cls(**coerced)


def from_dict(raw: dict[str, Any]) -> Config:
    raw = dict(raw)
    sections = {}
    for name, cls in _SECTIONS.items():
        sections[name] = _build(cls, raw.pop(name, None) or {}, name)
    top = _build(Config, raw, "top level")
    return dataclasses.replace(top, **sections)


def load(path: str | Path) -> Config:
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} must contain a YAML mapping")
    return from_dict(raw)


def to_dict(cfg: Config) -> dict[str, Any]:
    return dataclasses.asdict(cfg)


def add_config_arg(parser) -> None:
    """Shared CLI surface: `--config path.yaml --set a.b=c`."""
    parser.add_argument("--config", required=True, help="path to a YAML experiment config")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override a config value, e.g. --set train.steps=100",
    )


def load_from_args(args) -> Config:
    cfg = load(args.config)
    for override in args.set:
        if "=" not in override:
            raise ConfigError(f"--set expects SECTION.KEY=VALUE, got {override!r}")
        dotted, value = override.split("=", 1)
        obj = cfg
        parts = dotted.split(".")
        for part in parts[:-1]:
            if not hasattr(obj, part):
                raise ConfigError(f"no config section {part!r} in {dotted!r}")
            obj = getattr(obj, part)
        leaf = parts[-1]
        if not hasattr(obj, leaf):
            raise ConfigError(f"no config key {leaf!r} in {dotted!r}")
        setattr(obj, leaf, yaml.safe_load(value))
    return cfg

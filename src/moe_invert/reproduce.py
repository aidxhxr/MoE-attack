"""Run every experiment in the paper and emit Figures 1-6.

    python -m moe_invert.reproduce --config configs/gptoss20b.yaml

Assumes traces already exist (run ``moe_invert.extract`` first). Stages:

1. MLP baseline                       -> mlp.json      (Fig. 1, left)
2. Sequence decoder at 1M/10M/100M    -> scaling.json  (Fig. 1 right, Fig. 2)
3. Noise + frequency sweeps           -> eval.json     (Figs. 5, 6)
4. Layerwise entropy / MI             -> info.json     (Figs. 3, 4)
5. Figures

Each stage is skippable so a partial rerun does not redo expensive training.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

from . import config as config_mod
from . import infotheory, plots, train
from .evaluate import frequency_sweep, load_checkpoint, noise_sweep
from .extract import pick_device

DEFAULT_SIZES = (1_000_000, 10_000_000, 100_000_000)


def _variant(cfg, *, kind: str, out_dir: Path, max_train_tokens: int | None):
    """A copy of the config for one training run, leaving the original untouched."""
    decoder = dataclasses.replace(cfg.decoder, kind=kind)
    trainer = dataclasses.replace(
        cfg.train, out_dir=str(out_dir), max_train_tokens=max_train_tokens
    )
    return dataclasses.replace(cfg, decoder=decoder, train=trainer)


def run(cfg, sizes=DEFAULT_SIZES, stages=("mlp", "scaling", "sweeps", "info", "plots")) -> None:
    root = cfg.run_dir
    root.mkdir(parents=True, exist_ok=True)

    if "mlp" in stages:
        print("\n=== 3-layer MLP baseline (Fig. 1) ===")
        best = train.run(_variant(cfg, kind="mlp", out_dir=root / "mlp", max_train_tokens=None))
        (root / "mlp.json").write_text(json.dumps(best, indent=2) + "\n")

    seq_dirs = {size: root / f"seq-{size}" for size in sizes}
    if "scaling" in stages:
        scaling = {}
        for size in sizes:
            print(f"\n=== sequence decoder, {size:,} training tokens (Fig. 2) ===")
            scaling[str(size)] = train.run(
                _variant(cfg, kind="seq", out_dir=seq_dirs[size], max_train_tokens=size)
            )
            (root / "scaling.json").write_text(json.dumps(scaling, indent=2) + "\n")

    if "sweeps" in stages:
        largest = _variant(cfg, kind="seq", out_dir=seq_dirs[max(sizes)], max_train_tokens=max(sizes))
        ckpt = seq_dirs[max(sizes)] / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"{ckpt} missing; run the 'scaling' stage first")
        device = pick_device(cfg.model.device)
        model, vocab, _ = load_checkpoint(largest, ckpt, device)
        print("\n=== noise sweep (Fig. 6) ===")
        noise = noise_sweep(largest, model, vocab, device)
        print("\n=== frequency sweep (Fig. 5) ===")
        frequency = frequency_sweep(largest, model, vocab, device)
        (root / "eval.json").write_text(
            json.dumps({"checkpoint": str(ckpt), "noise": noise, "frequency": frequency}, indent=2)
            + "\n"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if "info" in stages:
        print("\n=== layerwise information analysis (Figs. 3, 4) ===")
        info = infotheory.analyze(cfg)
        (root / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    if "plots" in stages:
        print("\n=== figures ===")
        for path in plots.render_all(root):
            print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_mod.add_config_arg(parser)
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=list(DEFAULT_SIZES),
        help="training-set sizes in tokens for the Fig. 2 sweep",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["mlp", "scaling", "sweeps", "info", "plots"],
        choices=["mlp", "scaling", "sweeps", "info", "plots"],
    )
    args = parser.parse_args()
    run(config_mod.load_from_args(args), sizes=tuple(args.sizes), stages=tuple(args.stages))


if __name__ == "__main__":
    main()

"""Stage 1: run a corpus through the victim MoE and record expert selections.

Prefill only — the paper runs 32-token chunks through the model with no
autoregressive generation (§5), so every chunk is one independent forward pass and
routing at position t depends only on positions <= t inside that chunk.

    python -m moe_invert.extract --config configs/gptoss20b.yaml

Writes ``<extract.out_dir>/train`` and ``<extract.out_dir>/eval``.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import config as config_mod
from . import data as data_mod
from . import synth
from .routers import RouterTap
from .traces import ShardWriter, TraceMeta

_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_victim(cfg, device: torch.device):
    """Load the model to instrument, plus its tokenizer."""
    if cfg.model.source == "synthetic":
        model = synth.build(cfg).to(device)
        tokenizer = synth.SyntheticTokenizer(cfg.model.vocab_size)
        return model, tokenizer

    from transformers import AutoModelForCausalLM

    dtype = _DTYPES.get(cfg.model.dtype)
    if dtype is None:
        raise ValueError(f"unsupported model.dtype {cfg.model.dtype!r}")
    if device.type == "mps" and dtype is torch.bfloat16:
        dtype = torch.float16
    model = AutoModelForCausalLM.from_pretrained(cfg.model.model_id, dtype=dtype)
    model.to(device)
    model.eval()
    return model, data_mod.load_tokenizer(cfg)


def _writer(cfg, split: str, spec) -> ShardWriter:
    meta = TraceMeta(
        model_id=cfg.model.model_id if cfg.model.source == "hf" else "synthetic",
        num_layers=spec.num_layers,
        num_experts=spec.num_experts,
        top_k=spec.top_k,
        vocab_size=cfg.model.vocab_size,
        chunk_len=cfg.data.chunk_len,
        split=split,
    )
    out = Path(cfg.extract.out_dir) / split
    if (out / "meta.json").exists():
        # Resume: keep the counts already on disk so shard numbering continues.
        existing = TraceMeta.from_json(out / "meta.json")
        meta.num_chunks, meta.num_tokens = existing.num_chunks, existing.num_tokens
    return ShardWriter(out, meta, cfg.extract.chunks_per_shard)


def run(cfg) -> dict[str, int]:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.model.device)
    model, tokenizer = build_victim(cfg, device)

    tap = RouterTap(model, verify=cfg.extract.verify_hooks)
    tap.spec.check(cfg.model)
    print(f"instrumented {tap.spec.num_layers} routers "
          f"(n={tap.spec.num_experts}, k={tap.spec.top_k}) on {device}")

    writers = {
        split: _writer(cfg, split, tap.spec) for split in (data_mod.TRAIN, data_mod.EVAL)
    }
    # Resume support: chunks already extracted are re-tokenized but not re-run.
    skip = {split: w.resume_from() for split, w in writers.items()}
    seen = {split: 0 for split in writers}
    if any(skip.values()):
        print(f"resuming; already on disk: {skip}")

    start = time.time()
    with tap.capture(), torch.no_grad():
        for split, batch in data_mod.iter_batches(cfg, tokenizer, cfg.extract.batch_chunks):
            count = batch.shape[0]
            if seen[split] + count <= skip[split]:
                seen[split] += count
                continue
            input_ids = torch.from_numpy(batch.astype(np.int64)).to(device)
            model(input_ids)
            trace = tap.stack(*input_ids.shape).numpy()
            writers[split].add(trace, batch)
            seen[split] += count
            total = writers[data_mod.TRAIN].meta.num_tokens
            if seen[data_mod.TRAIN] % (cfg.extract.batch_chunks * 200) == 0:
                rate = total / max(time.time() - start, 1e-6)
                print(f"  train tokens={total:,} ({rate:,.0f} tok/s)", flush=True)

    counts = {}
    for split, writer in writers.items():
        writer.close()
        counts[split] = writer.meta.num_tokens
        print(f"{split}: {writer.meta.num_chunks:,} chunks / {writer.meta.num_tokens:,} tokens "
              f"-> {writer.dir}")
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_mod.add_config_arg(parser)
    args = parser.parse_args()
    run(config_mod.load_from_args(args))


if __name__ == "__main__":
    main()

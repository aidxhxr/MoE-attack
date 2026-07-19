"""Stage 4a: train a decoder to invert traces back into tokens.

Both decoders are fit by maximum likelihood, as in the paper (§5): "we train a
decoder p_theta(x_1:T | I) by maximum likelihood, i.e., minimizing the negative
log-likelihood over training pairs (x_1:T, I)."

    python -m moe_invert.train --config configs/gptoss20b.yaml --set decoder.kind=seq

``train.max_train_tokens`` caps the training set, which is how the Figure 2
data-scaling sweep (1M / 10M / 100M tokens) is produced.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import config as config_mod
from . import vocab as vocab_mod
from .evaluate import _fmt, evaluate, make_loader
from .extract import pick_device
from .models import build_decoder
from .traces import TraceDataset
from .vocab import IGNORE


def lr_at(step: int, cfg) -> float:
    """Linear warmup then cosine decay to ``min_lr_frac * lr``."""
    train = cfg.train
    if step < train.warmup_steps:
        return train.lr * (step + 1) / max(train.warmup_steps, 1)
    progress = (step - train.warmup_steps) / max(train.steps - train.warmup_steps, 1)
    cosine = 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return train.lr * (train.min_lr_frac + (1 - train.min_lr_frac) * cosine)


def _infinite(loader):
    while True:
        yield from loader


def run(cfg) -> dict:
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.model.device)
    out_dir = cfg.run_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    max_chunks = (
        None
        if cfg.train.max_train_tokens is None
        else max(1, cfg.train.max_train_tokens // cfg.data.chunk_len)
    )
    train_ds = TraceDataset(
        cfg.train.train_dir, max_chunks=max_chunks, noise=cfg.train.train_noise, seed=cfg.seed
    )
    eval_ds = TraceDataset(
        cfg.train.eval_dir,
        max_chunks=None
        if cfg.eval.max_eval_tokens is None
        else max(1, cfg.eval.max_eval_tokens // cfg.data.chunk_len),
    )
    vocab = vocab_mod.build(cfg, train_ds)

    model = build_decoder(cfg, train_ds, vocab.size).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(
        f"{cfg.decoder.kind} decoder: {params / 1e6:.1f}M params, "
        f"out_vocab={vocab.size:,}, train={train_ds.num_tokens:,} tokens, "
        f"eval={eval_ds.num_tokens:,} tokens, device={device}"
    )

    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay, betas=(0.9, 0.95)
    )
    scaler = torch.amp.GradScaler(enabled=cfg.train.amp and device.type == "cuda")

    train_loader = make_loader(
        train_ds, cfg.train.batch_size, cfg.train.num_workers, shuffle=True
    )
    eval_loader = make_loader(eval_ds, cfg.train.batch_size, cfg.train.num_workers)
    batches = _infinite(train_loader)

    metrics_path = out_dir / "metrics.jsonl"
    metrics_file = metrics_path.open("a")
    best = {"top1": -1.0}
    start = time.time()
    model.train()

    for step in range(cfg.train.steps):
        lr = lr_at(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr

        trace, tokens = next(batches)
        trace, tokens = trace.to(device), tokens.to(device)
        targets = vocab.to_slots(tokens)

        with _amp(device, cfg.train.amp):
            logits = model(trace)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=IGNORE,
            )

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.train.grad_clip:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
        scaler.step(opt)
        scaler.update()

        if step % 50 == 0:
            print(f"step {step:6d}  loss {loss.item():7.4f}  lr {lr:.2e}", flush=True)

        last = step == cfg.train.steps - 1
        if (step + 1) % cfg.train.eval_every == 0 or last:
            stats = evaluate(
                model,
                eval_loader,
                vocab,
                device,
                tuple(cfg.eval.topk),
                max_batches=cfg.train.eval_batches,
                amp=cfg.train.amp,
            )
            record = {
                "step": step + 1,
                "train_loss": float(loss.item()),
                "train_tokens": train_ds.num_tokens,
                "elapsed_s": time.time() - start,
                **stats,
            }
            metrics_file.write(json.dumps(record) + "\n")
            metrics_file.flush()
            print(f"  eval @ {step + 1}: " + _fmt(stats, cfg.eval.topk))
            if stats["top1"] > best["top1"]:
                best = record
                _save(out_dir / "best.pt", model, vocab, cfg, record)
        if (step + 1) % cfg.train.ckpt_every == 0 or last:
            _save(out_dir / "last.pt", model, vocab, cfg, {"step": step + 1})

    metrics_file.close()
    (out_dir / "best.json").write_text(json.dumps(best, indent=2) + "\n")
    print("best: " + _fmt(best, cfg.eval.topk))
    return best


def _amp(device: torch.device, enabled: bool):
    if not enabled or device.type == "cpu":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def _save(path: Path, model, vocab, cfg, record: dict) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "vocab": vocab.state_dict(),
            "config": config_mod.to_dict(cfg),
            "record": record,
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_mod.add_config_arg(parser)
    args = parser.parse_args()
    run(config_mod.load_from_args(args))


if __name__ == "__main__":
    main()

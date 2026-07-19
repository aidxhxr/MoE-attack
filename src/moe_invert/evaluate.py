"""Stage 4b: exact-token reconstruction accuracy and the paper's eval sweeps.

The headline metric throughout the paper is *exact token* top-1/top-5/top-10
accuracy on a held-out OpenWebText split (§5). This module computes that, plus the
three sweeps behind Figures 5, 6 and (with train.py) 2.

    python -m moe_invert.evaluate --config configs/smoke.yaml \
        --checkpoint runs/smoke-seq/best.pt --sweeps accuracy noise frequency
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import config as config_mod
from .extract import pick_device
from .models import build_decoder
from .traces import TraceDataset, token_counts
from .vocab import IGNORE, VocabMap


# --------------------------------------------------------------------------------------
# core accuracy
# --------------------------------------------------------------------------------------


def topk_hits(logits: torch.Tensor, targets: torch.Tensor, ks: tuple[int, ...]) -> dict[int, int]:
    """Hits per k over a flat batch of positions.

    Positions whose target has no output slot (``IGNORE``, only possible under
    ``vocab_mode: observed``) are counted as misses, never dropped — otherwise the
    reported accuracy would quietly exclude the hardest tokens.
    """
    max_k = min(max(ks), logits.shape[-1])
    top = logits.topk(max_k, dim=-1).indices  # [N, max_k]
    valid = targets != IGNORE
    match = (top == targets.unsqueeze(-1)) & valid.unsqueeze(-1)
    return {k: int(match[:, : min(k, max_k)].any(dim=-1).sum().item()) for k in ks}


@torch.no_grad()
def evaluate(
    model,
    loader: DataLoader,
    vocab: VocabMap,
    device: torch.device,
    ks: tuple[int, ...] = (1, 5, 10),
    max_batches: int | None = None,
    amp: bool = True,
) -> dict[str, float]:
    """Top-k accuracy (and mean loss) over a trace loader."""
    was_training = model.training
    model.eval()
    hits = {k: 0 for k in ks}
    total = 0
    loss_sum = 0.0
    loss_count = 0
    for step, (trace, tokens) in enumerate(loader):
        if max_batches is not None and step >= max_batches:
            break
        trace, tokens = trace.to(device), tokens.to(device)
        targets = vocab.to_slots(tokens)
        with _autocast(device, amp):
            logits = model(trace)
        flat_logits = logits.reshape(-1, logits.shape[-1]).float()
        flat_targets = targets.reshape(-1)
        batch_hits = topk_hits(flat_logits, flat_targets, ks)
        for k in ks:
            hits[k] += batch_hits[k]
        total += flat_targets.numel()
        valid = flat_targets != IGNORE
        if valid.any():
            loss_sum += float(
                torch.nn.functional.cross_entropy(
                    flat_logits, flat_targets, ignore_index=IGNORE
                ).item()
            )
            loss_count += 1
    model.train(was_training)
    out = {f"top{k}": (hits[k] / total if total else 0.0) for k in ks}
    out["loss"] = loss_sum / max(loss_count, 1)
    out["tokens"] = float(total)
    return out


def _autocast(device: torch.device, enabled: bool):
    if not enabled or device.type == "cpu":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_loader(dataset: TraceDataset, batch_size: int, num_workers: int = 0, shuffle: bool = False):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
    )


# --------------------------------------------------------------------------------------
# sweeps
# --------------------------------------------------------------------------------------


def noise_sweep(cfg, model, vocab, device, rates=None) -> list[dict]:
    """Figure 6: accuracy vs. the fraction of expert selections corrupted.

    Corruption is applied at evaluation time only — it models measurement error or
    a mitigation acting on the observed trace, not a change to the victim model.
    """
    rates = tuple(cfg.eval.noise_rates if rates is None else rates)
    max_chunks = _chunk_cap(cfg.eval.max_eval_tokens, cfg.data.chunk_len)
    results = []
    for rate in rates:
        dataset = TraceDataset(
            cfg.train.eval_dir, max_chunks=max_chunks, noise=rate, seed=cfg.seed
        )
        loader = make_loader(dataset, cfg.train.batch_size, cfg.train.num_workers)
        metrics = evaluate(model, loader, vocab, device, cfg.eval.topk, amp=cfg.train.amp)
        metrics["noise"] = float(rate)
        print(f"  noise={rate:.1f}  " + _fmt(metrics, cfg.eval.topk))
        results.append(metrics)
    return results


def frequency_sweep(cfg, model, vocab, device) -> list[dict]:
    """Figure 5: accuracy bucketed by how often a token occurred in training.

    Rare tokens are the interesting case: they are where reconstruction fails, and
    where high-entropy secrets (passwords, API keys) live.
    """
    train_ds = TraceDataset(cfg.train.train_dir)
    counts = token_counts(train_ds, cfg.model.vocab_size)
    eval_ds = TraceDataset(
        cfg.train.eval_dir, max_chunks=_chunk_cap(cfg.eval.freq_slice_tokens, cfg.data.chunk_len)
    )
    loader = make_loader(eval_ds, cfg.train.batch_size, cfg.train.num_workers)
    ks = tuple(cfg.eval.topk)

    # Bucket edges are uniform in log10(count), matching the paper's x axis.
    edges = np.linspace(0.0, max(np.log10(max(counts.max(), 10)), 1.0), cfg.eval.freq_bins + 1)
    hits = np.zeros((cfg.eval.freq_bins, len(ks)), dtype=np.int64)
    totals = np.zeros(cfg.eval.freq_bins, dtype=np.int64)

    model.eval()
    with torch.no_grad():
        for trace, tokens in loader:
            trace = trace.to(device)
            targets = vocab.to_slots(tokens.to(device))
            with _autocast(device, cfg.train.amp):
                logits = model(trace)
            flat_logits = logits.reshape(-1, logits.shape[-1]).float()
            flat_targets = targets.reshape(-1)
            max_k = min(max(ks), flat_logits.shape[-1])
            top = flat_logits.topk(max_k, dim=-1).indices
            correct = (top == flat_targets.unsqueeze(-1)) & (flat_targets != IGNORE).unsqueeze(-1)
            correct_np = np.stack(
                [correct[:, : min(k, max_k)].any(dim=-1).cpu().numpy() for k in ks], axis=1
            )
            token_counts_here = counts[tokens.reshape(-1).numpy()]
            bins = np.digitize(np.log10(np.maximum(token_counts_here, 1)), edges) - 1
            bins = np.clip(bins, 0, cfg.eval.freq_bins - 1)
            np.add.at(totals, bins, 1)
            for j in range(len(ks)):
                np.add.at(hits[:, j], bins, correct_np[:, j].astype(np.int64))

    centers = (edges[:-1] + edges[1:]) / 2
    results = []
    for b in range(cfg.eval.freq_bins):
        if totals[b] == 0:
            continue
        row = {"log10_count": float(centers[b]), "tokens": int(totals[b])}
        row.update({f"top{k}": float(hits[b, j] / totals[b]) for j, k in enumerate(ks)})
        results.append(row)
    return results


def _chunk_cap(token_budget: int | None, chunk_len: int) -> int | None:
    return None if token_budget is None else max(1, token_budget // chunk_len)


def _fmt(metrics: dict, ks) -> str:
    return "  ".join(f"top{k}={100 * metrics[f'top{k}']:.1f}%" for k in ks)


# --------------------------------------------------------------------------------------
# checkpoints & CLI
# --------------------------------------------------------------------------------------


def load_checkpoint(cfg, path: str | Path, device: torch.device):
    """Rebuild a decoder from a training checkpoint."""
    state = torch.load(path, map_location=device, weights_only=False)
    vocab = VocabMap.from_state_dict(state["vocab"])
    dataset = TraceDataset(cfg.train.eval_dir, max_chunks=1)
    model = build_decoder(cfg, dataset, vocab.size).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, vocab, state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_mod.add_config_arg(parser)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--sweeps",
        nargs="+",
        default=["accuracy"],
        choices=["accuracy", "noise", "frequency"],
    )
    parser.add_argument("--out", default=None, help="results json (default: <run_dir>/eval.json)")
    args = parser.parse_args()

    cfg = config_mod.load_from_args(args)
    device = pick_device(cfg.model.device)
    model, vocab, _ = load_checkpoint(cfg, args.checkpoint, device)

    results: dict[str, object] = {"checkpoint": str(args.checkpoint)}
    if "accuracy" in args.sweeps:
        dataset = TraceDataset(
            cfg.train.eval_dir, max_chunks=_chunk_cap(cfg.eval.max_eval_tokens, cfg.data.chunk_len)
        )
        loader = make_loader(dataset, cfg.train.batch_size, cfg.train.num_workers)
        metrics = evaluate(model, loader, vocab, device, cfg.eval.topk, amp=cfg.train.amp)
        print("held-out: " + _fmt(metrics, cfg.eval.topk))
        results["accuracy"] = metrics
    if "noise" in args.sweeps:
        print("noise sweep (Figure 6):")
        results["noise"] = noise_sweep(cfg, model, vocab, device)
    if "frequency" in args.sweeps:
        print("frequency sweep (Figure 5):")
        results["frequency"] = frequency_sweep(cfg, model, vocab, device)

    out = Path(args.out) if args.out else cfg.run_dir / "eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

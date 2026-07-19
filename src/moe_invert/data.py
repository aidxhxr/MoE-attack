"""Corpus loading and contiguous chunking.

The paper trains the sequence decoder "on contiguous token sequences (not shuffled
tokens), preserving the natural order in which tokens (and therefore selected
experts) appear" (§3), and evaluates on a held-out OpenWebText split "disjoint from
training" (§5). Both properties are structural here: documents are consumed in
stream order, packed end to end, and cut into fixed-length chunks; the eval split
begins only after the training budget is met plus a gap of whole documents.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np

TRAIN = "train"
EVAL = "eval"


def load_tokenizer(cfg):
    """Tokenizer of the victim model (assumed known to the adversary, §3)."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.model.tokenizer)


def iter_documents(cfg) -> Iterator[str]:
    """Yield raw documents in a fixed order."""
    data = cfg.data
    if data.local_path:
        yield from _iter_local(Path(data.local_path), data.text_field)
        return
    try:
        from datasets import load_dataset
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "`datasets` is required to stream OpenWebText; `pip install datasets`, "
            "or set data.local_path to a local .txt/.jsonl corpus"
        ) from exc
    stream = load_dataset(data.dataset, split=data.split, streaming=data.streaming)
    for record in stream:
        text = record.get(data.text_field)
        if text:
            yield text


def _iter_local(path: Path, text_field: str) -> Iterator[str]:
    if path.is_dir():
        for child in sorted(path.iterdir()):
            yield from _iter_local(child, text_field)
        return
    if path.suffix in (".jsonl", ".ndjson"):
        with path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    text = record.get(text_field)
                    if text:
                        yield text
    else:
        # Blank-line-separated paragraphs are documents. Treating the whole file as
        # one document would make `split_gap_docs` unsatisfiable and silently starve
        # the eval split.
        for block in path.read_text(errors="replace").split("\n\n"):
            block = block.strip()
            if block:
                yield block


def _encode(tokenizer, text: str) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    eos = getattr(tokenizer, "eos_token_id", None)
    # A document separator keeps chunk boundaries from silently welding two
    # unrelated documents into one 32-token "sentence".
    return ids + [eos] if eos is not None else ids


def iter_split_chunks(cfg, tokenizer) -> Iterator[tuple[str, np.ndarray]]:
    """Single pass over the corpus yielding ``(split, chunk[uint32])``.

    Emitting both splits from one pass is what makes them provably disjoint: the
    train budget is filled first, ``data.split_gap_docs`` whole documents are then
    discarded, and everything after that belongs to eval.
    """
    data = cfg.data
    chunk_len = data.chunk_len
    budgets = {TRAIN: data.train_tokens, EVAL: data.eval_tokens}
    emitted = {TRAIN: 0, EVAL: 0}
    split = TRAIN
    gap_remaining = 0
    buffer: list[int] = []

    for text in iter_documents(cfg):
        if gap_remaining > 0:
            gap_remaining -= 1
            continue
        buffer.extend(_encode(tokenizer, text))
        while len(buffer) >= chunk_len:
            chunk = np.asarray(buffer[:chunk_len], dtype=np.uint32)
            del buffer[:chunk_len]
            yield split, chunk
            emitted[split] += chunk_len
            if emitted[split] >= budgets[split]:
                if split == EVAL:
                    return
                split = EVAL
                gap_remaining = data.split_gap_docs
                buffer.clear()  # never carry train tokens into the eval split
                break
    for name, budget in budgets.items():
        if emitted[name] < budget:
            warnings.warn(
                f"corpus exhausted: {name} split got {emitted[name]:,} of {budget:,} "
                f"requested tokens",
                stacklevel=2,
            )


def iter_batches(cfg, tokenizer, batch_chunks: int) -> Iterator[tuple[str, np.ndarray]]:
    """Group chunks into ``[B, T]`` uint32 batches, never mixing splits."""
    pending: dict[str, list[np.ndarray]] = {TRAIN: [], EVAL: []}
    for split, chunk in iter_split_chunks(cfg, tokenizer):
        bucket = pending[split]
        bucket.append(chunk)
        if len(bucket) == batch_chunks:
            yield split, np.stack(bucket)
            bucket.clear()
    for split, bucket in pending.items():
        if bucket:
            yield split, np.stack(bucket)

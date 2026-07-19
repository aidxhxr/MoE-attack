"""On-disk format, dataset, and encodings for expert-selection traces.

A trace (paper §5, eqs. 1-3) is ``I = (I_{l,t})`` where ``I_{l,t}`` is the *unordered*
set of the k experts selected for token ``x_t`` at layer ``l``. On disk we keep the
raw index tensor; every consumer that cares about set semantics goes through
:func:`binary_from_indices` (multi-hot, order-invariant) or :func:`set_key`
(bitmask, order-invariant), so index order never leaks into a decoder.

Layout of a trace directory::

    meta.json                 model/routing config + token counts
    traces_0000.npy           uint8  [chunks, T, L, k]   expert indices
    tokens_0000.npy           uint32 [chunks, T]         ground-truth tokens
    traces_0001.npy ...

At the paper's scale (100M tokens, L=24, k=4) that is 96 bytes/token, ~9.6 GB.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

META_NAME = "meta.json"


# --------------------------------------------------------------------------------------
# metadata
# --------------------------------------------------------------------------------------


@dataclass
class TraceMeta:
    model_id: str
    num_layers: int
    num_experts: int
    top_k: int
    vocab_size: int
    chunk_len: int
    num_chunks: int = 0
    num_tokens: int = 0
    split: str = "train"

    def to_json(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path) -> "TraceMeta":
        return cls(**json.loads(Path(path).read_text()))


def read_meta(trace_dir: str | Path) -> TraceMeta:
    return TraceMeta.from_json(Path(trace_dir) / META_NAME)


# --------------------------------------------------------------------------------------
# writing
# --------------------------------------------------------------------------------------


class ShardWriter:
    """Buffers chunks and flushes fixed-size shards.

    Extraction is expensive, so writing is resumable: shards already present on disk
    are counted by :meth:`resume_from` and skipped by the caller.
    """

    def __init__(self, out_dir: str | Path, meta: TraceMeta, chunks_per_shard: int):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = meta
        self.chunks_per_shard = chunks_per_shard
        self._traces: list[np.ndarray] = []
        self._tokens: list[np.ndarray] = []
        self._buffered = 0
        self._shard = len(sorted(self.dir.glob("traces_*.npy")))

    def add(self, traces: np.ndarray, tokens: np.ndarray) -> None:
        """Append a batch: traces ``[B, T, L, k]`` uint8, tokens ``[B, T]`` uint32."""
        assert traces.dtype == np.uint8 and tokens.dtype == np.uint32
        assert traces.shape[:2] == tokens.shape
        self._traces.append(traces)
        self._tokens.append(tokens)
        self._buffered += traces.shape[0]
        while self._buffered >= self.chunks_per_shard:
            self._flush(self.chunks_per_shard)

    def _flush(self, count: int) -> None:
        if count == 0:
            return
        traces = np.concatenate(self._traces, axis=0)
        tokens = np.concatenate(self._tokens, axis=0)
        head_t, tail_t = traces[:count], traces[count:]
        head_k, tail_k = tokens[:count], tokens[count:]
        np.save(self.dir / f"traces_{self._shard:04d}.npy", head_t)
        np.save(self.dir / f"tokens_{self._shard:04d}.npy", head_k)
        self._shard += 1
        self.meta.num_chunks += count
        self.meta.num_tokens += count * self.meta.chunk_len
        self._traces = [tail_t] if tail_t.size else []
        self._tokens = [tail_k] if tail_k.size else []
        self._buffered = tail_t.shape[0]
        self.meta.to_json(self.dir / META_NAME)

    def close(self) -> None:
        self._flush(self._buffered)
        self.meta.to_json(self.dir / META_NAME)

    def resume_from(self) -> int:
        """Number of chunks already on disk (so extraction can skip ahead)."""
        existing = Path(self.dir / META_NAME)
        return TraceMeta.from_json(existing).num_chunks if existing.exists() else 0


# --------------------------------------------------------------------------------------
# encodings  (all order-invariant in the expert index dimension)
# --------------------------------------------------------------------------------------


def binary_from_indices(indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """``[..., k]`` expert indices -> ``[..., n]`` multi-hot float.

    This is the paper's sequence-decoder input encoding: "32-dimensional binary
    vectors with exactly 4 ones". Duplicate indices (which corruption can create)
    collapse to a single one, so a corrupted selection may carry fewer than k ones.
    """
    shape = (*indices.shape[:-1], num_experts)
    out = torch.zeros(shape, dtype=torch.float32, device=indices.device)
    out.scatter_(-1, indices.long(), 1.0)
    return out


def set_key(indices: np.ndarray) -> np.ndarray:
    """``[..., k]`` expert indices -> ``[...]`` uint64 bitmask of the selected set.

    Two selections share a key exactly when they are the same *set* of experts,
    which is the random variable the paper's entropy/MI estimators range over.
    """
    bits = (np.uint64(1) << indices.astype(np.uint64)).astype(np.uint64)
    return np.bitwise_or.reduce(bits, axis=-1)


def key_to_set(key: int) -> tuple[int, ...]:
    return tuple(i for i in range(64) if (key >> i) & 1)


def corrupt(indices: np.ndarray, rate: float, rng: np.random.Generator, num_experts: int) -> np.ndarray:
    """Independently replace a fraction ``rate`` of selections with a uniform expert.

    This is the Fig. 6 noise model: it stands in for side-channel measurement error
    and for probabilistic mitigations. Replacement can collide with an already
    selected expert, in which case the multi-hot encoding carries fewer than k ones.
    """
    if rate <= 0:
        return indices
    mask = rng.random(indices.shape) < rate
    replacement = rng.integers(0, num_experts, size=indices.shape, dtype=np.int64)
    return np.where(mask, replacement.astype(indices.dtype), indices)


# --------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------


class TraceDataset(Dataset):
    """Memory-mapped view over a trace directory.

    Yields ``(trace_int64 [T, L', k], tokens_int64 [T])`` where ``L'`` is the number
    of *observed* layers. ``layers`` exposes the partial-trace setting from the
    threat model (§3): the adversary may see only a subset of layers.
    """

    def __init__(
        self,
        trace_dir: str | Path,
        layers: list[int] | None = None,
        max_chunks: int | None = None,
        noise: float = 0.0,
        seed: int = 0,
    ):
        self.dir = Path(trace_dir)
        self.meta = read_meta(self.dir)
        trace_files = sorted(self.dir.glob("traces_*.npy"))
        token_files = sorted(self.dir.glob("tokens_*.npy"))
        if not trace_files:
            raise FileNotFoundError(f"no trace shards in {self.dir}")
        if len(trace_files) != len(token_files):
            raise RuntimeError(f"{self.dir}: {len(trace_files)} trace shards vs {len(token_files)} token shards")
        self._traces = [np.load(f, mmap_mode="r") for f in trace_files]
        self._tokens = [np.load(f, mmap_mode="r") for f in token_files]
        sizes = [t.shape[0] for t in self._traces]
        self._offsets = np.cumsum([0] + sizes)
        total = int(self._offsets[-1])
        self.num_chunks = total if max_chunks is None else min(total, int(max_chunks))
        self.layers = list(range(self.meta.num_layers)) if layers is None else list(layers)
        bad = [l for l in self.layers if not 0 <= l < self.meta.num_layers]
        if bad:
            raise ValueError(f"layer index out of range for this trace set: {bad}")
        self.noise = float(noise)
        self.seed = seed

    # -- shape helpers used by the decoders ------------------------------------------
    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def num_experts(self) -> int:
        return self.meta.num_experts

    @property
    def top_k(self) -> int:
        return self.meta.top_k

    @property
    def chunk_len(self) -> int:
        return self.meta.chunk_len

    @property
    def num_tokens(self) -> int:
        return self.num_chunks * self.chunk_len

    def __len__(self) -> int:
        return self.num_chunks

    def _locate(self, idx: int) -> tuple[int, int]:
        shard = int(np.searchsorted(self._offsets, idx, side="right") - 1)
        return shard, idx - int(self._offsets[shard])

    def raw(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        shard, offset = self._locate(idx)
        return self._traces[shard][offset], self._tokens[shard][offset]

    def __getitem__(self, idx: int):
        if idx < 0:
            idx += self.num_chunks
        if not 0 <= idx < self.num_chunks:
            raise IndexError(idx)
        trace, tokens = self.raw(idx)
        trace = np.asarray(trace)
        if self.noise > 0:
            # Deterministic per index: eval sweeps stay reproducible across workers.
            rng = np.random.default_rng((self.seed, idx))
            trace = corrupt(trace, self.noise, rng, self.num_experts)
        if len(self.layers) != self.meta.num_layers:
            trace = trace[:, self.layers, :]
        # Copy out of the memmap: torch cannot own a read-only buffer.
        return (
            torch.from_numpy(np.array(trace, dtype=np.int64)),
            torch.from_numpy(np.array(tokens, dtype=np.int64)),
        )

    def iter_tokens(self, limit: int | None = None):
        """Stream ground-truth tokens shard by shard (for frequency statistics)."""
        seen = 0
        for shard in self._tokens:
            block = np.asarray(shard).reshape(-1)
            if limit is not None and seen + block.size > limit:
                block = block[: limit - seen]
            yield block
            seen += block.size
            if limit is not None and seen >= limit:
                return

    def iter_set_keys(self, limit_tokens: int | None = None):
        """Stream per-layer expert-set bitmasks ``[tokens, L]`` for the estimators."""
        seen = 0
        for shard in self._traces:
            block = np.asarray(shard).reshape(-1, self.meta.num_layers, self.meta.top_k)
            if limit_tokens is not None and seen + block.shape[0] > limit_tokens:
                block = block[: limit_tokens - seen]
            yield set_key(block)
            seen += block.shape[0]
            if limit_tokens is not None and seen >= limit_tokens:
                return


def token_counts(dataset: TraceDataset, vocab_size: int, limit: int | None = None) -> np.ndarray:
    """Occurrence count per token id, used for the Fig. 5 frequency buckets."""
    counts = np.zeros(vocab_size, dtype=np.int64)
    for block in dataset.iter_tokens(limit):
        counts += np.bincount(block.astype(np.int64), minlength=vocab_size)
    return counts

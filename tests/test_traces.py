"""Encoding, corruption, and on-disk format invariants."""

from __future__ import annotations

import numpy as np
import torch

from moe_invert.traces import (
    ShardWriter,
    TraceDataset,
    TraceMeta,
    binary_from_indices,
    corrupt,
    key_to_set,
    set_key,
)


def test_binary_encoding_has_exactly_k_ones():
    indices = torch.tensor([[[0, 5, 9, 31]]])
    binary = binary_from_indices(indices, num_experts=32)
    assert binary.shape == (1, 1, 32)
    assert binary.sum().item() == 4
    assert binary[0, 0, [0, 5, 9, 31]].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_binary_encoding_is_order_invariant():
    """The trace is an *unordered* set (eq. 3); index order must not reach the decoder."""
    a = torch.tensor([[[3, 1, 7, 2]]])
    b = torch.tensor([[[7, 2, 3, 1]]])
    assert torch.equal(binary_from_indices(a, 16), binary_from_indices(b, 16))


def test_duplicate_indices_collapse():
    """Corruption can select the same expert twice; the set then has k-1 members."""
    indices = torch.tensor([[[4, 4, 1, 9]]])
    assert binary_from_indices(indices, 16).sum().item() == 3


def test_set_key_roundtrip_and_order_invariance():
    indices = np.array([[6, 0, 13, 2]], dtype=np.uint8)
    shuffled = np.array([[13, 2, 6, 0]], dtype=np.uint8)
    key = set_key(indices)
    assert key.tolist() == set_key(shuffled).tolist()
    assert key_to_set(int(key[0])) == (0, 2, 6, 13)


def test_set_key_distinguishes_different_sets():
    a = set_key(np.array([[0, 1, 2, 3]], dtype=np.uint8))
    b = set_key(np.array([[0, 1, 2, 4]], dtype=np.uint8))
    assert a[0] != b[0]


def test_corrupt_matches_requested_rate():
    rng = np.random.default_rng(0)
    num_experts = 32
    indices = rng.integers(0, num_experts, size=(20000, 4), dtype=np.int64).astype(np.uint8)
    noisy = corrupt(indices, 0.3, np.random.default_rng(1), num_experts)
    changed = (noisy != indices).mean()
    # A replacement can coincidentally equal the original, so the observed change
    # rate is rate * (1 - 1/n).
    expected = 0.3 * (1 - 1 / num_experts)
    assert abs(changed - expected) < 0.01


def test_corrupt_rate_zero_is_identity():
    indices = np.array([[1, 2, 3, 4]], dtype=np.uint8)
    assert np.array_equal(corrupt(indices, 0.0, np.random.default_rng(0), 32), indices)


def test_corrupt_rate_one_replaces_everything(monkeypatch):
    indices = np.zeros((5000, 4), dtype=np.uint8)
    noisy = corrupt(indices, 1.0, np.random.default_rng(0), 32)
    # Every slot was replaced by a uniform draw; ~1/32 land back on the original.
    assert abs((noisy != indices).mean() - (1 - 1 / 32)) < 0.02


def _write_traces(tmp_path, chunks=10, chunk_len=8, layers=3, top_k=4, experts=16, per_shard=4):
    meta = TraceMeta(
        model_id="test",
        num_layers=layers,
        num_experts=experts,
        top_k=top_k,
        vocab_size=64,
        chunk_len=chunk_len,
    )
    writer = ShardWriter(tmp_path, meta, chunks_per_shard=per_shard)
    rng = np.random.default_rng(0)
    traces = rng.integers(0, experts, size=(chunks, chunk_len, layers, top_k)).astype(np.uint8)
    tokens = rng.integers(0, 64, size=(chunks, chunk_len)).astype(np.uint32)
    writer.add(traces, tokens)
    writer.close()
    return traces, tokens


def test_shard_roundtrip(tmp_path):
    traces, tokens = _write_traces(tmp_path)
    dataset = TraceDataset(tmp_path)
    assert len(dataset) == traces.shape[0]
    assert dataset.num_tokens == traces.shape[0] * traces.shape[1]
    for i in range(len(dataset)):
        trace, token = dataset[i]
        assert np.array_equal(trace.numpy(), traces[i])
        assert np.array_equal(token.numpy(), tokens[i])


def test_shard_writer_splits_shards(tmp_path):
    _write_traces(tmp_path, chunks=10, per_shard=4)
    assert len(sorted(tmp_path.glob("traces_*.npy"))) == 3  # 4 + 4 + 2
    assert len(sorted(tmp_path.glob("tokens_*.npy"))) == 3


def test_layer_subset_selects_observed_layers(tmp_path):
    """Threat model §3: the adversary may observe only a subset of layers."""
    traces, _ = _write_traces(tmp_path, layers=3)
    dataset = TraceDataset(tmp_path, layers=[0, 2])
    assert dataset.num_layers == 2
    trace, _ = dataset[0]
    assert trace.shape == (traces.shape[1], 2, traces.shape[3])
    assert np.array_equal(trace.numpy(), traces[0][:, [0, 2], :])


def test_dataset_noise_is_deterministic(tmp_path):
    _write_traces(tmp_path)
    a = TraceDataset(tmp_path, noise=0.5, seed=7)
    b = TraceDataset(tmp_path, noise=0.5, seed=7)
    assert np.array_equal(a[3][0].numpy(), b[3][0].numpy())
    clean = TraceDataset(tmp_path)
    assert not np.array_equal(a[3][0].numpy(), clean[3][0].numpy())


def test_max_chunks_caps_training_set(tmp_path):
    """This is the knob behind the Fig. 2 data-scaling sweep."""
    _write_traces(tmp_path, chunks=10)
    assert len(TraceDataset(tmp_path, max_chunks=6)) == 6

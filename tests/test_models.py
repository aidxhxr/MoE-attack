"""Decoder shapes, invariances, and the accuracy metric."""

from __future__ import annotations

import numpy as np
import torch

from moe_invert.evaluate import topk_hits
from moe_invert.models import MLPDecoder, SequenceDecoder
from moe_invert.vocab import IGNORE, VocabMap


def _indices(batch=2, seq=8, layers=3, top_k=4, experts=16, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return torch.stack(
        [
            torch.randperm(experts, generator=gen)[:top_k]
            for _ in range(batch * seq * layers)
        ]
    ).reshape(batch, seq, layers, top_k)


def test_mlp_output_shape_and_depth():
    model = MLPDecoder(num_layers=3, num_experts=16, vocab_size=64, hidden=32, depth=3)
    out = model(_indices())
    assert out.shape == (2, 8, 64)
    # "3-layer MLP" = 3 weight layers total.
    assert sum(1 for m in model.modules() if isinstance(m, torch.nn.Linear)) == 3


def test_mlp_is_position_independent():
    """The baseline sees no context, so shuffling positions permutes the outputs."""
    model = MLPDecoder(num_layers=3, num_experts=16, vocab_size=64, hidden=32).eval()
    idx = _indices(batch=1, seq=4)
    with torch.no_grad():
        base = model(idx)
        flipped = model(idx.flip(dims=[1]))
    assert torch.allclose(base.flip(dims=[1]), flipped, atol=1e-5)


def test_sequence_decoder_output_shape():
    model = SequenceDecoder(
        num_layers=3, num_experts=16, vocab_size=64, chunk_len=8,
        d_layer=8, d_model=32, n_blocks=2, n_heads=4, d_ff=64,
    )
    assert model(_indices()).shape == (2, 8, 64)


def test_sequence_decoder_is_order_invariant_within_a_selection():
    """Permuting the k indices of a selection must not change the prediction."""
    model = SequenceDecoder(
        num_layers=3, num_experts=16, vocab_size=64, chunk_len=8,
        d_layer=8, d_model=32, n_blocks=2, n_heads=4, d_ff=64,
    ).eval()
    idx = _indices()
    permuted = idx[..., torch.tensor([2, 0, 3, 1])]
    with torch.no_grad():
        assert torch.allclose(model(idx), model(permuted), atol=1e-5)


def test_sequence_decoder_is_non_causal():
    """A later position must be able to influence an earlier prediction."""
    model = SequenceDecoder(
        num_layers=2, num_experts=16, vocab_size=64, chunk_len=8,
        d_layer=8, d_model=32, n_blocks=2, n_heads=4, d_ff=64,
    ).eval()
    idx = _indices(batch=1, seq=8, layers=2)
    changed = idx.clone()
    changed[0, 7] = changed[0, 7].flip(dims=[-1]) * 0 + torch.tensor([1, 2, 3, 4])
    with torch.no_grad():
        before = model(idx)[0, 0]
        after = model(changed)[0, 0]
    assert not torch.allclose(before, after, atol=1e-6)


def test_sequence_decoder_rejects_overlong_sequences():
    model = SequenceDecoder(
        num_layers=2, num_experts=16, vocab_size=64, chunk_len=4,
        d_layer=8, d_model=32, n_blocks=1, n_heads=4, d_ff=64,
    )
    try:
        model(_indices(seq=8, layers=2))
    except ValueError as exc:
        assert "chunk_len" in str(exc)
    else:
        raise AssertionError("expected a ValueError for T > chunk_len")


def test_sequence_decoder_can_overfit_a_tiny_set():
    """Sanity check that traces -> tokens is learnable through this stack at all."""
    torch.manual_seed(0)
    idx = _indices(batch=4, seq=6, layers=2, experts=16, seed=1)
    targets = torch.randint(0, 32, (4, 6))
    model = SequenceDecoder(
        num_layers=2, num_experts=16, vocab_size=32, chunk_len=6,
        d_layer=16, d_model=64, n_blocks=2, n_heads=4, d_ff=128,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        loss = torch.nn.functional.cross_entropy(
            model(idx).reshape(-1, 32), targets.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        predicted = model(idx).argmax(dim=-1)
    assert torch.equal(predicted, targets)


def test_topk_hits_counts_correctly():
    # Position 0: target 2 is ranked 1st; position 1: target 0 is ranked 3rd.
    logits = torch.tensor([[0.1, 0.2, 0.9, 0.0], [0.5, 0.9, 0.7, 0.1]])
    targets = torch.tensor([2, 0])
    hits = topk_hits(logits, targets, (1, 2, 5))
    assert hits[1] == 1
    assert hits[2] == 1
    assert hits[5] == 2


def test_topk_hits_counts_unrepresentable_targets_as_misses():
    logits = torch.tensor([[0.9, 0.1], [0.9, 0.1]])
    targets = torch.tensor([0, IGNORE])
    assert topk_hits(logits, targets, (1, 2))[2] == 1


def test_vocab_map_full_is_identity():
    vocab = VocabMap.full(100)
    tokens = torch.tensor([0, 42, 99])
    assert torch.equal(vocab.to_slots(tokens), tokens)
    assert vocab.size == 100


def test_vocab_map_observed_compacts_and_marks_unseen():
    counts = np.zeros(10, dtype=np.int64)
    counts[[2, 5, 7]] = [3, 1, 9]
    vocab = VocabMap.observed(counts)
    assert vocab.size == 3
    assert vocab.to_slots(torch.tensor([2, 5, 7])).tolist() == [0, 1, 2]
    assert vocab.to_slots(torch.tensor([4])).item() == IGNORE
    assert vocab.to_tokens(torch.tensor([0, 1, 2])).tolist() == [2, 5, 7]


def test_vocab_map_survives_a_roundtrip():
    counts = np.zeros(20, dtype=np.int64)
    counts[[1, 3, 19]] = 1
    original = VocabMap.observed(counts)
    restored = VocabMap.from_state_dict(original.state_dict())
    assert restored.size == original.size
    assert np.array_equal(restored.forward, original.forward)

"""The plug-in estimators against cases with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from moe_invert.infotheory import KeyCounter, entropy_from_counts, mutual_information


def test_entropy_of_uniform_distribution():
    """m equiprobable outcomes -> exactly log2(m) bits."""
    counts = np.full(8, 1000, dtype=np.int64)
    assert entropy_from_counts(counts)["entropy"] == pytest.approx(3.0)


def test_entropy_of_deterministic_outcome_is_zero():
    assert entropy_from_counts(np.array([500]))["entropy"] == pytest.approx(0.0)


def test_entropy_of_known_nonuniform_distribution():
    # p = (1/2, 1/4, 1/8, 1/8) -> H = 1.75 bits
    counts = np.array([4000, 2000, 1000, 1000], dtype=np.int64)
    assert entropy_from_counts(counts)["entropy"] == pytest.approx(1.75)


def test_entropy_ignores_unobserved_outcomes():
    """Paper §7: 'unobserved outcomes are treated as having probability 0'."""
    assert entropy_from_counts(np.array([50, 50, 0, 0]))["entropy"] == pytest.approx(1.0)


def test_miller_madow_correction_is_positive():
    stats = entropy_from_counts(np.array([10, 10, 10, 10]))
    assert stats["entropy_mm"] > stats["entropy"]
    assert stats["support"] == 4


def test_mutual_information_of_identical_streams_equals_entropy():
    """I(X; X) = H(X)."""
    rng = np.random.default_rng(0)
    stream = rng.integers(0, 8, size=20000)
    counts = np.bincount(stream)
    assert mutual_information(stream, stream) == pytest.approx(
        entropy_from_counts(counts)["entropy"], abs=1e-9
    )


def test_mutual_information_of_independent_streams_is_near_zero():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 4, size=200000)
    b = rng.integers(0, 4, size=200000)
    # Plug-in MI is biased upward for independent variables. The bias shrinks with
    # sample size, so only assert that it is small.
    assert 0.0 <= mutual_information(a, b) < 0.01


def test_mutual_information_of_deterministic_coupling():
    """Y = f(X) with f injective -> I(X; Y) = H(X)."""
    rng = np.random.default_rng(2)
    a = rng.integers(0, 4, size=40000)
    b = (a * 7 + 3) % 4  # bijection on {0,1,2,3}
    assert mutual_information(a, b) == pytest.approx(2.0, abs=0.01)


def test_key_counter_entropy_and_mi_matrix():
    """Two layers: one deterministic, one uniform and independent."""
    rng = np.random.default_rng(3)
    tokens = 20000
    layer0 = np.zeros(tokens, dtype=np.uint64)
    layer1 = rng.integers(0, 4, size=tokens).astype(np.uint64)
    counter = KeyCounter(num_layers=2, mi_tokens=tokens)
    counter.update(np.stack([layer0, layer1], axis=1))

    entropies = counter.entropies()
    assert entropies[0]["entropy"] == pytest.approx(0.0)
    assert entropies[1]["entropy"] == pytest.approx(2.0, abs=0.02)

    matrix = counter.mi_matrix()
    assert matrix.shape == (2, 2)
    assert matrix[0, 1] == pytest.approx(matrix[1, 0])  # symmetric
    assert matrix[0, 1] == pytest.approx(0.0, abs=0.01)  # independent
    assert matrix[1, 1] == pytest.approx(2.0, abs=0.02)  # diagonal is H


def test_key_counter_streams_across_updates():
    counter = KeyCounter(num_layers=1, mi_tokens=None)
    for _ in range(4):
        counter.update(np.array([[0], [1]], dtype=np.uint64))
    assert counter.samples == 8
    assert counter.entropies()[0]["entropy"] == pytest.approx(1.0)


def test_mi_sample_is_bounded():
    counter = KeyCounter(num_layers=2, mi_tokens=100)
    block = np.zeros((500, 2), dtype=np.uint64)
    counter.update(block)
    counter.update(block)
    assert counter.samples == 1000
    assert counter.mi_samples == 100

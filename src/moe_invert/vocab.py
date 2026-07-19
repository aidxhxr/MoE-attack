"""Output-vocabulary handling for the decoders.

The victim vocabulary is 201,088 tokens, so a decoder head alone is ~200M
parameters at d_model=1024. That matches the paper and is what ``vocab_mode: full``
does. ``vocab_mode: observed`` shrinks the head to the tokens actually present in
the training traces, which makes smoke runs cheap; held-out tokens that were never
seen in training then have no output slot and are scored as errors rather than
being dropped, so the accuracy denominator stays honest.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

IGNORE = -1


@dataclass
class VocabMap:
    """Maps victim token ids to decoder output slots (and back)."""

    forward: np.ndarray  # [victim_vocab] -> slot, or IGNORE
    inverse: np.ndarray  # [size] -> victim token id
    victim_vocab: int

    @property
    def size(self) -> int:
        return int(self.inverse.shape[0])

    @classmethod
    def full(cls, victim_vocab: int) -> "VocabMap":
        ids = np.arange(victim_vocab, dtype=np.int64)
        return cls(forward=ids.copy(), inverse=ids, victim_vocab=victim_vocab)

    @classmethod
    def observed(cls, counts: np.ndarray) -> "VocabMap":
        victim_vocab = int(counts.shape[0])
        inverse = np.flatnonzero(counts > 0).astype(np.int64)
        forward = np.full(victim_vocab, IGNORE, dtype=np.int64)
        forward[inverse] = np.arange(inverse.shape[0], dtype=np.int64)
        return cls(forward=forward, inverse=inverse, victim_vocab=victim_vocab)

    def to_slots(self, tokens: torch.Tensor) -> torch.Tensor:
        """Victim token ids -> output slots; unrepresentable tokens become IGNORE."""
        if self.size == self.victim_vocab:
            return tokens
        table = torch.as_tensor(self.forward, device=tokens.device)
        return table[tokens]

    def to_tokens(self, slots: torch.Tensor) -> torch.Tensor:
        if self.size == self.victim_vocab:
            return slots
        table = torch.as_tensor(self.inverse, device=slots.device)
        return table[slots.clamp_min(0)]

    def state_dict(self) -> dict:
        return {
            "inverse": self.inverse.tolist(),
            "victim_vocab": self.victim_vocab,
        }

    @classmethod
    def from_state_dict(cls, state: dict) -> "VocabMap":
        victim_vocab = int(state["victim_vocab"])
        inverse = np.asarray(state["inverse"], dtype=np.int64)
        if inverse.shape[0] == victim_vocab:
            return cls.full(victim_vocab)
        forward = np.full(victim_vocab, IGNORE, dtype=np.int64)
        forward[inverse] = np.arange(inverse.shape[0], dtype=np.int64)
        return cls(forward=forward, inverse=inverse, victim_vocab=victim_vocab)


def build(cfg, train_dataset) -> VocabMap:
    from .traces import token_counts

    if cfg.decoder.vocab_mode == "full":
        return VocabMap.full(cfg.model.vocab_size)
    counts = token_counts(train_dataset, cfg.model.vocab_size)
    return VocabMap.observed(counts)

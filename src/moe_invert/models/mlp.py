"""The per-token MLP baseline (paper §5, "Single-token MLP").

"A 3-layer MLP trained to predict a token from its expert selections obtains 63.1%
top-1 accuracy (80.3% top-5, 84.3% top-10)." The decoder "treats each token
independently, learning a mapping from a single token's expert-selection trace to a
distribution over the vocabulary" — so it sees no context, and the gap to the
sequence decoder is exactly the value of cross-position dependencies.
"""

from __future__ import annotations

import torch
from torch import nn

from ..traces import binary_from_indices


class MLPDecoder(nn.Module):
    """``[B, T, L, k]`` expert indices -> ``[B, T, V]`` token logits, position by position."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        vocab_size: int,
        hidden: int = 1024,
        depth: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        if depth < 2:
            raise ValueError("MLPDecoder needs at least 2 weight layers")
        self.num_experts = num_experts
        self.in_dim = num_layers * num_experts

        # `depth` counts weight layers, so a "3-layer MLP" is two hidden layers plus
        # the vocabulary head.
        blocks: list[nn.Module] = []
        width = self.in_dim
        for _ in range(depth - 1):
            blocks += [nn.Linear(width, hidden), nn.GELU()]
            if dropout:
                blocks.append(nn.Dropout(dropout))
            width = hidden
        self.body = nn.Sequential(*blocks)
        self.head = nn.Linear(width, vocab_size)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        binary = binary_from_indices(indices, self.num_experts)  # [B, T, L, n]
        flat = binary.flatten(start_dim=-2)  # [B, T, L*n]
        return self.head(self.body(flat))

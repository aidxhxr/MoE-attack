"""The sequence decoder (paper §5, "Sequence decoder").

Quoting the paper's description of the architecture, which this file follows step
for step:

    "Our implementation first converts the per-layer top-k expert selections into
    32-dimensional binary vectors with exactly 4 ones (to represent gpt-oss-20b with
    n = 32, k = 4), applies a small per-layer MLP and concatenates representations
    across the layers of the MoE model under observation, then projects into a
    token-level embedding stream with learned positional embeddings. We then apply a
    stack of non-causal self-attention blocks and predict token logits with a linear
    head, training with cross-entropy on the observed positions."

Non-causal is the point: the whole trace is observed at once, so position t may
attend to selections made at positions after it.
"""

from __future__ import annotations

import torch
from torch import nn

from ..traces import binary_from_indices


class Block(nn.Module):
    """Pre-LN bidirectional transformer block."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # No attn_mask: attention is non-causal by construction.
        attended, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(attended)
        return x + self.drop(self.ff(self.norm2(x)))


class SequenceDecoder(nn.Module):
    """``[B, T, L, k]`` expert indices -> ``[B, T, V]`` token logits, jointly over T."""

    def __init__(
        self,
        num_layers: int,
        num_experts: int,
        vocab_size: int,
        chunk_len: int,
        d_layer: int = 32,
        d_model: int = 512,
        n_blocks: int = 8,
        n_heads: int = 8,
        d_ff: int = 2048,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_layers = num_layers
        self.chunk_len = chunk_len

        # Step 2: a *small per-layer* MLP — each observed MoE layer gets its own
        # weights, since expert index j at layer 3 means nothing like expert j at
        # layer 17. Implemented as batched einsum over the layer axis.
        self.layer_w1 = nn.Parameter(torch.empty(num_layers, num_experts, d_layer))
        self.layer_b1 = nn.Parameter(torch.zeros(num_layers, d_layer))
        self.layer_w2 = nn.Parameter(torch.empty(num_layers, d_layer, d_layer))
        self.layer_b2 = nn.Parameter(torch.zeros(num_layers, d_layer))
        nn.init.normal_(self.layer_w1, std=num_experts**-0.5)
        nn.init.normal_(self.layer_w2, std=d_layer**-0.5)
        self.act = nn.GELU()

        # Step 3: concatenate across layers, project to the token-level stream, add
        # learned positional embeddings.
        self.proj = nn.Linear(num_layers * d_layer, d_model)
        self.pos = nn.Parameter(torch.zeros(chunk_len, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.drop = nn.Dropout(dropout)

        # Step 4/5: bidirectional blocks, then a linear vocabulary head.
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, d_ff, dropout) for _ in range(n_blocks)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def encode_trace(self, indices: torch.Tensor) -> torch.Tensor:
        """Steps 1-3: indices ``[B, T, L, k]`` -> token-level stream ``[B, T, d_model]``."""
        binary = binary_from_indices(indices, self.num_experts)  # [B, T, L, n]
        h = torch.einsum("btln,lnd->btld", binary, self.layer_w1) + self.layer_b1
        h = self.act(h)
        h = torch.einsum("btld,lde->btle", h, self.layer_w2) + self.layer_b2
        h = self.act(h)
        return self.proj(h.flatten(start_dim=-2))  # concat over layers

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        seq_len = indices.shape[1]
        if seq_len > self.chunk_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds the decoder's chunk_len {self.chunk_len}"
            )
        x = self.encode_trace(indices) + self.pos[:seq_len]
        x = self.drop(x)
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))

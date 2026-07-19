"""Decoders that invert expert-selection traces back into tokens."""

from __future__ import annotations

from .mlp import MLPDecoder
from .seq import SequenceDecoder

__all__ = ["MLPDecoder", "SequenceDecoder", "build_decoder"]


def build_decoder(cfg, dataset, out_vocab: int):
    """Instantiate the decoder named by ``cfg.decoder.kind``.

    Shapes come from the trace set rather than the config so that a decoder can
    never be built against a layer/expert count the traces do not have.
    """
    dec = cfg.decoder
    if dec.kind == "mlp":
        return MLPDecoder(
            num_layers=dataset.num_layers,
            num_experts=dataset.num_experts,
            vocab_size=out_vocab,
            hidden=dec.mlp_hidden,
            depth=dec.mlp_layers,
            dropout=dec.dropout,
        )
    return SequenceDecoder(
        num_layers=dataset.num_layers,
        num_experts=dataset.num_experts,
        vocab_size=out_vocab,
        chunk_len=dataset.chunk_len,
        d_layer=dec.d_layer,
        d_model=dec.d_model,
        n_blocks=dec.n_blocks,
        n_heads=dec.n_heads,
        d_ff=dec.d_ff,
        dropout=dec.dropout,
    )

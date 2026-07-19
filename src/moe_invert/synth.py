"""A synthetic MoE victim model for CPU smoke tests.

Running gpt-oss-20b needs a GPU box. To exercise extraction -> training -> evaluation
-> figures end to end on a laptop, this module provides a fake model whose routers
have the same *shape of behaviour* as a real one:

* deterministic given the token sequence (paper §6: routing is a deterministic
  function of the prefix, up to floating-point error);
* context-dependent, so selections at position t depend on tokens < t and a
  sequence decoder can beat a per-token classifier;
* non-uniform, so per-layer entropy sits below ``log2 C(n, k)``.

It is a stand-in for measurement, not a claim about any real model's routing.
"""

from __future__ import annotations

import zlib

import torch
import torch.nn.functional as F
from torch import nn


class SyntheticTopKRouter(nn.Module):
    """Mirrors the ``(logits, scores, indices)`` contract of transformers' routers.

    The class name ends in ``TopKRouter`` so ``routers.find_routers`` discovers it
    exactly like a real one, which keeps the extraction path under test.
    """

    def __init__(self, hidden_dim: int, num_experts: int, top_k: int):
        super().__init__()
        self.top_k = top_k
        self.num_experts = num_experts
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_dim))
        self.bias = nn.Parameter(torch.zeros(num_experts))

    def forward(self, hidden_states: torch.Tensor):
        logits = F.linear(hidden_states, self.weight, self.bias)
        top_value, indices = torch.topk(logits, self.top_k, dim=-1)
        scores = torch.softmax(top_value, dim=-1)
        return logits, scores, indices


class SyntheticMoE(nn.Module):
    """Toy 'victim': embed, build a causal context, route at every layer."""

    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        num_experts: int,
        top_k: int,
        hidden_dim: int = 64,
        seed: int = 0,
        context_weight: float = 0.6,
    ):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.context_weight = context_weight

        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.routers = nn.ModuleList(
            SyntheticTopKRouter(hidden_dim, num_experts, top_k) for _ in range(num_layers)
        )
        with torch.no_grad():
            self.embed.weight.normal_(0.0, 1.0, generator=gen)
            # A fixed per-layer rotation makes each layer route differently while
            # keeping all layers correlated through the shared embedding, which is
            # the redundancy structure the mutual-information analysis looks at.
            mixers = torch.stack(
                [
                    torch.linalg.qr(torch.randn(hidden_dim, hidden_dim, generator=gen))[0]
                    for _ in range(num_layers)
                ]
            )
            self.register_buffer("mixers", mixers)
            for router in self.routers:
                router.weight.normal_(0.0, 1.0 / hidden_dim**0.5, generator=gen)
                router.bias.normal_(0.0, 0.1, generator=gen)
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def _causal_context(self, x: torch.Tensor) -> torch.Tensor:
        """Running mean over the prefix — cheap, strictly causal, deterministic."""
        positions = torch.arange(1, x.shape[1] + 1, device=x.device, dtype=x.dtype)
        return x.cumsum(dim=1) / positions.view(1, -1, 1)

    def forward(self, input_ids: torch.Tensor):
        x = self.embed(input_ids)
        h = x + self.context_weight * self._causal_context(x)
        h = F.layer_norm(h, (self.hidden_dim,))
        flat = h.reshape(-1, self.hidden_dim)
        for layer, router in enumerate(self.routers):
            router(torch.tanh(flat @ self.mixers[layer]))
        return None


def build(cfg) -> SyntheticMoE:
    return SyntheticMoE(
        vocab_size=cfg.model.vocab_size,
        num_layers=cfg.model.num_layers,
        num_experts=cfg.model.num_experts,
        top_k=cfg.model.top_k,
        seed=cfg.seed,
    )


def write_corpus(path, docs: int = 4000, words: int = 120, seed: int = 0):
    """Generate the Zipf-distributed toy corpus that configs/smoke.yaml expects.

    The Zipf-ish word distribution is what gives the frequency analysis (Fig. 5)
    a real spread of common and rare tokens.

        python -m moe_invert.synth --out data/smoke_corpus.txt
    """
    import random
    import string
    from pathlib import Path

    rng = random.Random(seed)
    vocabulary = [
        "".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 8))) for _ in range(2000)
    ]
    weights = [1.0 / (i + 1) for i in range(len(vocabulary))]
    paragraphs = [" ".join(rng.choices(vocabulary, weights=weights, k=words)) for _ in range(docs)]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(paragraphs))  # blank lines separate documents
    return path


class SyntheticTokenizer:
    """Hashes words to ids so the synthetic path needs no tokenizer download."""

    def __init__(self, vocab_size: int):
        self.vocab_size = vocab_size
        self.eos_token_id = 0

    def __call__(self, text: str, add_special_tokens: bool = False):
        # crc32 rather than hash(): str hashing is salted per process, and the whole
        # point of the synthetic path is that reruns reproduce the same traces.
        ids = [
            (zlib.crc32(word.encode()) % (self.vocab_size - 1)) + 1 for word in text.split()
        ]
        return {"input_ids": ids}


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write the smoke-test corpus.")
    parser.add_argument("--out", default="data/smoke_corpus.txt")
    parser.add_argument("--docs", type=int, default=4000)
    parser.add_argument("--words", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = write_corpus(args.out, docs=args.docs, words=args.words, seed=args.seed)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    _main()

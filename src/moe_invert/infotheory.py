"""Stage 5: layerwise information analysis (paper §6-7).

Two plug-in estimators over the *unordered expert set* at each layer:

    H_hat(I_l)      = -sum_S p_hat_l(S) log2 p_hat_l(S)                        (eq. 7)
    I_hat(I_i; I_j) = sum_{a,b} p_hat_ij(a,b) log2 [p_hat_ij(a,b) / (p_i(a) p_j(b))]  (eq. 8)

Unobserved outcomes are treated as probability 0, exactly as in the paper. Both are
biased downward at small sample sizes; the paper relies on the sample being large
(10M tokens) for the bias to be negligible, and :func:`entropy_from_counts` reports
a Miller-Madow correction alongside the plug-in value so that assumption is visible
rather than assumed.

    python -m moe_invert.infotheory --config configs/gptoss20b.yaml
"""

from __future__ import annotations

import argparse
import json
from math import comb, log2
from pathlib import Path

import numpy as np

from . import config as config_mod
from .traces import TraceDataset


def entropy_from_counts(counts: np.ndarray) -> dict[str, float]:
    """Plug-in entropy in bits, plus a Miller-Madow bias correction."""
    counts = counts[counts > 0].astype(np.float64)
    total = counts.sum()
    if total <= 0:
        return {"entropy": 0.0, "entropy_mm": 0.0, "support": 0, "samples": 0}
    p = counts / total
    plug_in = float(-(p * np.log2(p)).sum())
    support = int(counts.size)
    return {
        "entropy": plug_in,
        "entropy_mm": plug_in + (support - 1) / (2 * total * np.log(2)),
        "support": support,
        "samples": int(total),
    }


def mutual_information(codes_i: np.ndarray, codes_j: np.ndarray) -> float:
    """Plug-in mutual information in bits between two aligned outcome streams."""
    if codes_i.size == 0:
        return 0.0
    total = float(codes_i.size)
    # Densify each stream, then pack the pair into one int64 so the joint
    # distribution is a single np.unique rather than a 2-D lexsort.
    _, dense_i = np.unique(codes_i, return_inverse=True)
    _, dense_j = np.unique(codes_j, return_inverse=True)
    base = dense_j.max() + 1
    joint, counts = np.unique(dense_i.astype(np.int64) * base + dense_j, return_counts=True)
    p_ij = counts / total
    p_i = np.bincount(dense_i, minlength=int(dense_i.max()) + 1) / total
    p_j = np.bincount(dense_j, minlength=int(base)) / total
    marg_i = p_i[joint // base]
    marg_j = p_j[joint % base]
    return float((p_ij * np.log2(p_ij / (marg_i * marg_j))).sum())


class KeyCounter:
    """Accumulates per-layer expert-set statistics.

    Entropy is streamed: the support of a single layer is at most C(n, k) = 35,960
    sets for gpt-oss-20b, so exact counts fit comfortably in a dict no matter how
    many tokens go by.

    Mutual information is not streamable the same way — the joint support of two
    layers is bounded only by the sample size, and there are L(L-1)/2 = 276 pairs.
    So MI is estimated from a bounded prefix of the stream (``mi_tokens``), held as
    dense int32 codes: 1M tokens x 24 layers is ~96 MB. The paper uses these
    estimates "primarily for qualitative comparison" (§7), which is what a
    subsample supports.
    """

    def __init__(self, num_layers: int, mi_tokens: int | None = 1_000_000):
        self.num_layers = num_layers
        self.single: list[dict[int, int]] = [{} for _ in range(num_layers)]
        self.mi_tokens = mi_tokens
        self._mi_blocks: list[np.ndarray] = []
        self._mi_held = 0
        self.samples = 0

    def update(self, keys: np.ndarray) -> None:
        """``keys``: ``[tokens, L]`` uint64 expert-set bitmasks."""
        assert keys.ndim == 2 and keys.shape[1] == self.num_layers
        self.samples += keys.shape[0]
        for layer in range(self.num_layers):
            values, counts = np.unique(keys[:, layer], return_counts=True)
            table = self.single[layer]
            for value, count in zip(values.tolist(), counts.tolist()):
                table[value] = table.get(value, 0) + count
        if self.mi_tokens is None or self._mi_held >= self.mi_tokens:
            return
        take = min(keys.shape[0], self.mi_tokens - self._mi_held)
        self._mi_blocks.append(np.array(keys[:take], dtype=np.uint64))
        self._mi_held += take

    def entropies(self) -> list[dict[str, float]]:
        return [entropy_from_counts(np.fromiter(t.values(), dtype=np.int64)) for t in self.single]

    def mi_matrix(self) -> np.ndarray:
        """Symmetric ``[L, L]``; the diagonal is H(I_l), since I(X; X) = H(X)."""
        matrix = np.zeros((self.num_layers, self.num_layers))
        entropies = self.entropies()
        for layer in range(self.num_layers):
            matrix[layer, layer] = entropies[layer]["entropy"]
        if not self._mi_blocks:
            return matrix
        keys = np.concatenate(self._mi_blocks, axis=0)
        for i in range(self.num_layers):
            # Recompute the diagonal on the same subsample as the off-diagonal, so
            # a row is internally comparable (I(X;Y) <= H(X) holds cell by cell).
            matrix[i, i] = mutual_information(keys[:, i], keys[:, i])
            for j in range(i + 1, self.num_layers):
                value = mutual_information(keys[:, i], keys[:, j])
                matrix[i, j] = matrix[j, i] = value
        return matrix

    @property
    def mi_samples(self) -> int:
        return self._mi_held


def analyze(cfg, trace_dir: str | None = None, pairs: bool = True) -> dict:
    dataset = TraceDataset(trace_dir or cfg.train.train_dir)
    counter = KeyCounter(
        dataset.meta.num_layers, mi_tokens=cfg.eval.mi_tokens if pairs else None
    )
    for block in dataset.iter_set_keys(cfg.eval.info_tokens):
        counter.update(block)

    entropies = counter.entropies()
    per_layer = [e["entropy"] for e in entropies]
    n, k, layers = dataset.num_experts, dataset.top_k, dataset.meta.num_layers
    # Eq. 5: the (extremely loose) subadditivity bound, ~363 bits for gpt-oss-20b.
    bound = layers * log2(comb(n, k))
    result = {
        "tokens": counter.samples,
        "mi_tokens": counter.mi_samples,
        "num_layers": layers,
        "num_experts": n,
        "top_k": k,
        "per_layer": entropies,
        "entropy_sum_bits": float(sum(per_layer)),
        "upper_bound_bits": bound,
        "single_layer_bound_bits": log2(comb(n, k)),
        "mi_matrix": counter.mi_matrix().tolist(),
    }
    print(
        f"summed per-layer entropy: {result['entropy_sum_bits']:.1f} bits "
        f"(subadditivity bound {bound:.0f} bits over {layers} layers)"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    config_mod.add_config_arg(parser)
    parser.add_argument("--trace-dir", default=None, help="defaults to train.train_dir")
    parser.add_argument("--no-pairs", action="store_true", help="skip the O(L^2) MI matrix")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    cfg = config_mod.load_from_args(args)
    result = analyze(cfg, args.trace_dir, pairs=not args.no_pairs)
    out = Path(args.out) if args.out else cfg.run_dir / "info.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

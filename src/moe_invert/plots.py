"""Stage 6: regenerate Figures 1-6 from saved metrics.

Every plot takes a plain dict, so figures can be redrawn without retraining:

    python -m moe_invert.plots --run runs/smoke-seq

Inputs it looks for inside the run directory (missing ones are skipped):

    scaling.json   {"1000000": {"top1": ...}, ...}   -> Fig. 1 (seq column) + Fig. 2
    mlp.json       {"top1": ..., "top5": ...}        -> Fig. 1 (MLP column)
    info.json      infotheory.analyze output         -> Figs. 3 and 4
    eval.json      evaluate.py output                -> Figs. 5 and 6
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

TOPK_LABELS = [("top1", "Top-1"), ("top5", "Top-5"), ("top10", "Top-10")]
# One hue per top-k series, consistent across every figure so the reader learns
# the legend once.
SERIES_COLORS = {"top1": "#3b5bdb", "top5": "#d6336c", "top10": "#8c6d31"}


def _pct(value: float) -> float:
    """Metrics are stored as fractions; the paper's axes are percentages."""
    return 100.0 * value if value <= 1.0 else value


def _save(fig, out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return path


def fig1_decoder_comparison(mlp: dict, seq: dict, out_dir: Path) -> Path:
    """Figure 1: MLP vs. sequence decoder, grouped by top-k."""
    fig, ax = plt.subplots(figsize=(6, 4))
    groups = ["3-layer MLP", "Sequence decoder"]
    width = 0.25
    positions = np.arange(len(groups))
    for i, (key, label) in enumerate(TOPK_LABELS):
        values = [_pct(mlp.get(key, 0.0)), _pct(seq.get(key, 0.0))]
        bars = ax.bar(
            positions + (i - 1) * width, values, width, label=label, color=SERIES_COLORS[key]
        )
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=2)
    ax.set_xticks(positions, groups)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig1_decoder_comparison")


def fig2_scaling(scaling: dict, out_dir: Path) -> Path:
    """Figure 2: accuracy vs. training-set size for the sequence decoder."""
    sizes = sorted(int(s) for s in scaling)
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in TOPK_LABELS:
        ax.plot(
            sizes,
            [_pct(scaling[str(s)][key]) for s in sizes],
            marker="o",
            label=label,
            color=SERIES_COLORS[key],
        )
    ax.set_xscale("log")
    ax.set_xticks(sizes, [_si(s) for s in sizes])
    ax.set_xlabel("Training-set size (tokens)")
    ax.set_ylabel("Accuracy (%)")
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig2_scaling")


def _si(value: int) -> str:
    for scale, suffix in ((1_000_000_000, "B"), (1_000_000, "M"), (1_000, "K")):
        if value >= scale:
            return f"{value // scale}{suffix}"
    return str(value)


def fig3_layer_entropy(info: dict, out_dir: Path) -> Path:
    """Figure 3: estimated per-layer entropy of expert selections."""
    entropies = [e["entropy"] for e in info["per_layer"]]
    layers = np.arange(1, len(entropies) + 1)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(layers, entropies, marker="o", color="#1b1b1b", markersize=4)
    ax.set_xticks(layers)
    ax.set_xlabel(r"Layer $\ell$")
    ax.set_ylabel(r"$\hat{H}(I_\ell)$ (bits)")
    ax.set_title(
        f"Sum across layers: {info['entropy_sum_bits']:.0f} bits "
        f"(bound {info['upper_bound_bits']:.0f})",
        fontsize=9,
    )
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig3_layer_entropy")


def fig4_mi_heatmap(info: dict, out_dir: Path) -> Path:
    """Figure 4: estimated mutual information between layers' expert selections."""
    matrix = np.asarray(info["mi_matrix"], dtype=float)
    layers = matrix.shape[0]
    # The paper shows the lower triangle only; the matrix is symmetric.
    masked = np.ma.masked_where(np.triu(np.ones_like(matrix), k=1).astype(bool), matrix)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(masked, origin="lower", cmap="viridis", extent=(0.5, layers + 0.5, 0.5, layers + 0.5))
    ticks = [1] + list(range(layers // 3, layers + 1, max(layers // 3, 1)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlabel("Layer $i$")
    ax.set_ylabel("Layer $j$")
    fig.colorbar(image, ax=ax, label="Mutual information (bits)")
    return _save(fig, out_dir, "fig4_mi_heatmap")


def fig5_frequency(rows: list[dict], out_dir: Path) -> Path:
    """Figure 5: accuracy vs. token frequency in the training set."""
    xs = [row["log10_count"] for row in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in TOPK_LABELS:
        ax.plot(
            xs, [_pct(row[key]) for row in rows], marker="o", label=label, color=SERIES_COLORS[key]
        )
    ax.set_xlabel(r"$\log_{10}$ token count")
    ax.set_ylabel("Reconstruction accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig5_frequency")


def fig6_noise(rows: list[dict], out_dir: Path) -> Path:
    """Figure 6: expert-selection noise vs. reconstruction accuracy."""
    rows = sorted(rows, key=lambda r: r["noise"])
    xs = [row["noise"] for row in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in TOPK_LABELS:
        ax.plot(
            xs, [_pct(row[key]) for row in rows], marker="o", label=label, color=SERIES_COLORS[key]
        )
    ax.set_xlabel("Noise rate (fraction of expert selections corrupted)")
    ax.set_ylabel("Reconstruction accuracy (%)")
    ax.set_ylim(0, 105)
    ax.legend(ncols=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, out_dir, "fig6_noise")


def _read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def render_all(run_dir: Path, out_dir: Path | None = None) -> list[Path]:
    out_dir = out_dir or run_dir / "figures"
    scaling = _read(run_dir / "scaling.json")
    mlp = _read(run_dir / "mlp.json")
    info = _read(run_dir / "info.json")
    evals = _read(run_dir / "eval.json")

    written = []
    seq_best = None
    if scaling:
        seq_best = scaling[str(max(int(s) for s in scaling))]
    elif evals and evals.get("accuracy"):
        seq_best = evals["accuracy"]
    if mlp and seq_best:
        written.append(fig1_decoder_comparison(mlp, seq_best, out_dir))
    if scaling:
        written.append(fig2_scaling(scaling, out_dir))
    if info:
        written.append(fig3_layer_entropy(info, out_dir))
        written.append(fig4_mi_heatmap(info, out_dir))
    if evals and evals.get("frequency"):
        written.append(fig5_frequency(evals["frequency"], out_dir))
    if evals and evals.get("noise"):
        written.append(fig6_noise(evals["noise"], out_dir))
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, help="run directory holding the metrics json")
    parser.add_argument("--out", default=None, help="figure directory (default: <run>/figures)")
    args = parser.parse_args()

    written = render_all(Path(args.run), Path(args.out) if args.out else None)
    if not written:
        print(f"no metrics found in {args.run}; nothing to plot")
    for path in written:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

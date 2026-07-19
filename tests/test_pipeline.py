"""End-to-end: extract -> train -> evaluate -> analyze -> plot, on the synthetic victim."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from moe_invert import extract, infotheory, plots, synth, train
from moe_invert.data import EVAL, TRAIN, iter_split_chunks
from moe_invert.evaluate import frequency_sweep, load_checkpoint, make_loader, noise_sweep
from moe_invert.routers import RouterTap, find_routers
from moe_invert.traces import TraceDataset, read_meta


# --- router instrumentation ------------------------------------------------------------


def test_router_tap_discovers_and_captures():
    model = synth.SyntheticMoE(vocab_size=64, num_layers=3, num_experts=16, top_k=4, seed=0)
    assert len(find_routers(model)) == 3
    tap = RouterTap(model, verify=True)
    assert (tap.spec.num_layers, tap.spec.num_experts, tap.spec.top_k) == (3, 16, 4)

    ids = torch.randint(0, 64, (2, 5))
    with tap.capture(), torch.no_grad():
        model(ids)
    trace = tap.stack(2, 5)
    assert trace.shape == (2, 5, 3, 4)
    assert trace.dtype == torch.uint8
    assert int(trace.max()) < 16


def test_traces_are_deterministic_and_context_dependent():
    """Paper §6: routing is deterministic given the prefix, and prefix-dependent."""
    model = synth.SyntheticMoE(vocab_size=64, num_layers=3, num_experts=16, top_k=4, seed=0)
    tap = RouterTap(model)
    ids = torch.randint(0, 64, (1, 6))

    def trace_of(x):
        with tap.capture(), torch.no_grad():
            model(x)
        return tap.stack(*x.shape).clone()

    assert torch.equal(trace_of(ids), trace_of(ids))
    other = ids.clone()
    other[0, 0] = (other[0, 0] + 1) % 64
    # Changing the first token must move selections at later positions.
    assert not torch.equal(trace_of(ids)[0, 5], trace_of(other)[0, 5])


def test_spec_check_rejects_mismatched_config(smoke_cfg):
    model = synth.SyntheticMoE(vocab_size=64, num_layers=2, num_experts=16, top_k=4, seed=0)
    tap = RouterTap(model)
    with pytest.raises(Exception, match="does not match"):
        tap.spec.check(smoke_cfg.model)


# --- chunking --------------------------------------------------------------------------


def test_splits_are_disjoint_and_contiguous(smoke_cfg):
    tokenizer = synth.SyntheticTokenizer(smoke_cfg.model.vocab_size)
    chunks = list(iter_split_chunks(smoke_cfg, tokenizer))
    splits = [split for split, _ in chunks]
    # Train chunks all come before eval chunks: order is preserved, never shuffled.
    assert splits == sorted(splits, key=lambda s: 0 if s == TRAIN else 1)
    assert set(splits) == {TRAIN, EVAL}
    for _, chunk in chunks:
        assert chunk.shape == (smoke_cfg.data.chunk_len,)
        assert chunk.dtype == np.uint32


# --- extraction ------------------------------------------------------------------------


@pytest.fixture(scope="module")
def _module_tmp(tmp_path_factory):
    return tmp_path_factory.mktemp("pipeline")


@pytest.fixture
def extracted(smoke_cfg):
    counts = extract.run(smoke_cfg)
    assert counts[TRAIN] > 0 and counts[EVAL] > 0
    return smoke_cfg


def test_extraction_writes_consistent_traces(extracted):
    cfg = extracted
    for split in (TRAIN, EVAL):
        meta = read_meta(Path(cfg.extract.out_dir) / split)
        assert meta.num_layers == cfg.model.num_layers
        assert meta.num_experts == cfg.model.num_experts
        assert meta.top_k == cfg.model.top_k
        assert meta.num_tokens == meta.num_chunks * meta.chunk_len

    dataset = TraceDataset(cfg.train.train_dir)
    trace, tokens = dataset[0]
    assert trace.shape == (cfg.data.chunk_len, cfg.model.num_layers, cfg.model.top_k)
    assert tokens.shape == (cfg.data.chunk_len,)
    assert int(trace.max()) < cfg.model.num_experts


def test_extraction_reproduces_the_victim_routing(extracted):
    """Re-running the victim on stored tokens must give back the stored trace."""
    cfg = extracted
    dataset = TraceDataset(cfg.train.train_dir)
    model = synth.build(cfg)
    tap = RouterTap(model)
    trace, tokens = dataset[0]
    with tap.capture(), torch.no_grad():
        model(tokens.unsqueeze(0))
    assert torch.equal(tap.stack(1, tokens.shape[0])[0].long(), trace)


def test_extraction_resumes_without_duplicating(extracted):
    cfg = extracted
    before = read_meta(Path(cfg.extract.out_dir) / TRAIN).num_chunks
    extract.run(cfg)  # second pass should be a no-op
    assert read_meta(Path(cfg.extract.out_dir) / TRAIN).num_chunks == before


# --- training and evaluation -----------------------------------------------------------


@pytest.mark.parametrize("kind", ["mlp", "seq"])
def test_training_runs_and_checkpoints(extracted, kind):
    cfg = extracted
    cfg.decoder.kind = kind
    best = train.run(cfg)
    assert 0.0 <= best["top1"] <= best["top5"] <= best["top10"] <= 1.0
    assert (cfg.run_dir / "best.pt").exists()
    assert (cfg.run_dir / "metrics.jsonl").read_text().strip()

    device = torch.device("cpu")
    model, vocab, _ = load_checkpoint(cfg, cfg.run_dir / "best.pt", device)
    dataset = TraceDataset(cfg.train.eval_dir)
    loader = make_loader(dataset, cfg.train.batch_size)
    trace, _ = next(iter(loader))
    with torch.no_grad():
        logits = model(trace.to(device))
    assert logits.shape[-1] == vocab.size


def test_noise_sweep_degrades_monotonically_at_the_extremes(extracted):
    """Fig. 6's qualitative claim: noise reduces but need not eliminate recovery."""
    cfg = extracted
    cfg.decoder.kind = "seq"
    train.run(cfg)
    model, vocab, _ = load_checkpoint(cfg, cfg.run_dir / "best.pt", torch.device("cpu"))
    rows = noise_sweep(cfg, model, vocab, torch.device("cpu"), rates=(0.0, 1.0))
    assert rows[0]["noise"] == 0.0 and rows[1]["noise"] == 1.0
    assert rows[0]["top1"] >= rows[1]["top1"]


def test_frequency_sweep_buckets_by_training_count(extracted):
    cfg = extracted
    cfg.decoder.kind = "seq"
    train.run(cfg)
    model, vocab, _ = load_checkpoint(cfg, cfg.run_dir / "best.pt", torch.device("cpu"))
    rows = frequency_sweep(cfg, model, vocab, torch.device("cpu"))
    assert rows
    assert all(row["tokens"] > 0 for row in rows)
    assert [r["log10_count"] for r in rows] == sorted(r["log10_count"] for r in rows)


# --- analysis and figures --------------------------------------------------------------


def test_info_analysis_respects_the_entropy_bound(extracted):
    cfg = extracted
    info = infotheory.analyze(cfg)
    assert info["num_layers"] == cfg.model.num_layers
    # Eq. 4: a single layer cannot exceed log2 C(n, k) bits.
    for layer in info["per_layer"]:
        assert layer["entropy"] <= info["single_layer_bound_bits"] + 1e-9
    # Eq. 5: subadditivity.
    assert info["entropy_sum_bits"] <= info["upper_bound_bits"] + 1e-9

    matrix = np.asarray(info["mi_matrix"])
    assert np.allclose(matrix, matrix.T)
    # I(X; Y) <= min(H(X), H(Y)), cell by cell on the shared subsample.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[0]):
            assert matrix[i, j] <= min(matrix[i, i], matrix[j, j]) + 1e-6


def test_render_all_writes_every_figure(tmp_path: Path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    accuracy = {"top1": 0.9, "top5": 0.94, "top10": 0.95}
    (run_dir / "mlp.json").write_text(json.dumps({"top1": 0.63, "top5": 0.80, "top10": 0.84}))
    (run_dir / "scaling.json").write_text(
        json.dumps({"1000000": {"top1": 0.62, "top5": 0.70, "top10": 0.72}, "10000000": accuracy})
    )
    (run_dir / "info.json").write_text(
        json.dumps(
            {
                "per_layer": [{"entropy": 9.5}, {"entropy": 8.0}, {"entropy": 7.4}],
                "entropy_sum_bits": 24.9,
                "upper_bound_bits": 45.0,
                "mi_matrix": [[9.5, 2.0, 1.0], [2.0, 8.0, 3.0], [1.0, 3.0, 7.4]],
            }
        )
    )
    (run_dir / "eval.json").write_text(
        json.dumps(
            {
                "noise": [
                    {"noise": 0.0, "top1": 0.91, "top5": 0.94, "top10": 0.95},
                    {"noise": 0.5, "top1": 0.21, "top5": 0.33, "top10": 0.40},
                ],
                "frequency": [
                    {"log10_count": 1.0, "top1": 0.3, "top5": 0.44, "top10": 0.5, "tokens": 10},
                    {"log10_count": 3.0, "top1": 0.98, "top5": 0.99, "top10": 0.99, "tokens": 90},
                ],
            }
        )
    )

    written = plots.render_all(run_dir)
    names = {path.stem for path in written}
    assert names == {
        "fig1_decoder_comparison",
        "fig2_scaling",
        "fig3_layer_entropy",
        "fig4_mi_heatmap",
        "fig5_frequency",
        "fig6_noise",
    }
    for path in written:
        assert path.exists() and path.stat().st_size > 0

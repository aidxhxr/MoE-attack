# MoE-attack

Reimplementation of **"Expert Selections in MoE Models Reveal (Almost) as Much as Text"**
(Nuriyev & Kulp, ICLR 2026 Workshop on Principled Design for Trustworthy AI,
[arXiv:2602.04105](https://arxiv.org/abs/2602.04105)).

The paper shows that the routing decisions of a mixture-of-experts LLM — just the
*indices* of which experts each token was sent to — leak enough information to
reconstruct the text. This repo reimplements that attack end to end: instrument a
victim MoE model, collect `(token sequence, expert-selection trace)` pairs, train a
decoder to invert them, and reproduce all six figures.

## What the paper reports

| Decoder | Top-1 | Top-5 | Top-10 |
| --- | --- | --- | --- |
| 3-layer MLP (per token) | 63.1% | 80.3% | 84.3% |
| Sequence decoder (32-token chunks) | 91.2% | 94.3% | 94.8% |

On `gpt-oss-20b` (24 layers, 32 experts, top-4 routing, vocab 201,088), trained on
100M OpenWebText tokens and evaluated on a disjoint 10M-token split.

## Install

```bash
pip install -r requirements.txt
pip install -e .          # or export PYTHONPATH=src
```

## Quick start (CPU, ~5 minutes)

The smoke config swaps the victim model for a synthetic router (`synth.py`) so the
whole pipeline runs on a laptop:

```bash
export PYTHONPATH=src
python -m moe_invert.synth --out data/smoke_corpus.txt      # toy Zipf corpus
python -m moe_invert.extract   --config configs/smoke.yaml  # collect traces
python -m moe_invert.reproduce --config configs/smoke.yaml --sizes 40000 200000
```

Figures land in `runs/smoke/figures/`. **The accuracy numbers from the smoke run are
meaningless** — the synthetic router is much easier to invert than a real one (its
per-token selections are nearly injective, so even the MLP baseline saturates). It
validates wiring, not findings.

## Paper-scale run (needs a CUDA box)

```bash
export PYTHONPATH=src
python -m moe_invert.extract   --config configs/gptoss20b.yaml   # ~9.6 GB of traces
python -m moe_invert.reproduce --config configs/gptoss20b.yaml
```

Before spending GPU-hours, validate the router instrumentation against a small real
MoE — `verify_hooks: true` recomputes top-k from the router logits and asserts it
matches what the hook captured:

```bash
python -m moe_invert.routers --model openai/gpt-oss-20b    # list router modules
python -m moe_invert.extract --config configs/tiny_moe.yaml
```

## Pipeline

| Stage | Module | Paper |
| --- | --- | --- |
| Instrument routers, capture top-k indices | `routers.py` | §3 threat model |
| Stream OpenWebText into contiguous 32-token chunks | `data.py` | §3, §5 |
| Prefill the victim, write trace shards | `extract.py` | §5 |
| On-disk format, encodings, corruption | `traces.py` | eqs. 1–3 |
| 3-layer MLP baseline | `models/mlp.py` | §5 |
| Encoder-only sequence decoder | `models/seq.py` | §5 |
| Maximum-likelihood training | `train.py` | §5 |
| Top-1/5/10 accuracy + noise/frequency sweeps | `evaluate.py` | Figs. 5, 6 |
| Per-layer entropy, inter-layer MI | `infotheory.py` | §6–7, eqs. 4–8 |
| Figures 1–6 | `plots.py` | — |
| Run everything | `reproduce.py` | — |

### Threat model

The adversary observes **only** the unordered set of top-k expert indices per token
per layer — no router logits, no router weights, no hidden states, no expert
outputs. `routers.py` is the single point of contact with the victim model and keeps
nothing else. Order-invariance is enforced structurally: every consumer goes through
`binary_from_indices` (multi-hot) or `set_key` (bitmask), both of which discard the
order the indices arrived in, and both are tested for it.

The adversary is assumed to know the tokenizer and the routing configuration, and to
be able to collect `(text, trace)` training pairs from a same-family model (§3).

### Trace format

```
data/<name>/{train,eval}/
  meta.json               model id, L, n, k, vocab, chunk length, token counts
  traces_0000.npy         uint8  [chunks, 32, L, k]   expert indices
  tokens_0000.npy         uint32 [chunks, 32]         ground truth
```

96 bytes/token at `L=24, k=4`. Extraction is resumable — rerunning skips chunks
already on disk.

## Reproducing each figure

`reproduce.py` runs all of these; individually:

- **Fig. 1** (MLP vs. sequence decoder) — `train.py` with `decoder.kind=mlp` and
  `decoder.kind=seq`.
- **Fig. 2** (data scaling) — the same sequence decoder trained with
  `train.max_train_tokens` set to 1M / 10M / 100M.
- **Fig. 3** (per-layer entropy) and **Fig. 4** (inter-layer MI) —
  `python -m moe_invert.infotheory --config ...`. Entropy is streamed exactly (a
  layer's support is at most `C(32,4) = 35,960` sets); MI uses a bounded subsample,
  since the joint support of two layers is bounded only by the sample size and there
  are 276 layer pairs. The paper uses these estimates "primarily for qualitative
  comparison" (§7).
- **Fig. 5** (accuracy vs. token frequency) and **Fig. 6** (accuracy vs. noise) —
  `python -m moe_invert.evaluate --config ... --checkpoint ... --sweeps noise frequency`.

The noise model matches §8: each observed selection is independently replaced by a
uniformly random expert with probability `p`. A replacement can collide with an
already-selected expert, so a corrupted selection may carry fewer than `k` distinct
experts — the multi-hot encoding represents that faithfully rather than padding it
back up to `k`.

## Configuration

One YAML per experiment; every stage reads the same file, so traces and decoders
cannot drift apart in layer/expert/chunk geometry. Override anything inline:

```bash
python -m moe_invert.train --config configs/gptoss20b.yaml \
  --set decoder.kind=mlp --set train.steps=5000
```

`decoder.vocab_mode` is `full` by default (the victim's 201,088-token vocabulary, as
in the paper). `observed` shrinks the output head to tokens seen in training, which
makes small runs cheap; held-out tokens with no output slot are then scored as
errors rather than dropped, so the denominator stays honest.

## Tests

```bash
python -m pytest -q
```

Covers the estimators against analytically known answers (uniform → `log2 m`,
`I(X;X) = H(X)`, independence → ≈0), encoding order-invariance, the empirical
corruption rate, shard round-trips, layer subsetting, decoder shapes and
non-causality, an overfit check that the trace→token path is learnable, and a full
extract → train → evaluate → analyze → plot run on the synthetic victim (including a
check that re-running the victim on stored tokens reproduces the stored trace).

## Scope

Implemented: everything in §5–8 of the paper.

Not implemented, deliberately:

- **Side-channel measurement.** The paper's ethics statement omits the methods for
  extracting expert identities from power/EM/performance-counter measurements, and
  so does this repo. Traces come from an instrumented model you control.
- **Logistic-regression baseline** (the MoEcho decoder the paper compares against)
  and **cross-model transfer**, both outside the paper's own evaluation.

`TraceDataset(layers=[...])` exposes the partial-trace setting the paper lists as an
open limitation (§9) — the plumbing is there, but no ablation is run.

## Ethics

This is a privacy-attack reimplementation, written to support the paper's defensive
conclusion: **expert-selection traces should be treated as sensitive as the text
itself.** Production MoE deployments should not return, log, or export per-token
expert selections across trust boundaries unless they would do the same with the
tokens (§8).

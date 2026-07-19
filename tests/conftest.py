from __future__ import annotations

import random
import string
from pathlib import Path

import pytest

from moe_invert import config as config_mod

REPO_ROOT = Path(__file__).resolve().parents[1]


def write_corpus(path: Path, docs: int = 400, words: int = 120, seed: int = 0) -> Path:
    """A small synthetic corpus with a Zipf-ish word distribution.

    Zipf matters: it is what gives the frequency analysis (Fig. 5) a spread of
    common and rare tokens rather than a uniform blur.
    """
    rng = random.Random(seed)
    vocabulary = ["".join(rng.choices(string.ascii_lowercase, k=rng.randint(2, 7))) for _ in range(500)]
    weights = [1.0 / (i + 1) for i in range(len(vocabulary))]
    paragraphs = [
        " ".join(rng.choices(vocabulary, weights=weights, k=words)) for _ in range(docs)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    # Blank lines separate documents (see data._iter_local).
    path.write_text("\n\n".join(paragraphs))
    return path


@pytest.fixture
def smoke_cfg(tmp_path: Path):
    """The shipped smoke config, redirected into a temp dir."""
    cfg = config_mod.load(REPO_ROOT / "configs" / "smoke.yaml")
    corpus = write_corpus(tmp_path / "corpus.txt")
    cfg.data.local_path = str(corpus)
    cfg.data.train_tokens = 12_000
    cfg.data.eval_tokens = 4_000
    cfg.extract.out_dir = str(tmp_path / "traces")
    cfg.extract.chunks_per_shard = 128
    cfg.train.train_dir = str(tmp_path / "traces" / "train")
    cfg.train.eval_dir = str(tmp_path / "traces" / "eval")
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.steps = 30
    cfg.train.warmup_steps = 5
    cfg.train.eval_every = 15
    cfg.train.eval_batches = 2
    cfg.train.ckpt_every = 30
    cfg.train.batch_size = 16
    return cfg

from __future__ import annotations

import numpy as np

from linker.candidates import _dense_neighbours, _outbound_pairs, run_candidates
from linker.config import Config, Feed, IngestSettings, RunSettings
from linker.textutil import normalise_body

DAY = 86400.0


def _config(window_days: int = 7) -> Config:
    return Config(
        run=RunSettings(llm_model="m", window_days=window_days),
        ingest=IngestSettings(max_age_days=max(window_days, 3)),
        feeds=[
            Feed(name="A", url="https://a.test/feed"),
            Feed(name="B", url="https://b.test/feed"),
        ],
    )


def test_dense_neighbours_respect_window():
    vectors = np.eye(3, dtype=np.float32)
    times = [0.0, 3600.0, 30 * DAY]
    found = _dense_neighbours(vectors, times, 7 * DAY, 20)
    assert (0, 1) in found
    assert (0, 2) not in found and (1, 2) not in found


def test_outbound_pairs_drop_boilerplate_urls():
    links = [{"https://news.test/subscribe", f"https://x.test/{i}"} for i in range(6)]
    pairs, shared = _outbound_pairs(links, [float(i) for i in range(6)], 7 * DAY)
    assert pairs == {} and shared == {}
    links[0].add("https://arxiv.test/abs/1")
    links[4].add("https://arxiv.test/abs/1")
    pairs, shared = _outbound_pairs(links, [float(i) for i in range(6)], 7 * DAY)
    assert pairs == {(0, 4): "outbound"}
    assert shared == {(0, 4): ["https://arxiv.test/abs/1"]}


def test_k_is_partner_budget_not_cluster_cap():
    # 30 units at the same timestamp; dense top-k (20) plus BM25 still leaves a connected graph.
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(30, 16)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    cs = run_candidates(
        _config(),
        unit_ids=[f"u{i}" for i in range(30)],
        times=[0.0] * 30,
        vectors_full=vectors,
        vectors_key=vectors,
        bm25_corpus=["common topic words"] * 30,
        outbound=[set() for _ in range(30)],
    )
    assert len(cs.pairs) > 20
    assert all(cs.sources.values())  # every unit got at least one partner


def test_normalise_is_idempotent_on_plain_text():
    text = "a\n\nb\n***\nc"
    assert normalise_body(normalise_body(text)) == normalise_body(text)

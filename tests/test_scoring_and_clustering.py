from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from linker.cluster import Edge, UnionFind, cluster
from linker.config import Config, Feed, RunSettings, Thresholds
from linker.pipeline import build_edges
from linker.schemas import EventKey, EventKeyEntry
from linker.score import apply_rules_and_score, build_features


def test_union_find_path_compression():
    uf = UnionFind(["a", "b", "c"])
    uf.union("a", "b")
    uf.union("b", "c")
    assert uf.find("a") == uf.find("c")


def test_cannot_link_blocks_must_link_and_is_recorded():
    must = [
        Edge("a", "b", 0.9, "above_band"),
        Edge("c", "d", 0.8, "above_band"),
        Edge("b", "c", 0.7, "above_band"),
    ]
    result = cluster(["a", "b", "c", "d"], must, {("a", "d")})
    assert result.assignment["a"] == result.assignment["b"]
    assert result.assignment["c"] == result.assignment["d"]
    assert result.assignment["a"] != result.assignment["c"]
    assert len(result.skipped) == 1
    assert result.skipped[0]["weight"] == 0.7


def test_cluster_keys_are_first_position_unit_for_remap_free_use():
    result = cluster(["b", "a", "c"], [Edge("a", "b", 0.5, "x")], set())
    assert result.assignment == {"b": "b", "a": "b", "c": "c"}


def test_cluster_is_order_stable():
    must = [Edge("a", "b", 0.5, "x"), Edge("b", "c", 0.5, "x")]
    r1 = cluster(["c", "b", "a"], must, set())
    r2 = cluster(["a", "b", "c"], list(reversed(must)), set())
    groups = lambda r: sorted(
        sorted(u for u, k in r.assignment.items() if k == root)
        for root in set(r.assignment.values())
    )
    assert groups(r1) == groups(r2) == [["a", "b", "c"]]


def _config(**thresholds) -> Config:
    thresholds.setdefault("rare_idf", 0.5)
    return Config(
        run=RunSettings(llm_model="m"),
        thresholds=Thresholds(**thresholds),
        feeds=[
            Feed(name="A", url="https://a.test/feed"),
            Feed(name="B", url="https://b.test/feed"),
        ],
    )


def _key(actor: str, entities: list[str], versions: list[str] | None = None) -> EventKey:
    return EventKey(
        event_keys=[EventKeyEntry(actor=actor, action="released", object="X")],
        entities=entities,
        versions=versions or [],
    )


def test_features_and_rules_and_score():
    ids = ["u1", "u2", "u3", "u4"]
    keys = {
        "u1": _key("Acme", ["Acme", "Widget 2.0", "Paris"], ["Widget 2.0"]),
        "u2": _key("Acme", ["Acme", "Widget 2.0", "Paris"], ["Widget 2.0"]),
        "u3": _key("Other", ["Other", "Gadget"], ["Gadget 3"]),
        "u4": _key("Other", ["Other", "Gadget"], ["Gadget 4"]),
    }
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(4, 8)).astype(np.float32)
    emb[1] = emb[0] + rng.normal(scale=0.01, size=8)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    data = type(
        "D",
        (),
        {
            "unit_ids": ids,
            "sources": ["A", "B", "A", "B"],
            "times": [0.0, 3600.0, 2 * 86400, 3 * 86400.0],
            "event_keys": keys,
            "emb_full": emb,
            "emb_title": emb,
            "emb_key": emb,
            "outbound": [set(), set(), set(), set()],
        },
    )()
    pairs = [(0, 1), (2, 3), (0, 3)]
    bm25 = {(0, 1): 10.0, (2, 3): 5.0, (0, 3): 0.0}
    df = build_features(_config(), data, pairs, bm25)
    df = apply_rules_and_score(df, _config())
    pair01 = df[(df.unit_id_i == "u1") & (df.unit_id_j == "u2")].iloc[0]
    assert pair01["shared_outbound_url"] == 0
    assert pair01["entity_rarity_max"] > 0.5
    # Same rare entities, 1h apart, no version conflict -> hard rule.
    assert pair01["rule"] == "rare_entity"
    pair23 = df[(df.unit_id_i == "u3") & (df.unit_id_j == "u4")].iloc[0]
    # Versions are recorded as features but never decide a pair on their own.
    assert pair23["version_conflict"] == 1
    assert pd.isna(pair23["rule"])
    assert df["s"].between(0, 1.01).all()
    assert (df["s"] >= df["s_mean"]).all()  # max is never below the mean


def test_cos_key_cal_subtracts_source_pair_mean():
    ids = ["u1", "u2", "u3", "u4"]
    keys = {u: _key(u, [u]) for u in ids}
    emb = np.eye(4, dtype=np.float32)
    data = type(
        "D",
        (),
        {
            "unit_ids": ids,
            "sources": ["A", "A", "B", "B"],
            "times": [0.0, 1.0, 2.0, 3.0],
            "event_keys": keys,
            "emb_full": emb,
            "emb_title": emb,
            "emb_key": emb,
            "outbound": [set() for _ in ids],
        },
    )()
    df = build_features(_config(), data, [(0, 1), (0, 2), (0, 3)], {})
    same = df[(df.source_i == "A") & (df.source_j == "A")]["cos_key_cal"]
    assert pytest.approx(float(same.iloc[0]), abs=1e-6) == 0.0
    cross = df[(df.source_i == "A") & (df.source_j == "B")]
    assert cross["cos_key_cal"].abs().max() < 1e-6  # constant within one source pair


def test_score_is_dataframe_serialisable_for_parquet(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", None]})
    df.to_parquet(tmp_path / "f.parquet")
    assert len(pd.read_parquet(tmp_path / "f.parquet")) == 2


def test_event_key_term_cannot_set_a_score_without_body_similarity():
    """Two unrelated stories on one broad topic must not be linked by key wording alone."""
    df = pd.DataFrame(
        {
            # Only the key lane differs between rows, so it is the sole possible source of s.
            "cos_full": [0.20, 0.20],  # both below key_min_cos_full (0.3)
            "cos_key_cal": [0.755, 0.20],
            "bm25": [0.05, 0.05],
            "entity_jaccard": [0.3, 0.3],
            "entity_rarity_max": [0.0, 0.0],
            "shared_outbound_url": [0, 0],
            "same_source": [0, 0],
            "date_delta_days": [1, 1],
        }
    )
    out = apply_rules_and_score(df, _config())
    weak, strong = out.iloc[0], out.iloc[1]
    assert bool(weak["key_only_suppressed"])
    assert weak["s"] < 0.35  # dropped, not sent to the LLM band
    assert not bool(strong["key_only_suppressed"])  # key is not the top term here
    # Suppression is what removes the key term: without it the weak pair would score 1.0.
    config = _config()
    config.thresholds.key_min_cos_full = 0.0
    unsuppressed = apply_rules_and_score(df.assign(cos_full=[0.9, 0.2]), config).iloc[0]
    assert unsuppressed["s"] > weak["s"]


def test_related_event_is_a_cannot_link_and_above_band_needs_adjudication():
    """High similarity alone must not link, and a related-but-distinct event must not chain."""
    keys = {
        "a": _key("Acme", ["Acme", "Hearing"], ["Hearing"]),
        "b": _key("Acme", ["Acme", "Hearing"], ["Hearing"]),
        "c": _key("Acme", ["Acme", "Filing"], ["Filing"]),
    }
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(3, 8)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    data = type(
        "D",
        (),
        {
            "unit_ids": ["a", "b", "c"],
            "sources": ["A", "B", "C"],
            "times": [0.0, 3600.0, 7200.0],
            "event_keys": keys,
            "emb_full": emb,
            "emb_title": emb,
            "emb_key": emb,
            "outbound": [set(), set(), set()],
        },
    )()
    df = build_features(_config(), data, [(0, 1), (1, 2)], {})
    df["s"] = [0.95, 0.90]  # both well above band_hi
    df["rule"] = None
    df["adj_label"] = ["same_event", "related_event"]
    df["adj_confidence"] = [0.9, 0.9]
    must, cannot, _ = build_edges(_config(), df)
    assert [(e.unit_id_i, e.unit_id_j, e.kind) for e in must] == [("a", "b", "adjudicated")]
    assert cannot == {("b", "c")}


def test_cluster_gets_pair_scores_in_any_frame_order():
    """Scores are keyed on the sorted pair; a frame storing (j, i) must not zero them out."""
    from linker.pipeline import assemble_clusters

    units = {
        uid: {
            "unit_id": uid,
            "article_id": uid,
            "source_name": "S",
            "title": uid,
            "published_at": f"2026-12-0{n}T00:00:00+00:00",
            "url_raw": "",
        }
        for n, uid in enumerate(("aaa", "zzz"), start=1)
    }
    df = pd.DataFrame(
        [
            {
                "unit_id_i": "zzz",
                "unit_id_j": "aaa",
                "s": 0.9,
                "adj_label": None,
                "adj_confidence": None,
            }
        ]  # stored in reverse id order
    )
    clusters = assemble_clusters({"aaa": "aaa", "zzz": "aaa"}, units, df)
    assert clusters[0]["pair_scores"] == [0.9]

"""Stage 4: candidate pair generation (recall-oriented).

Pairs within ``window_days`` (by publication time) that are the union of:
* dense top-k over the ``full`` embedding,
* dense top-k over the ``key`` embedding (event-key string),
* BM25 top-k over ``title + event key``,
* any pair sharing a canonical outbound URL.

The plan lists one dense lane; the event-key lane is an addition. It exists because newsletter
digests reuse a lot of house style and generic AI vocabulary, which dominates the
title+lede embedding; the event-key embedding is what actually matches "same actor, action,
object". Same-event partner articles that only the key lane retrieves would otherwise be
invisible downstream.

``k`` is a per-unit retrieval budget of candidate *partners*; the edge set is the union over
all units, so clusters (connected components) are not capped by ``k``.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.neighbors import NearestNeighbors

from .config import Config
from .textutil import tokenize_words

TOP_K = 20
OUTBOUND_DF_FRACTION = 0.1
WINDOW_SECONDS = 86400.0


@dataclass
class CandidateSet:
    unit_ids: list[str]
    pairs: list[tuple[int, int]]
    sources: dict[str, set[str]]  # unit index -> {dense, key, bm25, outbound}
    shared_outbound: dict[tuple[int, int], list[str]]


def _bucket(ts: float, bucket_days: float) -> int:
    return int(ts // (bucket_days * WINDOW_SECONDS))


def _dense_neighbours(
    vectors: np.ndarray, times: list[float], window_s: float, k: int
) -> dict[tuple[int, int], str]:
    result: dict[tuple[int, int], str] = {}
    bucket_days = max(1, int(window_s // WINDOW_SECONDS))
    buckets: dict[int, list[int]] = defaultdict(list)
    for i, ts in enumerate(times):
        buckets[_bucket(ts, bucket_days)].append(i)
    for bucket, members in buckets.items():
        pool = sorted({m for b in (bucket - 1, bucket, bucket + 1) for m in buckets.get(b, [])})
        if len(pool) < 2:
            continue
        n_neighbors = min(k + 2, len(pool))
        index = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine").fit(vectors[pool])
        distances, neighbours = index.kneighbors(vectors[np.array(members)])
        for row, member in enumerate(members):
            taken = 0
            for _, neighbour in zip(distances[row], neighbours[row], strict=True):
                j = pool[neighbour]
                if j == member or abs(times[j] - times[member]) > window_s:
                    continue
                result[(min(member, j), max(member, j))] = "dense"
                taken += 1
                if taken >= k:
                    break
    return result


def _bm25_neighbours(
    corpus: list[str], times: list[float], window_s: float, k: int
) -> dict[tuple[int, int], str]:
    tokenized = [tokenize_words(text) or ["∅"] for text in corpus]
    bm25 = BM25Okapi(tokenized)
    result: dict[tuple[int, int], str] = {}
    for i, tokens in enumerate(tokenized):
        scores = bm25.get_scores(tokens)
        taken = 0
        for j in np.argsort(-scores):
            if j == i or scores[j] <= 0 or abs(times[j] - times[i]) > window_s:
                continue
            result[(min(i, int(j)), max(i, int(j)))] = "bm25"
            taken += 1
            if taken >= k:
                break
    return result


def _outbound_pairs(
    links: list[set[str]], times: list[float], window_s: float
) -> tuple[dict[tuple[int, int], str], dict[tuple[int, int], list[str]]]:
    """Pairs sharing a canonical outbound URL.

    Links found in several units are boilerplate (a newsletter's subscribe page, a section's
    recurring sources), not evidence of a shared event, so URLs whose document frequency is
    greater than ``max(2, OUTBOUND_DF_FRACTION * n)`` are dropped.
    """
    by_url: dict[str, list[int]] = defaultdict(list)
    for i, urls in enumerate(links):
        for url in urls:
            by_url[url].append(i)
    max_df = max(2, int(OUTBOUND_DF_FRACTION * len(links)))
    result: dict[tuple[int, int], str] = {}
    shared: dict[tuple[int, int], list[str]] = defaultdict(list)
    for url, members in by_url.items():
        if len(members) < 2 or len(members) > max_df:
            continue
        for a_pos, a in enumerate(members):
            for b in members[a_pos + 1 :]:
                if a != b and abs(times[a] - times[b]) <= window_s:
                    pair = (min(a, b), max(a, b))
                    result[pair] = "outbound"
                    shared[pair].append(url)
    return result, dict(shared)


def run_candidates(
    config: Config,
    unit_ids: list[str],
    times: list[float],
    vectors_full: np.ndarray,
    vectors_key: np.ndarray | None,
    bm25_corpus: list[str],
    outbound: list[set[str]],
) -> CandidateSet:
    window_s = config.run.window_days * WINDOW_SECONDS
    found: dict[tuple[int, int], set[str]] = defaultdict(set)
    outbound_pairs, shared_outbound = _outbound_pairs(outbound, times, window_s)
    per_lane = {
        "dense": _dense_neighbours(vectors_full, times, window_s, TOP_K),
        "bm25": _bm25_neighbours(bm25_corpus, times, window_s, TOP_K),
        "outbound": outbound_pairs,
    }
    if vectors_key is not None:
        per_lane["key"] = _dense_neighbours(vectors_key, times, window_s, TOP_K)
    for lane, pairs in per_lane.items():
        for pair in pairs:
            found[pair].add(lane)
    if not found:
        raise RuntimeError(
            "candidates: no candidate pairs found; check window_days and unit embeddings"
        )
    sources: dict[str, set[str]] = {uid: set() for uid in unit_ids}
    for (i, j), via in found.items():
        sources[unit_ids[i]] |= via
        sources[unit_ids[j]] |= via
    return CandidateSet(
        unit_ids=unit_ids, pairs=sorted(found), sources=sources, shared_outbound=shared_outbound
    )

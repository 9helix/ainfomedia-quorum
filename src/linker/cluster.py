"""Stage 8: constrained clustering — greedy correlation clustering.

Units are nodes, ``same_event`` pairs are must-links, ``same_topic_different_event`` (and the
version-conflict rule) are cannot-links. Must-links are added in descending weight order (ties
broken on unit ids) via union-find; an edge that would put two cannot-linked units into one
component is skipped and recorded. Remaining units stay singletons.

This is *not* ``AgglomerativeClustering(connectivity=...)``: that only restricts which merges are
allowed and cannot express "these two must never share a cluster".
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {x: x for x in items}
        self.rank = {x: 0 for x in items}

    def find(self, x: str) -> str:
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass
class Edge:
    unit_id_i: str
    unit_id_j: str
    weight: float
    kind: str  # hard_rule | above_band | adjudicated


@dataclass
class ClusterResult:
    assignment: dict[str, str]  # unit_id -> cluster key (representative unit id)
    skipped: list[dict] = field(default_factory=list)
    attached: list[dict] = field(default_factory=list)


def cluster(
    unit_ids: list[str],
    must_links: list[Edge],
    cannot_links: set[tuple[str, str]],
    attach_candidates: list[Edge] | None = None,
) -> ClusterResult:
    uf = UnionFind(unit_ids)
    result = ClusterResult(assignment={})

    def blocked(i: str, j: str) -> bool:
        root_i, root_j = uf.find(i), uf.find(j)
        members_i = [u for u in unit_ids if uf.find(u) == root_i]
        members_j = [u for u in unit_ids if uf.find(u) == root_j]
        return any((min(a, b), max(a, b)) in cannot_links for a in members_i for b in members_j)

    ordered = sorted(must_links, key=lambda e: (-e.weight, e.unit_id_i, e.unit_id_j))
    for edge in ordered:
        if uf.find(edge.unit_id_i) == uf.find(edge.unit_id_j):
            continue
        if blocked(edge.unit_id_i, edge.unit_id_j):
            result.skipped.append(
                {
                    "unit_id_i": edge.unit_id_i,
                    "unit_id_j": edge.unit_id_j,
                    "weight": edge.weight,
                    "kind": edge.kind,
                    "reason": "cannot_link",
                }
            )
            continue
        uf.union(edge.unit_id_i, edge.unit_id_j)

    if attach_candidates:
        # Attach singletons to the best must-linked unit only; never merge two multi-unit clusters.
        cluster_size: dict[str, int] = {}
        for u in unit_ids:
            cluster_size[uf.find(u)] = cluster_size.get(uf.find(u), 0) + 1
        for edge in sorted(attach_candidates, key=lambda e: (-e.weight, e.unit_id_i, e.unit_id_j)):
            ri, rj = uf.find(edge.unit_id_i), uf.find(edge.unit_id_j)
            if ri == rj:
                continue
            if cluster_size.get(ri, 0) > 1 and cluster_size.get(rj, 0) > 1:
                continue
            if blocked(edge.unit_id_i, edge.unit_id_j):
                continue
            uf.union(edge.unit_id_i, edge.unit_id_j)
            new_root = uf.find(edge.unit_id_i)
            cluster_size[new_root] = cluster_size.get(ri, 0) + cluster_size.get(rj, 0)
            result.attached.append(
                {"unit_id_i": edge.unit_id_i, "unit_id_j": edge.unit_id_j, "weight": edge.weight}
            )

    roots_by_first_seen: dict[str, str] = {}
    assignment: dict[str, str] = {}
    for u in unit_ids:
        root = roots_by_first_seen.setdefault(uf.find(u), u)
        assignment[u] = root
    result.assignment = assignment
    return result


def cluster_confidence(
    member_scores: list[float], adjudication: list[tuple[str, float]], qa_pass_rate: float
) -> float:
    """f(mean intra-cluster score, adjudication confidence, QA pass rate) in [0, 1]."""
    mean_score = float(np.mean(member_scores)) if member_scores else 0.0
    if adjudication:
        adj = float(np.mean([c if label == "same_event" else 0.0 for label, c in adjudication]))
    else:
        adj = mean_score
    conf = 0.4 * mean_score + 0.35 * adj + 0.25 * qa_pass_rate
    if len(member_scores) == 0 and adjudication:
        conf = 0.5 * adj + 0.5 * qa_pass_rate
    return round(float(np.clip(conf, 0.0, 1.0)), 3)

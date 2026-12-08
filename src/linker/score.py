"""Stages 5-7: pair features, hard rules + soft score, adjudication.

Features are produced for every candidate pair (no decision yet) and kept as one row per pair
in ``data/features.parquet`` — the hook for a future learned classifier.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import Config, Thresholds
from .schemas import Adjudication, EventKey

_VERSION_RE = re.compile(
    r"(?i)\b((?:gpt|claude|gemini|llama|qwen|deepseek|mistral|grok|o)\s?[- ]?\d+(?:\.\d+)?\b|v\d+\.\d+(?:\.\d+)?|\d+\.\d+\.\d+)"
)


def normalise_version(version: str) -> str:
    return re.sub(r"\s+", "", version.strip().lower()).replace("-", ".")


def versions_of(event_key: EventKey) -> set[str]:
    found = {normalise_version(v) for v in event_key.versions}
    blob = event_key.key_string()
    for match in _VERSION_RE.findall(blob):
        found.add(normalise_version(match))
    return {v for v in found if v}


def entities_of(event_key: EventKey) -> set[str]:
    return {" ".join(e.lower().split()) for e in event_key.entities if e.strip()}


def cosine_batch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", a, b)


def minmax(values: np.ndarray) -> np.ndarray:
    lo, hi = float(np.min(values)), float(np.max(values))
    if hi - lo < 1e-12:
        return np.zeros_like(values, dtype=np.float64)
    return (values - lo) / (hi - lo)


@dataclass
class PairInputs:
    unit_ids: list[str]
    sources: list[str]
    times: list[float]
    event_keys: dict[str, EventKey]
    emb_full: np.ndarray
    emb_title: np.ndarray
    emb_key: np.ndarray
    outbound: list[set[str]]


def compute_entity_idf(keys: dict[str, EventKey]) -> dict[str, float]:
    df: Counter[str] = Counter()
    for key in keys.values():
        df.update(entities_of(key))
    n = max(1, len(keys))
    return {ent: math.log((n + 1) / (count + 0.5)) for ent, count in df.items()}


def build_features(
    config: Config,
    data: PairInputs,
    pairs: list[tuple[int, int]],
    bm25_scores: dict[tuple[int, int], float],
    shared_outbound: dict[tuple[int, int], list[str]] | None = None,
) -> pd.DataFrame:
    ids = data.unit_ids
    rows: list[dict[str, Any]] = []
    idf = compute_entity_idf(data.event_keys)
    ent_sets = {uid: entities_of(data.event_keys[uid]) for uid in ids}
    ver_sets = {uid: versions_of(data.event_keys[uid]) for uid in ids}
    for i, j in pairs:
        ui, uj = ids[i], ids[j]
        k_i, k_j = data.event_keys[ui], data.event_keys[uj]
        inter = ent_sets[ui] & ent_sets[uj]
        union = ent_sets[ui] | ent_sets[uj]
        shared_idf = max((idf.get(e, 0.0) for e in inter), default=0.0)
        shared_versions = ver_sets[ui] & ver_sets[uj]
        shared_urls = (
            shared_outbound.get((i, j), [])
            if shared_outbound is not None
            else sorted(data.outbound[i] & data.outbound[j])
        )
        rows.append(
            {
                "unit_id_i": ui,
                "unit_id_j": uj,
                "source_i": data.sources[i],
                "source_j": data.sources[j],
                "cos_full": float(np.dot(data.emb_full[i], data.emb_full[j])),
                "cos_title": float(np.dot(data.emb_title[i], data.emb_title[j])),
                "cos_key": float(np.dot(data.emb_key[i], data.emb_key[j])),
                "bm25_raw": float(bm25_scores.get((i, j), bm25_scores.get((j, i), 0.0))),
                "entity_jaccard": len(inter) / len(union) if union else 0.0,
                "entity_rarity_max": shared_idf,
                "version_overlap": 1 if shared_versions else 0,
                "version_conflict": int(
                    bool(ver_sets[ui]) and bool(ver_sets[uj]) and not shared_versions
                ),
                "date_delta_days": abs(data.times[i] - data.times[j]) / 86400.0,
                "shared_outbound_url": 1 if shared_urls else 0,
                "shared_outbound_examples": " ".join(shared_urls[:3]),
                "same_source": int(data.sources[i] == data.sources[j]),
                "cross_source": int(data.sources[i] != data.sources[j]),
                "has_keys": int(bool(k_i.event_keys) and bool(k_j.event_keys)),
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("features: no candidate pairs")
    df["bm25"] = minmax(df["bm25_raw"].to_numpy())
    # cos_key_cal: cos_key minus the mean cos_key for that (source_i, source_j) pair over the run.
    df["_pair"] = df.apply(lambda r: tuple(sorted((r["source_i"], r["source_j"]))), axis=1)
    df["cos_key_cal"] = df["cos_key"] - df.groupby("_pair")["cos_key"].transform("mean")
    df = df.drop(columns=["_pair"])
    return df


def apply_rules_and_score(df: pd.DataFrame, config: Config) -> pd.DataFrame:
    th: Thresholds = config.thresholds
    w = th.weights
    n_full = minmax(df["cos_full"].to_numpy())
    n_key = minmax(df["cos_key_cal"].to_numpy())
    n_bm25 = df["bm25"].to_numpy()
    n_ent = df["entity_jaccard"].to_numpy()
    full_term = w.w_full * n_full
    terms = np.vstack([full_term, w.w_key * n_key, w.w_bm25 * n_bm25, w.w_ent * n_ent])
    others = terms[[0, 2, 3]]
    # The event-key term alone cannot make a pair similar: two unrelated headlines on one broad
    # topic ("leaderboard", "crypto") share key wording while their bodies share nothing. When
    # the bodies are below key_min_cos_full the key term is left out of the max, so the pair is
    # scored on content, lexical overlap and entities only. Tested on the raw key cosine, not
    # the min-max value, which depends on the run's composition.
    weak_body = df["cos_full"].to_numpy() < th.key_min_cos_full
    key_only = weak_body & (terms[1] > others.max(axis=0))
    df["key_only_suppressed"] = key_only
    df["s"] = np.where(key_only, others.max(axis=0), terms.max(axis=0))
    df["s_mean"] = terms.mean(axis=0)
    df["rule"] = None

    # Hard rule 6a, scoped to cross-source pairs and gated on content similarity
    # (thresholds.min_cos_full): a shared link alone is weak evidence because newsletters and
    # section pages link to the same few sources on every item, which chains unrelated stories.
    # Same-source pairs are left to the soft score: the goal is cross-source event grouping, and
    # a newsletter's own blocks share boilerplate with each other. The exclusion is counted in
    # the diagnostics (`rule` / `same_source` columns).
    rule1 = (
        (df["shared_outbound_url"] == 1)
        & (df["date_delta_days"] <= th.hard_rule_max_days)
        & (df["same_source"] == 0)
        & (df["cos_full"] >= th.min_cos_full)
    )
    # Same-event evidence is entity AND action. Rarity alone merges different stories that
    # name the same prominent entity (one newsletter issue's recurring sources), so the rule
    # additionally needs a minimum content similarity, as for rule 1.
    rule2 = (
        (df["entity_rarity_max"] >= th.rare_idf)
        & (df["date_delta_days"] <= th.hard_rule_max_days)
        & (df["version_conflict"] == 0)
        & (df["cos_full"] >= th.min_cos_full)
    )
    rule3 = (df["version_conflict"] == 1) & (df["entity_jaccard"] >= 0.5)
    df.loc[rule1, "rule"] = "shared_outbound_url"
    df.loc[rule2 & df["rule"].isna(), "rule"] = "rare_entity"
    df.loc[rule3 & df["rule"].isna(), "rule"] = "version_conflict"
    return df


def band_pairs(df: pd.DataFrame, th: Thresholds) -> pd.DataFrame:
    masked = df[df["rule"].isna()]
    return masked[(masked["s"] >= th.band_lo) & (masked["s"] <= th.band_hi)]


ADJ_SYSTEM_PROMPT = """\
You decide whether two news units report the SAME EVENT. An event is something that happened or
was announced: a specific actor did a specific action to a specific object at (roughly) a specific
time. Two units about the same topic that describe different happenings are NOT the same event
(e.g. two unrelated funding rounds by different firms, two separate product launches).

Return ONLY a JSON object:
{"label": "same_event | same_topic_different_event | related_event | different | unclear",
 "confidence": 0.0,
 "reason": "one sentence citing a specific detail from both units"}

Labels:
- same_event: both describe the same single happening (same actor, action, object, time), even if
  wording, angle or details differ.
- same_topic_different_event: clearly about the same subject but different happenings.
- related_event: same broader story, causally linked but distinct events (e.g. a launch and the
  lawsuit that followed it).
- different: unrelated.
- unclear: not enough information to tell.
confidence is 0.0-1.0. Be conservative: only same_event with high confidence when the actors,
actions and objects line up."""


def unit_prompt_block(unit: dict, event_key: EventKey | None) -> str:
    lede = " ".join(unit["text"].split())[:700]
    key = event_key.key_string() if event_key is not None else "(no event key)"
    return f"TITLE: {unit['title']}\nLEDE: {lede}\nEVENT KEY: {key}"


def adjudication_messages(
    unit_a: dict, unit_b: dict, key_a: EventKey | None, key_b: EventKey | None
) -> list[dict]:
    return [
        {"role": "system", "content": ADJ_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"UNIT A ({unit_a['source_name']}, {unit_a['published_at'][:10]})\n{unit_prompt_block(unit_a, key_a)}\n\n"
            f"UNIT B ({unit_b['source_name']}, {unit_b['published_at'][:10]})\n{unit_prompt_block(unit_b, key_b)}",
        },
    ]


def parse_adjudication(content: str) -> Adjudication:
    from .llm import parse_json_content

    payload = parse_json_content(content)
    return Adjudication.model_validate(payload)

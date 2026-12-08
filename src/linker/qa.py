"""Stage 9: cluster QA — one-line summary per cluster, medoid QA, cluster flags."""

from __future__ import annotations

from .config import Config
from .embed import Embedder
from .llm import ChatClient, parse_json_content
from .schemas import ClusterSummary, EventKey
from .store import Store

SUMMARY_SYSTEM_PROMPT = """\
You write the headline of a news event for a cluster of units that report the SAME event.
One line, max 25 words, no quotes, no trailing period, start with the actor
(e.g. "OpenAI releases GPT-5.1 with a 1M-token context window"). Mention the object of the event
and any distinguishing version/number. If the units disagree on a detail, keep the detail all
members support and say nothing about the disagreement.

Return ONLY a JSON object: {"summary": "one line, max 25 words, no trailing period"}"""


def summary_messages(units: list[dict], keys: list[EventKey | None]) -> list[dict]:
    parts = []
    for unit, key in zip(units, keys, strict=True):
        key_string = key.key_string() if key is not None else "(no key)"
        parts.append(f"- [{unit['source_name']}] {unit['title']}\n  EVENT: {key_string}")
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": "Cluster members:\n" + "\n".join(parts)},
    ]


def medoid_member(unit_ids: list[str], vectors) -> str:
    if len(unit_ids) == 1:
        return unit_ids[0]
    import numpy as np

    sims = vectors @ vectors.T
    return unit_ids[int(np.argmax(sims.sum(axis=1)))]


def run_qa(
    config: Config,
    store: Store,
    client: ChatClient,
    embedder: Embedder,
    clusters: list[dict],
) -> dict:
    """Attach ``summary``, ``qa_pass_rate`` and ``low_similarity`` to each cluster dict in place."""
    for cluster in clusters:
        units = cluster["units"]
        keys = [u.get("event_key") for u in units]
        if len(units) == 1 or all(k is None for k in keys):
            cluster["summary"] = units[0]["title"]
            cluster["summary_source"] = "single_member_title" if len(units) == 1 else "member_title"
            continue
        try:
            response = client.call_json(stage="summary", messages=summary_messages(units, keys))
            summary = ClusterSummary.model_validate(parse_json_content(response["content"])).summary
            cluster["summary_source"] = "llm"
        except Exception as exc:  # noqa: BLE001 - extractive fallback is by design
            store.log_skip(units[0]["source_name"], "summary_failed", str(exc)[:200])
            summary = ""
            cluster["summary_source"] = "extractive"
        cluster["summary"] = summary

    # Extractive fallback: the medoid member's event key.
    member_vectors = embedder.embed(
        "full", [u["_lane"]["full"] for c in clusters for u in c["units"]]
    )
    offset = 0
    for cluster in clusters:
        units = cluster["units"]
        n = len(units)
        vectors = member_vectors[offset : offset + n]
        offset += n
        cluster["_vectors"] = vectors
        if not cluster.get("summary"):
            medoid = medoid_member([u["unit_id"] for u in units], vectors)
            medoid_unit = next(u for u in units if u["unit_id"] == medoid)
            key = medoid_unit.get("event_key")
            cluster["summary"] = key.key_string() if key is not None else medoid_unit["title"]
            cluster["summary_source"] = "extractive_medoid"

    summaries_list = [s for s in cluster_summaries(clusters) if s]
    summary_vectors = embedder.embed("summary", summaries_list) if summaries_list else None
    by_row = 0
    for cluster in clusters:
        vectors = cluster.pop("_vectors")
        summary = cluster["summary"]
        if summary and summary_vectors is not None:
            summary_vector = summary_vectors[by_row]
            by_row += 1
            sims = vectors @ summary_vector
        else:
            sims = vectors @ vectors.mean(axis=0)
            sims = sims / (max(float((vectors.mean(axis=0) ** 2).sum() ** 0.5), 1e-9))
        threshold = config.thresholds.member_min
        if len(cluster["units"]) == 1:
            cluster["low_similarity"] = []
            cluster["qa_pass_rate"] = 1.0
            continue
        low = [
            u["unit_id"]
            for u, sim in zip(cluster["units"], sims, strict=True)
            if float(sim) < threshold
        ]
        cluster["low_similarity"] = low
        cluster["qa_pass_rate"] = 1.0 - len(low) / len(cluster["units"])
        cluster["member_sims"] = [round(float(s), 3) for s in sims]
    return {
        "clusters": len(clusters),
        "llm_summaries": sum(1 for c in clusters if c["summary_source"] == "llm"),
    }


def cluster_summaries(clusters: list[dict]) -> list[str]:
    return [c["summary"] for c in clusters]

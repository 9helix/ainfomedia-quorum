"""Orchestration: stage functions + ``run()``.

Stage functions take and return plain data. The SQLite store is the only shared state, so
``--only <stage>`` / ``--from <stage>`` can restart anywhere without reading artefacts another
stage wrote as a file.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from . import candidates as candidates_mod
from .cluster import Edge, cluster
from .config import Config
from .cost import resolve_pricing
from .costreport import summarize_cost, write_costs
from .embed import Embedder, lane_inputs
from .ingest import backfill_seg_text, ensure_fulltext, ensure_threads, forget_pages, run_ingest
from .keys import run_event_keys
from .llm import CallLog, ChatClient
from .qa import run_qa
from .report import finalise_clusters, write_articles, write_diagnostics, write_html
from .roundup import resolve_roundups
from .schemas import Adjudication, ClusterMember, EventKey, RunOutput
from .score import (
    PairInputs,
    adjudication_messages,
    apply_rules_and_score,
    band_pairs,
    build_features,
    parse_adjudication,
)
from .segment import run_segment
from .store import Store, utcnow
from .textutil import tokenize_words

STAGES = [
    "ingest",
    "segment",
    "key",
    "candidates",
    "features",
    "score",
    "adjudicate",
    "cluster",
    "qa",
    "report",
]


# ---------------------------------------------------------------------------------------------
# Data helpers


def load_units(
    config: Config, store: Store, since: str | None = None, limit: int | None = None
) -> list[dict]:
    units = [dict(r) for r in store.units()]
    if since:
        cutoff = datetime.fromisoformat(since).replace(tzinfo=UTC)
        units = [u for u in units if datetime.fromisoformat(u["published_at"]) >= cutoff]
    units = [u for u in units if not u["segmentation_failed"]]
    if limit:
        units = units[-limit:]
    return units


def load_event_keys(config: Config, store: Store) -> dict[str, EventKey]:
    rows = store.all_event_keys()
    return {
        uid: EventKey.model_validate(json.loads(r["payload"]))
        for uid, r in rows.items()
        if r["status"] == "ok"
    }


def outbound_links(unit: dict) -> set[str]:
    return set(json.loads(unit["outbound_links"] or "[]"))


def times_of(units: list[dict]) -> list[float]:
    return [datetime.fromisoformat(u["published_at"]).timestamp() for u in units]


def bm25_corpus(units: list[dict], keys: dict[str, EventKey]) -> list[str]:
    corpus = []
    for u in units:
        key = keys.get(u["unit_id"])
        corpus.append(f"{u['title']} {key.key_string() if key is not None else ''}")
    return corpus


def bm25_tokenized(units: list[dict], keys: dict[str, EventKey]) -> list[list[str]]:
    return [tokenize_words(t) or ["∅"] for t in bm25_corpus(units, keys)]


# ---------------------------------------------------------------------------------------------
# Stage functions


def apply_stored_skips(config: Config, store: Store) -> dict:
    """Apply current ``skip_title_regex`` / ``link_filter_regex`` to already-stored articles.

    Marks rows ``provisional`` without deleting them: a title rule flipped later can be undone
    on the next run instead of requiring a re-ingest of the whole feed window.
    """
    feeds = {f.name: f for f in config.feeds}
    stats = {"provisional": 0, "restored": 0}
    rules = {
        name: (
            re.compile(f.skip_title_regex) if f.skip_title_regex else None,
            re.compile(f.link_filter_regex, re.IGNORECASE) if f.link_filter_regex else None,
        )
        for name, f in feeds.items()
    }
    for row in store.provisional_articles(True) + store.provisional_articles(False):
        # A row can flip either way, so its units are dropped on skip and the article is
        # segmented again on restore below.
        feed = feeds.get(row["source_name"])
        if feed is None:
            continue
        skip_re, link_re = rules[feed.name]
        matches = bool(skip_re and skip_re.search(row["title"])) or bool(
            link_re and not link_re.search(row["url_raw"])
        )
        if matches and not row["provisional"]:
            store.set_provisional(row["article_id"], True)
            title_hit = bool(skip_re and skip_re.search(row["title"]))
            store.log_skip(
                feed.name,
                "skip_title_regex" if title_hit else "skip_link_filter",
                row["title"][:80],
            )
            stats["provisional"] += 1
        elif not matches and row["provisional"]:
            store.set_provisional(row["article_id"], False)
            stats["restored"] += 1
    return stats


def stage_candidates(
    config: Config, units: list[dict], keys: dict[str, EventKey], embedder: Embedder
):
    lanes = [lane_inputs(u, keys.get(u["unit_id"])) for u in units]
    units = [u | {"_lane": lane} for u, lane in zip(units, lanes, strict=True)]
    emb_full = embedder.embed("full", [lane["full"] for lane in lanes])
    emb_key = embedder.embed("key", [lane["key"] for lane in lanes])
    cs = candidates_mod.run_candidates(
        config,
        unit_ids=[u["unit_id"] for u in units],
        times=times_of(units),
        vectors_full=emb_full,
        vectors_key=emb_key,
        bm25_corpus=bm25_corpus(units, keys),
        outbound=[outbound_links(u) for u in units],
    )
    return cs, emb_full, lanes


def stage_features(
    config: Config,
    units: list[dict],
    keys: dict[str, EventKey],
    embedder: Embedder,
    cs,
    emb_full: np.ndarray,
    lanes: list[dict],
) -> pd.DataFrame:
    emb_title = embedder.embed("title", [lane["title"] for lane in lanes], units=len(units))
    emb_key = embedder.embed("key", [lane["key"] for lane in lanes], units=len(units))
    tokenized = bm25_tokenized(units, keys)
    bm25 = BM25Okapi(tokenized)
    bm25_scores = {(i, j): float(bm25.get_batch_scores(tokenized[i], [j])[0]) for i, j in cs.pairs}
    data = PairInputs(
        unit_ids=cs.unit_ids,
        sources=[u["source_name"] for u in units],
        times=times_of(units),
        event_keys={u["unit_id"]: keys[u["unit_id"]] for u in units if u["unit_id"] in keys},
        emb_full=emb_full,
        emb_title=emb_title,
        emb_key=emb_key,
        outbound=[outbound_links(u) for u in units],
    )
    df = build_features(config, data, cs.pairs, bm25_scores, cs.shared_outbound)
    df["candidate_via"] = ["+".join(sorted(cs.sources[u])) for u in df["unit_id_i"]]
    df["run_config_hash"] = config.config_hash()
    df["embed_model"] = config.run.embed_model
    return df, emb_full


def stage_adjudicate(
    config: Config, df: pd.DataFrame, unit_map: dict[str, dict], client: ChatClient
) -> pd.DataFrame:
    df["adj_label"] = None
    df["adj_confidence"] = np.nan
    df["adj_reason"] = None
    todo = band_pairs(df, config.thresholds)

    def work(index: Any) -> tuple[Any, Adjudication | None, str | None]:
        row = df.loc[index]
        a, b = unit_map[row["unit_id_i"]], unit_map[row["unit_id_j"]]
        messages = adjudication_messages(a, b, a.get("event_key"), b.get("event_key"))
        error = "unknown"
        for attempt in range(2):
            try:
                response = client.call_json(
                    stage="adjudicate" if attempt == 0 else "adjudicate_retry", messages=messages
                )
                return index, parse_adjudication(response["content"]), None
            except Exception as exc:  # noqa: BLE001 - logged below, pair kept as failed
                error = str(exc)[:300]
        return index, None, error

    if not todo.empty:
        with ThreadPoolExecutor(max_workers=config.run.llm.max_concurrency) as pool:
            results = list(pool.map(work, list(todo.index)))
        for index, adjudication, error in results:
            if adjudication is None:
                df.at[index, "adj_label"] = "failed"
                df.at[index, "adj_reason"] = error
            else:
                df.at[index, "adj_label"] = adjudication.label
                df.at[index, "adj_confidence"] = adjudication.confidence
                df.at[index, "adj_reason"] = adjudication.reason
    return df


def build_edges(
    config: Config, df: pd.DataFrame
) -> tuple[list[Edge], set[tuple[str, str]], list[Edge]]:
    th = config.thresholds
    must_links: list[Edge] = []
    cannot: set[tuple[str, str]] = set()
    matched = set()
    for row in df.itertuples():
        pair = (min(row.unit_id_i, row.unit_id_j), max(row.unit_id_i, row.unit_id_j))
        if row.rule in ("shared_outbound_url", "rare_entity"):
            must_links.append(Edge(pair[0], pair[1], float(row.s), f"hard_rule:{row.rule}"))
            matched.update(pair)
        elif row.adj_label == "same_event" and (row.adj_confidence or 0) >= th.must_link_min:
            # Above band_hi a pair is linked only after the model agrees: high similarity alone
            # links different stories on one topic (same body vocabulary, different event).
            must_links.append(Edge(pair[0], pair[1], float(row.s), "adjudicated"))
            matched.update(pair)
        elif row.adj_label == "related_event" and (row.adj_confidence or 0) >= th.must_link_min:
            # "Same story, distinct event" (a hearing and a later filing): related, not one event,
            # so it must not chain two clusters into one.
            cannot.add(pair)
        if (
            row.adj_label == "same_topic_different_event"
            and (row.adj_confidence or 0) >= th.must_link_min
        ):
            cannot.add(pair)
    attach: list[Edge] = []
    if th.attach:
        all_units = {row.unit_id_i for row in df.itertuples()} | {
            row.unit_id_j for row in df.itertuples()
        }
        for row in df.itertuples():
            if float(row.s) >= th.attach_min and not ({row.unit_id_i, row.unit_id_j} & matched):
                attach.append(Edge(row.unit_id_i, row.unit_id_j, float(row.s), "attach"))
        _ = all_units
    return must_links, cannot, attach


def assemble_clusters(
    assignment: dict[str, str],
    unit_map: dict[str, dict],
    df: pd.DataFrame,
    lanes: dict[str, dict] | None = None,
) -> list[dict]:
    groups: dict[str, list[str]] = {}
    for unit_id, root in assignment.items():
        groups.setdefault(root, []).append(unit_id)

    # Keyed on the sorted pair: the frame keeps whichever order candidate search produced, so a
    # direct (i, j) key misses about half the pairs and their score silently becomes 0.
    def pair_key(i: str, j: str) -> tuple[str, str]:
        return (i, j) if i <= j else (j, i)

    scores = {pair_key(r.unit_id_i, r.unit_id_j): float(r.s) for r in df.itertuples()}
    adj = {
        pair_key(r.unit_id_i, r.unit_id_j): (r.adj_label, float(r.adj_confidence or 0.0))
        for r in df.itertuples()
        if isinstance(r.adj_label, str) and r.adj_label != "failed"
    }
    clusters = []
    for index, members in enumerate(
        sorted(groups.values(), key=lambda m: (-len(m), min(m))), start=1
    ):
        members = sorted(members, key=lambda uid: unit_map[uid]["published_at"])
        pair_scores = []
        adjudications = []
        adjudications_detail = []  # (other unit id, label, confidence) for cross-cluster links
        for a_pos, a in enumerate(members):
            for b in members[a_pos + 1 :]:
                pair = (min(a, b), max(a, b))
                if pair in scores:
                    pair_scores.append(scores[pair])
                if pair in adj:
                    adjudications.append(adj[pair])
                    adjudications_detail.append((b, *adj[pair]))
        clusters.append(
            {
                "cluster_id": f"c{index:04d}",
                "units": [
                    unit_map[uid] | ({"_lane": lanes[uid]} if lanes and uid in lanes else {})
                    for uid in members
                ],
                "pair_scores": pair_scores,
                "adjudications": adjudications,
                "adjudications_detail": adjudications_detail,
                "qa_pass_rate": 1.0,
                "low_similarity": [],
                "summary": "",
                "summary_source": "",
            }
        )
    return clusters


# ---------------------------------------------------------------------------------------------
# Orchestration


def run(
    config: Config,
    only: str | None = None,
    from_stage: str | None = None,
    limit: int | None = None,
    since: str | None = None,
    verbose: bool = False,
    refetch_pages: bool = False,
) -> dict:
    if only and from_stage:
        raise SystemExit("use either --only or --from, not both")
    for stage in (only, from_stage):
        if stage is not None and stage not in STAGES:
            raise SystemExit(f"unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    start = STAGES.index(only or from_stage) if (only or from_stage) else 0
    end = STAGES.index(only) if only else len(STAGES) - 1

    def active(stage: str) -> bool:
        return start <= STAGES.index(stage) <= end

    run_started = time.monotonic()
    store = Store(config.run.db_path)
    log = CallLog(store, config.run.cache_dir / "llm_calls.jsonl")
    client = ChatClient(config.run, store, log)
    embedder = Embedder(config.run, store)
    summary: dict[str, Any] = {"config_hash": config.config_hash(), "stages": []}

    def record(stage: str, t0: float, **extra: Any) -> None:
        row = {"stage": stage, "wall_s": round(time.monotonic() - t0, 2), **extra}
        summary["stages"].append(row)
        if verbose:
            print(f"[{stage}] " + " ".join(f"{k}={v}" for k, v in row.items() if k != "stage"))

    keys: dict[str, EventKey] = {}
    df: pd.DataFrame | None = None
    clusters: list[dict] = []
    excluded: list[dict] = []
    emb_full: np.ndarray | None = None
    cs = None
    lanes: list[dict] = []

    try:
        if active("ingest"):
            t0 = time.monotonic()
            for feed in config.feeds:
                if not feed.enabled:
                    store.log_skip(feed.name, "feed_url_missing", "no url configured; feed skipped")
            ingested = run_ingest(config, store)
            # Rules changed in feeds.yaml since the last ingest: entries stored earlier were
            # filtered with the old ones, so run the rule skips again over what is stored.
            reskipped = apply_stored_skips(config, store)
            record("ingest", t0, **ingested, **reskipped)
        if active("segment"):
            t0 = time.monotonic()
            backfilled = backfill_seg_text(config, store)
            if refetch_pages:
                summary["forget_pages"] = forget_pages(config, store, store.articles())
            # Must run before run_segment: it rewrites body_text, and units are cut from that.
            # Threads first: an item's page is its thread page, so there is no article to fetch.
            threads = ensure_threads(config, store, store.articles())
            fulltext = ensure_fulltext(config, store, store.articles())
            record(
                "segment",
                t0,
                **run_segment(config, store),
                threads=threads,
                fulltext=fulltext,
                **backfilled,
            )

        # --only ingest/segment stop here; every later stage needs keyed units.
        if only in ("ingest", "segment"):
            summary["llm"] = log.summary()
            summary["embedding_batches"] = embedder.remote_calls
            return summary
        units_all = load_units(config, store, since=since, limit=limit)
        if not units_all:
            raise RuntimeError(
                "no analysable units for the selected window; run ingest/segment first"
            )

        if active("key"):
            t0 = time.monotonic()
            keyed = run_event_keys(config, store, client, units_all)
            record(
                "key",
                t0,
                units=keyed["units"],
                cached=keyed["cached"],
                keyed=keyed["keyed"],
                quarantined=keyed["quarantined"],
                roundups=keyed["roundups"],
                llm_calls=log.calls,
            )
            t_roundup = time.monotonic()
            roundup_decisions = resolve_roundups(config, store)
            if roundup_decisions:
                rekeyed = [
                    dict(r)
                    for r in store.units()
                    if r["unit_id"] not in keys and not r["segmentation_failed"]
                ]
                if rekeyed:
                    again = run_event_keys(config, store, client, rekeyed)
                    keyed["keys"].update(again["keys"])
                    keyed["quarantined"] += again["quarantined"]
                summary["roundup_decisions"] = roundup_decisions
                record(
                    "roundups",
                    t_roundup,
                    candidates=len(roundup_decisions),
                    resplit=sum(1 for d in roundup_decisions if d["reason"] == "roundup_resplit"),
                    excluded=sum(1 for d in roundup_decisions if d["reason"] == "roundup_excluded"),
                    rekeyed=len(rekeyed),
                )
                keys = {
                    uid: EventKey.model_validate(p)
                    for uid, p in keyed["keys"].items()
                    if uid in {u["unit_id"] for u in store.units()}
                }
            else:
                keys = {uid: EventKey.model_validate(p) for uid, p in keyed["keys"].items()}
        else:
            keys = load_event_keys(config, store)

        all_units = [dict(r) for r in store.units()]
        skips = {
            r["detail"].split(":")[0] for r in store.skips() if r["reason"] == "roundup_excluded"
        }
        excluded += [
            {
                "unit_id": u["unit_id"],
                "article_id": u["article_id"],
                "source": u["source_name"],
                "reason": "roundup_excluded"
                if "roundup_excluded" in skips
                else "segmentation_failed",
            }
            for u in all_units
            if u["segmentation_failed"]
        ]
        unit_map = {
            u["unit_id"]: {**u, "event_key": keys.get(u["unit_id"])}
            for u in units_all
            if u["unit_id"] in keys
        }
        excluded += [
            {
                "unit_id": u["unit_id"],
                "article_id": u["article_id"],
                "source": u["source_name"],
                "reason": "event_key_quarantined",
            }
            for u in units_all
            if u["unit_id"] not in keys
        ]
        units = list(unit_map.values())
        if only == "key":
            summary["llm"] = log.summary()
            summary["embedding_batches"] = embedder.remote_calls
            summary["excluded"] = excluded
            return summary
        if not units:
            raise RuntimeError("no units with event keys; see excluded_units and the LLM call log")

        if active("candidates"):
            t0 = time.monotonic()
            cs, emb_full, lanes = stage_candidates(config, units, keys, embedder)
            via: dict[str, int] = {}
            for sources in cs.sources.values():
                for source in sources:
                    via[source] = via.get(source, 0) + 1
            record(
                "candidates",
                t0,
                units=len(cs.unit_ids),
                units_with_candidates=sum(1 for s in cs.sources.values() if s),
                pairs=len(cs.pairs),
                via=via,
                embedding_batches=embedder.remote_calls,
            )
        if (cs is None or emb_full is None or not lanes) and not active("candidates"):
            # Starting after 'candidates': rebuild the candidate set (no network, no LLM).
            cs, emb_full, lanes = stage_candidates(config, units, keys, embedder)

        # Downstream stages need features and a score even when starting later in the chain;
        # every call below is cache-backed, so recomputing costs no network or LLM work.
        if active("features") or df is None or cs is None or emb_full is None:
            t0 = time.monotonic()
            df, emb_full = stage_features(config, units, keys, embedder, cs, emb_full, lanes)
            if active("features"):
                record("features", t0, pairs=len(df), embedding_batches=embedder.remote_calls)

        if active("score") or df is None or "s" not in df.columns:
            t0 = time.monotonic()
            df = apply_rules_and_score(df, config)
            if not active("score"):
                t0 = time.monotonic()
            th = config.thresholds
            th = config.thresholds
            record(
                "score",
                t0,
                pairs=len(df),
                hard_rules=int(df["rule"].notna().sum()),
                # Counted for the histogram only: above band_hi is a call, not a link.
                above_band=int(((df["s"] > th.band_hi) & df["rule"].isna()).sum()),
                in_band=len(band_pairs(df, th)),
                below_band=int(((df["s"] < th.band_lo) & df["rule"].isna()).sum()),
            )

        if active("adjudicate"):
            t0 = time.monotonic()
            before = log.calls
            df = stage_adjudicate(config, df, unit_map, client)
            record(
                "adjudicate",
                t0,
                adjudicated=int(df["adj_label"].notna().sum()),
                http_calls=log.calls - before,
                labels={str(k): int(v) for k, v in df["adj_label"].dropna().value_counts().items()},
            )

        if not active("adjudicate"):
            # Clustering needs the labels: when adjudication ran in this pass they are in df,
            # otherwise a run started at a later stage has none to work from.
            df["adj_label"] = None
            df["adj_confidence"] = np.nan
            df["adj_reason"] = None

        if active("cluster"):
            t0 = time.monotonic()
            must_links, cannot, attach = build_edges(config, df)
            result = cluster([u["unit_id"] for u in units], must_links, cannot, attach)
            lane_of = {u["unit_id"]: lane for u, lane in zip(units, lanes, strict=True)}
            clusters = assemble_clusters(result.assignment, unit_map, df, lane_of)
            record(
                "cluster",
                t0,
                must_links=len(must_links),
                cannot_links=len(cannot),
                skipped=len(result.skipped),
                attached=len(result.attached),
                clusters=len(clusters),
                singletons=sum(1 for c in clusters if len(c["units"]) == 1),
            )
            summary["skipped"] = result.skipped
            summary["attached"] = result.attached
        elif start > STAGES.index("cluster"):
            raise RuntimeError(
                "--from/--only stages after 'cluster' need clusters; use --from cluster (cheap: caches are warm)"
            )

        if active("qa"):
            t0 = time.monotonic()
            record("qa", t0, **run_qa(config, store, client, embedder, clusters))

        if active("report"):
            t0 = time.monotonic()
            record("report", t0, **write_outputs(config, summary, df, clusters, excluded, store))
    finally:
        embedder.close()
        store.close()
    summary["llm"] = log.summary()
    summary["embedding_batches"] = embedder.remote_calls
    summary["excluded"] = excluded
    summary["wall_s"] = round(time.monotonic() - run_started, 2)
    if active("report"):
        # The cost report needs the final log, so it is written here rather than inside
        # write_outputs, which runs before the log is complete.
        pricing = resolve_pricing(config)
        cost = summarize_cost(summary["llm"], pricing)
        summary["cost"] = cost
        summary["_paths"] = summary.get("_paths", {}) | {
            "costs": str(write_costs(config, summary, pricing, summary["wall_s"]))
        }
        (config.run.data_dir / "run_summary.json").write_text(
            json.dumps(
                {k: v for k, v in summary.items() if not k.startswith("_")}, indent=2, default=str
            )
        )
    return summary


def write_outputs(
    config: Config,
    summary: dict,
    df: pd.DataFrame,
    clusters: list[dict],
    excluded: list[dict],
    store: Store,
) -> dict:
    finalise_clusters(config, clusters, df)
    data_dir, report_dir = config.run.data_dir, config.run.report_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{config.config_hash()[:8]}"

    defined = df.drop(columns=[c for c in df.columns if c.startswith("_")], errors="ignore")
    defined.to_parquet(data_dir / "features.parquet", index=False)
    defined.to_csv(data_dir / "pairs.csv", index=False)

    output = RunOutput(
        run_id=run_id,
        config_hash=config.config_hash(),
        embed_model=config.run.embed_model,
        llm_model=config.run.llm_model,
        created_at=utcnow(),
        clusters=[c["out"] for c in clusters],
        excluded_units=[_excluded(e) for e in excluded],
    )
    (data_dir / "clusters.json").write_text(output.model_dump_json(indent=2))
    summary["run_id"] = run_id
    (data_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    write_diagnostics(config, summary, defined, clusters)
    write_html(config, clusters, summary)
    articles_md, articles_csv = write_articles(config, store, excluded)
    summary["_paths"] = {
        "run_id": run_id,
        "features_parquet": str(data_dir / "features.parquet"),
        "clusters_json": str(data_dir / "clusters.json"),
        "diagnostics": str(report_dir / "diagnostics.md"),
        "clusters_html": str(report_dir / "clusters.html"),
        "articles_md": str(articles_md),
        "articles_csv": str(articles_csv),
    }
    return summary["_paths"]


def _excluded(entry: dict) -> dict:
    return {k: v for k, v in entry.items() if v is not None}


__all__ = ["STAGES", "ClusterMember", "load_event_keys", "load_units", "run"]

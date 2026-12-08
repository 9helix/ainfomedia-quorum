"""Stage 10 + diagnostics: ``report/diagnostics.md``, ``report/clusters.html``,
``report/articles.md`` and ``report/articles.csv``."""

from __future__ import annotations

import html as html_mod
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import Config
from .schemas import ClusterMember, ClusterOut, RelatedCluster


def load_event_keys(config: Config, store) -> dict:
    """Event keys stored for the run's prompt version and model."""
    from .pipeline import load_event_keys as _load  # deferred: pipeline imports this module

    return _load(config, store)


def link_related(df: pd.DataFrame, clusters: list[dict]) -> None:
    """Attach ``related`` to each cluster: other clusters joined by an adjudicated related pair.

    A ``related_event`` verdict is a cannot-link, so the units stay in separate clusters — but
    they describe the same story (a hearing, the later filing about it). The link keeps the
    strongest such pair so the HTML can show "related to c00XX" instead of two unrelated cards.
    """
    by_unit = {u["unit_id"]: c["cluster_id"] for c in clusters for u in c["units"]}
    best: dict[tuple[str, str], float] = {}
    for row in df.itertuples():
        if row.adj_label != "related_event":
            continue
        a, b = by_unit.get(row.unit_id_i), by_unit.get(row.unit_id_j)
        if a is None or b is None or a == b:
            continue
        key = tuple(sorted((a, b)))
        best[key] = max(best.get(key, 0.0), float(row.adj_confidence or 0.0))
    related: dict[str, list[dict]] = {c["cluster_id"]: [] for c in clusters}
    summaries = {c["cluster_id"]: c.get("summary") or c["units"][0]["title"] for c in clusters}
    for (a, b), conf in sorted(best.items()):
        related[a].append({"cluster_id": b, "confidence": round(conf, 2), "summary": summaries[b]})
        related[b].append({"cluster_id": a, "confidence": round(conf, 2), "summary": summaries[a]})
    for cluster in clusters:
        cluster["related"] = related[cluster["cluster_id"]]


def finalise_clusters(config: Config, clusters: list[dict], df: pd.DataFrame) -> None:
    """Compute confidence and flags, and the JSON-facing ``out`` model for each cluster."""
    link_related(df, clusters)
    for cluster in clusters:
        units = cluster["units"]
        sources = Counter(u["source_name"] for u in units)
        flags: list[str] = []
        for uid in cluster.get("low_similarity", []):
            flags.append(f"low_member_similarity:{uid}")
        if len(units) == 1:
            flags.append("single_source")
        if cluster.get("summary_source") in ("extractive", "extractive_medoid"):
            flags.append("summary_extractive")
        if cluster.get("summary_source") == "member_title":
            flags.append("summary_fallback_title")
        if len(units) > 1 and len(sources) == 1:
            flags.append("single_source")
        mean_score = float(np.mean(cluster["pair_scores"])) if cluster["pair_scores"] else 0.0
        adj = cluster.get("adjudications", [])
        qa = 1.0 if len(units) == 1 else float(cluster.get("qa_pass_rate", 1.0))
        if adj:
            adj_component = float(
                np.mean([c if label == "same_event" else 0.0 for label, c in adj])
            )
            confidence = 0.4 * mean_score + 0.35 * adj_component + 0.25 * qa
        elif len(units) == 1:
            confidence = 0.5 * qa
        else:
            confidence = 0.65 * mean_score + 0.35 * qa
        cluster["confidence"] = round(float(np.clip(confidence, 0.0, 1.0)), 3)
        cluster["mean_pair_score"] = round(mean_score, 3)
        cluster["out"] = ClusterOut(
            cluster_id=cluster["cluster_id"],
            summary=cluster["summary"],
            members=[
                ClusterMember(
                    unit_id=u["unit_id"],
                    article_id=u["article_id"],
                    source=u["source_name"],
                    url=u["url_raw"],
                    published_at=u["published_at"],
                    title=u["title"],
                )
                for u in units
            ],
            source_count=len(sources),
            source_counts=dict(sources),
            confidence=cluster["confidence"],
            flags=flags,
            related=[RelatedCluster(**r) for r in cluster.get("related", [])],
        )


# ---------------------------------------------------------------------------------------------
# Markdown diagnostics


def _histogram(
    values: np.ndarray, bins: int = 20, lo: float = 0.0, hi: float = 1.0
) -> list[tuple[float, float, int]]:
    if len(values) == 0:
        return []
    counts, edges = np.histogram(values, bins=bins, range=(lo, hi))
    return [(float(edges[i]), float(edges[i + 1]), int(counts[i])) for i in range(bins)]


def _bar(count: int, scale: float, width: int = 40) -> str:
    return "█" * max(0, min(width, round(count * scale)))


def _ascii_hist(
    values: np.ndarray, title: str, lo: float, hi: float, marks: dict[str, float] | None = None
) -> list[str]:
    rows = _histogram(values, bins=20, lo=lo, hi=hi)
    peak = max((c for _, _, c in rows), default=0) or 1
    lines = ["```", f"{title} (n={len(values)})"]
    for start, end, count in rows:
        mark = ""
        if marks:
            for name, value in marks.items():
                if start <= value < end:
                    mark += f"  <-- {name}={value:g}"
        lines.append(
            f"[{start:4.2f},{end:4.2f}) {_bar(count, 1 / peak)}{' ' * (40 - len(_bar(count, 1 / peak)))} {count:5d}{mark}"
        )
    lines.append("```")
    return lines


def _cluster_block(cluster: dict, full: bool = True) -> list[str]:
    out = cluster["out"]
    lines = [
        f"### {out.cluster_id} — {out.summary}",
        f"confidence {out.confidence} · members {len(out.members)} · sources {out.source_count} {out.source_counts}",
    ]
    if out.flags:
        lines.append(f"flags: `{'`, `'.join(out.flags)}`")
    for m in out.members:
        line = f"- [{m.source}] {m.published_at.date()} — {m.title} ({m.unit_id})"
        if full:
            line += f"\n  {m.url}"
        lines.append(line)
    if full and cluster.get("pair_scores"):
        lines.append(f"- intra-cluster scores: {[round(s, 2) for s in cluster['pair_scores']]}")
    return lines


def write_diagnostics(
    config: Config, summary: dict, df: pd.DataFrame, clusters: list[dict]
) -> Path:
    th = config.thresholds
    lines: list[str] = []
    add = lines.append
    add("# Diagnostics")
    add("")
    add(f"- run_id: `{summary.get('run_id', 'n/a')}`")
    add(f"- config_hash: `{summary.get('config_hash')}`")
    add(f"- embed_model: `{config.run.embed_model}` · llm_model: `{config.run.llm_model}`")
    add(
        f"- window_days: {config.run.window_days} · band: [{th.band_lo}, {th.band_hi}] (set by inspection, not validation)"
    )
    add("")
    add("## Stages")
    add("")
    add("| stage | wall_s | detail |")
    add("|---|---|---|")
    for row in summary.get("stages", []):
        detail = {k: v for k, v in row.items() if k not in ("stage", "wall_s")}
        add(f"| {row['stage']} | {row['wall_s']} | `{json.dumps(detail, default=str)[:400]}` |")
    llm = summary.get("llm", {})
    add("")
    add(
        f"LLM: {llm.get('http_calls', 0)} network calls, {llm.get('cached_calls', 0)} cache hits, "
        f"{llm.get('prompt_tokens', 0)} prompt + {llm.get('completion_tokens', 0)} completion tokens, "
        f"~{llm.get('latency_ms', 0) / 1000:.1f}s total latency. Embedding batches: {summary.get('embedding_batches', 0)}."
    )
    add("")

    sizes = np.array([len(c["units"]) for c in clusters]) if clusters else np.array([0])
    n_units = int(sizes.sum())
    add("## Clusters")
    add("")
    add(f"- clusters: {len(clusters)} over {n_units} units")
    add(f"- singletons: {int((sizes == 1).sum())} ({(sizes == 1).mean():.1%})")
    add(
        f"- largest cluster: {int(sizes.max())} units ({sizes.max() / max(1, n_units):.1%} of corpus)"
    )
    add(f"- size distribution: {dict(sorted(Counter(sizes.tolist()).items()))}")
    add("")

    if df is not None and len(df):
        add("## Pair candidates and score")
        add("")
        add(f"- candidate pairs: {len(df)}")
        labels = df["adj_label"].dropna() if "adj_label" in df else pd.Series(dtype=str)
        add(
            f"- adjudicated: {int(labels.ne('failed').sum())} · label distribution: {labels.value_counts().to_dict()}"
        )
        add(
            f"- candidate source: {dict(Counter(v for value in df['candidate_via'] for v in value.split('+')))}"
        )
        rule_counts = df["rule"].value_counts(dropna=False).to_dict()
        add(f"- hard rules: { {str(k): int(v) for k, v in rule_counts.items()} }")
        shared_same = int(((df["shared_outbound_url"] == 1) & (df["same_source"] == 1)).sum())
        add(
            f"- shared-outbound same-source pairs (hard rule 6a is applied to cross-source pairs "
            f"only, see README): {shared_same}"
        )
        add(
            "- hard rules also require content similarity >= "
            f"{th.min_cos_full:g} (`thresholds.min_cos_full`)"
        )
        add("- `None` in the hard-rule tally is the soft-score path (no hard rule fired)")
        add("")
        add("Score histogram over all candidate pairs (`s`), hard-rule pairs counted in place,")
        add("absence of marks means no pair falls in a bin:")
        add("")
        lines.extend(
            _ascii_hist(
                df["s"].to_numpy(),
                "s",
                0.0,
                max(1.0, float(df["s"].max())),
                marks={"band_lo": th.band_lo, "band_hi": th.band_hi},
            )
        )
        masked = df[df["rule"].isna()]["s"].to_numpy()
        lines.extend(
            _ascii_hist(
                masked,
                "s (non-hard-rule pairs only)",
                0.0,
                max(
                    1.0,
                    float(df["s"].max()),
                ),
            )
        )
        add(
            "Band. The plan sets the band edges by inspection of this histogram (the density "
            "valley between clearly-different and clearly-same pairs), not by validation. "
            f"This run used band_lo={th.band_lo:g}, band_hi={th.band_hi:g}."
        )
        add("")
        if masked.size:
            in_band = masked[(masked >= th.band_lo) & (masked <= th.band_hi)]
            add(
                f"- share of non-hard-rule candidate pairs in the band: {in_band.size} / "
                f"{masked.size} ({100.0 * in_band.size / masked.size:.1f}%) — each is one LLM call."
            )
            add(
                f"- above band_hi (linked without a call): {int((masked > th.band_hi).sum())}; "
                f"below band_lo (dropped): {int((masked < th.band_lo).sum())}"
            )
            if in_band.size:
                counts, edges = np.histogram(masked, bins=10, range=(th.band_lo, th.band_hi))
                densest = int(np.argmax(counts))
                add(
                    f"- densest bin inside the band: ({edges[densest]:.2f}, "
                    f"{edges[densest + 1]:.2f}] with {int(counts[densest])} pairs — moving the "
                    "nearer edge toward this bin cuts calls."
                )
        add("")
        add("## cos_key vs cos_key_cal")
        add("")
        add("| same_source | raw mean | calibrated mean | raw std | calibrated std |")
        add("|---|---|---|---|---|")
        for same in (0, 1):
            subset = df[df["same_source"] == same]
            if subset.empty:
                continue
            add(
                f"| {bool(same)} | {subset['cos_key'].mean():.3f} | {subset['cos_key_cal'].mean():.3f} | "
                f"{subset['cos_key'].std():.3f} | {subset['cos_key_cal'].std():.3f} |"
            )
        lines.extend(_ascii_hist(df["cos_key"].to_numpy(), "cos_key", -1.0, 1.0))
        lines.extend(_ascii_hist(df["cos_key_cal"].to_numpy(), "cos_key_cal", -1.0, 1.0))
        add("interpretation: raw cos_key is inflated by house style on same-source pairs; the")
        add("calibrated column subtracts the per-source-pair mean so cross-source same-event")
        add("pairs (the ones that matter) are not pushed below same-source noise.")
        add("")
        add("## Pair features")
        add("")
        add("| feature | mean | std | min | max |")
        add("|---|---|---|---|---|")
        stats = df.select_dtypes("number").describe().T
        for name, row in stats.iterrows():
            add(
                f"| {name} | {row['mean']:.3f} | {row['std']:.3f} | {row['min']:.3f} | {row['max']:.3f} |"
            )
        add("")
        if "adj_reason" in df and df["adj_label"].notna().any():
            add("### Sample adjudications")
            add("")
            for row in df[df["adj_label"].notna()].head(25).itertuples():
                add(f"- `{row.adj_label}` ({row.adj_confidence}) s={row.s:.3f} — {row.adj_reason}")
            add("")

    add("## Constrained clustering")
    add("")
    skipped = summary.get("skipped", [])
    add(f"- skipped must-links: {len(skipped)}")
    if skipped:
        by_pair = Counter()
        for s in skipped:
            by_pair[(s["unit_id_i"], s["unit_id_j"])] += 1
        add(f"- most skipped: {by_pair.most_common(10)}")
    add(f"- singleton attachments: {len(summary.get('attached', []))} (attach={th.attach})")
    add("")

    add("## Exclusions and skips")
    add("")
    excluded_counts = Counter(e["reason"] for e in summary.get("excluded", []) if e)
    add(f"- excluded units: {dict(excluded_counts)}")
    add(f"- roundup decisions: {summary.get('roundup_decisions', [])}")
    add("")

    add("## Per-source contribution")
    add("")
    add("| source | units | clusters as sole source | clusters as confirmation |")
    add("|---|---|---|---|")
    total_by_source: Counter = Counter()
    sole_by_source: Counter = Counter()
    conf_by_source: Counter = Counter()
    for c in clusters:
        for source in c["out"].source_counts:
            total_by_source[source] += c["out"].source_counts[source]
            if c["out"].source_count == 1:
                sole_by_source[source] += 1
            else:
                conf_by_source[source] += 1
    for source in sorted(total_by_source):
        add(
            f"| {source} | {total_by_source[source]} | {sole_by_source[source]} | {conf_by_source[source]} |"
        )
    add("")

    add("## Sample clusters")
    add("")
    multi = [c for c in clusters if len(c["units"]) > 1]
    add(f"Multi-unit clusters: {len(multi)}.")
    add("")
    for cluster in multi[:10]:
        lines.extend(_cluster_block(cluster))
        add("")
    add("## 10 lowest-confidence clusters")
    add("")
    for cluster in sorted(clusters, key=lambda c: c["confidence"])[:10]:
        lines.extend(_cluster_block(cluster, full=False))
        add("")

    report_dir = config.run.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / "diagnostics.md"
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------------------------------
# HTML


CSS = """
body{font:15px/1.45 system-ui,sans-serif;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#111}
h1{font-size:1.5rem}h2{margin-top:2.5rem;border-bottom:2px solid #ddd;padding-bottom:.2rem}
.cluster{border:1px solid #d0d0d0;border-radius:6px;padding:.6rem .9rem;margin:1rem 0;background:#fafafa}
.cluster.multi{border-left:5px solid #2a6fdb}.cluster.single{border-left:5px solid #bbb}
.cluster.related{border-left:5px solid #d08b00;background:#fffaf0}
.related-line{margin:.1rem 0 .35rem;font-size:.85rem}
a.rel{color:#a56600;font-weight:600;text-decoration:none}
a.rel:hover{text-decoration:underline}
.legend{font-size:.85rem;color:#555;margin:.2rem 0 1rem}
.legend span{display:inline-block;margin-right:1rem}
.legend b{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:4px;vertical-align:middle}
.cluster:target{outline:2px dashed #2a6fdb;outline-offset:2px}
.summary{font-weight:600;font-size:1.05rem}
.meta{color:#555;font-size:.85rem;margin:.2rem 0 .5rem}
.flag{display:inline-block;background:#fff2cc;border-radius:4px;padding:0 5px;margin-right:4px;font-size:.75rem;font-family:monospace}
table{border-collapse:collapse;width:100%;font-size:.9rem}
td,th{border-bottom:1px solid #eee;padding:3px 6px;text-align:left;vertical-align:top}
.src{white-space:nowrap;color:#2a6fdb;font-weight:600}
input{padding:4px 8px;width:60%}
"""

SEARCH_JS = """
document.getElementById('q').addEventListener('input',function(e){
  var q=e.target.value.toLowerCase();
  document.querySelectorAll('.cluster').forEach(function(el){
    el.style.display = el.dataset.text.includes(q) ? '' : 'none';
  });
});
document.getElementById('onlymulti').addEventListener('change',function(e){
  // A related cluster is a single story too, but it is an interesting one: keep it visible.
  document.querySelectorAll('.cluster.single').forEach(function(el){
    el.style.display = e.target.checked ? 'none' : '';
  });
});
"""


def _unit_line(unit: dict, excluded: dict[str, str]) -> str:
    """One article/unit line: date, linked title, body source, event key, exclusion reason."""
    key = unit.get("event_key")
    bits = [f"{unit['published_at'][:16].replace('T', ' ')}"]
    url = unit.get("url_raw")
    bits.append(f"[{unit['title']}]({url})" if url else unit["title"])
    if unit.get("block_index"):
        bits.append(f"(block {unit['block_index']})")
    bits.append(f"`{unit.get('text_source', 'feed')}`")
    if key is not None:
        bits.append(f"key: {key.key_string()}")
    reason = excluded.get(unit["unit_id"])
    if reason:
        bits.append(f"**{reason}**")
    return "- " + " · ".join(bits)


def write_articles(config: Config, store, excluded: list[dict]) -> tuple[Path, Path]:
    """``report/articles.md`` / ``.csv``: every unit with title, URL, date and event key.

    ``excluded`` are the units dropped before scoring, so an article missing from every cluster
    is still listed with the reason it was dropped.
    """
    report_dir = config.run.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    reasons = {e["unit_id"]: e["reason"] for e in excluded}
    keys = load_event_keys(config, store)
    units = [{**dict(r), "event_key": keys.get(r["unit_id"])} for r in store.units()]
    rows = sorted(
        (u for u in units if u["unit_id"] not in reasons),
        key=lambda u: (u["source_name"], u["published_at"]),
    )
    excluded_rows = sorted(
        (u for u in units if u["unit_id"] in reasons), key=lambda u: u["source_name"]
    )

    lines = [
        "# Articles in this run",
        "",
        (
            f"{len(rows)} analysed unit(s) from {len({u['source_name'] for u in rows})} source(s); "
            f"{len(excluded_rows)} excluded before scoring."
        ),
        "",
        (
            "Each line is one analysed unit: publish time · title · (block) · body source · event"
            " key. `feed` is the RSS body, `page` is the article page. Compare titles within a"
            " source to see what the separator produced, and across sources to judge whether a"
            " same-event pair the pipeline reported as `different` really is unrelated."
        ),
        "",
    ]
    by_source: dict[str, list[dict]] = {}
    for unit in rows:
        by_source.setdefault(unit["source_name"], []).append(unit)
    for source, items in by_source.items():
        lines.append(f"## {source} ({len(items)})")
        lines.append("")
        lines.extend(_unit_line(u, reasons) for u in items)
        lines.append("")

    if excluded_rows:
        lines.append(f"## Excluded before scoring ({len(excluded_rows)})")
        lines.append("")
        lines.extend(_unit_line(u, reasons) for u in excluded_rows)
        lines.append("")

    md_path = report_dir / "articles.md"
    md_path.write_text("\n".join(lines))

    csv_path = report_dir / "articles.csv"
    pd.DataFrame(
        [
            {
                "source": u["source_name"],
                "published_at": u["published_at"],
                "title": u["title"],
                "block_index": u["block_index"],
                "url": u.get("url_raw", ""),
                "text_source": u.get("text_source", "feed"),
                "event_key": u["event_key"].key_string() if u.get("event_key") else "",
                "excluded": reasons.get(u["unit_id"], ""),
            }
            for u in excluded_rows + rows
        ]
    ).to_csv(csv_path, index=False)
    return md_path, csv_path


def write_html(config: Config, clusters: list[dict], summary: dict) -> Path:
    n_single = sum(1 for c in clusters if len(c["units"]) == 1)
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'><title>Clusters</title>",
        f"<style>{CSS}</style></head><body>",
        "<h1>Event clusters</h1>",
        (
            f"<p class='meta'>run <code>{summary.get('run_id')}</code> · config <code>{summary.get('config_hash')}</code> · "
            f"embed <code>{config.run.embed_model}</code> · llm <code>{config.run.llm_model}</code> · "
            f"{len(clusters)} clusters ({n_single} singletons)</p>"
        ),
        (
            "<p class='legend'><span><b style='background:#2a6fdb'></b>one event, several stories"
            "</span><span><b style='background:#d08b00'></b>related event (separate cluster)"
            "</span><span><b style='background:#bbb'></b>singleton</span></p>"
        ),
        (
            "<p><input id='q' placeholder='filter by source, title, summary…'> "
            "<label><input type='checkbox' id='onlymulti'> hide singletons</label></p>"
        ),
    ]
    for cluster in clusters:
        out = cluster["out"]
        members = sorted(out.members, key=lambda m: m.published_at)
        search_text = " ".join([out.summary, *[f"{m.source} {m.title}" for m in members]]).lower()
        rows = "".join(
            f"<tr><td class='src'>{html_mod.escape(m.source)}</td><td>{m.published_at:%Y-%m-%d %H:%M}</td>"
            f"<td><a href='{html_mod.escape(m.url, quote=True)}'>{html_mod.escape(m.title)}</a>"
            f"<div class='meta'>{m.unit_id}</div></td></tr>"
            for m in members
        )
        flags = "".join(f"<span class='flag'>{html_mod.escape(f)}</span>" for f in out.flags)
        count_badge = " ".join(f"{k}×{v}" for k, v in out.source_counts.items())
        related = cluster.get("related") or []
        if len(members) > 1:
            css = "multi"
        elif related:
            css = "related"
        else:
            css = "single"
        related_html = ""
        if related:
            links = " · ".join(
                f"<a class='rel' href='#{html_mod.escape(r['cluster_id'], quote=True)}' "
                f"title='{html_mod.escape(r['summary'], quote=True)}'>"
                f"related to {html_mod.escape(r['cluster_id'])}"
                f" ({r['confidence']:.2f})</a>"
                for r in related
            )
            related_html = f"<div class='related-line'>{links}</div>"
        parts.append(
            f"<div class='cluster {css}' id='{out.cluster_id}' data-text={json.dumps(search_text)}>"
            f"<div class='summary'>{html_mod.escape(out.summary)}</div>"
            f"<div class='meta'>{out.cluster_id} · confidence {out.confidence} · "
            f"{out.source_count} source(s) [{html_mod.escape(count_badge)}] · {flags}</div>"
            f"{related_html}<table>{rows}</table></div>"
        )
    parts.append(f"<script>{SEARCH_JS}</script></body></html>")
    path = config.run.report_dir / "clusters.html"
    path.write_text("\n".join(parts))
    return path


def load_clusters(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())

"""``link`` CLI: ``run`` and ``inspect`` only."""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from .config import load_config
from .pipeline import STAGES, run

app = typer.Typer(add_completion=False, help="Event-level linking of RSS news articles.")
console = Console()


@app.command(name="run")
def run_pipeline(
    config: Path = typer.Option(
        Path("feeds.yaml"), "--config", "-c", help="YAML config with run thresholds and feeds"
    ),
    only: str | None = typer.Option(
        None, "--only", help=f"run only this stage ({', '.join(STAGES)})"
    ),
    from_stage: str | None = typer.Option(
        None, "--from", help="start at this stage and run to the end"
    ),
    limit: int | None = typer.Option(
        None, "--limit", min=1, help="analyse only the N most recent units"
    ),
    since: str | None = typer.Option(
        None, "--since", help="analyse units published on/after YYYY-MM-DD"
    ),
    out: Path | None = typer.Option(None, "--out", help="override data dir"),
    report_dir: Path | None = typer.Option(None, "--report", help="override report dir"),
    quiet: bool = typer.Option(False, "--quiet", help="only print the summary table"),
    refetch_pages: bool = typer.Option(
        False,
        "--refetch-pages",
        help="drop cached full-text pages so the segment stage downloads them again",
    ),
) -> None:
    """Ingest, key, link and report. Safe to re-run: only new data costs anything."""
    if only and from_stage:
        raise typer.BadParameter("use either --only or --from")
    for stage in (only, from_stage):
        if stage is not None and stage not in STAGES:
            raise typer.BadParameter(f"unknown stage {stage!r}; choose from {', '.join(STAGES)}")
    cfg = load_config(config)
    if out is not None:
        cfg.run.data_dir = out.resolve()
        cfg.run.db_path = cfg.run.data_dir / "linker.sqlite3"
    if report_dir is not None:
        cfg.run.report_dir = report_dir.resolve()
    try:
        summary = run(
            cfg,
            only=only,
            from_stage=from_stage,
            limit=limit,
            since=since,
            verbose=not quiet,
            refetch_pages=refetch_pages,
        )
    except RuntimeError as exc:
        console.print(f"[bold red]failed:[/] {exc}")
        raise typer.Exit(1) from exc

    table = Table(
        title=f"run {summary.get('run_id', '(partial)')} · config {summary.get('config_hash')}"
    )
    table.add_column("stage")
    table.add_column("wall s", justify="right")
    table.add_column("detail")
    for row in summary["stages"]:
        detail = {k: v for k, v in row.items() if k not in ("stage", "wall_s")}
        table.add_row(row["stage"], f"{row['wall_s']:.1f}", json.dumps(detail, default=str)[:160])
    console.print(table)
    llm = summary.get("llm", {})
    cost = summary.get("cost") or {}
    spend = (
        f", ${cost['usd']:.4f} ({cost['per_call_usd']:.5f}/call)"
        if cost.get("usd") is not None
        else ", cost unknown"
    )
    console.print(
        f"LLM: {llm.get('http_calls', 0)} network calls, {llm.get('cached_calls', 0)} cached, "
        f"{llm.get('prompt_tokens', 0)}+{llm.get('completion_tokens', 0)} tokens{spend}, "
        f"embedding batches: {summary.get('embedding_batches', 0)}"
    )
    if summary.get("wall_s") is not None:
        console.print(f"wall time: {summary['wall_s']:.1f} s")
    paths = summary.get("_paths") or (summary["stages"][-1] if summary["stages"] else {})
    for key in (
        "clusters_json",
        "features_parquet",
        "diagnostics",
        "clusters_html",
        "articles_md",
        "articles_csv",
        "costs",
    ):
        if key in paths:
            console.print(f"  {key}: {paths[key]}")


@app.command()
def inspect(
    clusters: Path = typer.Option(
        Path("data/clusters.json"), "--clusters", help="clusters.json from a run"
    ),
    cluster: str | None = typer.Option(None, "--cluster", help="only print this cluster id"),
    open_browser: bool = typer.Option(False, "--open", help="open report/clusters.html"),
) -> None:
    """List clusters from a run, or print one in full."""
    data = json.loads(clusters.read_text())
    console.print(
        f"run {data['run_id']} · config {data['config_hash']} · {len(data['clusters'])} clusters · "
        f"{len(data['excluded_units'])} excluded units"
    )
    if cluster is not None:
        match = next((c for c in data["clusters"] if c["cluster_id"] == cluster), None)
        if match is None:
            console.print(f"[red]no cluster {cluster}[/]")
            raise typer.Exit(1)
        console.print(f"\n[bold]{match['cluster_id']}[/]: {match['summary']}")
        console.print(
            f"confidence {match['confidence']} · {match['source_count']} sources · flags: {', '.join(match['flags']) or '-'}"
        )
        for member in match["members"]:
            console.print(
                f"  [{member['source']}] {member['published_at'][:10]} {member['title']}\n    {member['url']}"
            )
    else:
        table = Table()
        table.add_column("id")
        table.add_column("n", justify="right")
        table.add_column("sources", justify="right")
        table.add_column("conf", justify="right")
        table.add_column("summary")
        for c in sorted(
            data["clusters"], key=lambda c: (len(c["members"]) == 1, -len(c["members"]))
        ):
            table.add_row(
                c["cluster_id"],
                str(len(c["members"])),
                str(c["source_count"]),
                f"{c['confidence']:.2f}",
                c["summary"][:90],
            )
        console.print(table)
        excluded = data["excluded_units"]
        if excluded:
            reasons: dict[str, int] = {}
            for e in excluded:
                reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
            console.print(f"excluded: {reasons}")
    if open_browser:
        html_path = clusters.parent.parent / "report" / "clusters.html"
        if not html_path.exists():
            html_path = Path("report/clusters.html")
        webbrowser.open(html_path.resolve().as_uri())
        console.print(f"opened {html_path}")


if __name__ == "__main__":
    app()

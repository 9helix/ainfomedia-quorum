"""``report/costs.md``: tokens, USD per token, total and average cost, and wall time."""

from __future__ import annotations

from pathlib import Path

from .config import Config
from .cost import cost_usd


def _money(value: float) -> str:
    if value == 0:
        return "$0"
    if value < 0.01:
        return f"${value:.5f}"
    return f"${value:.4f}"


def summarize_cost(llm: dict, pricing: dict | None) -> dict:
    """The run summary's ``cost`` block: totals plus the per-stage split (USD or None)."""
    prompt = llm.get("prompt_tokens", 0)
    completion = llm.get("completion_tokens", 0)
    calls = llm.get("http_calls", 0)
    if pricing is None:
        return {
            "usd": None,
            "per_call_usd": None,
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "calls": calls,
        }
    total = cost_usd(prompt, completion, pricing)
    return {
        "usd": round(total, 6),
        "per_call_usd": round(total / calls, 6) if calls else 0.0,
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "calls": calls,
        "price_per_million": {
            "input": pricing["input"],
            "output": pricing["output"],
            "discount": pricing.get("discount", 0.0),
        },
    }


def write_costs(config: Config, summary: dict, pricing: dict | None, wall_s: float) -> Path:
    llm = summary.get("llm") or {}
    stages = summary.get("stages") or []
    per_stage = llm.get("per_stage") or {}
    prompt = llm.get("prompt_tokens", 0)
    completion = llm.get("completion_tokens", 0)
    calls = llm.get("http_calls", 0)

    lines = ["# Run cost and time", "", f"- run: `{summary.get('run_id', 'n/a')}`", ""]
    lines += [
        "| | |",
        "|---|---|",
        f"| wall time (all stages) | {wall_s:.1f} s |",
        f"| LLM network calls | {calls} |",
        f"| LLM cached calls (no network, no cost) | {llm.get('cached_calls', 0)} |",
        f"| LLM failed calls | {llm.get('failed_calls', 0)} |",
        f"| prompt tokens | {prompt:,} |",
        f"| completion tokens | {completion:,} |",
    ]
    if pricing is None:
        lines.append("| cost | unknown: no published price for this model was found |")
    else:
        total = (prompt * pricing["input"] + completion * pricing["output"]) / 1_000_000
        total *= 1.0 - pricing.get("discount", 0.0)
        avg = total / calls if calls else 0.0
        lines += [
            f"| price | ${pricing['input']:.2f}/1M in, ${pricing['output']:.2f}/1M out"
            + (f" ({pricing['discount'] * 100:.0f}% off list)" if pricing.get("discount") else "")
            + f" — source: {pricing.get('source', 'unknown')} |",
            f"| **total cost** | **{_money(total)}** |",
            f"| average per call | {_money(avg)} |",
        ]
    lines += ["", "## Wall time per stage", "", "| stage | seconds | share |", "|---|---|---|"]
    for row in stages:
        share = 100 * row["wall_s"] / wall_s if wall_s else 0
        lines.append(f"| {row['stage']} | {row['wall_s']:.2f} | {share:.0f}% |")
    if per_stage:
        lines += [
            "",
            "## LLM calls and cost per stage",
            "",
            "| stage | calls | prompt tokens | completion tokens | cost |",
            "|---|---|---|---|---|",
        ]
        for stage, row in sorted(per_stage.items()):
            if pricing is None:
                cost = "—"
            else:
                value = (
                    row["prompt_tokens"] * pricing["input"]
                    + row["completion_tokens"] * pricing["output"]
                ) / 1_000_000
                cost = _money(value * (1.0 - pricing.get("discount", 0.0)))
            lines.append(
                f"| {stage} | {row['calls']} | {row['prompt_tokens']:,} | "
                f"{row['completion_tokens']:,} | {cost} |"
            )
    lines += [
        "",
        "Cached calls replay a stored response from the run cache: they cost nothing and do not",
        "reach the provider, so a second run over the same data costs little or nothing.",
    ]
    path = config.run.report_dir / "costs.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path

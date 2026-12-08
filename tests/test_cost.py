from __future__ import annotations

import pytest

from linker.config import Config
from linker.cost import cost_usd
from linker.costreport import summarize_cost, write_costs

PRICE = {"input": 0.2, "output": 0.6, "cache_read": 0.006, "discount": 0.51, "source": "test"}


def _config(tmp_path) -> Config:
    config = Config.model_validate(
        {
            "run": {"llm_model": "m", "report_dir": str(tmp_path / "report")},
            "feeds": [{"name": "F", "url": "https://f.test/rss"}],
        }
    )
    return config


def test_cost_applies_the_discount_to_list_price():
    # 1M in + 1M out at list = 0.2 + 0.6 = 0.8; 51% off -> 0.392
    assert cost_usd(1_000_000, 1_000_000, PRICE) == pytest.approx(0.392)


def test_cost_of_a_small_run():
    # 80,000 in + 9,000 out: (80_000*0.2 + 9_000*0.6)/1e6 = 0.0214, less 51% -> 0.010486
    assert cost_usd(80_000, 9_000, PRICE) == pytest.approx(0.010486)


def test_cost_unknown_without_a_price():
    summary = summarize_cost({"http_calls": 3, "prompt_tokens": 10}, None)
    assert summary["usd"] is None and summary["calls"] == 3


def test_report_states_total_and_average(tmp_path):
    config = _config(tmp_path)
    llm = {
        "http_calls": 2,
        "cached_calls": 5,
        "failed_calls": 0,
        "prompt_tokens": 1_000_000,
        "completion_tokens": 0,
        "per_stage": {
            "event_key": {"calls": 2, "prompt_tokens": 1_000_000, "completion_tokens": 0}
        },
    }
    summary = {"run_id": "r1", "llm": llm, "stages": [{"stage": "key", "wall_s": 4.0}]}
    path = write_costs(config, summary, PRICE, wall_s=4.0)
    text = path.read_text()
    assert "**total cost**" in text
    assert "$0.0980" in text  # 1M in at 0.2, 51% off
    assert "$0.0490" in text  # average of 2 calls
    assert "| 2 | 1,000,000 | 0 | $0.0980 |" in text
    assert "cached calls (no network, no cost) | 5" in text
    assert "4.0 s" in text


def test_report_without_price_shows_tokens_only(tmp_path):
    config = _config(tmp_path)
    summary = {"run_id": "r", "llm": {"http_calls": 1, "prompt_tokens": 5}, "stages": []}
    text = write_costs(config, summary, None, wall_s=1.0).read_text()
    assert "cost | unknown" in text
    assert "$" not in text.split("## Wall time")[0].replace("no network, no cost", "")

"""Pydantic models for ``feeds.yaml``."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class Weights(BaseModel):
    w_full: float = 0.5
    w_key: float = 1.0
    w_bm25: float = 0.8
    w_ent: float = 0.6


class Thresholds(BaseModel):
    rare_idf: float = 3.0
    hard_rule_max_days: int = 2
    band_lo: float = 0.35
    band_hi: float = 0.65
    must_link_min: float = 0.8
    member_min: float = 0.55
    attach: bool = False
    attach_min: float = 0.70
    # Shared-outbound and rare-entity hard rules also need this much body similarity. 0.65, not
    # 0.6: on a 7-day corpus two unrelated stories linked by a shared NSA press release sat at 0.62.
    min_cos_full: float = 0.65
    # Below this body similarity the event-key term cannot set a pair's score. Set from the
    # corpus: unrelated pairs peak near cos_full 0.31, while same-event pairs sit above 0.5.
    key_min_cos_full: float = 0.5
    weights: Weights = Field(default_factory=Weights)


class LLMSettings(BaseModel):
    """How to reach an OpenAI-compatible chat endpoint. API keys come only from the env."""

    base_url: str | None = None
    api_key_env: str = "LINKER_LLM_API_KEY"
    provider: str = "openai"
    max_concurrency: int = 4
    timeout_s: float = 120.0
    max_retries: int = 3
    local: bool = False  # use sentence-transformers instead of the HTTP endpoint
    # Cost reporting. Left unset, prices are read from the provider's model list; set any of
    # these to price a run at a fixed rate instead (USD per 1M tokens).
    price_input: float | None = None
    price_output: float | None = None
    price_cache_read: float | None = None


class EmbeddingSettings(BaseModel):
    batch_size: int = 32
    max_concurrency: int = 4
    timeout_s: float = 120.0
    dimension: int | None = Field(
        default=None,
        description="Truncate to this many dimensions (Qwen3-Embedding is Matryoshka). "
        "None requires an explicit matryoshka_dimension per model.",
    )


class RunSettings(BaseModel):
    window_days: int = Field(
        default=3,
        ge=1,
        description="Only units published within this many days of the newest unit are paired. "
        "It cannot exceed ingest.max_age_days, since older articles are never stored.",
    )
    embed_model: str = "Qwen/Qwen3-Embedding-0.6B"
    llm_model: str
    cache_dir: Path = Path("./cache")
    data_dir: Path = Path("./data")
    db_path: Path = Path("./data/linker.sqlite3")
    report_dir: Path = Path("./report")
    seed: int = 13
    max_unit_chars: int = 6000
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)


class IngestSettings(BaseModel):
    timeout_s: float = 30.0
    per_host_requests_per_second: float = 1.0
    user_agent: str = "Mozilla/5.0 (compatible; ainfomedia-linker/0.1; research pipeline; +mailto:admin@example.invalid)"
    robots_cache_s: int = 86400
    max_age_days: int = Field(
        default=3,
        ge=1,
        description="Ingest only entries published at most this many days ago. Older entries "
        "are counted as stale_older and never stored; 0 is not allowed because an undated feed "
        "would then capture nothing.",
    )
    # Failed article fetches (404, non-HTML) are retried after this long; a fetched page is
    # kept as long as it is in the store cache.
    page_cache_s: int = 7 * 86400
    min_article_words: int = Field(
        default=200,
        ge=0,
        description="An article whose final body has fewer words is dropped before keying "
        "(logged as too_short). Applies to the page extract when one was fetched, and to the "
        "feed body otherwise: too little text to judge which event it is about.",
    )
    feed_read_cache_s: int = 900


class FeedComments(BaseModel):
    """Where an item's discussion thread lives and which items are worth fetching it for."""

    include_title_regex: str = Field(
        description="Only items whose title matches this regex get their thread fetched. "
        "Hacker News: '^Ask HN:' — the thread is the substance of the item; for a linked "
        "article the comments are people reacting to a page we already have.",
    )
    item_id_regex: str = Field(
        pattern=r"^\S+$",
        description="Regex on the item URL with exactly one capture group holding the thread "
        "id, e.g. 'news\\.ycombinator\\.com/item\\?id=(\\d+)'.",
    )
    api_url: str = Field(
        description="Item API endpoint; {id} is replaced by the captured thread id.",
    )
    max_comments: int = Field(default=20, ge=1, le=500)
    max_depth: int = Field(default=4, ge=1, le=20)
    min_chars: int = Field(
        default=240,
        ge=0,
        description="Stop collecting once the collected comments reach this many characters.",
    )

    @field_validator("include_title_regex", "item_id_regex", "api_url")
    @classmethod
    def _valid_regex(cls, v: str) -> str:
        re.compile(v)
        return v


class Feed(BaseModel):
    name: str
    url: str | None = None
    max_entries: int | None = Field(
        default=None,
        ge=1,
        description="Keep only the newest N entries of the feed (None = every entry).",
    )
    fetch_fulltext: bool = True
    fetch_fulltext_max_words: int = Field(
        default=0,
        ge=0,
        description="Fetch the page whenever the feed body is shorter than this. 0 = use the "
        "default teaser threshold in ingest.TEASER_WORDS.",
    )
    min_article_words: int | None = Field(
        default=None,
        ge=0,
        description="Override ingest.min_article_words for this feed. Use for sources whose "
        "items are legitimately short (a breach notice), where the global floor would drop "
        "every article. None = the global value.",
    )
    newsletter: bool = Field(
        default=False,
        description="The feed publishes a whole email per entry (Kill the Newsletter). Each entry "
        "is split into one entry per story (email_split.split_newsletter) before ingest, so no "
        "separator regex is involved.",
    )
    skip_title_regex: str | None = None
    link_filter_regex: str | None = None
    separator_regex: str | None = None
    comments: FeedComments | None = Field(
        default=None,
        description="Fetch the item's discussion thread (Hacker News) for items whose title "
        "matches, and append the top comments to the body. None = the feed has no thread to "
        "fetch (an ordinary article feed).",
    )

    @field_validator("link_filter_regex")
    @classmethod
    def _valid_link_filter(cls, v: str | None) -> str | None:
        if v is not None:
            re.compile(v, re.IGNORECASE)
        return v

    @field_validator("separator_regex")
    @classmethod
    def _valid_separator(cls, v: str | None) -> str | None:
        if v is not None:
            re.compile(v.removeprefix("§"), re.MULTILINE)
        return v

    @field_validator("skip_title_regex")
    @classmethod
    def _valid_skip(cls, v: str | None) -> str | None:
        if v is not None:
            re.compile(v)
        return v

    @property
    def enabled(self) -> bool:
        """A feed without a URL stays in config (so its rules survive) but is skipped at ingest."""
        return bool(self.url)


class Config(BaseModel):
    run: RunSettings
    thresholds: Thresholds = Field(default_factory=Thresholds)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    feeds: list[Feed]

    @model_validator(mode="after")
    def _unique_names(self) -> Config:
        names = [f.name for f in self.feeds]
        if len(set(names)) != len(names):
            raise ValueError("feed names must be unique")
        if self.run.window_days > self.ingest.max_age_days:
            raise ValueError(
                f"run.window_days ({self.run.window_days}) cannot exceed ingest.max_age_days "
                f"({self.ingest.max_age_days}): older articles are not stored"
            )
        return self

    def config_hash(self) -> str:
        payload = self.model_dump(
            mode="json", exclude={"run": {"cache_dir", "data_dir", "db_path", "report_dir"}}
        )
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def load_dotenv(path: Path) -> None:
    """Export ``KEY=value`` lines from a ``.env`` file that are not already in the environment.

    A ``.env`` is a data file, not a shell script: ``. ./.env`` in bash does not export anything
    unless every line says ``export``, which is why a key in the file looked "not set". Values may
    be quoted; ``#`` comments and blank lines are ignored. The real environment always wins, so an
    exported key overrides the file.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(path: Path | str) -> Config:
    path = Path(path)
    # The .env next to feeds.yaml is where keys live, so a plain `uv run link run` works.
    load_dotenv(path.resolve().parent / ".env")
    raw = yaml.safe_load(path.read_text())
    config = Config.model_validate(raw)
    base = path.resolve().parent
    run = config.run
    for attr in ("cache_dir", "data_dir", "db_path", "report_dir"):
        p = getattr(run, attr)
        if not p.is_absolute():
            setattr(run, attr, (base / p).resolve())
    return config

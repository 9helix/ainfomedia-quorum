"""SQLite store: articles, units, LLM/embedding caches, call log.

The store is the only thing stages share. Stage functions take and return plain data; nothing
reads an artefact another stage wrote as a file.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    article_id TEXT PRIMARY KEY,
    source_name TEXT NOT NULL,
    guid TEXT NOT NULL,
    url_raw TEXT NOT NULL,
    url_canonical TEXT NOT NULL,
    title TEXT NOT NULL,
    published_at TEXT NOT NULL,
    body_html TEXT NOT NULL,
    body_text TEXT NOT NULL,
    seg_text TEXT NOT NULL DEFAULT '',
    outbound_links TEXT NOT NULL DEFAULT '[]',
    duplicate_of TEXT,
    provisional INTEGER NOT NULL DEFAULT 0,
    first_seen_at TEXT NOT NULL,
    text_source TEXT NOT NULL DEFAULT 'feed',
    thread_id TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS articles_guid ON articles(source_name, guid);
CREATE INDEX IF NOT EXISTS articles_canonical ON articles(url_canonical);

CREATE TABLE IF NOT EXISTS units (
    unit_id TEXT PRIMARY KEY,
    article_id TEXT NOT NULL REFERENCES articles(article_id),
    block_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    segmentation_failed INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS units_article ON units(article_id);

CREATE TABLE IF NOT EXISTS event_keys (
    unit_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    payload TEXT,
    error TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cache (
    key TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    value BLOB NOT NULL,
    meta TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    stage TEXT NOT NULL,
    model TEXT NOT NULL,
    cache_key TEXT NOT NULL,
    http_attempts INTEGER NOT NULL,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    latency_ms INTEGER
);

CREATE TABLE IF NOT EXISTS feed_state (
    source_name TEXT PRIMARY KEY,
    url TEXT,
    etag TEXT,
    last_modified TEXT,
    last_fetch_at TEXT,
    last_status TEXT
);

CREATE TABLE IF NOT EXISTS skips (
    source_name TEXT NOT NULL,
    reason TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    logged_at TEXT NOT NULL
);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: datetime) -> str:
    return dt.astimezone(UTC).isoformat()


class Store:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA busy_timeout=60000")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        columns = {r["name"] for r in self.conn.execute("PRAGMA table_info(articles)")}
        if "seg_text" not in columns:
            self.conn.execute("ALTER TABLE articles ADD COLUMN seg_text TEXT NOT NULL DEFAULT ''")
        if "provisional" not in columns:
            self.conn.execute(
                "ALTER TABLE articles ADD COLUMN provisional INTEGER NOT NULL DEFAULT 0"
            )
        if "prompt_version" in {
            r["name"] for r in self.conn.execute("PRAGMA table_info(event_keys)")
        }:
            # Earlier databases keyed event keys on the prompt version, which is no longer kept.
            self.conn.executescript(
                "ALTER TABLE event_keys RENAME TO event_keys_old;"
                "CREATE TABLE event_keys (unit_id TEXT PRIMARY KEY, status TEXT NOT NULL,"
                " payload TEXT, error TEXT, created_at TEXT NOT NULL);"
                "INSERT OR IGNORE INTO event_keys SELECT unit_id, status, payload, error, created_at"
                " FROM event_keys_old ORDER BY created_at;"
                "DROP TABLE event_keys_old;"
            )
        if "thread_id" not in columns:
            # Rows written before threads existed have had no discussion thread appended.
            self.conn.execute("ALTER TABLE articles ADD COLUMN thread_id TEXT")
        if "text_source" not in columns:
            # Rows written before the column existed: body_html was set by a page extraction.
            self.conn.execute(
                "ALTER TABLE articles ADD COLUMN text_source TEXT NOT NULL DEFAULT 'feed'"
            )
            self.conn.execute("UPDATE articles SET text_source = 'page' WHERE body_html != ''")

    def close(self) -> None:
        self.conn.close()

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        with self.conn:
            yield self.conn

    # ---- articles -------------------------------------------------------------------

    def provisional_articles(self, provisional: bool) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM articles WHERE provisional = ? AND duplicate_of IS NULL",
            (int(provisional),),
        ).fetchall()

    def set_provisional(self, article_id: str, provisional: bool) -> None:
        with self.tx() as conn:
            conn.execute(
                "UPDATE articles SET provisional = ? WHERE article_id = ?",
                (int(provisional), article_id),
            )

    def set_article_thread(self, article_id: str, thread_id: str) -> None:
        """Record that this article's discussion thread has been appended to its body."""
        with self.tx() as conn:
            conn.execute(
                "UPDATE articles SET thread_id = ?, text_source = 'thread' WHERE article_id = ?",
                (thread_id, article_id),
            )

    def articles_missing_seg_text(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM articles WHERE seg_text = '' ORDER BY published_at"
        ).fetchall()

    def set_article_text(
        self,
        article_id: str,
        body_html: str | None,
        body_text: str,
        seg_text: str,
        outbound_links: str,
    ) -> None:
        with self.tx() as conn:
            if body_html is None:
                conn.execute(
                    "UPDATE articles SET body_text = ?, seg_text = ?, outbound_links = ? "
                    "WHERE article_id = ?",
                    (body_text, seg_text, outbound_links, article_id),
                )
            else:
                conn.execute(
                    "UPDATE articles SET body_html = ?, body_text = ?, seg_text = ?, "
                    "outbound_links = ?, text_source = 'page' WHERE article_id = ?",
                    (body_html, body_text, seg_text, outbound_links, article_id),
                )

    def article_exists(self, source_name: str, guid: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM articles WHERE source_name = ? AND guid = ? LIMIT 1", (source_name, guid)
        ).fetchone()
        return row is not None

    def canonical_url_seen(self, url_canonical: str) -> bool:
        row = self.conn.execute(
            "SELECT 1 FROM articles WHERE url_canonical = ? AND duplicate_of IS NULL LIMIT 1",
            (url_canonical,),
        ).fetchone()
        return row is not None

    def first_article_by_url(self, url_canonical: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM articles WHERE url_canonical = ? AND duplicate_of IS NULL ORDER BY first_seen_at LIMIT 1",
            (url_canonical,),
        ).fetchone()

    def insert_article(self, row: dict[str, Any]) -> None:
        keys = sorted(row)
        self.conn.execute(
            f"INSERT INTO articles ({', '.join(keys)}) VALUES ({', '.join('?' for _ in keys)})",
            [row[k] for k in keys],
        )

    def articles(self, only_unprocessed: bool = False) -> list[sqlite3.Row]:
        sql = "SELECT * FROM articles WHERE duplicate_of IS NULL AND provisional = 0"
        if only_unprocessed:
            sql += " AND article_id NOT IN (SELECT article_id FROM units)"
        return self.conn.execute(sql + " ORDER BY published_at").fetchall()

    def article(self, article_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM articles WHERE article_id = ?", (article_id,)
        ).fetchone()

    # ---- units ----------------------------------------------------------------------

    def replace_units(self, article_id: str, units: Iterable[dict[str, Any]]) -> None:
        with self.tx() as conn:
            conn.execute("DELETE FROM units WHERE article_id = ?", (article_id,))
            for u in units:
                conn.execute(
                    "INSERT OR REPLACE INTO units (unit_id, article_id, block_index, title, text, "
                    "segmentation_failed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (
                        u["unit_id"],
                        u["article_id"],
                        u["block_index"],
                        u["title"],
                        u["text"],
                        int(u["segmentation_failed"]),
                        iso(utcnow()),
                    ),
                )

    def replace_units_new(self, unit: dict[str, Any]) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO units (unit_id, article_id, block_index, title, text, "
                "segmentation_failed, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    unit["unit_id"],
                    unit["article_id"],
                    unit["block_index"],
                    unit["title"],
                    unit["text"],
                    int(unit["segmentation_failed"]),
                    iso(utcnow()),
                ),
            )

    def units(self) -> list[sqlite3.Row]:
        """Analysable units: those of non-provisional articles.

        A title rule that starts matching after an article was segmented marks the row
        ``provisional`` (``set_provisional``) but leaves its units in the table. Without this
        filter the article is skipped in ``articles()`` yet its units still reach keying, scoring
        and the reports, so a "skipped" article kept appearing in the results.
        """
        return self.conn.execute(
            "SELECT u.*, a.source_name, a.title AS article_title, a.url_raw, a.url_canonical, "
            "a.outbound_links, a.published_at, a.text_source "
            "FROM units u JOIN articles a USING (article_id) WHERE a.provisional = 0 "
            "ORDER BY a.published_at, u.unit_id"
        ).fetchall()

    def unit_ids(self) -> set[str]:
        return {r["unit_id"] for r in self.conn.execute("SELECT unit_id FROM units")}

    # ---- event keys -----------------------------------------------------------------

    def get_event_key(self, unit_id: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM event_keys WHERE unit_id = ?", (unit_id,)
        ).fetchone()

    def put_event_key(
        self,
        unit_id: str,
        status: str,
        payload: dict | None,
        error: str | None,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO event_keys (unit_id, status, payload, error, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    unit_id,
                    status,
                    json.dumps(payload) if payload is not None else None,
                    error,
                    iso(utcnow()),
                ),
            )

    def all_event_keys(self) -> dict[str, sqlite3.Row]:
        rows = self.conn.execute("SELECT * FROM event_keys").fetchall()
        return {r["unit_id"]: r for r in rows}

    # ---- caches ---------------------------------------------------------------------

    def cache_get(self, key: str) -> bytes | None:
        row = self.conn.execute("SELECT value FROM cache WHERE key = ?", (key,)).fetchone()
        return bytes(row["value"]) if row else None

    def cache_delete(self, key: str) -> None:
        with self.tx() as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))

    def cache_put(self, key: str, kind: str, value: bytes, meta: dict | None = None) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?, ?)",
                (key, kind, value, json.dumps(meta or {}), iso(utcnow())),
            )

    def log_llm_call(
        self,
        stage: str,
        model: str,
        cache_key: str,
        attempts: int,
        prompt_tokens: int | None,
        completion_tokens: int | None,
        latency_ms: int,
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO llm_calls (created_at, stage, model, cache_key, http_attempts, "
                "prompt_tokens, completion_tokens, latency_ms) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    iso(utcnow()),
                    stage,
                    model,
                    cache_key,
                    attempts,
                    prompt_tokens,
                    completion_tokens,
                    latency_ms,
                ),
            )

    # ---- feed state and skips -------------------------------------------------------

    def feed_state(self, source_name: str) -> sqlite3.Row | None:
        return self.conn.execute(
            "SELECT * FROM feed_state WHERE source_name = ?", (source_name,)
        ).fetchone()

    def set_feed_state(
        self, source_name: str, url: str, etag: str | None, last_modified: str | None, status: str
    ) -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO feed_state VALUES (?, ?, ?, ?, ?, ?)",
                (source_name, url, etag, last_modified, iso(utcnow()), status),
            )

    def log_skip(self, source_name: str, reason: str, detail: str = "") -> None:
        with self.tx() as conn:
            conn.execute(
                "INSERT INTO skips VALUES (?, ?, ?, ?)",
                (source_name, reason, detail, iso(utcnow())),
            )

    def skips(self) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM skips ORDER BY logged_at").fetchall()

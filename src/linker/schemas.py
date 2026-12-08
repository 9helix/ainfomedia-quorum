"""Pydantic schemas for LLM responses and pipeline artefacts."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

Label = Literal[
    "same_event",
    "same_topic_different_event",
    "related_event",
    "different",
    "unclear",
]


class EventKeyEntry(BaseModel):
    actor: str = ""
    action: str = ""
    object: str = ""
    date: str = ""
    outcome: str = ""

    def as_string(self) -> str:
        actor = self.actor or "?"
        action = self.action or "?"
        obj = self.object or "?"
        date = f" ({self.date})" if self.date else ""
        outcome = f" -> {self.outcome}" if self.outcome else ""
        return f"{actor} {action} {obj}{date}{outcome}"


class EventKey(BaseModel):
    event_keys: list[EventKeyEntry] = Field(min_length=1)

    @field_validator("event_keys", mode="before")
    @classmethod
    def _not_blank(cls, value):
        """A key whose every field is empty is not a key; the model must not get one."""
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict) and not any(
                    isinstance(v, str) and v.strip() for v in entry.values()
                ):
                    raise ValueError("event key entry has no non-empty field")
        return value

    entities: list[str] = Field(default_factory=list)
    versions: list[str] = Field(default_factory=list)
    is_roundup: bool = False

    @field_validator("entities", "versions")
    @classmethod
    def _clean_list(cls, values: list[str]) -> list[str]:
        seen: list[str] = []
        for v in values:
            v = " ".join(str(v).split())
            if v and v not in seen:
                seen.append(v)
        return seen

    def key_string(self) -> str:
        return " ; ".join(entry.as_string() for entry in self.event_keys)


class Adjudication(BaseModel):
    label: Label
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""


_SUMMARY_KEYS = ("summary", "headline", "title", "event", "text", "one_line", "line")


class ClusterSummary(BaseModel):
    summary: str

    @model_validator(mode="before")
    @classmethod
    def _first_string(cls, value):
        """Models sometimes answer with ``{"headline": ...}``; schema is a JSON object either way."""
        if isinstance(value, dict) and "summary" not in value:
            for key in _SUMMARY_KEYS:
                if isinstance(value.get(key), str) and value[key].strip():
                    return {"summary": value[key]}
            for item in value.values():
                if isinstance(item, str) and item.strip():
                    return {"summary": item}
        return value

    @field_validator("summary")
    @classmethod
    def _one_line(cls, v: str) -> str:
        return " ".join(v.split())


class ClusterMember(BaseModel):
    unit_id: str
    article_id: str
    source: str
    url: str
    published_at: datetime
    title: str


class RelatedCluster(BaseModel):
    cluster_id: str
    summary: str
    confidence: float


class ClusterOut(BaseModel):
    cluster_id: str
    summary: str
    members: list[ClusterMember]
    source_count: int
    source_counts: dict[str, int]
    confidence: float
    flags: list[str] = Field(default_factory=list)
    # Clusters joined to this one by a "related event" verdict: same story, separate event.
    related: list[RelatedCluster] = Field(default_factory=list)


class ExcludedUnit(BaseModel):
    unit_id: str | None = None
    article_id: str | None = None
    source: str | None = None
    reason: str


class RunOutput(BaseModel):
    run_id: str
    config_hash: str
    embed_model: str
    llm_model: str
    created_at: datetime
    clusters: list[ClusterOut]
    excluded_units: list[ExcludedUnit]

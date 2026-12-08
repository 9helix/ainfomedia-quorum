from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from linker.keys import parse_event_key
from linker.llm import parse_json_content
from linker.schemas import Adjudication, ClusterSummary, EventKey


def test_event_key_validation_rejects_empty_keys():
    assert EventKey.model_validate(
        {"event_keys": [{"actor": "A", "action": "released", "object": "X"}], "entities": ["A"]}
    ).event_keys
    for payload in ({"event_keys": []}, {}, {"event_keys": [{}]}, {"event_keys": "A released X"}):
        with pytest.raises(ValidationError):
            EventKey.model_validate(payload)


def test_adjudication_label_and_confidence_bounds():
    ok = Adjudication.model_validate({"label": "same_event", "confidence": 0.9, "reason": "r"})
    assert ok.label == "same_event"
    for bad in ({"label": "same", "confidence": 0.9}, {"label": "different", "confidence": 1.5}):
        with pytest.raises(ValidationError):
            Adjudication.model_validate(bad)


def test_cluster_summary_accepts_alternate_key():
    assert ClusterSummary.model_validate({"headline": "X does Y"}).summary == "X does Y"
    assert ClusterSummary.model_validate({"summary": "X  does\nY"}).summary == "X does Y"


def test_parse_json_content_tolerates_fences_and_prose():
    assert parse_json_content('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json_content('Here you go: {"a": 2} thanks') == {"a": 2}


def test_parse_event_key_ignores_debug_fields():
    payload = json.dumps(
        {
            "event_keys": [{"actor": "A", "action": "released", "object": "X", "_error": "x"}],
            "entities": [],
        }
    )
    assert parse_event_key(payload).entities == []


def test_parse_event_key_rejects_prose():
    with pytest.raises((ValueError, TypeError)):
        parse_event_key("I think the event is a release.")

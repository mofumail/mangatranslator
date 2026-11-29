"""The settings model."""

import json

import pytest
from pydantic import ValidationError

from mangatl.settings import Settings


def test_round_trip_and_defaults():
    s = Settings()
    again = Settings.model_validate_json(s.to_json())
    assert again.model_dump() == s.model_dump()
    assert s.typesetting.sfx == "label" and s.preprocessing.split_long_strips


def test_secrets_never_serialised(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "SECRET_HF")
    s = Settings().resolve_secrets()
    assert s.runtime.hf_token == "SECRET_HF"
    for text in (s.to_json(), repr(s)):
        assert "SECRET" not in text
    assert "hf_token" not in json.loads(s.to_json())["runtime"]


def test_validation_and_overrides():
    s = Settings()
    with pytest.raises(ValidationError):
        s.cleaning.threshold = 999
    with pytest.raises(ValidationError):
        Settings.model_validate({"translation": {"model": "x"}})  # the LLM translation is gone
    u = s.updated(**{"typesetting.sfx": "redraw"})
    assert u.typesetting.sfx == "redraw" and s.typesetting.sfx == "label"
    with pytest.raises(KeyError):
        s.updated(**{"typesetting.nope": 1})
    v = s.overridden(
        ["typesetting.base_size=20", "typesetting.bubbles.font=Bangers", "ocr.source_language=Korean"]
    )
    assert v.typesetting.base_size == 20.0 and isinstance(v.typesetting.base_size, float)
    assert v.typesetting.bubbles.font == "Bangers" and v.ocr.source_language == "Korean"
    with pytest.raises(ValueError):
        s.overridden(["no-equals-sign"])

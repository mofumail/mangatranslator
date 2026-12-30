"""The settings model."""

import pytest
from pydantic import ValidationError

from mangatl.settings import PRESETS, Settings


def test_round_trip_and_defaults():
    s = Settings()
    assert Settings.model_validate_json(s.model_dump_json()) == s
    assert s.typesetting.sfx == "label" and s.typesetting.presets == PRESETS


def test_changes_are_validated():
    s = Settings()
    u = s.updated({"typesetting.sfx": "redraw", "typesetting.presets": {"dialogue": {"caps": True}}})
    assert u.typesetting.sfx == "redraw" and u.typesetting.presets["dialogue"].caps
    assert s.typesetting.sfx == "label"
    for wrong in ({"typesetting.nope": 1}, {"nope.sfx": 1}):
        with pytest.raises(KeyError):
            s.updated(wrong)
    with pytest.raises(ValidationError):
        s.updated({"output.png_compression": 9})


def test_overrides_from_the_command_line():
    v = Settings().overridden(["typesetting.base_size=20", "typesetting.bubbles.font=Bangers"])
    assert v.typesetting.base_size == 20.0 and v.typesetting.bubbles.font == "Bangers"
    with pytest.raises(ValueError):
        Settings().overridden(["no-equals-sign"])

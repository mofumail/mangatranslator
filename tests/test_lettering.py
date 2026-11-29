"""The studio's routine lettering (typesetting.auto_lettering) choosing a region's style; needs cv2
(typeset.page), no models."""

import pytest

pytest.importorskip("cv2")

from mangatl.settings import Settings  # noqa: E402
from mangatl.typeset.page import region_style  # noqa: E402
from mangatl.typeset.style import LetterStyle  # noqa: E402

BOX = (10, 10, 110, 210)


def config(auto: bool = True) -> Settings:
    presets = {
        "dialogue": LetterStyle(font="CC Wild Words", caps=True),
        "shout": LetterStyle(font="CC Wild Words", caps=True, bold=True, scale=1.3),
    }
    return Settings().updated(**{"typesetting.presets": presets, "typesetting.auto_lettering": auto})


def glyphs(ratio: float, parts: int = 10) -> dict:
    return {"page": 20.0, "own": {BOX: (20.0 * ratio, parts)}}


def test_a_loud_bubble_takes_the_shout_lettering_at_its_emphasis_size():
    style = region_style({"bbox": BOX}, config(), "bubble", glyphs(1.6))
    assert style is not None and style.preset == "shout" and style.bold
    assert style.scale is None and style.size is None  # sized from the source (_emphasis_sizes)


def test_the_routine_lettering_leaves_alone_what_isnt_its_call():
    def preset(bubble=None, kind="bubble", g=None, auto=True):
        style = region_style({"bbox": BOX, **(bubble or {})}, config(auto), kind, g or glyphs(1.6))
        return style.preset if style else None

    assert preset(g=glyphs(1.45)) is None  # big lettering alone: often a calm line
    assert preset(g=glyphs(1.6, parts=2)) is None  # a lone "!!": too little ink to measure
    assert preset({"style": {"preset": "dialogue"}}) == "dialogue"  # the agent's choice
    assert preset(kind="outside") is None  # text on the art keeps its own lettering
    assert preset(auto=False) is None
    kept = region_style({"bbox": BOX, "style": {"scale": 2.0}}, config(), "bubble", glyphs(1.6))
    assert kept is not None and kept.preset == "shout" and kept.scale == 2.0  # own fields win

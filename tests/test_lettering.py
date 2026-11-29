"""Lettering the agent chooses: a stacked layout (LetterStyle.layout), and nothing stacked
unless it asks. Needs skia and the bundled fonts, no models."""

import pytest

pytest.importorskip("skia")

from PIL import Image  # noqa: E402

from mangatl.settings import FONTS_DIR  # noqa: E402
from mangatl.typeset.renderer import RenderingConfig, render_text_skia  # noqa: E402

PAGE = Image.new("RGB", (400, 1300), "white")
COLUMN = (50, 20, 350, 1280)  # a tall column on the art, as a brush word is drawn (run 3: DETOX)


def layout(text: str, stacked: bool, box=COLUMN, **config) -> dict:
    rc = RenderingConfig(min_font_size=8, max_font_size=80, **config)
    out = render_text_skia(
        PAGE, text, box, str(FONTS_DIR / "Bangers"), None, None, rc, vertical_stack=stacked
    )
    return {"font_size": out.info["font_size"], **out.info["layout"]}


def test_a_stacked_word_is_lettered_as_big_as_its_column():
    stack = layout("DETOX", stacked=True, vertical_max_font_size=1260)
    assert stack["font_size"] > 160 and stack["lines"] == 5


def test_nothing_is_stacked_unless_asked():
    # a short word in a tall column stays one line at the page's cap: stacking is the agent's call
    line = layout("DETOX", stacked=False)
    assert line["font_size"] <= 80 and line["lines"] == 1

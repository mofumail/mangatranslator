"""The studio's pieces that need no models: what counts as a problem, overlays, project ids, page
order, where strips' sections go."""

from pathlib import Path

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402

from mangatl.studio.workspace import StudioProject, _natural_key, _problem, _slug, overlay  # noqa: E402


def region(**kw):
    return {
        "id": "r1",
        "order": 1,
        "bbox": [10, 10, 60, 90],
        "translation": "Hi.",
        "outcome": "fit",
        "font_size": 20,
        "max_font": 20,
        **kw,
    }


def test_problems_an_agent_must_fix():
    assert _problem(region()) is None
    assert _problem(region(translation="")) == "not translated"
    assert "minimum font size" in str(_problem(region(outcome="below_min_font")))
    assert "Japanese lettering was put back" in str(_problem(region(outcome="kept_original_no_fit")))
    assert _problem(region(outcome="kept_original")) is None  # on purpose (a labelled SFX)
    assert str(_problem(region(font_size=10))).startswith("small text")


def test_overlay_scales_boxes_from_the_work_image():
    image = Image.new("RGB", (200, 300), "white")
    out = overlay(image, (100, 150), [region()])  # the work image was half the size
    assert out.size == (200, 300)
    assert out.getpixel((20, 100)) != (255, 255, 255)  # the box's left edge, at x = 10 * 2


def test_project_ids_are_stable_and_distinct():
    assert _slug(Path("/a/My Manga ch.1")) == _slug(Path("/a/My Manga ch.1"))
    assert _slug(Path("/a/ch1")) != _slug(Path("/b/ch1"))
    assert _slug(Path("/a/My Manga ch.1")).startswith("My-Manga-ch-1-")


def test_pages_in_reading_order():
    names = ["ch2/10.png", "ch10/1.png", "ch2/2.png", "ch2/Cover.png", "ch2/1b.png"]
    ordered = sorted(names, key=lambda n: _natural_key(Path(n)))
    assert ordered == ["ch2/1b.png", "ch2/2.png", "ch2/10.png", "ch2/Cover.png", "ch10/1.png"]


def test_a_strips_sections_render_beside_its_page(tmp_path):
    p = object.__new__(StudioProject)  # output paths need only the out folder
    p.out = tmp_path / "out"
    assert p.output_path("ch1/strip.png") == tmp_path / "out/ch1/strip_translated.png"
    assert p.output_path("ch1/strip.png#2") == tmp_path / "out/sections/ch1/strip_2.png"

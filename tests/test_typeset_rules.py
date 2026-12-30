"""Typesetting rules that need no fonts or models."""

from mangatl.typeset.sfx_labels import sfx_label
from mangatl.typeset.text import segments


def testsfx_label_needs_kana_source_styling_and_one_word():
    assert sfx_label("ドドドッ", "**BAM**") == "BAM"
    assert sfx_label("ピクピク", "*twitch twitch*") == "TWITCH TWITCH"
    assert sfx_label("ズキン♡", "*throb*♡") == "THROB"


def testsfx_label_rejects_speech_and_kanji():
    assert sfx_label("うそ…", "*No way...*") is None  # spoken, with an ellipsis
    assert sfx_label("ドン", "BAM") is None  # not styled as an effect
    assert sfx_label("轟", "**RUMBLE**") is None  # kanji source
    assert sfx_label("ガタッ", "**CLATTER BANG**") is None  # two different words


def test_symbols_are_set_in_their_own_font():
    assert segments("**Ah♡♡ yes**") == [("Ah", "bold"), ("♡♡", "symbol"), (" yes", "bold")]

"""Typesetting rules that need no fonts or models."""

from mangatl.typeset.sfx_labels import _sfx_label
from mangatl.typeset.symbols import split_symbols


def test_sfx_label_needs_kana_source_styling_and_one_word():
    assert _sfx_label("[OSB] ドドドッ", "**BAM**") == "BAM"
    assert _sfx_label("ピクピク", "*twitch twitch*") == "TWITCH TWITCH"
    assert _sfx_label("ズキン♡", "*throb*♡") == "THROB"


def test_sfx_label_rejects_speech_and_kanji():
    assert _sfx_label("うそ…", "*No way...*") is None  # spoken, with an ellipsis
    assert _sfx_label("ドン", "BAM") is None  # not styled as an effect
    assert _sfx_label("轟", "**RUMBLE**") is None  # kanji source
    assert _sfx_label("ガタッ", "**CLATTER BANG**") is None  # two different words


def test_split_symbols():
    assert split_symbols("Ah♡♡ yes", "bold") == [("Ah", "bold"), ("♡♡", "symbol"), (" yes", "bold")]

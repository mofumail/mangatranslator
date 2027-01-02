"""The rules an English line has to pass before it is lettered, and what can be put right without
asking the model again. Each rule says in words what is wrong: that is what the model is told when it
is asked for the line again (mangatl.offline.script)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

OCR_FAILED = "[OCR FAILED]"  # a source nobody could read
JAPANESE = re.compile(r"[぀-ヿ㐀-鿿ｦ-ﾟ]")
LETTERS = re.compile(r"[^\W_]")
HONORIFIC = re.compile(r"(?<=\w)-(?:san|kun|chan|sama|dono|tan)\b", re.IGNORECASE)
COMMENT = re.compile(r"→|\((?:note|lit|literally|sfx|sound|t/?n)\b|\b(?:translation|t/n)\s*:", re.IGNORECASE)
LABEL = re.compile(r"^\s*\[[^\]]*\]\s*")  # "[Leaf, shout] Run!": how the script shows a line
SPILL = re.compile(r"\s*(?<!\S)\d+\.\s*\[.*$")  # "Run! 2. [Leaf, shout] No!": the next lines after it
STAGE = re.compile(r"^\s*[\[(*]+\s*([^\])*]+?)\s*[\])*]+\s*$")  # "(sigh)", "*gulp*": the sound alone

# Japanese letters turn into about two and a half English ones. What is far from that either dropped
# a sentence of a long line or explains a short one
CUT_SHORT, LONG_SOURCE = 0.75, 16  # English letters per Japanese one; only lines this long tell
RUNS_ON, RUNS_ON_FREE = 6.0, 24
MAX_EFFECT = 20  # characters: a sound effect is a word or two
PIECE = 2  # letters: a stray part of an effect (ッ) may stay blank

# Marks as the lettering fonts and English have them
MARKS = {"…": "...", "‥": "..", "．": ".", "。": ".", "、": ",", "！": "!", "？": "?", "　": " "}
MARKS |= {
    "—": "--",
    "–": "-",
    "―": "--",
    "ー": "--",
    "“": '"',
    "”": '"',
    "‘": "'",
    "’": "'",
    "「": "",
    "」": "",
}
MARKS |= {"『": "", "』": "", "〜": "~", "～": "~", "♡": "♥", "・": "."}


@dataclass
class Line:
    """One region of the chapter as the model works on it."""

    page: str
    region: str
    source: str
    kind: str = "speech"  # as `look` in prompts.md has them
    speaker: str = ""
    art: bool = False  # drawn on the art, not in a bubble
    alt: str | None = None  # the other OCR pass's read
    room: int | None = None  # characters that fit at full size
    word: int | None = None  # letters of the longest word that fits
    panel: int | None = None
    means: str = ""  # what it says, word for word, as read without the pictures
    english: str = ""

    @property
    def spoken(self) -> bool:
        return self.kind in ("speech", "shout", "whisper", "thought")


def letters(text: str) -> int:
    return len(LETTERS.findall(text))


def marks(text: str) -> str:
    return "".join(MARKS.get(ch, ch) for ch in text)


def wordless(source: str) -> str | None:
    """The English of a line of marks alone ("!?", "...", "♥"): the same marks."""
    if letters(source.replace("ー", "")):
        return None
    return re.sub(r"\.{4,}", "......", re.sub(r"\s+", "", marks(source)))


def tidy(text: str, line: Line) -> str:
    """The model's English as the studio letters it: one line, plain marks, no quotation marks the
    source doesn't have, no honorifics, no label, no stage directions around a sound."""
    text = SPILL.sub("", LABEL.sub("", " ".join(marks(text).split())))
    text = re.sub(r"(?<=[A-Za-z])--(?=[A-Za-z])", "-- ", text) if line.spoken else text
    if text[:1] == text[-1:] == '"' and len(text) > 2 and '"' not in text[1:-1]:
        text = text[1:-1].strip()
    if re.search("[「『]", line.source):  # quoted there: in an American comic by double marks
        text = re.sub(r"(?<!\w)'([^'\"]+)'(?!\w)", r'"\1"', text)
    if line.kind == "sound" and (stage := STAGE.match(text)):
        text = stage[1]
    text = re.sub(r"\s*--+\s*(?=\.\.\.)", "", text).replace("?!", "!?")  # "are you--...?"
    text = HONORIFIC.sub("", text)
    text = re.sub(r"\s+([,.!?~♥♪])", r"\1", text)
    return re.sub(r"\.{4,}", "......", re.sub(r"(?<!\.)\.\.(?!\.)", "...", text)).strip()


# --- the rules ------------------------------------------------------------------------------------
def _missing(line: Line, terms: Sequence[dict]) -> str | None:
    if line.english or OCR_FAILED in line.source:
        return None
    if line.art and not line.spoken and letters(line.source) <= PIECE:
        return None
    return "it was left without English"


def _japanese(line: Line, terms: Sequence[dict]) -> str | None:
    left = "".join(JAPANESE.findall(line.english))
    return f"Japanese was left in it ({left}): write it in English letters" if left else None


def _comment(line: Line, terms: Sequence[dict]) -> str | None:
    found = COMMENT.search(line.english)
    return f'it comments on the line ("{found[0]}"): give only what is lettered' if found else None


def _cut_short(line: Line, terms: Sequence[dict]) -> str | None:
    said, source = letters(line.english), letters(line.source)
    if not line.english or source < LONG_SOURCE or said >= CUT_SHORT * source:
        return None
    return "most of the Japanese is missing from it: say all of it"


def _runs_on(line: Line, terms: Sequence[dict]) -> str | None:
    if line.kind == "sound":
        if len(line.english) > MAX_EFFECT:
            return "a sound effect is one or two short words"
        return None
    most = RUNS_ON * letters(line.source) + RUNS_ON_FREE
    return "it says much more than the Japanese" if letters(line.english) > most else None


def _terms(line: Line, terms: Sequence[dict]) -> str | None:
    """A name or term whose English isn't there. One inside a longer one that is (リーフ in リーフ草)
    is that one's; possessives, plurals and capitals don't matter."""
    if not line.english:
        return None
    found = [t for t in terms if t["source"] in line.source]
    found = [t for t in found if not any(t["source"] in o["source"] and t is not o for o in found)]
    said = re.sub(r"[^a-z0-9]", "", line.english.lower())
    missing = [t for t in found if re.sub(r"[^a-z0-9]", "", t["english"].lower()) not in said]
    if not missing:
        return None
    return "; ".join(f'{t["source"]} is "{t["english"]}" in this chapter' for t in missing)


Rule = Callable[[Line, Sequence[dict]], str | None]
RULES: tuple[Rule, ...] = (_missing, _japanese, _comment, _cut_short, _runs_on, _terms)


def refused(line: Line, terms: Sequence[dict] = ()) -> str | None:
    """Why a line can't be lettered as it is (the first rule it breaks), or None."""
    return next((why for rule in RULES if (why := rule(line, terms))), None)


def dropped(line: Line) -> bool:
    """Whether what a line still breaks when the tries are over makes it unfit to print: then it is
    left blank, and said so, instead of Japanese letters the font doesn't have or a comment."""
    return bool(_japanese(line, ()) or _comment(line, ()))

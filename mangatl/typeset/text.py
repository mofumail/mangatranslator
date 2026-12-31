"""The text of a region as the layout works on it: its style markers and symbols, the words it can
be broken between, and where a long word can be broken. Nothing here knows about fonts; widths come
from the caller."""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable
from functools import cache

import pyphen

# ***bold italic***, **bold**, *italic*
_STYLED = re.compile(r"(\*{1,3})(.*?)(\1)")
_STYLES = {3: "bold_italic", 2: "bold", 1: "italic"}

# Hearts, notes and stars are everywhere in doujin text, but lettering fonts rarely have them: they
# are drawn from a bundled symbol font (typeset.shaping). "—": lettering fonts often lack it; it only
# reaches here with typesetting.em_dash on
SYMBOLS = set("♡♥❤♪♫☆★♂♀→←↑↓⇒■□▶◀▲▼△▽●○◆◇※✓∼—")

_CLOSERS = r"\)\]\}\u2019\u201D'\""
_ENDS_IN_MARKS = re.compile(rf"^(.*?)([.!?]{{2,}}[{_CLOSERS}]*)$")
_MARKS = re.compile(rf"^[.!?]{{2,}}[{_CLOSERS}]*$")
_GLUED = re.compile(rf"^([,.;:!?…]+|[{_CLOSERS}]+)$")  # never alone at the start of a line

# A word's core may hold hyphens and apostrophes; outer punctuation splits off
_WORD = re.compile(r"^(\W*)([\w\-]+(?:['’‘][\w\-]+)*)(\W*)$")
_BREAK_SEPARATORS = "-'’‘"


def _marked(text: str) -> list[tuple[str, str]]:
    """The text cut at its style markers: (text, marker)."""
    out, last = [], 0
    for m in _STYLED.finditer(text):
        out += [(text[last : m.start()], ""), (m.group(2), m.group(1))]
        last = m.end()
    return [(part, marker) for part, marker in [*out, (text[last:], "")] if part]


def segments(text: str) -> list[tuple[str, str]]:
    """The text in runs of one face: (run, "regular" / "bold" / "italic" / "bold_italic" / "symbol")."""
    return [
        ("".join(chars), "symbol" if symbol else _STYLES.get(len(marker), "regular"))
        for part, marker in _marked(text)
        for symbol, chars in itertools.groupby(part, key=lambda ch: ch in SYMBOLS)
    ]


def _bare(token: str) -> tuple[str, str]:
    """(marker, the token without it)."""
    m = _STYLED.match(token)
    return (m.group(1), m.group(2)) if m else ("", token)


def words(text: str, detach: bool, too_wide: Callable[[str], bool], min_word: int | None = None) -> list[str]:
    """The text's words, each with its style markers. `detach`: trailing marks ("!!", "...") may go
    on a line of their own. `min_word`: words this long that are `too_wide` are hyphenated."""
    out: list[str] = []
    for part, marker in _marked(text):
        for word in part.split():
            m = _ENDS_IN_MARKS.match(word) if detach else None
            pieces = [m.group(1), m.group(2)] if m and m.group(1) else [word]
            for piece in pieces:
                token = f"{marker}{piece}{marker}"
                broken = None
                if min_word and too_wide(token):
                    broken = hyphenate(piece, min_word, lambda p, k=marker: not too_wide(f"{k}{p}{k}"))
                for p in broken or [piece]:
                    if out and _GLUED.match(p) and not (detach and _MARKS.match(p)):
                        out[-1] += f"{marker}{p}{marker}"
                    else:
                        out.append(f"{marker}{p}{marker}")
    return out


def _spaced(left: str, right: str, detach: bool) -> bool:
    return not (detach and _MARKS.match(_bare(right)[1]))


def _joined(line: list[str], detach: bool) -> str:
    out = line[0]
    for i, (left, right) in enumerate(itertools.pairwise(line)):
        leading_dots = detach and i == 0 and _bare(left)[1].startswith("..") and _MARKS.match(_bare(left)[1])
        out += right if leading_dots or not _spaced(left, right, detach) else f" {right}"
    return out


def break_lines(
    tokens: list[str], max_width: float, width: Callable[[str], float], detach: bool
) -> list[str] | None:
    """The words set in lines no wider than max_width, as evenly filled as can be (the smallest sum
    of the lines' spare widths cubed, after Knuth and Plass). None: a word is too wide."""
    widths, space = [width(t) for t in tokens], width(" ")
    cost, start = [0.0] + [math.inf] * len(tokens), [0] * (len(tokens) + 1)
    for end in range(1, len(tokens) + 1):
        line = 0.0
        for i in range(end - 1, -1, -1):
            if i < end - 1 and _spaced(tokens[i], tokens[i + 1], detach):
                line += space
            line += widths[i]
            if line > max_width:
                break
            if (total := cost[i] + (max_width - line) ** 3) < cost[end]:
                cost[end], start[end] = total, i
    if cost[-1] == math.inf:
        return None
    lines, end = [], len(tokens)
    while end > 0:
        lines.append(_joined(tokens[start[end] : end], detach))
        end = start[end]
    return lines[::-1]


_BY_HAND = re.compile(r"[\w'’‘]+(?:-\n[\w'’‘]+)+")
_GRADED = {"rank", "class", "grade", "level", "tier", "type", "side", "mail"}  # "A-rank" has its own hyphen
MANY_BREAKS = 10  # letters: a shorter word is broken once at most


def bad_breaks(text: str) -> list[str]:
    """The words an agent broke where no letterer would: a single letter left alone ("A-/greed",
    "would-/n't"), or two breaks in a short word. A stutter ("T-/that") and a word broken at its own
    hyphen ("S-/rank") are fine."""
    found = []
    for m in _BY_HAND.finditer(text.replace("*", "")):
        pieces = m.group().split("-\n")
        while len(pieces) > 1 and len(pieces[0]) == 1 and pieces[0].lower() == pieces[1][:1].lower():
            del pieces[0]  # a stutter
        # what a possessive or a contraction ends in is no syllable
        sizes = [len(re.sub(r"['’‘].*|\W", "", piece)) for piece in pieces]
        if len(pieces) < 2:
            continue
        # a syllable of one letter is a vowel
        opens = pieces[0].lower() in set("aeiou") and pieces[1].lower() not in _GRADED
        if opens or min(sizes[1:]) < 2 or (len(pieces) > 2 and sum(sizes) < MANY_BREAKS):
            found.append("-/".join(pieces))
    return found


# --- breaking a word --------------------------------------------------------------------------
# One syllable of romanized Japanese, as names are written (Hepburn: "shi", "tsu", a closing n or
# half of a doubled consonant). English words rarely split into these all the way through.
_ROMAJI = re.compile(
    r"(?:(?:[kgnhbpmr]y|sh|ch|[kgnhbpmrj])[auo]|(?:sh|ch|[kgnbpmrj])i|[kgsztdnhbpmr][eo]|[szdtw]a|hi|[szy]u|y[ao]"
    r"|tsu|fu|[aiueo])(?:n(?![aiueoy])|k(?=k)|s(?=s)|p(?=p)|t(?=t|ch)|c(?=ch))?"
)


@cache
def _dictionary() -> pyphen.Pyphen:
    return pyphen.Pyphen(lang="en_US")


def _romaji_breaks(word: str) -> list[int]:
    """Where a romanized Japanese name may break (Taka-shi, Gao-shun); nowhere in other words.

    Never before a lone vowel (Kae-de, not Ka-ede), nor before a last syllable in -e: that is
    how an English word with a silent e would come apart (minu-te)."""
    lower, breaks, pos = word.lower(), [], 0
    while pos < len(lower):
        m = _ROMAJI.match(lower, pos)
        if not m:
            return []
        if pos and lower[pos] not in "aiueo" and not (m.end() == len(lower) and lower.endswith("e")):
            breaks.append(pos)
        pos = m.end()
    return breaks


def break_pairs(word: str) -> list[tuple[str, str]]:
    """The (left, right) splits of a word, most balanced first: where the dictionary allows (its
    patterns leave some words whole on purpose: stranger), or a Japanese name it doesn't know
    between its syllables. Never beside a hyphen or an apostrophe."""
    pairs = list(_dictionary().iterate(word)) or [(word[:i], word[i:]) for i in _romaji_breaks(word)]
    pairs = [
        (left, right)
        for left, right in pairs
        if len(left) >= 2
        and len(right) >= 2
        and left[-1] not in _BREAK_SEPARATORS
        and right[0] not in _BREAK_SEPARATORS
        and right.lower() not in ("n't", "n’t", "ed", "ing")  # could-n't, wait-ed
    ]
    # A two-letter start only when there is no other way (real-ly, not re-ally)
    pairs = [p for p in pairs if len(p[0]) > 2] or pairs
    middle = len(word) // 2
    return sorted(pairs, key=lambda p: (abs(len(p[0]) - middle), len(p[0])))


def hyphenate(word: str, min_letters: int, fits: Callable[[str], bool]) -> list[str] | None:
    """The word in two parts that both fit, broken at a hyphen it has or with a new one; None when
    it is short or can't be broken."""
    m = _WORD.match(word)
    if not m or len(m.group(2)) < min_letters:
        return None
    before, core, after = m.groups()
    middle = len(core) // 2
    hyphens = sorted(
        (i for i, ch in enumerate(core) if ch == "-" and 0 < i < len(core) - 1),
        key=lambda i: abs(i - middle),
    )
    splits = [(core[: i + 1], core[i + 1 :]) for i in hyphens]
    for left, right in splits + [(f"{left}-", right) for left, right in break_pairs(core)]:
        if fits(before + left) and fits(right + after):
            return [before + left, right + after]
    return None

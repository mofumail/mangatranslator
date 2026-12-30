"""What to make of an OCR read: its script, whether its lines are a list, which of two reads of
one region to keep, and whether they really disagree."""

from __future__ import annotations

import re
import unicodedata


def script_ratios(text: str) -> tuple[int, float, float]:
    """(letters and digits, the share of kana, the share of kanji)."""
    chars = [c for c in text if c.isalnum()]
    if not chars:
        return 0, 0.0, 0.0
    kana = sum(1 for c in chars if "぀" <= c <= "ヿ")
    han = sum(1 for c in chars if "一" <= c <= "鿿" or "㐀" <= c <= "䶿")
    return len(chars), kana / len(chars), han / len(chars)


def is_japanese(text: str) -> bool:
    n, kana, _ = script_ratios(text)
    return n >= 4 and kana >= 0.2


# Characters that are everyday Chinese but (almost) never appear in Japanese text:
# sentence particles and simplified-only forms.
ZH_MARKERS = set("们呢吧吗么这嗯哦啊呀您她说让没还对给吃过时间样边见")
# Simplified forms Japanese never uses (Japanese writes 這説話時過対開関門見譲還発気...)
ZH_SIMPLIFIED = ZH_MARKERS | set(
    "们这说话时过对开关门见让还发气车东经书长问间听现实认识应该样边头动从觉为无么个给吗呢吧"
    "爱乐欢够难变种进远连级员单层战视请谁论读课谢买卖脑脸点儿哪"
)


def is_other_cjk(text: str) -> bool:
    """A block in Chinese, e.g. a translation printed next to the Japanese: little kana
    (OCR may misread a few glyphs as kana) plus Chinese-only particles, or no kana at all."""
    n, kana, han = script_ratios(text)
    if n < 6 or han < 0.4:
        return False
    markers = sum(1 for c in text if c in ZH_MARKERS)
    simplified = sum(1 for c in text if c in ZH_SIMPLIFIED)
    # No kana alone is not enough: Japanese status screens and labels are often all kanji
    # (状態：乳房開発完了 人格消失), so also ask for characters only Chinese writes this way.
    return (kana < 0.08 and n >= 8 and simplified >= 2) or (kana < 0.25 and markers >= 2)


def _letters(text: str) -> str:
    """Letters and digits only: a read of only "..." must not count as contained in another."""
    return "".join(c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c)[0] in "LN")


def pick_read(other: str, preferred: str) -> str:
    """Two OCR reads of one region: keep the longer when one contains the other (the usual
    failure is stopping early: ドクッ -> ド, 十年後ーー夏 -> 十年後), else the preferred one."""
    a, b = _letters(other), _letters(preferred)
    if a and b and (a in b or b in a):
        if len(a) == len(b):  # same letters: keep the punctuation too (はい、 "here" vs はい "yes")
            return other if len(other.strip()) > len(preferred.strip()) else preferred
        return other if len(a) > len(b) else preferred
    return preferred if preferred.strip() else other


_SMALL_KANA = str.maketrans("ぁぃぅぇぉっゃゅょゎゕゖ", "あいうえおつやゆよわかけ")


def _folded(text: str) -> str:
    """A read's letters with small kana as large, katakana as hiragana, long-vowel marks dropped."""
    t = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in _letters(text))
    return "".join(c for c in t.translate(_SMALL_KANA) if c not in "ー〜〰～")


def other_read(a: str, b: str, picked: str) -> str | None:
    """The read not picked, when two reads of a region disagree (neither holds the other's
    letters; ぇ / ェ and 〜 / 〰 aren't doubts): the OCR's doubt, shown to the translator beside
    the picked one."""
    la, lb = _folded(a), _folded(b)
    if not la or not lb or la in lb or lb in la:
        return None
    return (b if picked == a else a).strip() or None


def is_list(lines: list, texts: list[str]) -> bool:
    """Horizontal lines that mostly start with a "name:" / "label:" prefix are a list (stream
    comments, credits, status readouts): one entry per line, never one flowing sentence."""
    if len(texts) < 2 or any(line.vertical for line in lines):
        return False
    labeled = sum(bool(re.match(r"^[^:：]{1,12}[:：]", t)) for t in texts)
    return labeled * 2 >= len(texts)

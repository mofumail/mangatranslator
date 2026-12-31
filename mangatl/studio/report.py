"""What agents read: a page's regions with what needs work, the chapter as a script, and the
consistency pass's findings. Made from what StudioProject.page_info tells about a page.

Problems and hints are short codes with their numbers: every later request re-reads them, and the
playbook says what to do about each.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import Any, Literal

from PIL import ImageFont

from mangatl.typeset.fonts import font_files
from mangatl.typeset.style import SMALL_TEXT, LetterStyle, default_preset
from mangatl.typeset.text import bad_breaks

# The problem of a bubble's text under SMALL_TEXT of its size cap (the source dialogue's size): it
# reads as crowded. Text on the art isn't held to it: its cap is a ceiling, not the source's size.
# Small text is the letterers' to solve (line breaks, room, size), not the words': the translator's
# and the editor's results leave it out (run 6: a fifth of the translator's turns reworked lines for
# it, and half the lines flagged were within their ~N).
SMALL = "small text"
# ...but for text at about half its cap or less: critics rejected 8 of run 9's 11, and none of those
# above it. It takes other words, which cost least while they are being written
TINY, TINY_TEXT = "tiny text", 0.56
# An effect or title much smaller than it was drawn (typeset.page). Run 11's translator was told, and
# sized them itself in nine more turns, half of the run's tokens; the critics rejected what it made
QUIET = "quiet"
UNTRANSLATED = "not translated"
CROSSES, COVERS, OFF_PAGE = "crosses the outline", "covers", "runs off the page"
UNPLACED = {"below_min_font": "below minimum size", "kept_original_no_fit": "doesn't fit, original kept"}
UNDERFILLED = 0.2  # text at its size cap covering less of the bubble than this: a hint to go bigger
LETTERS = "e12t9a8o8i7n7s6h6r6d4l4c3u3m2w2f2g2y2p2b1v1"  # English letters by how often they come (per 100)

# What an edit doesn't change (the agent has it from start_fixes / get_page), or just sent
STATIC = ("kind", "bbox", "ocr", "ocr_alt", "shape", "panel", "detected_as", "source_size", "fits")
STATIC += ("longest_word",)
SENT = ("translation", "speaker")


# --- one region -----------------------------------------------------------------------------------
def problem_of(region: dict, came_out: dict | None = None, dialogue: float | None = None) -> str | None:
    """What needs work ("; " between two). `came_out`: the region's outcome from its last render;
    `dialogue`: the page's dialogue size, at which a shout under its own cap still isn't small."""
    o = came_out or {}
    if not region["translation"]:
        return None if o.get("piece_of") else UNTRANSLATED
    if region["outcome"] in UNPLACED:
        return UNPLACED[region["outcome"]]
    found = [CROSSES] if o.get("crosses") else []
    if o.get("covers"):
        found.append(f"{COVERS} {', '.join(o['covers'])}")
    if o.get("off_page"):
        found.append(OFF_PAGE)
    if broken := bad_breaks(region["translation"]):
        found.append(f"bad break: {', '.join(broken)}")
    size, cap = region.get("font_size"), region.get("max_font")
    if o.get("rewrapped"):
        found.append("line breaks re-wrapped")
    elif region["kind"] == "bubble" and size and cap and size < min(SMALL_TEXT * cap, dialogue or cap):
        found.append(f"{TINY if size < TINY_TEXT * cap else SMALL}: {size:.0f}px of {cap:.0f}px")
    if o.get("quiet"):
        found.append("{}: {}px long, source {}px".format(QUIET, *o["quiet"]))
    return "; ".join(found) or None


def plainly_wrong(problem: str | None) -> str | None:
    """The part of a problem that needs no critic to be rejected."""
    wrong = (*UNPLACED.values(), CROSSES, COVERS, OFF_PAGE)
    return "; ".join(p for p in (problem or "").split("; ") if p.startswith(wrong)) or None


def for_the_words(problem: str | None) -> str | None:
    """A problem without what the letterers solve, not the words: small text and what is `quiet`."""
    return "; ".join(p for p in (problem or "").split("; ") if not p.startswith((SMALL, QUIET))) or None


def hint_of(region: dict, came_out: dict | None = None, has_problem: bool = False) -> str | None:
    """Not a problem, but worth a look: line breaks that cost size (also beside a problem: they may
    be its cause), text on the art past its panel's border, text touching a bubble's edge, short
    text left small in a big bubble."""
    o = came_out or {}
    if o.get("auto_font"):
        return f"without line breaks: {o['auto_font']:.0f}px"
    if has_problem or region["outcome"] != "fit":
        return None
    if o.get("off_panel"):
        return "crosses its panel's border"
    if region["kind"] == "bubble" and region.get("margin") == 0:
        return "touches the edge"
    fill, size, cap = region.get("fill"), region.get("font_size"), region.get("max_font")
    if (
        region["kind"] == "bubble"
        and fill is not None
        and size
        and cap
        and fill < UNDERFILLED
        and size >= cap - 0.5
    ):
        return f"fills {fill:.0%} at full size"
    return None


@lru_cache(maxsize=64)
def _letter_em(font: str, caps: bool, bold: bool) -> float:
    """The average letter's width in a font, in em."""
    files = font_files(font)
    face = ImageFont.truetype(str((bold and files.get("bold")) or files["regular"]), 200)
    counts = [(ch.upper() if caps else ch, int(n)) for ch, n in re.findall(r"([a-z])(\d+)", LETTERS)]
    return sum(face.getlength(ch) * n for ch, n in counts) / sum(n for _, n in counts) / 200


def longest_word(width: float, size: float, style: LetterStyle, font: str) -> int:
    """How many letters of a word fit in `width` px at this size, in the style's font (else `font`)
    and case."""
    return max(1, int(width / (_letter_em(style.font or font, bool(style.caps), bool(style.bold)) * size)))


# --- a page, as tool results show it --------------------------------------------------------------
def agent_region(region: dict, drop: tuple[str, ...] = ()) -> dict:
    """A region as tool results show it: no empty fields, no defaults (the preset a kind takes
    anyway or its own style names, an untranslated region's problem), nothing in `drop`; the list
    order is the reading order."""
    hidden = {"order", *drop}
    preset = region.get("preset")
    if preset in (
        default_preset(region["kind"], region.get("speaker"), region.get("ocr") or ""),
        region.get("style", {}).get("preset"),
    ):
        hidden.add("preset")
    if not region.get("translation"):
        hidden.add("problem")
    return {k: v for k, v in region.items() if v not in (None, "", []) and k not in hidden}


def agent_page(info: dict, full: bool = False, drop: tuple[str, ...] = ()) -> dict:
    """A page as tool results show it. full: every region, the page's size and dialogue size,
    reviews and reports. Otherwise only the regions in `info` (the ones just changed) and, for the
    rest, which are untranslated and which are plainly wrong (an edit can cause that): what only a
    critic can judge was accepted, and named here it gets reworked."""
    out: dict[str, Any] = {
        "page": info["page"],
        "translated": f"{info['translated']}/{info['regions_total']}",
    }
    if full:
        out.update({k: info[k] for k in ("state", "size", "dialogue_font_size")})
        if info["claimed_by"]:
            out["claimed_by"] = info["claimed_by"]
    out["regions"] = [agent_region(r, drop) for r in info["regions"]]
    shown = {r["id"] for r in info["regions"]}
    elsewhere = {rid: problem for rid, problem in info["problems"].items() if rid not in shown}
    if untranslated := [rid for rid, problem in elsewhere.items() if problem == UNTRANSLATED]:
        out["untranslated_elsewhere"] = untranslated
    if wrong := {rid: w for rid, problem in elsewhere.items() if (w := plainly_wrong(problem))}:
        out["problems_elsewhere"] = wrong
    if full and info["reviews"]:
        out["reviews"] = [
            {"by": r["worker"], "verdict": r["verdict"], **({"notes": r["notes"]} if r["notes"] else {})}
            for r in info["reviews"]
        ]
    if full and info["reports"]:
        out["reports"] = [{"by": r["worker"], "text": r["text"]} for r in info["reports"]]
    return out


def words_left(info: dict, links: bool) -> dict:
    """What a page's words still need: the regions untranslated, those whose text doesn't fit or
    comes out tiny; and its linked sentences, when they were set."""
    out: dict[str, Any] = {"translated": f"{info['translated']}/{info['regions_total']}"}
    if untranslated := [rid for rid, problem in info["problems"].items() if problem == UNTRANSLATED]:
        out["untranslated"] = untranslated
    open_problems = {rid: for_the_words(p) for rid, p in info["problems"].items() if p != UNTRANSLATED}
    if problems := {rid: p for rid, p in open_problems.items() if p}:
        out["problems"] = problems
    if links:
        groups = {}
        for r in info["regions"]:
            if r.get("linked_with"):
                group = [r["id"], *r["linked_with"]]
                groups.setdefault(frozenset(group), group)
        out["links"] = list(groups.values())
    return out


# --- the chapter ----------------------------------------------------------------------------------
def script_page(
    info: dict,
    speaker: str | None = None,
    budgets: bool = False,
    source: bool = True,
    flags: Literal["problems", "words", "all"] = "problems",
) -> list[str]:
    """A page as a script: each region in reading order on one line: number, id, [speaker],
    source → translation, and what's wrong with it; a line where a new panel starts. speaker: only
    their lines (none: no page). budgets: each bubble's `~N` (about how many characters fit at full
    size), `~N/W` in a narrow one (W: the longest word that fits on a line). source=False: the
    English alone. flags: the problems, only those the words must solve (not small text, the
    letterers'), or the hints too."""
    rows = info["regions"]
    if speaker is not None:
        rows = [r for r in rows if (r.get("speaker") or "").lower() == speaker.lower()]
        if not rows:
            return []
    lines = [f"## {info['page']} ({info['state']}, {info['translated']}/{info['regions_total']} translated)"]
    panel = None
    for r in rows:
        if speaker is None and r.get("panel") is not None and r["panel"] != panel:
            panel = r["panel"]
            lines.append(f"(panel {panel})")
        kind = " (art)" if r["kind"] == "outside" else f" ({r['shape']})" if r.get("shape") else ""
        line = f"{r['order']}. {r['id']}{kind}"
        if r.get("dismissed"):
            lines.append(f"{line}: dismissed ({r['dismissed']})")
            continue
        if budgets and r.get("fits"):
            line += f" ~{r['fits']}" + (f"/{r['longest_word']}" if r.get("longest_word") else "")
        if r.get("linked_with"):
            line += f" (+{','.join(r['linked_with'])})"
        if r.get("speaker"):
            line += f" [{r['speaker']}]"
        if source:
            line += f" {r['ocr']}" + (f" (or {r['ocr_alt']}?)" if r.get("ocr_alt") else "") + " →"
        line += f" {r['translation'] or '—'}"
        flagged = r.get("problem")
        if flags == "words":
            flagged = for_the_words(flagged)
        elif flags == "all":
            flagged = "; ".join(filter(None, (flagged, r.get("hint"))))
        lines.append(f"{line}   !! {flagged}" if flagged else line)
    return lines


def fixed_page(info: dict, rejected: dict[str, dict], note: str | None) -> list[str]:
    """A page a letterer worked on, as the critic checks it: per rejected region why it was, the text
    now and what is still flagged; and what the letterer said."""
    by_id = {r["id"]: r for r in info["regions"]}
    lines = [f"## {info['page']}"]
    for rid, was in rejected.items():
        r = by_id.get(rid)
        now = ""
        if r:
            text = r["translation"].replace("\n", " / ")
            size = f" ({r['font_size']:.0f}px of {r['max_font']:.0f}px)" if r.get("font_size") else ""
            flagged = "; ".join(filter(None, (r.get("problem"), r.get("hint"))))
            now = f" → now {text}{size}" + (f"   !! {flagged}" if flagged else "")
        lines.append(f"{rid}: rejected: {was['why']}{now}")
    return [*lines, f"letterer: {note}"] if note else lines


def sentences(regions: list[tuple[str, dict]]) -> list[tuple[str, str, str, str]]:
    """(page, ids, source, English) per sentence: linked bubbles together, in reading order, line
    breaks read as spaces, but for those after a hyphen; what the consistency pass checks names and
    terms in."""
    groups: dict[tuple, list[dict]] = {}
    for page, r in regions:
        groups.setdefault((page, frozenset([r["id"], *r.get("linked_with", [])])), []).append(r)
    return [
        (
            page,
            "+".join(r["id"] for r in rs),
            "".join(r["ocr"] for r in rs),
            " ".join(re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "-", " ".join(r["translation"] for r in rs)).split()),
        )
        for (page, _), rs in groups.items()
    ]


def consistency(glossary: list[dict], infos: list[dict]) -> dict:
    """What a consistency pass looks for: glossary terms whose chosen English is missing where the
    source has them, variants of a chosen English (Tortiyanos vs Tortiyano), honorifics left in and
    lines without a speaker."""
    regions = [(info["page"], r) for info in infos for r in info["regions"] if not r.get("dismissed")]
    units = sentences(regions)

    def bare(text: str) -> str:
        return re.sub(r"(?<=\w)-(?=\w)", "", text)

    missing, variants = [], defaultdict(set)
    for e in glossary:
        # hyphens don't count: a term broken over two lines ("disquali-/fied") is the term
        english = re.escape(e["english"].replace("-", ""))
        for page, ids, source, text in units:
            if e["source"] in source and text and not re.search(rf"\b{english}\b", bare(text), re.I):
                missing.append(f"{page} {ids}: source has {e['source']} but not '{e['english']}': {text}")
            for m in re.finditer(rf"\b{english}\w+\b", bare(text), re.I):
                variants[e["english"]].add(f"{m[0]} ({page} {ids})")
    honorific = re.compile(r"\b\w+-(san|kun|chan|sama|senpai|sensei|dono|tan)\b", re.I)
    speakers: dict[str, int] = defaultdict(int)
    for _, r in regions:
        if r.get("speaker"):
            speakers[r["speaker"]] += 1
    return {
        "glossary_missing": missing,
        "variants": {k: sorted(v) for k, v in variants.items()},
        "honorifics": [
            f"{page} {ids}: {m[0]}" for page, ids, _, text in units for m in honorific.finditer(text)
        ],
        "speakers": dict(sorted(speakers.items(), key=lambda kv: -kv[1])),
        "bubbles_without_speaker": [
            f"{page} {r['id']}" for page, r in regions if r["kind"] == "bubble" and not r.get("speaker")
        ],
    }

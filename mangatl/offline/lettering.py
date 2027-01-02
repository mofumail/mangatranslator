"""The lettering put right without anybody looking at it: the studio measures what is wrong with each
text (mangatl.studio.report), every problem has its remedies, and a remedy is kept when the page,
rendered with it, measures better. What no remedy solves goes back to the model for shorter words.

This stands in for the critic and the letterers: the critic's reasons are the problems the studio can
measure, the letterers' moves are `remedies`.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol

from mangatl.common.log import log_message
from mangatl.studio.report import COVERS, CROSSES, OFF_PAGE, QUIET, SMALL, TINY, UNPLACED, UNTRANSLATED

WORKER = "offline"
# What a problem weighs against others: a remedy may trade a big one for a small one. Words nobody can
# read or that hide others can't be published; small text can
UNREADABLE, MISPLACED, TINY_TEXT, QUIET_EFFECT, SMALL_TEXT, OTHER = 100.0, 50.0, 20.0, 12.0, 6.0, 4.0
SCREAM = re.compile(r"([A-Za-z])\1{3,}")  # "GAAAAAH": as long as there is room for
EDGE, PER_STEP = 1.0, 0.05  # a hint; and what every remedy costs, so that the mildest one wins
WORTH = 0.5  # a remedy that gains less than this isn't applied
PAGES_AT_ONCE = 4
SHORT = 7  # letters: a word or two can't be said shorter, only differently
ROOM_PER_TRY = (1.0, 0.85, 0.7)  # of the bubble's room, what shorter words are asked to take
GAP = 4  # px kept between a moved text and what it covered


class Lettered(Protocol):
    """What this needs of a project (mangatl.studio.workspace.StudioProject)."""

    def page(self, page_id: str) -> dict: ...
    def page_info(self, page_id: str) -> dict: ...
    def edit(self, page_id: str, worker: str, *, translations: dict, styles: dict) -> dict: ...
    def try_variants(self, page_id: str, region_id: str, variants: Sequence[dict]) -> list[dict]: ...


@dataclass
class Wordy:
    """A text that needs shorter words: what the model is told of its room."""

    page: str
    region: str
    room: int
    word: int | None


# Shorter wordings for each of these, the n-th time they are asked for
Reword = Callable[[list[Wordy], int], list[list[str]]]


@dataclass
class Report:
    fixed: list[str] = field(default_factory=list)  # "001.jpg r3: small text: ... → padding 2"
    left: dict[str, dict[str, str]] = field(default_factory=dict)  # page → region → problem


# --- judging --------------------------------------------------------------------------------------
def cost(result: dict, others_before: dict[str, str]) -> float:
    """How bad a text came out, its page with it: 0 is fine."""
    total = 0.0
    for problem in (result.get("problem") or "").split("; "):
        if problem in UNPLACED.values():
            total += UNREADABLE
        elif problem.startswith((CROSSES, COVERS, OFF_PAGE)):
            total += MISPLACED
        elif problem.startswith((TINY, SMALL)):
            size, cap = result.get("font_size") or 0, result.get("max_font") or 1
            total += (TINY_TEXT if problem.startswith(TINY) else SMALL_TEXT) * (2 - size / cap)
        elif problem.startswith(QUIET):
            long, source = (int(n) for n in re.findall(r"\d+", problem)[:2])
            total += QUIET_EFFECT * (1 - long / max(source, 1))
        elif problem and problem != UNTRANSLATED:
            total += OTHER
    if result.get("hint") and not result["hint"].startswith("fills"):
        total += EDGE
    return total + MISPLACED * len(set(result.get("others") or {}) - set(others_before))


# --- remedies -------------------------------------------------------------------------------------
def drawn_out(text: str) -> Iterator[str]:
    """A scream that is one word too wide for its bubble, fitted to it as a letterer would: with fewer
    letters, then all of them on lines of their own."""
    runs = [len(found[0]) for found in SCREAM.finditer(text)]
    if not runs or "\n" in text:
        return
    for most in (7, 5, 4, 3, 2):
        if most < max(runs):
            yield SCREAM.sub(lambda found, most=most: found[0][:most], text)
    for wide in (5, 4, 3):
        if wide < max(runs):
            yield "\n".join(line for word in text.split() for line in _in_lines(word, wide))


def remedies(region: dict, outcome: dict, page: dict) -> Iterator[dict[str, Any]]:
    """Style changes that may solve a text's problem, the mildest first. `region`: as page_info tells
    it, `outcome`: its last render's, `page`: its page_info."""
    problem, hint = region.get("problem") or "", region.get("hint") or ""
    size = outcome.get("font_size") or 0
    wide = (page["size"][0] * page["size"][1] / 1e6) ** 0.5  # the studio's margins are for 1 MP
    if region["kind"] == "bubble":
        if problem.startswith((SMALL, TINY, *UNPLACED.values())):
            for padding in (2.0, 1.0):
                yield {"padding": round(padding * wide, 1)}
                yield {"padding": round(padding * wide, 1), "hyphenate": True}
        if CROSSES in problem or hint.startswith("touches"):
            for padding in (6, 9, 13):
                yield {"padding": round(padding * wide, 1)}
            for share in (0.9, 0.8, 0.7):
                yield {"size": max(1, round(share * size))}
        return
    if QUIET in problem:
        yield from _louder(region, page)
    if COVERS in problem or OFF_PAGE in problem or "border" in hint:
        yield from _moved(region, outcome, page, size)
    if problem.startswith(tuple(UNPLACED.values())):
        x1, y1, x2, y2 = region["bbox"]
        for grow in (0.15, 0.3, 0.5):
            dx, dy = grow * (x2 - x1), grow * (y2 - y1)
            yield {"box": _on_page((x1 - dx, y1 - dy, x2 + dx, y2 + dy), page)}


def _in_lines(word: str, wide: int) -> list[str]:
    """A screamed word in even pieces of about `wide` letters, its marks with the last; another whole."""
    scream = re.match(r"\w+", word)
    if not scream or not SCREAM.search(word):
        return [word]
    long = scream.end()
    count = -(-long // wide)
    cuts = [round(long * k / count) for k in range(count)]
    return [word[a:b] for a, b in zip(cuts, [*cuts[1:], len(word)], strict=True)]


def _on_page(box: Sequence[float], page: dict) -> list[int]:
    w, h = page["size"]
    return [max(0, round(box[0])), max(0, round(box[1])), min(w, round(box[2])), min(h, round(box[3]))]


def _louder(region: dict, page: dict) -> Iterator[dict[str, Any]]:
    """An effect as big as it was drawn: along its column, stacked down it, across all of its room."""
    x1, y1, x2, y2 = region["bbox"]
    w, h = x2 - x1, y2 - y1
    big = {"size": max(w, h)}
    if h > w:
        yield {**big, "rotation": 90}
        yield {**big, "layout": "stacked"}
    for grow in (0.0, 0.25, 0.5):
        box = _on_page((x1 - grow * w, y1 - grow * h, x2 + grow * w, y2 + grow * h), page)
        yield {**big, "box": box}
        if h > 1.3 * w:
            yield {**big, "box": box, "rotation": 90}


def _moved(region: dict, outcome: dict, page: dict, size: float) -> Iterator[dict[str, Any]]:
    """The text off what it covers and back on the page: each way by as little as that takes, then
    smaller where it is, then both."""
    x1, y1, x2, y2 = outcome.get("text_box") or region["bbox"]
    covered = set(re.findall(r"r\d+", region.get("problem") or ""))
    others = [r["bbox"] for r in page["regions"] if r["id"] in covered]
    w, h = page["size"]
    ways: set[tuple[float, float]] = set()
    for ox1, oy1, ox2, oy2 in others:
        ways |= {(ox1 - x2 - GAP, 0), (ox2 - x1 + GAP, 0), (0, oy1 - y2 - GAP), (0, oy2 - y1 + GAP)}
    if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
        ways.add((max(0, GAP - x1) - max(0, x2 + GAP - w), max(0, GAP - y1) - max(0, y2 + GAP - h)))
    ways = {(dx, dy) for dx, dy in ways if (dx or dy) and x1 + dx >= 0 and x2 + dx <= w}
    ways = {(dx, dy) for dx, dy in ways if y1 + dy >= 0 and y2 + dy <= h}
    near = sorted(ways, key=lambda way: abs(way[0]) + abs(way[1]))
    ox, oy = (region.get("style") or {}).get("offset") or (0, 0)
    half = [(dx / 2, dy / 2) for dx, dy in near[:2]]
    for dx, dy in near:
        yield {"offset": [round(ox + dx), round(oy + dy)]}
    for share in (0.85, 0.7, 0.55):
        yield {"size": max(1, round(share * size))}
        for dx, dy in half:
            yield {"size": max(1, round(share * size)), "offset": [round(ox + dx), round(oy + dy)]}


# --- the loop -------------------------------------------------------------------------------------
def put_right(
    project: Lettered,
    pages: Sequence[str],
    reword: Reword,
    tries: int,
    tick: Callable[[float, int, str], object] = lambda done, of, now: None,
) -> Report:
    """Every problem on these pages solved as far as it can be: in each round the remedies of every
    flagged text, then shorter words for what still doesn't fit; over when nothing is flagged,
    nothing helps any more, or after `tries` rounds. `tick`: told how many rounds of how many are done,
    and what was solved last."""
    report, waiting = Report(), list(pages)
    for n in range(1, tries + 1):
        changed: set[str] = set()
        wordy: list[Wordy] = []
        with ThreadPoolExecutor(PAGES_AT_ONCE) as pool:
            solved = pool.map(lambda page_id: _remedied(project, page_id), waiting)
            for k, (page_id, fixed) in enumerate(zip(waiting, solved, strict=True), 1):
                tick(n - 1 + k / len(waiting), tries, next(reversed(report.fixed), ""))
                report.fixed += fixed
                changed |= {page_id} if fixed else set()
        for page_id in waiting:
            wordy += _wordy(page_id, project.page_info(page_id), n)
        if wordy:
            for text, wordings in zip(wordy, reword(wordy, n), strict=True):
                if wordings and _reworded(project, text, wordings, report):
                    changed.add(text.page)
        # a text nothing helped may still be worded shorter next time
        waiting = [p for p in waiting if p in changed or any(text.page == p for text in wordy)]
        log_message(f"Lettering, round {n}: {len(changed)} pages changed")
        if not waiting:
            break
    for page_id in pages:
        if left := {rid: p for rid, p in project.page_info(page_id)["problems"].items() if p != UNTRANSLATED}:
            report.left[page_id] = left
    return report


def _flagged(info: dict) -> list[str]:
    """The regions worth a remedy."""
    hints = ("touches", "crosses its panel")
    return [
        r["id"]
        for r in info["regions"]
        if (r.get("problem") and r["problem"] != UNTRANSLATED) or (r.get("hint") or "").startswith(hints)
    ]


def _now(project: Lettered, page_id: str, rid: str) -> dict:
    return project.try_variants(page_id, rid, [{}])[0]


def _remedied(project: Lettered, page_id: str) -> list[str]:
    """What could be solved on a page, each as the report tells it."""
    flagged = _flagged(project.page_info(page_id))
    return [fixed for rid in flagged if (fixed := _remedy(project, page_id, rid))]


def _remedy(project: Lettered, page_id: str, rid: str) -> str | None:
    """Apply the remedy that leaves the least wrong, and say which; None: none helps."""
    info = project.page_info(page_id)
    region = next(r for r in info["regions"] if r["id"] == rid)
    outcome = (project.page(page_id).get("outcomes") or {}).get(rid) or {}
    variants: list[dict[str, Any]] = [{"style": change} for change in remedies(region, outcome, info)]
    if region["kind"] == "bubble" and (region.get("problem") or "").startswith((SMALL, TINY)):
        variants = [*({"text": text} for text in drawn_out(region["translation"])), *variants]
    if not variants:
        return None
    now, *results = project.try_variants(page_id, rid, [{}, *variants])
    costs = [cost(r, now["others"]) + PER_STEP * k for k, r in enumerate(results, 1)]
    best = min(range(len(costs)), key=costs.__getitem__)
    if costs[best] > cost(now, now["others"]) - WORTH:
        return None
    text, style = variants[best].get("text"), variants[best].get("style", {})
    project.edit(
        page_id,
        WORKER,
        translations={rid: text} if text else {},
        styles={rid: style} if style else {},
    )
    told = repr(text) if text else ", ".join(f"{k} {v}" for k, v in style.items())
    return f"{page_id} {rid}: {region.get('problem') or region.get('hint')} → {told}"


def _wordy(page_id: str, info: dict, n: int) -> list[Wordy]:
    """The bubbles whose words have to get shorter: too small to read, or not placed at all."""
    found = []
    for r in info["regions"]:
        if r["kind"] != "bubble" or not (r.get("problem") or "").startswith((TINY, *UNPLACED.values())):
            continue
        if sum(map(str.isalnum, r["translation"])) < SHORT:
            continue
        share = ROOM_PER_TRY[min(n, len(ROOM_PER_TRY)) - 1]
        room = max(4, round(share * min(r.get("fits") or 99, len(r["translation"]))))
        found.append(Wordy(page_id, r["id"], room, r.get("longest_word")))
    return found


def _reworded(project: Lettered, text: Wordy, wordings: list[str], report: Report) -> bool:
    """Take the first wording (they come longest first) that solves it, else the one that comes out
    best, if that is better than now."""
    now = _now(project, text.page, text.region)
    wordings = sorted(wordings, key=len, reverse=True)
    results = project.try_variants(text.page, text.region, [{"text": wording} for wording in wordings])
    costs = [cost(r, now["others"]) + PER_STEP * k for k, r in enumerate(results)]
    best = min(range(len(costs)), key=costs.__getitem__)
    if costs[best] > cost(now, now["others"]) - WORTH:
        return False
    project.edit(text.page, WORKER, translations={text.region: wordings[best]}, styles={})
    report.fixed.append(f"{text.page} {text.region}: {now.get('problem')} → {wordings[best]!r}")
    return True

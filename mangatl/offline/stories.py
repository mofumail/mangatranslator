"""Which stories a folder has. Some are collections: a hundred stories of eight pages, each with people and
words of its own. Translated as one they would share a cast of hundreds, and every question would carry
the notes of all the stories before it; so each story gets its own (mangatl.offline.run).

The model looks at contact sheets and says which pages seem to begin another story, each page on two
sheets; then at the pages before and after each of these, closer. A missed one costs less than a false
one: of two short stories taken for one the English stands, though lines may be given to the other's people,
but the second half of a story that is cut in two knows nothing of the first. On the sheets every chapter's title page begins a story, so the closer look
decides, which asks for the people first; and a few pages are never a story of their own.

What was found is written to a file the user can correct (`write`, `read`)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from mangatl.common.log import log_message
from mangatl.offline.llm import BadAnswer, Tick, together
from mangatl.offline.script import TEXT, Asks, object_of, prompt

ONE_STORY = 24  # pages: a folder of no more is one chapter, whatever is in it (run.MEET_PAGES)
SHEET, COLS = 12, 4  # pages on a contact sheet: at 6 in a row faces are too small to tell people apart
PAGE_W, PAGE_H, LABEL_H, GAP = 386, 540, 38, 8  # px: a sheet is as wide as the model sees
CLOSER = 4  # pages before and after a border, looked at closer (with 8 it found fewer: 41 of 56, not 48)
NEAR = 2  # pages: a cover this near to a story's beginning is no border of its own
SMALL = 4  # fewer pages than this are part of the story after them
KEPT = 300  # thumbnails in memory: 0.6 MB each

GOES_ON, BEGINS, BETWEEN, NONE = "goes on", "begins", "between", "none"

HEADER = """\
# The stories of this folder, each by its first page. Every story is translated by itself, with people and
# terms of its own. To correct it, add pages or take some out, and go on with the run (offline.py --resume):
# only the stories that changed are done again. A new run into this folder goes by this file too; delete it
# to have them looked for again.
"""


# --- the file -------------------------------------------------------------------------------------
def write(path: Path, firsts: Sequence[str]) -> None:
    path.write_text(HEADER + "\n".join(firsts) + "\n")


def read(path: Path, pages: Sequence[str]) -> list[str]:
    """The first pages a file names. ValueError when it names one that isn't there."""
    lines = (line.strip() for line in path.read_text().splitlines())
    firsts = [line for line in lines if line in pages or (line and not line.startswith("#"))]
    if unknown := [page for page in firsts if page not in pages]:
        raise ValueError(
            f"{path} names pages that aren't in the folder: {', '.join(unknown)}; correct or delete it"
        )
    return firsts


def cut(pages: Sequence[str], firsts: Sequence[str]) -> list[list[str]]:
    """The pages of each story. What comes before the first of `firsts` is a story too."""
    stories: list[list[str]] = []
    for page in pages:
        if page in firsts or not stories:
            stories.append([])
        stories[-1].append(page)
    return stories


# --- finding them ---------------------------------------------------------------------------------
def find(
    llm: Asks, pages: Sequence[str], picture: Callable[[str], Image.Image], tick: Tick | None = None
) -> list[str]:
    """The pages that begin a story, the first one among them."""
    folders = [k for k in range(1, len(pages)) if _folder(pages[k]) != _folder(pages[k - 1])]
    if len(pages) <= ONE_STORY and not folders:
        return list(pages[:1])

    @lru_cache(KEPT)
    def thumb(k: int) -> Image.Image:
        page = picture(pages[k])
        page.thumbnail((PAGE_W, PAGE_H))
        out = Image.new("RGB", (PAGE_W, PAGE_H + LABEL_H), (40, 40, 40))
        out.paste(page, ((PAGE_W - page.width) // 2, LABEL_H))
        ImageDraw.Draw(out).text((6, 2), _name(k), fill="yellow", font=ImageFont.load_default(30))
        return out

    def sheet(ks: Sequence[int]) -> Image.Image:
        rows = -(-len(ks) // COLS)
        out = Image.new("RGB", (COLS * (PAGE_W + GAP) - GAP, rows * (PAGE_H + LABEL_H + GAP) - GAP))
        for n, k in enumerate(ks):
            out.paste(thumb(k), (n % COLS * (PAGE_W + GAP), n // COLS * (PAGE_H + LABEL_H + GAP)))
        return out

    def seen(ks: list[int]) -> dict[int, str]:
        about = object_of(shows=TEXT, **{"is": _one_of(GOES_ON, BEGINS, BETWEEN)})
        question = f"The pages {', '.join(map(_name, ks))}"
        shape = object_of(**{_name(k): about for k in ks})
        try:
            answer = llm.ask(prompt("stories"), question, shape, [sheet(ks)], max_tokens=200 + 50 * len(ks))
        except BadAnswer as e:  # (its pages are on another sheet too)
            log_message(f"Stories on {pages[ks[0]]} to {pages[ks[-1]]}: {e}", warn=True)
            return {}
        return {k: answer[_name(k)]["is"] for k in ks[1:]}  # (the first has nothing before it)

    votes: dict[int, list[str]] = {}
    for said in together(seen, _sheets(len(pages)), tick):
        for k, vote in said.items():
            votes.setdefault(k, []).append(vote)
    maybe = candidates(votes, folders)
    borders = [0, *maybe, len(pages)]

    def closer(k: int) -> int | None:
        """Where the other story begins, if there is one."""
        n = borders.index(k)
        before = list(range(max(borders[n - 1], k - CLOSER), k))
        after = list(range(k, min(borders[n + 1], k + CLOSER)))
        where: dict[str, int | None] = {_name(j): j for j in [*before[1:], *after]} | {NONE: None}
        shape = object_of(first_pages=TEXT, last_pages=TEXT, same=TEXT, begins=_one_of(*where))
        question = (
            f"First image: {', '.join(map(_name, before))}. Last image: {', '.join(map(_name, after))}."
        )
        try:
            images = [sheet(before), sheet(after)]
            return where[llm.ask(prompt("border"), question, shape, images, max_tokens=500)["begins"]]
        except BadAnswer as e:
            log_message(f"Whether a story begins at {pages[k]}: {e}", warn=True)
            return None

    found = {k for k in together(closer, maybe) if k is not None}
    return [pages[k] for k in grouped(sorted({0, *found}), len(pages))]


def _folder(page: str) -> PurePosixPath:
    return PurePosixPath(page).parent


def _name(k: int) -> str:
    return f"p{k + 1}"


def _one_of(*words: str) -> dict[str, Any]:
    return {"type": "string", "enum": list(words)}


def _sheets(count: int) -> list[list[int]]:
    """The pages of each sheet: every page but the first is on two with the page before it."""
    half = SHEET // 2
    sheets = [[k for k in range(a, a + SHEET) if 0 <= k < count] for a in range(-half, count, half)]
    return [ks for ks in sheets if len(ks) > 1]


def candidates(votes: dict[int, list[str]], folders: Sequence[int] = ()) -> list[int]:
    """The pages to look at closer: those that seemed to begin a story on one of their sheets (of two in
    a row, the one that did on more), the first of a folder (`folders`: it may be a story, or the next
    chapter of one), and a cover or an advert with none of these near, as a story may come after it."""
    begins = {k: cast.count(BEGINS) for k, cast in votes.items()} | dict.fromkeys(folders, 3)
    found = {k for k, n in begins.items() if n and n > begins.get(k - 1, 0) and n >= begins.get(k + 1, 0)}
    for k, cast in votes.items():
        lone = set(cast) == {BETWEEN} and BETWEEN not in votes.get(k - 1, [])
        if lone and not found & set(range(k - NEAR, k + NEAR + 1)):
            found.add(k)
    return sorted(found)


def grouped(starts: list[int], count: int) -> list[int]:
    """Without stories of a few pages: a first picture goes with the title page after it, gags of two
    pages with the next, and what is left at the end with the last story."""
    kept = [0]
    for start in starts:
        if start - kept[-1] >= SMALL:
            kept.append(start)
    return kept[:-1] if len(kept) > 1 and count - kept[-1] < SMALL else kept

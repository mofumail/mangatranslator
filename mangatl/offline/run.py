"""A folder of pages translated from start to finish with no agent: the studio drafts and letters, a
local model writes the English, rules decide what is good enough.

    draft      the studio's: detect, clean, read, size (mangatl.studio.workspace)
    stories    where a collection's stories begin (mangatl.offline.stories); a chapter is one
    meet       the model sees the whole story: who is in it, by looks
    look       each page: what happens, who of them speaks, what each text is; doubtful reads close up
    notes      the story, the people and their voices, the glossary; then the script proofread with them
    translate  page after page, refused lines again with the reason (mangatl.offline.words)
    edit       the English as a whole, where it reads stiff
    letter     every problem the studio measures, remedied or reworded (mangatl.offline.lettering)

Nothing the model is told goes from one story to another: each has its own people, notes and terms, so
the last of a hundred is translated as well as the first. They are asked about side by side.

What the model wrote is kept beside the project (offline/, a file per story) after every step, in the
folder of the run (mangatl.offline.runs), so one that was stopped goes on where it was. The project is an
ordinary one: `studio.py --workspace offline_data/<run>` opens it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from itertools import batched, groupby
from pathlib import Path
from typing import Any

from PIL import Image

from mangatl.common.log import log_message
from mangatl.engine import Engine
from mangatl.ocr.read import FAILED, SKIPPED
from mangatl.offline import script, stories
from mangatl.offline.lettering import WORKER, Report, Wordy, put_right
from mangatl.offline.llm import BadAnswer, Llm, together
from mangatl.offline.progress import Progress, Step
from mangatl.offline.runs import keep
from mangatl.offline.words import Line, letters, wordless
from mangatl.studio.images import MAX_VIEW_REGIONS, closeups, contact_sheet
from mangatl.studio.workspace import Studio, StudioProject

STORIES = "stories.txt"  # in the output folder
DRAFT_LOOK_S = 0.25  # how often the draft is asked how far it is
NOTES_PARTS = 3  # noted, proofread, speakers
SHORTEN_AT_ONCE = 20  # lines that need shorter words, in one question
FALSE_LETTERS = 3  # a detection the model sees no text in is dropped only when this little was read
LOOK_AT_ONCE = 8  # pages (four are answered at a time: llm.AT_ONCE)
BEFORE_LINES = 5  # of the page before, told when looking at the next
SPREAD, SPREAD_H = 3, 1100  # pages on an image when the chapter is looked through, and their height
MEET_PAGES = 24  # looked through at once
LETTER_AT_ONCE = 4
LOUD_SOURCE = 1.15  # of the page's lettering: a shout drawn smaller than this isn't lettered as one


@dataclass
class Done:
    """What a run has of a story so far, as its file keeps it."""

    path: Path
    cast: dict[str, str] = field(default_factory=dict)
    scenes: dict[str, str] = field(default_factory=dict)  # of the pages looked at
    notes: dict[str, Any] = field(default_factory=dict)
    lines: dict[str, dict[str, dict]] = field(default_factory=dict)  # page → region → kind, speaker, ...
    translated: list[str] = field(default_factory=list)  # pages
    edited: bool = False

    @classmethod
    def load(cls, folder: Path, pages: Sequence[str]) -> Done:
        """Of the story with these pages. One cut otherwise is another story."""
        path = folder / f"{hashlib.sha1('\n'.join(pages).encode()).hexdigest()[:16]}.json"
        return cls(path, **json.loads(path.read_text())) if path.exists() else cls(path)

    def save(self, lines: Sequence[Line]) -> None:
        for line in lines:
            kept = {k: getattr(line, k) for k in ("source", "alt", "kind", "speaker", "means", "english")}
            self.lines.setdefault(line.page, {})[line.region] = kept
        self.path.parent.mkdir(exist_ok=True)
        keep(self.path, {k: v for k, v in asdict(self).items() if k != "path"})

    def forget(self, step: str) -> None:
        """Drop what was made after `step`: it was made from something that changed."""
        steps = ("look", "notes", "translate", "edit")
        after = steps[steps.index(step) + 1 :]
        if "notes" in after:
            self.notes = {}
        if "translate" in after:
            self.translated = []
        self.edited = False


@dataclass
class Story:
    pages: list[str]
    lines: list[Line]
    done: Done

    def on(self, page_id: str) -> list[Line]:
        return [line for line in self.lines if line.page == page_id]

    @property
    def said(self) -> list[Line]:
        return [line for line in self.lines if said(line)]

    @property
    def span(self) -> str:
        return f"{self.pages[0]} to {self.pages[-1]}"


def translate_folder(
    source: Path,
    output: Path,
    workspace: Path,
    engine: Engine,
    llm: Llm,
    *,
    overrides: Sequence[str] = (),
    tries: int = 3,
    known: dict[str, Any] | None = None,
    progress: Progress,
) -> dict[str, Any]:
    """Every page of `source`, translated, into `output` (the same names, as PNG). `workspace`: where the
    work is kept, and gone on with. `known`: names and terms settled before (script.take_notes). Returns
    what was done and what is left."""
    studio = Studio(engine, workspace, overrides)
    project = studio.open(source)
    if not project.files:
        raise ValueError(f"no page images in {source}")
    progress.title = f"{source.name}, {len(project.files)} pages"
    llm.warm()
    with progress.step("draft", len(project.files), len(_files(project)), hears=True) as step:
        _draft(project, step)
        engine.release()  # the card is the language model's from here on
    pages = [p for p in project.pages if project.is_drafted(p)]

    def so_far(pages_of: Callable[[Story], int]) -> int:
        return sum(map(pages_of, them))

    with ExitStack() as running:
        with progress.step("start the model", hears=True):
            running.enter_context(llm)
        with progress.step("stories", counted=False) as step:
            them = _stories(llm, project, pages, output / STORIES, step)
        many = len(them) > 1  # (of one story it can't be told how many pages of it are noted or edited)
        progress.title += f", {len(them)} stories" if many else ""
        with progress.step("meet", len(pages) if many else None) as step:
            _meet(llm, project, them, step)
        with progress.step("look", len(pages), so_far(lambda story: len(story.done.scenes))) as step:
            _look(llm, project, them, step)
        noted = so_far(lambda story: len(story.pages) if story.done.notes else 0)
        with progress.step("notes", len(pages), noted, counted=many) as step:
            _notes(llm, project, them, known or {}, step)
        with progress.step("translate", len(pages), so_far(lambda story: len(story.done.translated))) as step:
            _translate(llm, them, tries, step)
        edited = so_far(lambda story: len(story.pages) if story.done.edited else 0)
        with progress.step("edit", len(pages), edited, counted=many) as step:
            _edit(llm, them, step)
        with progress.step("letter", len(pages)) as step:
            letter(project, [line for story in them for line in story.lines], step)
        with progress.step("put right", tries, counted=False) as step:
            report = _put_right(llm, project, them, tries, step)
    return {
        "pages": finish(project, output),
        "notes": names_and_terms(them),
        "stories": [story.span for story in them],
        "errors": {
            f: project.meta["pages"][f].get("error") for f in project.files if f not in _files(project)
        },
        "fixed": report.fixed,
        "left": report.left,
        "blank": [
            f"{line.page} {line.region}: {line.source}"
            for story in them
            for line in story.lines
            if _unsaid(line)
        ],
        "seconds": progress.seconds(),
    }


def names_and_terms(them: Sequence[Story]) -> dict[str, list[dict[str, Any]]]:
    """Of every story, and which of them each is of when there are several."""
    return {
        kind: [
            {**entry, **({"story": story.span} if len(them) > 1 else {})}
            for story in them
            for entry in story.done.notes[kind]
        ]
        for kind in ("people", "terms")
    }


# --- the steps ------------------------------------------------------------------------------------
def read_lines(project: StudioProject, pages: Sequence[str], done: Done) -> list[Line]:
    """Every region of the pages in reading order, with what the model said of it before."""
    lines = []
    for page_id in pages:
        for r in project.page_info(page_id)["regions"]:
            line = Line(
                page_id,
                r["id"],
                r["ocr"],
                art=r["kind"] == "outside",
                alt=r.get("ocr_alt"),
                room=r.get("fits"),
                word=r.get("longest_word"),
                panel=r.get("panel"),
            )
            for name, value in done.lines.get(page_id, {}).get(r["id"], {}).items():
                setattr(line, name, value)
            lines.append(line)
    return lines


def _draft(project: StudioProject, step: Step) -> None:
    """The studio's draft, file after file."""
    project.start_draft(None, redo=False)
    at = None
    while project.job is not None and project.job.active:
        project.wait_draft(DRAFT_LOOK_S)
        states = {f: project.meta["pages"][f].get("draft") for f in project.files}
        step.done = sum(state in ("drafted", "error") for state in states.values())
        file = next((f for f, state in states.items() if state == "drafting"), None)
        if file != at:  # (then what the studio tells of it, which step.now gets from the log)
            at, step.now = file, file or ""


def _stories(llm: Llm, project: StudioProject, pages: Sequence[str], file: Path, step: Step) -> list[Story]:
    """The stories of the folder: those its file names, or else those that the model finds."""
    step.now, told = "which pages begin another story", file.exists()
    if told:
        firsts = stories.read(file, project.pages)
    elif llm.sees:
        firsts = stories.find(llm, pages, lambda page_id: project.image(page_id, "original"), step.at)
    else:
        firsts = list(pages[:1])
        if len(pages) > stories.ONE_STORY:
            log_message(f"This model can't see: if there are several stories, name them in {file}", warn=True)
    if not told and len(pages) > stories.ONE_STORY:
        stories.write(file, firsts)
    drafted, them = set(pages), []
    for cut in stories.cut(project.pages, firsts):
        if mine := [page_id for page_id in cut if page_id in drafted]:
            done = Done.load(project.dir / "offline", mine)
            them.append(Story(mine, read_lines(project, mine, done), done))
    log_message(f"Stories: {', '.join(story.span for story in them)}")
    step.result = (f"{len(them)} stories" if len(them) > 1 else "one") + (f", by {file.name}" if told else "")
    return them


def _meet(llm: Llm, project: StudioProject, them: Sequence[Story], step: Step) -> None:
    """Who is in each story, seen a section at a time."""

    def one(story: Story) -> None:
        pages, done = story.pages, story.done
        if not done.cast and llm.sees:
            for k in range(0, len(pages), MEET_PAGES):
                part = pages[k : k + MEET_PAGES]
                step.now = f"{part[0]} to {part[-1]}, side by side"
                images = [spread(project, part[n : n + SPREAD]) for n in range(0, len(part), SPREAD)]
                try:
                    script.meet(llm, images, [line for line in story.said if line.page in part], done.cast)
                except BadAnswer as e:
                    log_message(f"Who is on {part[0]} to {part[-1]}: {e}", warn=True)
            done.save([])
        step.add(pages=len(pages))

    together(one, them)
    step.result = f"{sum(len(story.done.cast) for story in them)} seen"


def spread(project: StudioProject, pages: Sequence[str]) -> Image.Image:
    """Pages side by side from right to left, as they are read."""
    images = [contact_sheet(project, [page_id], "original", per_image=1)[0] for page_id in pages]
    images = [image.resize((round(image.width * SPREAD_H / image.height), SPREAD_H)) for image in images]
    sheet = Image.new("RGB", (x := sum(image.width for image in images), SPREAD_H))
    for image in images:
        x -= image.width
        sheet.paste(image, (x, 0))
    return sheet


def _look(llm: Llm, project: StudioProject, them: Sequence[Story], step: Step) -> None:
    """The pages looked at, LOOK_AT_ONCE side by side."""

    def one(at: tuple[Story, str]) -> str:
        story, page_id = at
        k, lines, scene = story.pages.index(page_id), story.on(page_id), ""
        before = [line for line in story.on(story.pages[k - 1]) if said(line)][-BEFORE_LINES:] if k else []
        try:
            image = contact_sheet(project, [page_id], "original", per_image=1)[0]
            scene = script.look(llm, image, lines, story.done.cast, before)
            _read_again(llm, project, page_id, lines, scene)
        except BadAnswer as e:  # (its lines are translated as read, their speakers unknown)
            log_message(f"Looking at {page_id}: {e}", warn=True)
        step.add(f"{page_id}: {scene}")
        return scene

    todo = [(story, p) for story in them for p in story.pages if p not in story.done.scenes]
    for part in batched(todo, LOOK_AT_ONCE):
        step.now = f"{part[0][1]} to {part[-1][1]}"
        scenes = together(one, part)
        for (story, page_id), scene in zip(part, scenes, strict=True):
            story.done.scenes[page_id] = scene
            script.word_effects(story.on(page_id))
            log_message(f"Looked at {page_id}: {scene}")
            story.done.forget("look")
            story.done.save(story.on(page_id))
    for story in them:
        story.done.scenes = {p: story.done.scenes[p] for p in story.pages}


def _read_again(llm: Llm, project: StudioProject, page_id: str, lines: list[Line], scene: str) -> None:
    """A closer look at the texts of a page that may be misread."""
    doubted = [line for line in lines if said(line, all_of_it=True) and script.doubtful(line)]
    if not llm.sees:
        return
    for k in range(0, len(doubted), MAX_VIEW_REGIONS):
        part = doubted[k : k + MAX_VIEW_REGIONS]
        image = closeups(project, [(page_id, line.region) for line in part], ("original",))[0]
        script.read_close(llm, image, part, scene)


def _notes(
    llm: Llm, project: StudioProject, them: Sequence[Story], known: dict[str, Any], step: Step
) -> None:
    def one(story: Story) -> None:
        done, told, part = story.done, story.said, len(story.pages) / NOTES_PARTS
        if done.notes:
            return
        step.now = f"{story.span}: the story, the people, the names and terms"
        done.notes = script.take_notes(llm, told, done.scenes, done.cast, known)
        done.forget("notes")
        script.name_speakers(story.lines, done.notes["people"])
        step.add(f"{story.span}: reading the Japanese through for misread letters", part)
        changed = script.proofread(llm, told, done.scenes, done.notes)
        step.add(f"{story.span}: who says each line, by its words", part)
        for change in [*changed, *script.who_says(llm, told, done.notes)]:
            log_message(f"Corrected {change}")
        done.save(story.lines)
        step.add(pages=part)

    together(one, them)
    notes = names_and_terms(them)
    step.result = f"{len(notes['people'])} people, {len(notes['terms'])} terms"
    texts = [(story.span, script.notes_text(story.done.notes, None)) for story in them]
    told = [f"# {span}\n{text}" if len(them) > 1 else text for span, text in texts]
    project.update_notes("\n\n".join(told), "replace")
    project.set_glossary(agreed(story.done.notes for story in them), replace=True)


def agreed(notes: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    """The glossary of the whole project, for the studio's checks: without what two stories call by
    different names."""
    entries = [entry for of in notes for entry in script.glossary(of)]
    english: dict[str, set[str]] = {}
    for entry in entries:
        english.setdefault(entry["source"], set()).add(entry["english"])
    return [entry for entry in entries if len(english[entry["source"]]) == 1]


def _translate(llm: Llm, them: Sequence[Story], tries: int, step: Step) -> None:
    def one(story: Story) -> None:
        lines, done = story.lines, story.done
        todo = [line for line in lines if line.page not in done.translated]
        for line in todo:
            if line.kind != "sound":  # (those have theirs from the table)
                line.english = ""
        wanted = [line for line in todo if said(line)]
        for batch in script.translate(llm, lines, done.scenes, done.notes, tries, todo=wanted):
            # a page is done with its last line (a page of many is translated in parts)
            before = len(done.translated)
            done.translated = [p for p in done.scenes if p in done.translated or _all_said(lines, p)]
            done.edited = False
            done.save(batch)
            step.add(f"{batch[-1].page}: {batch[-1].english}", len(done.translated) - before)
        step.add(pages=len(done.scenes) - len(done.translated))
        done.translated = list(done.scenes)
        done.save(lines)

    together(one, them)


def _edit(llm: Llm, them: Sequence[Story], step: Step) -> None:
    def one(story: Story) -> int:
        done, pages = story.done, len(story.pages)
        if done.edited:
            return 0
        step.now = f"{story.span}: reading the English as a whole"
        rewritten = script.edit(
            llm, story.lines, done.scenes, done.notes, lambda _, of: step.add(pages=pages / of)
        )
        for line, was, why in rewritten:
            log_message(f"Edited {line.page} {line.region}: {was!r} → {line.english!r} ({why})")
        done.edited = True
        done.save(story.lines)
        return len(rewritten)

    step.result = f"{sum(together(one, them))} lines rewritten"


def said(line: Line, all_of_it: bool = False) -> bool:
    """Whether a region is the model's to put into words (all_of_it: those it sees no text in too)."""
    return line.source not in (FAILED, SKIPPED) and (all_of_it or not _false(line))


def _all_said(lines: list[Line], page: str) -> bool:
    return all(line.english or not said(line) for line in lines if line.page == page)


def _unsaid(line: Line) -> bool:
    return not line.english and line.source != SKIPPED and not _false(line)


def _false(line: Line) -> bool:
    """A detection on the art that is no text: the model sees none there, and hardly any was read."""
    return line.kind == "nothing" and line.art and letters(line.source) <= FALSE_LETTERS


def letter(project: StudioProject, lines: Sequence[Line], step: Step) -> None:
    """The script put on the pages: speakers, dismissals, English and presets, a render per page."""
    pages: dict[str, list[Line]] = {}
    for line in lines:
        pages.setdefault(line.page, []).append(line)

    def one(page_id: str) -> None:
        mine = pages[page_id]
        by_id = {r["id"]: r for r in project.page_info(page_id)["regions"]}
        project.edit(
            page_id,
            WORKER,
            translations={line.region: line.english for line in mine},
            styles={line.region: style for line in mine if (style := style_of(line, by_id[line.region]))},
            regions={
                line.region: {
                    # speech drawn on the art is lettered as such when it has a speaker
                    "speaker": line.speaker or ("?" if line.spoken and line.art else ""),
                    "dismissed": "no text there" if _false(line) else "",
                    **({"source": line.source} if line.source != by_id[line.region]["ocr"] else {}),
                }
                for line in mine
            },
        )
        step.add(page_id)

    with ThreadPoolExecutor(LETTER_AT_ONCE) as pool:
        list(pool.map(one, pages))


def style_of(line: Line, region: dict) -> dict[str, Any] | None:
    """The preset a text's kind calls for. A shout that was drawn big is set as big as it was drawn by
    the studio and only needs the weight; one in ordinary lettering is ordinary speech, whatever its
    exclamation marks say."""
    loud = region.get("source_size") or 1.0
    if line.kind == "shout":
        if loud >= 1.4:
            return {"preset": "dialogue", "bold": True}
        return {"preset": "shout"} if region.get("shape") == "spiky" or loud >= LOUD_SOURCE else None
    if line.kind == "thought" or (line.kind == "whisper" and loud < LOUD_SOURCE):
        return {"preset": line.kind}
    if line.kind in ("narration", "print"):
        return {"preset": "narration"}
    return {"preset": "sfx"} if line.kind == "sound" and not line.art and not wordless(line.source) else None


def _put_right(llm: Llm, project: StudioProject, them: Sequence[Story], tries: int, step: Step) -> Report:
    at = {(line.page, line.region): line for story in them for line in story.lines}
    of = {page_id: k for k, story in enumerate(them) for page_id in story.pages}

    def reword(wordy: list[Wordy], n: int) -> list[list[str]]:
        for page_id in {text.page for text in wordy}:  # what the last round changed
            for r in project.page_info(page_id)["regions"]:
                at[page_id, r["id"]].english = r["translation"]

        def shorter(asked: tuple[Story, tuple[Wordy, ...]]) -> list[list[str]]:
            story, texts = asked
            wanted = [(at[text.page, text.region], text.room, text.word) for text in texts]
            return script.shorter(llm, wanted, story.lines, story.done.notes, n)

        by_story = groupby(wordy, key=lambda text: of[text.page])  # (they come in the pages' order)
        questions = [(them[k], texts) for k, mine in by_story for texts in batched(mine, SHORTEN_AT_ONCE)]
        return [wordings for answer in together(shorter, questions) for wordings in answer]

    report = put_right(project, [p for story in them for p in story.pages], reword, tries, step.at)
    left = sum(len(regions) for regions in report.left.values())
    step.result = f"{len(report.fixed)} fixed, {left} left"
    return report


# --- the output -----------------------------------------------------------------------------------
def _files(project: StudioProject) -> list[str]:
    return [f for f in project.files if project.meta["pages"][f].get("draft") == "drafted"]


def finish(project: StudioProject, output: Path) -> list[str]:
    """The finished pages in the output folder, under their own names; the script beside them."""
    written = []
    for file in _files(project):
        target = output / Path(file).with_suffix(".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(project.output_path(file), target)
        written.append(str(target))
    (output / "script.md").write_text(f"# {project.folder.name}\n\n{project.script()}\n")
    return written

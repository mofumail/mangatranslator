"""A folder of pages translated from start to finish with no agent: the studio drafts and letters, a
local model writes the English, rules decide what is good enough.

    draft      the studio's: detect, clean, read, size (mangatl.studio.workspace)
    meet       the model sees the whole chapter: who is in it, by looks
    look       each page: what happens, who of them speaks, what each text is; doubtful reads close up
    notes      the story, the people and their voices, the glossary; then the script proofread with them
    translate  page after page, refused lines again with the reason (mangatl.offline.words)
    edit       the English as a whole, where it reads stiff
    letter     every problem the studio measures, remedied or reworded (mangatl.offline.lettering)

What the model wrote is kept beside the project (offline.json) after every step, so a run that was
stopped goes on where it was. The project is an ordinary one: `studio.py --workspace <output>/.mangatl`
opens it.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from mangatl.common.log import log_message
from mangatl.engine import Engine
from mangatl.ocr.read import FAILED, SKIPPED
from mangatl.offline import script
from mangatl.offline.lettering import WORKER, Report, Wordy, put_right
from mangatl.offline.llm import BadAnswer, Llm, together
from mangatl.offline.progress import Progress, Step
from mangatl.offline.words import Line, letters, wordless
from mangatl.studio.images import MAX_VIEW_REGIONS, closeups, contact_sheet
from mangatl.studio.workspace import Studio, StudioProject

WORKSPACE = ".mangatl"  # in the output folder
DRAFT_LOOK_S = 0.25  # how often the draft is asked how far it is
NOTES_PARTS = 3  # noted, proofread, speakers
FALSE_LETTERS = 3  # a detection the model sees no text in is dropped only when this little was read
LOOK_AT_ONCE = 8  # pages (four are answered at a time: llm.AT_ONCE)
BEFORE_LINES = 5  # of the page before, told when looking at the next
SPREAD, SPREAD_H = 3, 1100  # pages on an image when the chapter is looked through, and their height
MEET_PAGES = 24  # looked through at once
LETTER_AT_ONCE = 4
LOUD_SOURCE = 1.15  # of the page's lettering: a shout drawn smaller than this isn't lettered as one


@dataclass
class Done:
    """What a run has so far, as offline.json keeps it."""

    path: Path
    cast: dict[str, str] = field(default_factory=dict)
    scenes: dict[str, str] = field(default_factory=dict)  # of the pages looked at
    notes: dict[str, Any] = field(default_factory=dict)
    lines: dict[str, dict[str, dict]] = field(default_factory=dict)  # page → region → kind, speaker, ...
    translated: list[str] = field(default_factory=list)  # pages
    edited: bool = False

    @classmethod
    def load(cls, path: Path) -> Done:
        return cls(path, **json.loads(path.read_text())) if path.exists() else cls(path)

    def save(self, lines: Sequence[Line]) -> None:
        for line in lines:
            kept = {k: getattr(line, k) for k in ("source", "alt", "kind", "speaker", "means", "english")}
            self.lines.setdefault(line.page, {})[line.region] = kept
        told = {k: v for k, v in asdict(self).items() if k != "path"}
        part = self.path.with_suffix(".tmp")
        part.write_text(json.dumps(told, ensure_ascii=False, indent=1))
        part.replace(self.path)

    def forget(self, step: str) -> None:
        """Drop what was made after `step`: it was made from something that changed."""
        steps = ("look", "notes", "translate", "edit")
        after = steps[steps.index(step) + 1 :]
        if "notes" in after:
            self.notes = {}
        if "translate" in after:
            self.translated = []
        self.edited = False


def translate_folder(
    source: Path,
    output: Path,
    engine: Engine,
    llm: Llm,
    *,
    overrides: Sequence[str] = (),
    tries: int = 3,
    known: dict[str, Any] | None = None,
    progress: Progress,
) -> dict[str, Any]:
    """Every page of `source`, translated, into `output` (the same names, as PNG). `known`: names and
    terms settled before (script.take_notes). Returns what was done and what is left."""
    studio = Studio(engine, output / WORKSPACE, overrides)
    project = studio.open(source)
    if not project.files:
        raise ValueError(f"no page images in {source}")
    progress.title = f"{source.name}, {len(project.files)} pages"
    llm.warm()
    with progress.step("draft", len(project.files), len(_files(project)), hears=True) as step:
        _draft(project, step)
        engine.release()  # the card is the language model's from here on
    pages = [p for p in project.pages if project.is_drafted(p)]

    done = Done.load(project.dir / "offline.json")
    lines = read_lines(project, pages, done)
    with ExitStack() as running:
        with progress.step("start the model", hears=True):
            running.enter_context(llm)
        with progress.step("meet") as step:
            _meet(llm, project, pages, lines, done, step)
        with progress.step("look", len(pages), len(done.scenes)) as step:
            _look(llm, project, pages, lines, done, step)
        with progress.step("notes", NOTES_PARTS, NOTES_PARTS if done.notes else 0, counted=False) as step:
            _notes(llm, project, lines, done, known or {}, step)
        with progress.step("translate", len(pages), len(done.translated)) as step:
            _translate(llm, pages, lines, done, tries, step)
        with progress.step("edit", 1, int(done.edited), counted=False) as step:
            _edit(llm, lines, done, step)
        with progress.step("letter", len(pages)) as step:
            letter(project, lines, step)
        with progress.step("put right", tries, counted=False) as step:
            report = _put_right(llm, project, pages, lines, done, tries, step)
    return {
        "pages": finish(project, output),
        "notes": {k: done.notes[k] for k in ("people", "terms")},
        "errors": {
            f: project.meta["pages"][f].get("error") for f in project.files if f not in _files(project)
        },
        "fixed": report.fixed,
        "left": report.left,
        "blank": [f"{line.page} {line.region}: {line.source}" for line in lines if _unsaid(line)],
        "seconds": progress.seconds(),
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


def _meet(
    llm: Llm, project: StudioProject, pages: Sequence[str], lines: list[Line], done: Done, step: Step
) -> None:
    """Who is in the chapter, seen a section at a time."""
    if done.cast or not llm.sees:
        return
    for k in range(0, len(pages), MEET_PAGES):
        part = pages[k : k + MEET_PAGES]
        step.now = f"{part[0]} to {part[-1]}, side by side"
        images = [spread(project, part[n : n + SPREAD]) for n in range(0, len(part), SPREAD)]
        try:
            script.meet(llm, images, [line for line in lines if line.page in part and said(line)], done.cast)
        except BadAnswer as e:
            log_message(f"Who is on {part[0]} to {part[-1]}: {e}", warn=True)
    done.save([])
    step.result = f"{len(done.cast)} seen"


def spread(project: StudioProject, pages: Sequence[str]) -> Image.Image:
    """Pages side by side from right to left, as they are read."""
    images = [contact_sheet(project, [page_id], "original", per_image=1)[0] for page_id in pages]
    images = [image.resize((round(image.width * SPREAD_H / image.height), SPREAD_H)) for image in images]
    sheet = Image.new("RGB", (x := sum(image.width for image in images), SPREAD_H))
    for image in images:
        x -= image.width
        sheet.paste(image, (x, 0))
    return sheet


def _look(
    llm: Llm, project: StudioProject, pages: Sequence[str], lines: list[Line], done: Done, step: Step
) -> None:
    """The pages looked at, LOOK_AT_ONCE side by side."""
    of = {page_id: [line for line in lines if line.page == page_id] for page_id in pages}

    def one(page_id: str) -> str:
        at, scene = pages.index(page_id), ""
        before = [line for line in of[pages[at - 1]] if said(line)][-BEFORE_LINES:] if at else []
        try:
            image = contact_sheet(project, [page_id], "original", per_image=1)[0]
            scene = script.look(llm, image, of[page_id], done.cast, before)
            _read_again(llm, project, page_id, of[page_id], scene)
        except BadAnswer as e:  # (its lines are translated as read, their speakers unknown)
            log_message(f"Looking at {page_id}: {e}", warn=True)
        step.add(f"{page_id}: {scene}")
        return scene

    todo = [p for p in pages if p not in done.scenes]
    for k in range(0, len(todo), LOOK_AT_ONCE):
        part = todo[k : k + LOOK_AT_ONCE]
        step.now = f"{part[0]} to {part[-1]}"
        for page_id, scene in zip(part, together(one, part), strict=True):
            done.scenes[page_id] = scene
            script.word_effects(of[page_id])
            log_message(f"Looked at {page_id}: {scene}")
        done.forget("look")
        done.save([line for page_id in part for line in of[page_id]])
    done.scenes = {p: done.scenes[p] for p in pages}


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
    llm: Llm, project: StudioProject, lines: list[Line], done: Done, known: dict[str, Any], step: Step
) -> None:
    if not done.notes:
        told = [line for line in lines if said(line)]
        step.now = "the story, the people, the names and terms"
        done.notes = script.take_notes(llm, told, done.scenes, done.cast, known)
        done.forget("notes")
        script.name_speakers(lines, done.notes["people"])
        step.at(1, now="reading the Japanese through for misread letters")
        changed = script.proofread(llm, told, done.scenes, done.notes)
        step.at(2, now="who says each line, by its words")
        for change in [*changed, *script.who_says(llm, told, done.notes)]:
            log_message(f"Corrected {change}")
        done.save(lines)
    step.result = f"{len(done.notes['people'])} people, {len(done.notes['terms'])} terms"
    project.update_notes(script.notes_text(done.notes, None), "replace")
    project.set_glossary(script.glossary(done.notes), replace=True)


def _translate(llm: Llm, pages: Sequence[str], lines: list[Line], done: Done, tries: int, step: Step) -> None:
    todo = [line for line in lines if line.page not in done.translated]
    for line in todo:
        if line.kind != "sound":  # (those have theirs from the table)
            line.english = ""
    for batch in script.translate(
        llm, lines, done.scenes, done.notes, tries, todo=[x for x in todo if said(x)]
    ):
        # a page is done with its last line (a page of many is translated in parts)
        done.translated = [p for p in done.scenes if p in done.translated or _all_said(lines, p)]
        done.edited = False
        done.save(batch)
        step.at(pages.index(batch[-1].page) + 1, now=f"{batch[-1].page}: {batch[-1].english}")
    done.translated = list(done.scenes)
    done.save(lines)


def _edit(llm: Llm, lines: list[Line], done: Done, step: Step) -> None:
    if done.edited:
        return
    step.now = "reading the English as a whole"
    rewritten = script.edit(llm, lines, done.scenes, done.notes, step.at)
    for line, was, why in rewritten:
        log_message(f"Edited {line.page} {line.region}: {was!r} → {line.english!r} ({why})")
    done.edited = True
    done.save(lines)
    step.result = f"{len(rewritten)} lines rewritten"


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


def _put_right(
    llm: Llm,
    project: StudioProject,
    pages: Sequence[str],
    lines: list[Line],
    done: Done,
    tries: int,
    step: Step,
) -> Report:
    at = {(line.page, line.region): line for line in lines}

    def reword(wordy: list[Wordy], n: int) -> list[list[str]]:
        for page_id in {text.page for text in wordy}:  # what the last round changed
            for r in project.page_info(page_id)["regions"]:
                at[page_id, r["id"]].english = r["translation"]
        wanted = [(at[text.page, text.region], text.room, text.word) for text in wordy]
        return script.shorter(llm, wanted, lines, done.notes, n)

    report = put_right(project, pages, reword, tries, step.at)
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

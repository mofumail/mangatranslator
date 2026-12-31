"""The studio's MCP server: what an agent (Claude Code, or any MCP client) sees and does.

A tool's docstring is its description. Every call on a project is logged to its activity (who, which
tool, which page, how it went), which the inspector UI shows live. Tools that change a page take
`worker`: Claude Code's subagents share one MCP connection, so the name is how the studio tells
them apart (and keeps two off one page).

Every agent pays for the tool list and for each result on every later call (its context grows),
so results are compact (report.agent_page: no empty fields, each problem once) and the tools few.
"""

from __future__ import annotations

import functools
import inspect
import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import PIL.Image
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from mangatl.studio.book import StudioError
from mangatl.studio.images import (
    MAX_VIEW_REGIONS,
    boxes_view,
    closeups,
    contact_sheet,
    encode,
    fit,
    font_samples,
    overlay,
    review_image,
)
from mangatl.studio.report import SENT, STATIC, agent_page, agent_region
from mangatl.typeset.fonts import font_packs

if TYPE_CHECKING:
    from mangatl.studio.workspace import Studio, StudioProject

PLAYBOOK = (Path(__file__).parent / "playbook.md").read_text()
# Each role reads its own steps and the guidelines it uses
ROLE_SECTIONS = {
    "coordinator": ("Coordinator",),
    "translator": (
        "Translator",
        "Natural English",
        "Writing for the bubble",
        "Reading the outcomes",
        "Limits of this version",
    ),
    "editor": ("Editor", "Natural English", "Writing for the bubble"),
    "critic": ("Critic",),
    "letterer": (
        "Letterer",
        "Writing for the bubble",
        "Lettering",
        "Reading the outcomes",
        "Limits of this version",
    ),
}

INSTRUCTIONS = """\
Manga translation studio: it detects the text on manga pages, removes it from the art, reads the \
Japanese and letters the English; agents write that English and correct the lettering where a critic \
rejects it: a coordinator, one translator for the whole chapter, an editor, a critic, letterers. \
Call get_playbook first with your role and follow it. Tools that change a page need `worker`: a \
name for whoever calls."""

MAX_WAIT_S = 600  # the longest a call waits for a draft

TOOLS: list[tuple[Callable, bool]] = []  # the tools on a project, and whether they only read


def tool(fn: Callable) -> Callable:
    """A tool on a project: `project`, an id to the agent, is the open project to the function. It
    returns what the agent gets: text, data (sent as JSON), an image or a tuple of these; "summary"
    in the data is for the activity log."""
    TOOLS.append((fn, False))
    return fn


def reader(fn: Callable) -> Callable:
    """A tool that changes nothing."""
    TOOLS.append((fn, True))
    return fn


def playbook(role: str) -> str:
    keep = ROLE_SECTIONS[role]
    head, *sections = re.split(r"(?m)^## ", PLAYBOOK)
    return "\n".join(
        [head.strip(), "", *("## " + s for s in sections if s.split("\n", 1)[0].strip() in keep)]
    )


# --- drafting -------------------------------------------------------------------------------------
@tool
def redraft(project: StudioProject, pages: list[str], worker: str = "coordinator"):
    """Draft pages again: one whose draft ended in an error, or to start it over (its translations
    are discarded). Waits up to 10 minutes; returns the chapter's progress."""
    project.wait_draft(MAX_WAIT_S)
    if project.job and project.job.active:  # one draft at a time: a second is not started
        raise StudioError("the chapter is still drafting: project_status(wait_seconds=600) first")
    project.start_draft(pages, redo=True)
    project.wait_draft(MAX_WAIT_S)
    return {**project.progress(), "summary": f"drafted {', '.join(pages)} again"}


@reader
def project_status(project: StudioProject, wait_seconds: int = 0):
    """How far the chapter is: pages by state (to translate, to review, rejected, approved, left to
    the user after two rounds of fixes), rejected regions, how many `critics` or `letterers` to
    start for what waits, who works on what, draft errors.
    `wait_seconds` (up to 600) first waits for a running draft to finish."""
    project.wait_draft(min(wait_seconds, MAX_WAIT_S))
    return project.progress()


# --- the critic and the letterers -----------------------------------------------------------------
@tool
def start_review(project: StudioProject, worker: str, pages: list[str] | None = None, instead_of: str = ""):
    """The critic's pages, all it needs in one result: the notes, the English in reading order with
    what the studio measured (`!!`), and the rendered pages, three to an image (red: a problem,
    orange: a hint), each image followed by the originals of its three. Of pages a letterer fixed:
    only the regions that were rejected, close up (all of it if the art was changed). Default: your
    share of the pages that wait for a review, up to 18. instead_of: a critic that returned without
    a verdict, whose pages these are."""
    text, images = project.start_review(pages, worker, instead_of)
    return text, *images


@tool
def review(project: StudioProject, worker: str, rejected: dict[str, dict[str, str]]):
    """The critic's verdict on all the pages of its start_review: {page: {region: what to change}},
    only what has to change; "page" instead of a region for something no region has (Japanese the
    studio missed: say where, and its English). Everything else is accepted, and a page with nothing
    rejected is approved ({}: all of them). The studio adds what is plainly wrong."""
    out = project.judge(rejected, worker)
    count = sum(len(regions) for regions in out["rejected"].values())
    return {**out, "summary": f"approved {out['approved']} pages, rejected {count} regions"}


@tool
def start_fixes(project: StudioProject, worker: str, instead_of: str = ""):
    """A letterer's batch, all it needs in one result: its share of the rejected regions (about 24
    at most), on pages nobody else has, each with why it was rejected, its text and measurements,
    and the original beside the render, close up; with the notes and the presets. instead_of: a
    letterer that returned without finish_fixes, whose pages these are."""
    out, images = project.start_fixes(worker, instead_of)
    count = sum(len(page["regions"]) for page in out["pages"].values())
    return {**out, "summary": f"{count} rejected regions on {', '.join(out['pages'])}"}, *images


@tool
def finish_fixes(project: StudioProject, worker: str, notes: dict[str, str] | None = None):
    """Hand your pages back to the critic. notes, {page: text}, only where there is something to
    say: wording you changed, a rejected region you left as it was and why, what you couldn't fix."""
    pages = project.finish_fixes(notes or {}, worker)
    return {"handed_back": pages, "summary": f"handed back {', '.join(pages)}"}


# --- looking --------------------------------------------------------------------------------------
@reader
def get_page(project: StudioProject, page: str, worker: str = ""):
    """A page's regions in reading order: id, kind (bubble / outside = text on the art), bbox,
    OCR, translation, outcome and measurements, problem / hint; with reviews and reports."""
    return agent_page(project.page_info(page), full=True)


@reader
def view_page(
    project: StudioProject,
    page: str,
    layer: str = "rendered",
    overlay_regions: bool = True,
    max_side: int = 1100,
    worker: str = "",
):
    """The page as an image. layer: "original", "cleaned" (text removed, nothing drawn),
    "rendered", or "review" (original beside rendered at a reviewing size: every region boxed
    on the original, the ones that need a look on the rendered side: red problem, orange hint,
    blue untranslated; overlay_regions and max_side don't apply). overlay_regions: each region's box,
    reading order and id, coloured by outcome (green fit, orange too small, red doesn't fit, blue
    untranslated, purple original kept), and a ruler in page pixels."""
    if layer == "review":
        image, flags = review_image(project, page)
        return {"page": page, **flags}, image
    image = project.image(page, layer)
    ruled = overlay_regions and project.is_drafted(page)
    if ruled:
        image = overlay(image, image.size, project.page_info(page)["regions"])
    shown = fit(image, min(max_side, 1600))
    where = f"page {image.width}x{image.height} px, shown at {shown.width / image.width:.2f}x"
    if ruled:
        where += "; the magenta ruler marks page pixels (boxes are given in page pixels)"
    return f"{page} ({layer}): {where}", shown


@reader
def view_pages(
    project: StudioProject,
    pages: list[str] | None = None,
    layer: str = "original",
    per_image: int = 12,
    worker: str = "",
):
    """The chapter (or `pages`) side by side, all in one result, each region marked with its id.
    per_image: 12 (thumbnails: the layout at a glance) or 3 (big enough to read faces and
    follow the action, as a translator reads the raws). The text is in get_script."""
    return tuple(contact_sheet(project, pages or project.pages, layer, per_image))


@reader
def view_regions(
    project: StudioProject,
    page: str,
    regions: list[str],
    layers: list[str] | None = None,
    zoom: float = 1.0,
    boxes: bool = False,
    worker: str = "",
):
    """Up to 8 regions close up in one image, each showing `layers` side by side ("original",
    "cleaned", "rendered"; default original and rendered), plus their data.
    zoom: 0.5-3; boxes: the region's box (blue) and where its text landed (green)."""
    by_id = {r["id"]: r for r in project.page_info(page)["regions"]}
    if unknown := [rid for rid in regions if rid not in by_id]:
        raise StudioError(f"no region {unknown} on {page}; regions: {list(by_id)}")
    if not 0 < len(regions) <= MAX_VIEW_REGIONS:
        raise StudioError(f"name 1 to {MAX_VIEW_REGIONS} regions")
    images = closeups(project, [(page, r) for r in regions], layers or ("original", "rendered"), zoom, boxes)
    return [agent_region(by_id[r]) for r in regions], *images


# --- the text and its lettering -------------------------------------------------------------------
@tool
def set_translations(
    project: StudioProject,
    page: str,
    worker: str,
    translations: dict[str, str] | None = None,
    styles: dict[str, Any] | None = None,
    speakers: dict[str, str] | None = None,
):
    """Set translations {region_id: text} and/or styles and speakers, and re-render. Returns the
    changed regions, close up as they are now, and which others are untranslated or plainly wrong.
    Text may use \\n line
    breaks, *italic*, **bold**, ***bold italic***; "" leaves the region blank.
    speakers: {region_id: who says it}.
    styles: {region_id: style}, merged into the region's style (a field set to null clears it;
    null for the region clears its style). Style fields, all optional:
      preset: a preset of the style sheet (dialogue, shout, thought, whisper, narration, ...);
        the other fields override it
      font: a font pack (list_fonts); caps; bold / italic: the whole text
      size: the largest size in px the text is fitted at, or scale: that size relative to the
        page's dialogue size (1.2 = 20% bigger)
      align: center | left | right; line_spacing: multiple of normal (1.0)
      rotation: degrees clockwise (-180..180); layout: "stacked" (one letter per line, as
        big as the area allows: a word drawn down a tall column) | "horizontal"
      color / outline_color: "#rrggbb"; outline: width in px (0 none)
      backing: "#rrggbb": on the art, a solid rectangle of this colour under the text (its box, else
        over the source lettering)
      box: [x1, y1, x2, y2] the text area on the page instead of the bubble's
      offset: [dx, dy] move the text block in px; padding: margin to the bubble's edge in px
      hyphenate: false never breaks a word with a hyphen (bubbles too narrow for one do it
        by themselves); true also does on the art
    Refuses a page another worker holds."""
    info = project.edit(page, worker, translations=translations, styles=styles, speakers=speakers)
    summary = f"{len(info['regions'])} regions; {len(info['problems'])} problems on the page"
    shown = closeups(project, [(page, r["id"]) for r in info["regions"]], ("rendered",))
    return {**agent_page(info, drop=STATIC + SENT), "summary": summary}, *shown


@tool
def fix_regions(
    project: StudioProject,
    page: str,
    worker: str,
    add: list[list[int]] | None = None,
    split: dict[str, list[list[int]]] | None = None,
    merge: list[list[str]] | None = None,
    restore: list[list[int]] | None = None,
    clean: list[list[int]] | None = None,
):
    """Fix what detection and cleaning got wrong on the art, boxes in page pixels [x1, y1, x2,
    y2] (as region bboxes): add: text the detector missed, one box per text (it is erased,
    read and comes back as a new region to translate; a region on the art mostly inside the
    box, a fragment, is replaced); split: {region_id: [box, box, ...]}
    one text-on-art region that holds several texts; merge: [[region ids]] text-on-art
    regions that are one text; restore: boxes where cleaning took a drawing: the original again
    (with any lettering in the box); clean: boxes around leftover lettering: on plain paper what is
    mostly inside goes, whole, and a line running through stays; on art all of the box is
    redrawn. In this order.
    Returns the new regions, the replaced ones' source and translation, per cleaned box the
    share of its pixels that changed, and all of these close up beside the original."""
    info = project.fix_regions(
        page, worker, add=add, split=split, merge=merge, restore_art=restore, clean=clean
    )
    out = {**agent_page(info), **{k: info[k] for k in ("replaced", "cleaned") if info[k]}}
    done = sum(1 for c in info["cleaned"] if c["changed"])
    out["summary"] = f"{len(info['regions'])} new regions; {done}/{len(info['cleaned'])} boxes cleaned"
    shown = closeups(project, [(page, r["id"]) for r in info["regions"]])
    if boxes := [*(restore or []), *(clean or [])]:
        shown.append(boxes_view(project, page, boxes))
    return out, *shown


@reader
def preview_region(
    project: StudioProject, page: str, region: str, variants: list[dict[str, Any]], worker: str = ""
):
    """Try up to 4 variants of one region side by side without changing anything. Each variant
    is {"text": ..., "style": {...}} (both optional; the style merges into the region's own, as
    in set_translations). Returns the image (variants numbered left to right) and each
    variant's outcome and measurements. Apply the one you pick with set_translations."""
    image, results = project.preview(page, region, variants)
    return [{k: v for k, v in r.items() if v is not None and k != "text_box"} for r in results], image


@reader
def get_style_sheet(project: StudioProject, worker: str = ""):
    """The chapter's style sheet: its presets and base dialogue size, and the fonts."""
    return project.style_sheet()


@tool
def set_style_sheet(
    project: StudioProject,
    presets: dict[str, Any] | None = None,
    base_size: float | None = None,
    replace: bool = False,
    worker: str = "coordinator",
):
    """Change the chapter's style sheet and re-render every drafted page. presets: {name: style
    fields (as in set_translations, without preset / box / offset)}, merged into the sheet (null
    removes one; replace=true: only these). "dialogue" applies to every bubble and "outside" to
    text on the art unless a region names another preset. base_size: one dialogue size (px)
    for the whole chapter instead of each page's own (0: back to per page)."""
    sheet = project.set_style_sheet(presets, base_size, replace, worker)
    return {**sheet, "summary": f"sheet set; {sum(sheet['problems_per_page'].values())} problems"}


@tool
def annotate_regions(project: StudioProject, page: str, regions: dict[str, Any], worker: str):
    """Record what you know about regions, {region_id: {fields}}, any of:
      speaker: who says it (one consistent name per character; "" clears)
      source: the Japanese as actually written, when the OCR misread it
      dismissed: why it isn't text to translate (a false detection: speed lines, art); drawn
        as the original art. "" restores it.
      link: a name shared by the bubbles of one sentence split across bubbles: the same
        name (e.g. "s1") on each of them ("" unlinks); translate linked bubbles as one unit
    Re-renders the page and returns those regions."""
    info = project.edit(page, worker, regions=regions)
    return {**agent_page(info, drop=STATIC), "summary": f"annotated {len(regions)} regions"}


@tool
def set_order(project: StudioProject, page: str, order: list[str], worker: str):
    """Fix the reading order: every translatable region id of the page, once, in reading
    order. Returns the page."""
    info = project.edit(page, worker, order=order)
    return {"page": page, "order": [r["id"] for r in info["regions"]], "summary": "reading order set"}


# --- the chapter ----------------------------------------------------------------------------------
@reader
def get_script(
    project: StudioProject,
    pages: list[str] | None = None,
    speaker: str | None = None,
    source: bool = True,
    worker: str = "",
):
    """The chapter (or some pages) as a script: per page, each region in reading order, grouped
    by panel, with its speaker, source and translation, `~N` (about how many characters fit in
    a bubble at full size; `~N/W`: a narrow one, its longest word about W letters) and its
    problem if any. `speaker`: only that character's lines.
    source=False: the English alone (problems: only lines that don't fit)."""
    return project.script(pages, speaker, True, source, flags="problems" if source else "words")


@tool
def set_script(project: StudioProject, pages: dict[str, dict[str, Any]], worker: str):
    """The translator's pass over several pages: {page: {"order": [every region id, in reading
    order], "regions": {region_id: {"source" | "dismissed" | "speaker": ...}}, "links":
    [[region ids of one sentence split across bubbles, in reading order], ...] (a group of one
    unlinks), "translations": {region_id: text}, "speakers": {region_id: name}, "styles":
    {region_id: {"preset": name, ...}}}}, all optional. Each page is rendered once; returns per page
    only what the words still need (untranslated regions, lines that don't fit or come out tiny,
    quiet effects) and, when you set links, the page's linked groups."""
    return {**project.set_script(pages, worker), "summary": f"script for {len(pages)} pages"}


@reader
def get_notes(project: StudioProject, worker: str = ""):
    """The chapter notes, every page's notes and the glossary."""
    return {
        "notes": project.notes() or "(no notes yet)",
        "page_notes": project.page_notes(),
        "glossary": project.glossary(),
    }


@tool
def update_notes(
    project: StudioProject,
    text: str,
    mode: str = "replace",
    page: str | None = None,
    worker: str = "coordinator",
):
    """Write the chapter notes (markdown), or with `page` that page's notes (only the workers
    on that page get them). mode: "replace" or "append"."""
    size = len(project.update_notes(text, mode, page))
    return {"chars": size, "summary": f"{f'page {page} ' if page else ''}notes {mode}d ({size} chars)"}


@tool
def set_glossary(
    project: StudioProject, entries: list[dict[str, Any]], replace: bool = False, worker: str = "coordinator"
):
    """Add or change glossary entries: [{"source": Japanese, "english": chosen English,
    "kind": "name" | "term" | ..., "note": ...}], by source term; "english": "" removes one.
    replace: the glossary becomes exactly these. Workers get every name and the terms that
    appear on their pages."""
    size = len(project.set_glossary(entries, replace))
    return {"entries": size, "summary": f"{size} entries"}


@reader
def check_consistency(project: StudioProject, worker: str = ""):
    """The consistency pass's findings: glossary terms whose English is missing where the source
    has them, variants of a chosen English (e.g. plural or misspelt names), honorifics left in
    the translations, how many lines each speaker has and bubbles without a speaker."""
    return project.check_consistency()


@reader
def region_history(project: StudioProject, page: str, region: str, worker: str = ""):
    """A region's earlier translations, source reads, speakers, styles and dismissals, oldest
    first, with who made each change. To go back, set the old value again."""
    return project.history(page, region)


@tool
def export_project(project: StudioProject, cbz: bool = False, worker: str = "coordinator"):
    """Finish: write the chapter script (script.md) and, with cbz, a .cbz of the rendered
    pages; returns where they are and what is still unresolved (what the critic rejected and
    nobody fixed, pages it didn't approve, claims)."""
    out = project.export(cbz)
    return {**out, "summary": f"exported; {len(out['unresolved'])} unresolved"}


# --- the server -----------------------------------------------------------------------------------
def _content(result: Any) -> Any:
    if isinstance(result, tuple):
        return [_content(part) for part in result]
    if isinstance(result, PIL.Image.Image):
        return Image(data=encode(result, quality=85), format="jpeg")
    return (
        result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    )


def _on_project(studio: Studio, fn: Callable) -> Callable:
    """The tool as the server calls it: `project` is its id, the call is logged to its activity (the
    tools that take `worker`), refusals come back as tool errors. Any call by a worker renews its
    claims."""
    signature = inspect.signature(fn)

    @functools.wraps(fn)
    def call(**args: Any) -> Any:
        since = time.time()
        try:
            project = studio.get(args["project"])
        except StudioError as e:
            raise ToolError(str(e)) from e
        worker = args.get("worker")
        several = args.get("pages") or args.get("rejected") or args.get("notes") or ()
        page = args.get("page") or next(iter(several), None)
        try:
            result = fn(**{**args, "project": project})
        except Exception as e:
            error = str(e) if isinstance(e, StudioError) else f"{type(e).__name__}: {e}"
            if worker is not None:
                project.log(worker, fn.__name__, page, False, error, since)
            raise ToolError(error) from e
        data = result[0] if isinstance(result, tuple) else result
        summary = data.pop("summary", "") if isinstance(data, dict) else ""
        if worker is not None:
            project.log(worker, fn.__name__, page, True, summary, since)
            project.renew(worker)
        return _content(result)

    named = [p.replace(annotation="str") if p.name == "project" else p for p in signature.parameters.values()]
    call.__signature__ = signature.replace(parameters=named)  # type: ignore[attr-defined]
    return call


def _lean_schema(schema: Any) -> Any:
    """A parameter schema without what tells an agent nothing: pydantic's titles (the property
    names again) and null defaults."""
    if isinstance(schema, dict):
        return {
            k: _lean_schema(v)
            for k, v in schema.items()
            if k != "title" and not (k == "default" and v is None)
        }
    return [_lean_schema(v) for v in schema] if isinstance(schema, list) else schema


def build(studio: Studio) -> MCPServer:
    mcp = MCPServer("mangatl-studio", instructions=INSTRUCTIONS)
    edits = mcp.tool(structured_output=False)
    reads = mcp.tool(structured_output=False, annotations=ToolAnnotations(read_only_hint=True))

    @reads
    def get_playbook(role: str = "coordinator") -> str:
        """Your role's steps and the guidelines it uses. Read it first. role: "coordinator",
        "translator", "editor", "critic" or "letterer"."""
        if role not in ROLE_SECTIONS:
            raise ToolError(f"role is one of {sorted(ROLE_SECTIONS)}")
        return playbook(role)

    @edits
    def start_chapter(folder: str, wait_seconds: int = MAX_WAIT_S, worker: str = "coordinator") -> str:
        """Open a folder of page images (jpg/png/webp, subfolders included) and draft its pages:
        detect the text, remove it from the art, read it (OCR) and size the lettering. Waits for the
        draft (up to 600 seconds; `still_drafting` in the result: project_status(wait_seconds=600)
        for the rest). Returns the project id that every other tool takes, the pages' names and the
        chapter's progress. Calling it again is harmless: only pages not drafted yet are."""
        since = time.time()
        try:
            p = studio.open(folder)
        except StudioError as e:
            raise ToolError(str(e)) from e
        p.start_draft(None, redo=False)
        p.wait_draft(min(wait_seconds, MAX_WAIT_S))
        p.log(worker, "start_chapter", None, True, f"{len(p.pages)} pages", since)
        return _content({**p.progress(), "page_names": p.pages})

    @reads
    def list_projects() -> str:
        """The projects the studio has open (from this and earlier sessions)."""
        projects = studio.projects.values()
        return _content([{"project": p.id, "folder": str(p.folder), "pages": len(p.pages)} for p in projects])

    @reads
    def list_fonts(worker: str = "") -> list:
        """The font packs a style can use, with the styles each has (bold / italic are drawn from
        the regular when a pack lacks them) and a sample line of each."""
        return _content((font_packs(), font_samples()))

    for fn, read_only in TOOLS:
        (reads if read_only else edits)(_on_project(studio, fn))

    for t in mcp._tool_manager.list_tools():  # every agent reads the tool list on every call
        t.parameters = _lean_schema(t.parameters)

    @mcp.prompt()
    def translate_folder(folder: str) -> str:
        """Translate a folder of manga pages with the studio."""
        return (
            f"Translate the manga pages in {folder} with the studio's tools. You are the coordinator; "
            "this is your playbook (you have it, don't fetch it again).\n\n"
            f"{playbook('coordinator')}"
        )

    return mcp

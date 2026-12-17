"""The studio's MCP server: what an agent (Claude Code, or any MCP client) sees and does.

Every call is logged to the project's activity (who, which tool, which page, how it went), which
the inspector UI shows live. Tools that change a page take `worker`: Claude Code's subagents share
one MCP connection, so the name is how the studio tells them apart (and keeps two off one page).

Every agent pays for the tool list and for each result on every later call (its context grows),
so results are compact (agent_page: no empty fields, each problem once) and the tools few.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp_types import ToolAnnotations

from mangatl.studio.workspace import (
    SENT,
    STATIC,
    Studio,
    StudioError,
    StudioProject,
    agent_page,
    agent_region,
    contact_sheet,
    encode,
    fit,
    overlay,
    regions_view,
    review_image,
)

PLAYBOOK = (Path(__file__).parent / "playbook.md").read_text()
# Each role reads its own steps and the guidelines it uses
ROLE_SECTIONS = {
    "coordinator": None,  # all of it
    "translator": (
        "Translator",
        "Natural English",
        "Writing for the bubble",
        "Reading the outcomes",
        "Limits of this version",
    ),
    "editor": ("Editor", "Natural English", "Writing for the bubble"),
    "letterer": (
        "Letterer",
        "Writing for the bubble",
        "Lettering",
        "Reading the outcomes",
        "Limits of this version",
    ),
}


def playbook(role: str) -> str:
    keep = ROLE_SECTIONS[role]
    if keep is None:
        return PLAYBOOK
    sections = re.split(r"(?m)^## ", PLAYBOOK)
    return "\n".join(
        [sections[0].strip(), ""] + ["## " + s for s in sections[1:] if s.split("\n", 1)[0].strip() in keep]
    )


INSTRUCTIONS = """\
Manga translation studio: it detects the text on manga pages, removes it from the art and reads the \
Japanese; agents write the English and letter it, as a scanlation team: a coordinator, one \
translator for the whole chapter, an editor for its English, letterers for batches of pages. Call \
get_playbook first with your role ("coordinator", "translator", "editor" or "letterer") and follow \
it. Tools that change a page need `worker`: a name for whoever calls."""


def _lean_schema(schema: Any) -> Any:
    """A parameter schema without what tells an agent nothing: pydantic's titles (the property
    names again) and null defaults."""
    if isinstance(schema, dict):
        return {
            k: _lean_schema(v)
            for k, v in schema.items()
            if k != "title" and not (k == "default" and v is None)
        }
    if isinstance(schema, list):
        return [_lean_schema(v) for v in schema]
    return schema


def _json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def build(studio: Studio) -> MCPServer:
    mcp = MCPServer("mangatl-studio", instructions=INSTRUCTIONS)

    def call(
        tool: str, project: str | None, worker: str, page: str | None, fn: Callable[[StudioProject], Any]
    ) -> Any:
        """Run one tool on a project, logged to its activity; refusals come back as tool errors.
        Any call by a worker renews its claims."""
        p = studio.get(project)
        t0 = time.time()
        try:
            result = fn(p)
        except StudioError as e:
            p.log(worker, tool, page, False, str(e), (time.time() - t0) * 1000)
            raise ToolError(str(e)) from e
        except Exception as e:
            p.log(worker, tool, page, False, f"{type(e).__name__}: {e}", (time.time() - t0) * 1000)
            raise ToolError(f"{type(e).__name__}: {e}") from e
        summary = result.pop("summary", "") if isinstance(result, dict) else ""
        p.log(worker, tool, page, True, summary, (time.time() - t0) * 1000)
        p.renew(worker)
        return result

    tool = mcp.tool(structured_output=False)
    read = mcp.tool(structured_output=False, annotations=ToolAnnotations(read_only_hint=True))

    @read
    def get_playbook(role: str = "coordinator") -> str:
        """The workflow and the guidelines. Read it first. role: "coordinator" (all of it),
        "translator", "editor" or "letterer" (that role's steps and the guidelines it uses)."""
        if role not in ROLE_SECTIONS:
            raise ToolError(f"role is one of {sorted(ROLE_SECTIONS)}")
        return playbook(role)

    @tool
    def open_project(folder: str, worker: str = "coordinator") -> str:
        """Open a folder of page images (jpg/png/webp, subfolders included) as a project. Returns
        the project id that every other tool takes, and its pages. Opening it again is harmless."""
        try:
            p = studio.open(folder)
        except StudioError as e:
            raise ToolError(str(e)) from e
        p.log(worker, "open_project", None, True, f"{len(p.pages)} pages", 0)
        return _json(p.status())

    @read
    def list_projects() -> str:
        """The projects the studio has open (from this and earlier sessions)."""
        return _json(
            [
                {"project": p.id, "folder": str(p.folder), "pages": len(p.pages)}
                for p in studio.projects.values()
            ]
        )

    @tool
    def draft(
        project: str, pages: list[str] | None = None, redo: bool = False, worker: str = "coordinator"
    ) -> str:
        """Start drafting pages in the background: detect the text, remove it from the art, read it
        (OCR) and size the lettering. Default: every page not yet drafted; `redo` drafts them again
        (discarding their translations). Follow with project_status(wait_seconds=...)."""

        def run(p: StudioProject) -> dict:
            p.start_draft(pages, redo)
            return {**p.status(), "summary": "draft started"}

        return _json(call("draft", project, worker, None, run))

    @read
    def project_status(project: str, wait_seconds: int = 0) -> str:
        """Each page's draft state, regions, translated, problems, claim and reports.
        `wait_seconds` (up to 600) first waits for a running draft to finish."""
        p = studio.get(project)
        p.wait_draft(min(max(wait_seconds, 0), 600))
        return _json(p.status())

    @tool
    def start_pages(project: str, pages: list[str], worker: str, take_over: bool = False) -> str:
        """A letterer's start: claim a batch of pages (all or none) and get the notes for letterers
        and these pages' notes, the style sheet's presets, and each page's regions (reading order,
        translation, outcome, measurements), reviews and reports. Claims lapse after 15 minutes
        without a call by the worker. take_over: replace another worker's claim, once that worker
        has returned."""

        def run(p: StudioProject) -> dict:
            out = p.start(pages, worker, take_over)
            return {**out, "summary": f"started {', '.join(pages)}"}

        return _json(call("start_pages", project, worker, pages[0] if pages else None, run))

    @read
    def get_page(project: str, page: str, worker: str = "") -> str:
        """A page's regions in reading order: id, kind (bubble / outside = text on the art), bbox,
        OCR, translation, outcome and measurements, problem / hint; with reviews and reports."""
        return _json(
            call("get_page", project, worker, page, lambda p: agent_page(p.page_info(page), full=True))
        )

    @read
    def view_page(
        project: str,
        page: str,
        layer: str = "rendered",
        overlay_regions: bool = True,
        max_side: int = 1100,
        worker: str = "",
    ) -> list:
        """The page as an image. layer: "original", "cleaned" (text removed, nothing drawn),
        "rendered", or "review" (original beside rendered at a reviewing size: every region boxed
        on the original, the ones that need a look on the rendered side: red problem, orange hint,
        blue untranslated; overlay_regions and max_side don't apply). overlay_regions: each region's box, reading order and id,
        coloured by outcome (green fit, orange too small, red doesn't fit, blue untranslated,
        purple original kept), and a ruler in page pixels. A letterer passes its `worker`: its look
        since its last change is what lets release_pages release the page."""

        def run(p: StudioProject) -> list:
            if layer == "review":
                image, flags = review_image(p, page)
                return [_json({"page": page, **flags}), Image(data=encode(image, quality=80), format="jpeg")]
            image = p.image(page, layer)
            size = image.size
            ruled = overlay_regions and p.page(page).get("draft") == "drafted"
            if ruled:
                size, regions = p.regions_for_overlay(page)
                image = overlay(image, size, regions)
            shown = fit(image, min(max_side, 1600))
            where = f"page {size[0]}x{size[1]} px, shown at {shown.width / size[0]:.2f}x"
            if ruled:
                where += "; the magenta ruler marks page pixels (boxes are given in page pixels)"
            return [f"{page} ({layer}): {where}", Image(data=encode(shown, quality=80), format="jpeg")]

        return call("view_page", project, worker, page, run)

    @read
    def view_pages(
        project: str,
        pages: list[str] | None = None,
        layer: str = "original",
        per_image: int = 12,
        worker: str = "",
    ) -> list:
        """The chapter (or `pages`) side by side, all in one result, each region boxed with its id.
        per_image: 12 (thumbnails: the layout at a glance) or 3 (big enough to read faces and
        follow the action, as a translator reads the raws). The text is in get_script."""

        def run(p: StudioProject) -> list:
            sheets = contact_sheet(p, pages or p.pages, layer, per_image)
            return [Image(data=encode(s, quality=80), format="jpeg") for s in sheets]

        return call("view_pages", project, worker, None, run)

    @read
    def view_regions(
        project: str,
        page: str,
        regions: list[str],
        layers: list[str] | None = None,
        zoom: float = 1.0,
        boxes: bool = False,
        worker: str = "",
    ) -> list:
        """Up to 8 regions close up in one image, one row each, every row showing `layers` side by
        side ("original", "cleaned", "rendered"; default original and rendered), plus their data.
        zoom: 0.5-3; boxes: the region's box (blue) and where its text landed (green)."""

        def run(p: StudioProject) -> list:
            image, data = regions_view(
                p, page, regions, tuple(layers or ("original", "rendered")), zoom, boxes
            )
            return [_json([agent_region(r) for r in data]), Image(data=encode(image), format="jpeg")]

        return call("view_regions", project, worker, page, run)

    @tool
    def set_translations(
        project: str,
        page: str,
        worker: str,
        translations: dict[str, str] | None = None,
        styles: dict[str, Any] | None = None,
        speakers: dict[str, str] | None = None,
    ) -> str:
        """Set translations {region_id: text} and/or styles and speakers, and re-render. Returns the
        changed regions and which others are untranslated or have problems. Text may use \\n line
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
          rotation: degrees clockwise (-90..90); layout: "stacked" (one letter per line, as
            big as the area allows: a word drawn down a tall column) | "horizontal"
          color / outline_color: "#rrggbb"; outline: width in px (0 none)
          box: [x1, y1, x2, y2] the text area on the page instead of the bubble's
          offset: [dx, dy] move the text block in px; padding: margin to the bubble's edge in px
          hyphenate: false never breaks a word with a hyphen (bubbles too narrow for one do it
            by themselves); true also does on the art
        Refuses a page another worker holds."""

        def run(p: StudioProject) -> dict:
            info = p.set_translations(page, translations or {}, worker, styles, speakers)
            n = len(set(translations or {}) | set(styles or {}) | set(speakers or {}))
            return {
                **agent_page(info, drop=STATIC + SENT),
                "summary": f"{n} regions; {len(info['problems'])} problems on the page",
            }

        return _json(call("set_translations", project, worker, page, run))

    @tool
    def fix_regions(
        project: str,
        page: str,
        worker: str,
        add: list[list[int]] | None = None,
        split: dict[str, list[list[int]]] | None = None,
        merge: list[list[str]] | None = None,
        clean: list[list[int]] | None = None,
    ) -> str:
        """Fix what detection and cleaning got wrong on the art, boxes in page pixels [x1, y1, x2,
        y2] (as region bboxes): add: text the detector missed, one box per text (it is erased,
        read and comes back as a new region to translate; a region on the art mostly inside the
        box, a fragment, is replaced); split: {region_id: [box, box, ...]}
        one text-on-art region that holds several texts; merge: [[region ids]] text-on-art
        regions that are one text; clean: boxes around leftover lettering to erase. One render;
        returns the new regions, the replaced ones' source and translation, and per cleaned box
        the share of its pixels that changed."""

        def run(p: StudioProject) -> dict:
            info = p.fix_regions(page, worker, add=add, split=split, merge=merge, clean=clean)
            out = agent_page(info)
            out.update({k: info[k] for k in ("replaced", "cleaned") if info.get(k)})
            n, boxes = len(info["regions"]), info.get("cleaned") or []
            done = sum(1 for c in boxes if c["changed"])
            return {**out, "summary": f"{n} new regions; {done}/{len(boxes)} boxes cleaned"}

        return _json(call("fix_regions", project, worker, page, run))

    @read
    def preview_region(
        project: str, page: str, region: str, variants: list[dict[str, Any]], worker: str = ""
    ) -> list:
        """Try up to 4 variants of one region side by side without changing anything. Each variant
        is {"text": ..., "style": {...}} (both optional; the style merges into the region's own, as
        in set_translations). Returns the image (variants numbered left to right) and each
        variant's outcome and measurements. Apply the one you pick with set_translations."""

        def run(p: StudioProject) -> list:
            image, results = p.preview(page, region, variants)
            compact = [{k: v for k, v in r.items() if v is not None and k != "text_box"} for r in results]
            return [_json(compact), Image(data=encode(image), format="jpeg")]

        return call("preview_region", project, worker, page, run)

    @read
    def list_fonts(worker: str = "") -> list:
        """The font packs a style can use, with the styles each has (bold / italic are drawn from
        the regular when a pack lacks them) and a sample line of each."""
        from mangatl.settings import FONTS_DIR
        from mangatl.studio.workspace import font_samples
        from mangatl.typeset.style import font_packs

        return [_json(font_packs(FONTS_DIR)), Image(data=encode(font_samples()), format="jpeg")]

    @read
    def get_style_sheet(project: str, worker: str = "") -> str:
        """The chapter's style sheet: its presets and base dialogue size, and the fonts."""
        return _json(call("get_style_sheet", project, worker, None, lambda p: p.style_sheet()))

    @tool
    def set_style_sheet(
        project: str,
        presets: dict[str, Any] | None = None,
        base_size: float | None = None,
        replace: bool = False,
        worker: str = "coordinator",
    ) -> str:
        """Change the chapter's style sheet and re-render every drafted page. presets: {name: style
        fields (as in set_translations, without preset / box / offset)}, merged into the sheet (null
        removes one; replace=true: only these). "dialogue" applies to every bubble and "outside" to
        text on the art unless a region names another preset. base_size: one dialogue size (px)
        for the whole chapter instead of each page's own (0: back to per page)."""

        def run(p: StudioProject) -> dict:
            result = p.set_style_sheet(presets, base_size, replace, worker)
            return {**result, "summary": f"sheet set; {sum(result['problems_per_page'].values())} problems"}

        return _json(call("set_style_sheet", project, worker, None, run))

    @tool
    def annotate_regions(project: str, page: str, regions: dict[str, Any], worker: str) -> str:
        """Record what you know about regions, {region_id: {fields}}, any of:
          speaker: who says it (one consistent name per character; "" clears)
          source: the Japanese as actually written, when the OCR misread it
          dismissed: why it isn't text to translate (a false detection: speed lines, art); drawn
            as the original art. "" restores it.
          link: a name shared by the bubbles of one sentence split across bubbles: the same
            name (e.g. "s1") on each of them ("" unlinks); translate linked bubbles as one unit
        Re-renders the page and returns those regions."""

        def run(p: StudioProject) -> dict:
            info = p.annotate(page, regions, worker)
            return {**agent_page(info, drop=STATIC), "summary": f"annotated {len(regions)} regions"}

        return _json(call("annotate_regions", project, worker, page, run))

    @tool
    def set_order(project: str, page: str, order: list[str], worker: str) -> str:
        """Fix the reading order: every translatable region id of the page, once, in reading
        order. Returns the page."""

        def run(p: StudioProject) -> dict:
            info = p.set_order(page, order, worker)
            return {"page": page, "order": [r["id"] for r in info["regions"]], "summary": "reading order set"}

        return _json(call("set_order", project, worker, page, run))

    @read
    def get_script(
        project: str,
        pages: list[str] | None = None,
        speaker: str | None = None,
        source: bool = True,
        worker: str = "",
    ) -> str:
        """The chapter (or some pages) as a script: per page, each region in reading order, grouped
        by panel, with its speaker, source and translation, `~N` (about how many characters fit in
        a bubble at full size; `~N/W`: a narrow one, its longest word about W letters) and its
        problem if any. `speaker`: only that character's lines.
        source=False: the English alone (problems: only lines that don't fit)."""
        return call(
            "get_script",
            project,
            worker,
            None,
            lambda p: p.script(pages, speaker, budgets=True, source=source),
        )

    @read
    def get_notes(project: str, worker: str = "") -> str:
        """The chapter notes, every page's notes and the glossary."""

        def run(p: StudioProject) -> dict:
            return {
                "notes": p.notes() or "(no notes yet)",
                "page_notes": p.page_notes(),
                "glossary": p.glossary(),
            }

        return _json(call("get_notes", project, worker, None, run))

    @tool
    def update_notes(
        project: str, text: str, mode: str = "replace", page: str | None = None, worker: str = "coordinator"
    ) -> str:
        """Write the chapter notes (markdown), or with `page` that page's notes (only the workers
        on that page get them). mode: "replace" or "append"."""

        def run(p: StudioProject) -> dict:
            new = p.update_notes(text, mode, page)
            where = f"page {page} notes" if page else "notes"
            return {"chars": len(new), "summary": f"{where} {mode}d ({len(new)} chars)"}

        return _json(call("update_notes", project, worker, page, run))

    @tool
    def set_glossary(
        project: str, entries: list[dict[str, Any]], replace: bool = False, worker: str = "coordinator"
    ) -> str:
        """Add or change glossary entries: [{"source": Japanese, "english": chosen English,
        "kind": "name" | "term" | ..., "note": ...}], by source term; "english": "" removes one.
        replace: the glossary becomes exactly these. Workers get every name and the terms that
        appear on their pages."""

        def run(p: StudioProject) -> dict:
            g = p.set_glossary(entries, replace)
            return {"entries": len(g), "summary": f"{len(g)} entries"}

        return _json(call("set_glossary", project, worker, None, run))

    @read
    def check_consistency(project: str, worker: str = "") -> str:
        """The consistency pass's findings: glossary terms whose English is missing where the source
        has them, variants of a chosen English (e.g. plural or misspelt names), honorifics left in
        the translations, how many lines each speaker has and bubbles without a speaker, open
        problems."""
        return _json(call("check_consistency", project, worker, None, lambda p: p.check_consistency()))

    @read
    def region_history(project: str, page: str, region: str, worker: str = "") -> str:
        """A region's earlier translations, source reads, speakers, styles and dismissals, oldest
        first, with who made each change. To go back, set the old value again."""
        return _json(call("region_history", project, worker, page, lambda p: p.history(page, region)))

    @tool
    def set_script(project: str, pages: dict[str, dict[str, Any]], worker: str) -> str:
        """The translator's pass over several pages: {page: {"order": [every region id, in reading
        order], "regions": {region_id: {"source" | "dismissed" | "speaker": ...}}, "links":
        [[region ids of one sentence split across bubbles, in reading order], ...] (a group of one
        unlinks), "translations": {region_id: text}, "speakers": {region_id: name}}}, all
        optional. Each page is rendered once; returns per page only what the words still need
        (untranslated regions, lines that don't fit) and, when you set links, the page's linked
        groups."""

        def run(p: StudioProject) -> dict:
            out = p.set_script(pages, worker)
            return {**out, "summary": f"script for {len(pages)} pages"}

        return _json(call("set_script", project, worker, next(iter(pages), None), run))

    @tool
    def release_pages(project: str, worker: str, reports: dict[str, str]) -> str:
        """Release your pages when done, {page: report}: per page what you decided, every wording
        change, and what you couldn't fix (missed text, bad cleaning). Kept with the pages."""

        def run(p: StudioProject) -> dict:
            p.release_all(reports, worker)
            return {"released": list(reports), "summary": f"released {', '.join(reports)}"}

        return _json(call("release_pages", project, worker, next(iter(reports), None), run))

    @tool
    def review_pages(
        project: str,
        approved: list[str] | None = None,
        changes: dict[str, str] | None = None,
        worker: str = "coordinator",
    ) -> str:
        """The coordinator's verdicts, any number of pages in one call: `approved` pages, and
        `changes` {page: what to change} (the next worker on the page gets it from start_pages)."""
        pages = [*(approved or []), *(changes or {})]

        def run(p: StudioProject) -> dict:
            states = p.review(approved or [], changes or {}, worker)
            return {
                "pages": states,
                "summary": f"approved {len(approved or [])}, changes {len(changes or {})}",
            }

        return _json(call("review_pages", project, worker, pages[0] if len(pages) == 1 else None, run))

    @tool
    def export_project(project: str, cbz: bool = False, worker: str = "coordinator") -> str:
        """Finish: write the chapter script (script.md) and, with cbz, a .cbz of the rendered
        pages; returns where they are and what is still unresolved (problems, pages not approved,
        claims)."""

        def run(p: StudioProject) -> dict:
            out = p.export(cbz)
            return {**out, "summary": f"exported; {len(out['unresolved'])} unresolved"}

        return _json(call("export_project", project, worker, None, run))

    for t in mcp._tool_manager.list_tools():  # every agent reads the tool list on every call
        t.parameters = _lean_schema(t.parameters)

    @mcp.prompt()
    def translate_folder(folder: str) -> str:
        """Translate a folder of manga pages with the studio."""
        return (
            f"Translate the manga pages in {folder} with the studio's tools. You are the coordinator; "
            "this is the playbook (the coordinator's get_playbook: you have it, don't fetch it again).\n\n"
            f"{PLAYBOOK}"
        )

    return mcp

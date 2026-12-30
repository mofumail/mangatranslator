# mangatl studio: agent-based manga translation

An Agent-based translation and lettering pipeline for manga pages, emulating the way scanlation teams work.
A local server runs the studio work where the standard pipeline tools live: text detection, cleaning, reading and typesetting.
These tools are exposed as an MCP server the agent can connect to. The agent (Claude Code, Codex, any MCP client) 
works as the translator, letterer and editor. 
It reads the chapter(s), keeps a glossary of terms and character notes,
hands pages to sub-agents, writes the target language, figures out the lettering per speech bubble, 
reviews the rendered page and can send weak pages back for more rounds.

A run costs about **350k tokens per page**, 91% of them cache reads (the latest measured run: 36 pages from
opening the folder to the export, 12.7M tokens over all agents, December 2026;
[`eval/usage.py`](eval/usage.py) measures yours).

```bash
uv run python studio.py                                                  # UI: http://127.0.0.1:7870
claude mcp add --transport http mangatl-studio http://127.0.0.1:7870/mcp  # once, in Claude Code
```

Then, in Claude Code: `/mcp__mangatl-studio__translate_folder /path/to/chapter`, or simply
*"translate the manga in /path/to/chapter with the studio"*.

## Examples

Japanese original on the left, with the studio's output on the right. Each line is translated and
lettered by Claude Code through the MCP tools. The coordinator wrote the chapter notes first
(characters, terms, lettering conventions), and then ran one sub-agent per page. No human edits were made.
Opus 5.5 on High effort was used for the below example.

**Dialogue.** Siora is polite and flustered and the thug is crude, as the chapter notes said.
閉じ眼 ("closed-eye", the series' word for a blind person) is kept as the fixed term the notes
chose. The agent's lettering choices:
- the yelled line uses the `shout` preset;
- the thug's "Y-you little...!" is at 1.4× size;
- the sound effect is rotated 60° into its own box on the art;
- each line is broken to suit the shape of its bubble.

![Dialogue: original and translated](docs/examples/dialogue.jpg)

**Action.**
- KRAK is lettered white with a black outline, at 158 px, tilted 20° counter-clockwise across
  the panel.
- The "!?" is scaled up to fill its jagged bubble.
- The shaken lines are set slightly smaller.
- The outburst uses `shout`.

![Action page: original and translated](docs/examples/action.jpg)

Pages from the [OpenMantra dataset](https://github.com/mantra-inc/open-mantra-dataset) (Hinami et
al., AAAI 2021; CC BY-NC 4.0): *Tojime no Siora*, `eval/in/tojime_no_siora/`.

## How it works

```
 the agents (MCP clients)             the studio (local GPU server)
 ────────────────────────             ─────────────────────────────
 coordinator
   open_project, draft     ──►        detect bubbles, text on the art, panels,
                                      reading order; erase the text; OCR;
                                      size the lettering per page
   set_style_sheet
 translator (the whole chapter)
   get_script, view_pages  ◄──        the chapter as a script (by panel, each
                                      bubble's length budget) and the art
   set_glossary, update_notes
   set_script              ──►        render; the lines that don't fit
 editor (the English alone)
   get_script, set_script             the script without the Japanese
 letterer (a batch of pages)
   start_pages             ◄──        notes, regions with their translations
   set_translations        ──►        re-render; per region: fit / too small /
   (styles), preview_region           doesn't fit, size, fill, margin, lines
   view_page, view_regions ◄──        the page (or original beside rendered),
                                      or several regions, as one image
   release_pages (reports)
 coordinator
   get_script, review_pages, check_consistency
   export_project          ──►        script.md, .cbz, what's still unresolved
```

No language model runs in the studio. Everything that needs judgment is left to the agent:
translation, voice, names, which lettering a bubble calls for, whether a detection is really text,
and whether a page reads well. The studio does what models do reliably (detection, inpainting, OCR)
and reports exact measurements back, so the agent never has to guess whether its text fits.

The workflow the agents follow is in [`mangatl/studio/playbook.md`](mangatl/studio/playbook.md),
given to each role by the server (`get_playbook(role)`, and the `translate_folder` prompt). It
works like a scanlation team:
1. The **coordinator** drafts the chapter and sets up the lettering's style sheet.
2. One **translator** reads the whole chapter (the script and the art), fixes the reading order and
   the OCR, writes the glossary and the notes for letterers, and translates every line in one
   voice, using each bubble's room (its characters and, where it is narrow, its longest word),
   rewording what doesn't fit.
3. An **editor** reads the English alone, start to finish, and rewrites the lines that read stiff
   or translated (text only, so it costs little).
4. **Letterers**, one per 6-8 pages, letter the pages that need it (a problem, a hint or a note from
   the translator; the coordinator looks at the others itself): presets, sizes, line breaks where
   theirs beat the studio's (a bubble keeps them as written), placement. They change wording only to
   make a line fit, report every change, and release a page only after looking at it since their
   last change.
5. The coordinator reviews the pages (the script for flow, the rendered pages three to an image, the
   original beside a page that looks wrong), sends fixes back to letterers in even batches, runs a
   consistency pass and exports.

[`docs/agents/`](docs/agents) has Claude Code agent definitions for the translator, the editor and
the letterers, limited to the studio tools each needs: a subagent then starts without Claude Code's
general-purpose tools, which in run 3 were most of each worker's tokens. Link them into your
user-level agents so every Claude Code session has them, and edits here reach them:
`mkdir -p ~/.claude/agents && ln -sf "$PWD"/docs/agents/*.md ~/.claude/agents/`. [`eval/usage.py`](eval/usage.py) reports what a run cost
from Claude Code's transcripts (advisor calls apart).

The coordinator is the session you start the run in, and it re-reads everything that session
loads on every turn. In run 6, the listings that session's plugins and other MCP servers added
(skills, deferred tools, agents, server instructions) came to about 11k tokens per coordinator
request, half of it the plugins' skill listing; Claude Code's advisor tool, which the subagents
inherit, took 0.35M tokens over three calls (uncached, on Opus). Start studio runs in a session
with only the studio's MCP server (`claude --strict-mcp-config --mcp-config <config with
mangatl-studio>`; plugins are not affected by it), with the plugins you don't need for the run
disabled and without the advisor.

## The tools

| Area | Tools |
|---|---|
| Project | `get_playbook` (coordinator, translator, editor or letterer), `open_project`, `list_projects`, `draft`, `project_status` |
| Reading | `get_script` (by panel, with length budgets; one speaker; or the English alone), `view_pages` (3 or 12 pages per image), `view_page` (a layer, or original beside rendered for review), `view_regions` (several close up in one image), `get_page`, `region_history` |
| Translating | `set_script` (several pages: order, corrected source, speakers, links, dismissals, translations), `set_translations` (with speakers and styles), `annotate_regions`, `set_order` |
| Regions | `fix_regions` (text on the art: add what the detector missed, split, merge; clean up leftover lettering) |
| Lettering | `start_pages` (claim a batch), `preview_region` (up to four variants side by side, nothing saved), `get_style_sheet`, `set_style_sheet`, `list_fonts` |
| Chapter | `get_notes`, `update_notes` (chapter or page notes), `set_glossary`, `check_consistency` (glossary misses, name variants, honorifics, lines without a speaker) |
| Workflow | `release_pages` (letterer reports), `review_pages` (approve / request changes, many pages per call), `export_project` (script, CBZ) |

**Lettering.** Each project has a style sheet of presets. By default:

| Preset | Lettering |
|---|---|
| `dialogue` | CC Wild Words, capitals |
| `shout` | bold, 1.3× size |
| `thought` | italic |
| `whisper` | 0.85× size |
| `narration` | Anime Ace |

Text on the art gets the automatic lettering (Bangers for sound effects), unless the sheet
defines an `outside` preset (the example run's coordinator added one: Bangers, black with a white
outline). Any region can override its preset with font, size or scale, capitals, bold or italic,
alignment, line spacing, rotation, a stacked layout, colour, outline, a text box or offset, and
padding.
Inline `*italic*` and `**bold**` work for single words, and `--` is drawn as an em dash. Styles are
saved in the page document and survive re-rendering. Lettering decisions are the agent's, made by
looking at the source as a letterer would (which preset a bubble calls for, whether a word drawn
in a tall column is stacked with `layout: "stacked"`); the studio only fits the size, hyphenates a
word too wide for a narrow bubble, and letters short text that would sit small in a big bubble
bigger.

## Inspector UI

![The studio inspector](docs/studio.jpg)

`http://127.0.0.1:7870` shows the work as it happens:
- each page's progress, state (drafted, in progress, translated, changes requested, approved),
  problems, claims and reports;
- the original, cleaned and rendered layers (hold `C` to compare), with regions outlined and
  coloured by outcome;
- each region's source, translation, preset, size, fill and margin;
- tabs for the worker reports and reviews, the chapter notes and glossary, the script, and a log of
  every tool call.

Projects live in `studio_data/<folder>-<hash>/`:
- `project.mtl`: SQLite, holding the page documents and the history of every edit;
- `out/`: the rendered pages;
- `notes.md`, `script.md`, `activity.jsonl`.

## What the studio runs (all local)

| Stage | Models |
|---|---|
| Detection | YOLOv8 manga109 bubble segmentation, RT-DETR conjoined-bubble detector, manga109 panel YOLO (reading order), AnimeText YOLO for text on the art, comic-text-detector (its lines) |
| OCR | Hayai OCR v2.5 Nova (line by line for text blocks on the art), cross-checked with manga-ocr in bubbles |
| Cleaning | flat fill in bubbles, Koharu SAM-TS-L glyph masks, LaMa-manga inpainting |
| Typesetting | Skia / HarfBuzz: fitting to the bubble, hyphenation, per-page size matching, real and synthetic bold and italic, ♥ ♪ ★ from a symbol font |

Long strips (webtoons) are cut at text-free rows into sections, all lettered at one size. Each
section is a page for the agent, and the strip's output is stitched from them.

Models stay loaded in one long-lived engine, which unloads idle ones when VRAM runs short
(`--set runtime.vram_budget_mb=N` caps it). Interactive requests (an agent re-rendering a page) go
ahead of drafting.

## Setup

- An NVIDIA GPU (developed on an RTX 4070 Ti, 12 GB), [uv](https://docs.astral.sh/uv/), Python 3.13.
- Models download on first use; `--offline` refuses to download.
- **Fonts.** The default style sheet uses CC Wild Words and Anime Ace. Their licences forbid
  redistribution, so add them yourself as `fonts/CC Wild Words/` and `fonts/Anime Ace/`, with
  -Regular, -Bold and -Italic in the file names. Alternatively, have the agent switch the sheet to
  the bundled Comic Neue and Bangers (SIL OFL) with `set_style_sheet`.
- **Text on the art** (narration, signs) needs the gated
  [`deepghs/AnimeText_yolo`](https://huggingface.co/deepghs/AnimeText_yolo) model. Accept its terms
  with the Hugging Face account whose token is in `~/.cache/huggingface/token`, or set `HF_TOKEN`.
  Without it, only bubbles are drafted.
- The studio binds to 127.0.0.1. Options: `--port`, `--workspace`, `--set PATH=VALUE` (settings
  for drafts).

## Status

This is a research prototype that improves one run at a time. Each run puts a fresh Claude Code
instance on a chapter, and its output and its own feedback on the tools become the next issue.
Done so far:
- the MCP server and the inspector;
- per-region lettering with measurements and previews;
- chapter bookkeeping: speakers, glossary, script, reviews, history, export;
- region editing on the art (add, split, merge) and cleaning touch-ups.

Not yet possible:
- splitting or merging bubbles;
- curved text;
- editing in the UI.

The agent reports these as it meets them.

The project started as a fully local batch translator (Gemma via llama.cpp behind a CLI and a web
reader). That path is gone: the agent translates, and a local model can still drive the studio
through any open-source MCP agent.

## Development

```bash
uv run ruff check . && uv run ruff format --check .
uv run --group dev pyright
uv run python -m pytest -q --ignore=tests/test_pipeline_gpu.py --ignore=tests/test_studio_gpu.py
uv run python -m pytest -q tests/test_pipeline_gpu.py tests/test_studio_gpu.py   # GPU: a full MCP session end to end
uv run python eval/harness.py check --against ref --name x --force               # GPU: drafts + lettering vs the reference
```

CI runs ruff, pyright and the light tests on CPU. Changes to detection, cleaning, OCR or
typesetting are checked with the harness (`eval/README.md`): it drafts the eval pages through the
studio, letters them with fixed translations and must show zero differences unless a change is
meant to alter output.

## Layout

```
studio.py             entry point: MCP server + inspector UI
mangatl/settings.py   the settings (`--set`) and the default style sheet
mangatl/studio/       tools.py (MCP tools), workspace.py (projects: drafts, edits, renders), book.py
                      (a project's files, claims, reviews, notes, glossary), report.py (what agents
                      are told), images.py (what they are shown), web.py + static/ (UI), playbook.md
mangatl/pipeline/     draft.py (a file drafted, long strips cut into sections), work.py (a stored
                      page loaded to work on), regions.py (regions edited by hand)
mangatl/detect/       bubbles, text on the art, tilt, panels and reading order
mangatl/clean/        bubbles, text on the art, inpainting
mangatl/ocr/          reading the regions, choosing between two reads
mangatl/typeset/      page.py (a page's lettering), layout.py (fitting a text), draw.py, style.py
                      (a region's lettering), fonts
mangatl/project/      the page document and the SQLite project file
mangatl/engine/       models (local-first download), VRAM budget, priority GPU slot, jobs
mangatl/ml/           the networks that aren't in a library
fonts/                Comic Neue, Bangers (OFL); add licensed fonts as fonts/<Name>/
eval/                 benchmark pages (OpenMantra), the regression harness and its fixtures
tests/
```

## License

GNU Affero General Public License v3.0 (`LICENSE`): if you change this project and distribute it,
or let others use it over a network, you must publish your changes under the same licence. Code
derived from MangaTranslator keeps its Apache-2.0 licence (`mangatl/LICENSE-MangaTranslator`,
`mangatl/NOTICE`).

## Credits

The image pipeline in `mangatl/` is derived from
[MangaTranslator](https://github.com/meangrinch/MangaTranslator) (Apache-2.0; see `mangatl/NOTICE`).
Model licences: Hayai OCR Apache-2.0; comic-text-detector weights GPL-3.0. Symbol font: DejaVu Sans
(`assets/symbols/LICENSE-DejaVu.txt`).

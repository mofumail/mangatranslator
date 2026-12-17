# mangatranslator

A manga translation studio driven by agents. `studio.py` runs a local server (UI on 7870, MCP at
`/mcp`): it drafts pages (detect, clean, OCR, size the lettering), and an agent (e.g. a separate
Claude Code instance with the MCP added) translates and letters them. The agent-side workflow is
`mangatl/studio/playbook.md`. No LLM runs in this codebase.

## How we work
- Incremental, per run: the user runs the studio on a chapter with a separate Claude instance (kept
  apart so its judgment stays impartial), brings back its feedback, we file it as an issue and
  implement it. The old roadmap issues are ignored.
- Zero backwards compatibility: replace outdated systems outright; no shims, no legacy paths.
- Commit and push only when the user says so. End commit messages with
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- Leave the user's processes alone: their studio on 7870 (and anything on 7860). Experiments use
  port 7871 and a scratch `--workspace`. No `pkill -f`.
- Never send the user's email or HF token anywhere. Adult (R18) pages are fine to process.

## Checks before every commit
```bash
uv run ruff check . && uv run ruff format --check .
uv run --group dev pyright
uv run python -m pytest -q --ignore=tests/test_engine_gpu.py --ignore=tests/test_stages_gpu.py --ignore=tests/test_studio_gpu.py
uv run python -m pytest -q tests/test_studio_gpu.py tests/test_stages_gpu.py   # GPU, ~2 min
uv run python eval/harness.py check --against ref --name X --force --only om10   # then all sets for pipeline changes
uv run python eval/rebuild_check.py eval/runs/X                                 # every page rebuilt from project.mtl
```
- Always `uv run python -m pytest`; plain `uv run pytest` fails with ModuleNotFoundError.
- The harness must report zero differences unless a change is meant to alter output (then take a
  new `ref` and say so). Variants are runs with `--set` overrides checked against their own
  references: `ref-redraw` (`typesetting.sfx=redraw`), `ref-keep` (`ocr.keep_other_language=true`,
  `--fixtures eval/fixtures/keep`), `ref-budget` (`runtime.vram_budget_mb=1200`, must equal `ref`), `ref-grow`
  (`typesetting.grow_short_text=true`: the studio's one automatic lettering choice);
  `check --against ref-keep` reuses its overrides and fixtures. See `eval/README.md`.
- CI runs ruff, pyright and the light tests with a minimal package set (see
  `.github/workflows/ci.yml`): light tests must not import torch or cv2.

## Gotchas
- Token cost is a design constraint (#34), measured with `eval/usage.py` on the run's Claude Code
  transcripts (run 3: 24.5M tokens, 94% cache reads; half the workers' tokens were their 30.7k
  startup context re-read on every request): every agent re-reads the tool list and all earlier
  results on each call. Tool results go through `agent_page` / `agent_region` (no empty fields,
  no defaults, each problem once, edits return only what changed); keep tool descriptions short
  and don't add a tool where a parameter of an existing one does. An agent's cost is turns x
  context, so it grows with how long it runs (run 5, 142 pages: 100M; one translator for the book
  reached 415k context): the playbook has agents batch independent calls into one turn, letterers
  look at a page through one review image, long books get a translator per section. A false
  problem costs twice: its text is re-read, and agents rework what was fine (run 5's "small
  text" on text on the art was a quarter of all result text). Run 6 (18 pages, 6.8M: translator
  48%, coordinator 41%): small text in the translator's `set_script` results drove a fifth of
  its turns (now only letterers and the coordinator see it), and the coordinator lettering pages
  itself was an eighth of the run (the playbook now routes lettering fixes to a letterer).
  `eval/usage.py` lists Claude Code's advisor calls apart; they aren't the studio's.
- `tests/roundtrip.py` `READ_KEYS`: every region key typesetting reads must be listed there
  (and carried by capture `_region` / `_item`); `tests/test_project.py` enforces the list and
  `test_studio_gpu` checks every capture of a page against the live values (capture doesn't
  check itself at runtime; `eval/rebuild_check.py` proves the pixels). Keys the renderer writes
  (`mt_outcome`, `mt_font_size`, `mt_max_font`, `mt_layout`) are listed in the test.
- Project files: capture and edits put their blobs inside `Project.batch()`, written with the
  page in one commit (a commit per blob, each a sync to disk, was most of a draft's time). Blobs
  are PNGs encoded by Pillow: pyoxipng holds the GIL while it works (seconds on a big page),
  stalling every other thread; an edit re-encodes only what changed (`Project.encoded`). Output
  pages are optimised by oxipng in a child process, on a temp file beside the page then moved
  over it (`image_utils._oxipng`): no bytes through pipes, whose 4 KB writes each wait for the
  GIL while other threads are busy.
- Region fields the agent sets (`style`, `speaker`, `dismissed`, `link`) and the OCR's doubt
  (`ocr_alt`) live in the page document (`mangatl/project/model.py` Region) and in
  `stages.TEXT_STAGE_KEYS`, so they survive re-preparation.
- Editing a drafted page never re-sorts its reading order (the translator's fixes stand): new
  regions are inserted where they belong (`regions._insert`).
- Fonts `fonts/CC Wild Words` and `fonts/Anime Ace` are licensed, user-supplied and gitignored; the
  studio's default style sheet uses them. Comic Neue and Bangers are bundled (OFL).
- The studio's lettering defaults (presets, em dash, synthetic styles, `grow_short_text`,
  `hyphenate_narrow`) are off in the harness (`PLAIN`) and the studio GPU test, so a
  page can be compared pixel for pixel with the harness output; `ref-grow` covers
  `grow_short_text`.
- Narrow bubbles: text that would come out under `SMALL_TEXT` (0.75) of its cap gets a word of 6+
  letters broken with a hyphen when each break makes it 1.2x bigger, and its trailing marks on their
  own line for the same gain ("AHH/...") (`hyphenate_narrow`, `find_optimal_layout`); everything else
  lays out as without it. Kept `\n` lines aren't hyphenated;
  a hint names the size it would get without its breaks (`without line breaks: 28px`). Names the
  English dictionary can't break go by romaji syllables (`_romaji_syllable_breaks`). A style's
  `hyphenate: false` wins.
- Problems and hints are short codes with their numbers (`small text: 11px of 22px`, `crosses the
  outline`, `touches the edge`): what to do about each is the playbook's, not the result's.
  `crosses the outline` is measured on the ink as drawn (box, offset, rotation) against the
  detected bubble, with ~3 px of tolerance (`renderer._crosses_outline`).
- Lettering decisions belong to the agent, as to a professional letterer: the studio measures and
  fits sizes, it doesn't choose presets or stack letters on its own (`LetterStyle.layout`). A
  bubble keeps the agent's `\n` lines as written (`RenderingConfig.keep_line_breaks`) and only
  wraps them further when they don't fit at the minimum size, reported as `line breaks re-wrapped`;
  text on the art wraps inside long lines (run 5's one-utterance-per-line blocks).
- Prose quality (#37): the playbook treats `~N` as room, not a cap, and puts
  rebreaking and room before cutting words (cuts made run 6 stiff). An editor reads the English
  alone (`get_script(source=false)`). `release_pages` refuses a page the worker hasn't viewed
  since its last change (activity log, `StudioProject._checked`).
- skia's bundled fontconfig prints "Fontconfig error" lines at start; entry points call
  `mangatl.typeset.fontconfig.start_fontconfig_quietly()` first. Never pipe fd 2 through a Python
  thread (it deadlocks on the GIL).
- Harness reference: `eval/runs/ref` (drafted + lettered with `eval/fixtures/`). Settings are stored
  in every project file and validated on load (extra fields forbidden): removing a setting makes
  older projects and runs unloadable, so take a new `ref` after settings changes.
- The MCP SDK is v2 (`mcp.server.mcpserver.MCPServer`, not FastMCP); sync tools run in worker threads.

## Layout
- `mangatl/studio/`: workspace.py (projects, drafts, renders with outcomes, batch claims, reviews,
  glossary, chapter and page notes, script, export, the agent's images), tools.py (MCP tools),
  web.py + static/ (inspector UI), playbook.md (split by role: coordinator, translator, editor,
  letterer); `docs/agents/` (Claude Code agent definitions for the translator, editor and
  letterers)
- `mangatl/pipeline/stages.py` (the stage API), `draft.py` (drafting a file, long strips cut into
  sections), `stored.py` (stages on a stored page), `regions.py` (regions edited by hand: text on
  the art added, split or merged as drafting would have found it; cleaning touch-ups)
- `mangatl/engine/`: models, VRAM budget, priority GPU slot, jobs
- `mangatl/project/`: page document, op log (region history), the SQLite project file
- `mangatl/typeset/`: layout, rendering, `style.py` (per-region lettering)
- `mangatl/detect/`, `ocr/`, `clean/`

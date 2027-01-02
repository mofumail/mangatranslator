# mangatl studio: agent-based manga translation

An Agent-based translation and lettering pipeline for manga pages, emulating the way scanlation teams work.
A local server runs the studio work where the standard pipeline tools live: text detection, cleaning, reading and typesetting.
These tools are exposed as an MCP server the agent can connect to. The agent (Claude Code, Codex, any MCP client) 
works as the translator, editor, critic and letterer. 
It reads the chapter(s), keeps a glossary of terms and character notes,
writes the target language, reviews the rendered pages as a critic, and sends the lettering that
isn't good enough to sub-agents for another round.

A run costs about **106k tokens per page**, 83% of them cache reads (the latest measured run: 36 pages from
opening the folder to the export, 3.8M tokens over all agents, December 2026; the three before it, on the same
pages, took 84k, 145k and 106k: the difference is how much the critic sends back, and how long the translator
runs.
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
   start_chapter           ──►        detect bubbles, text on the art, panels,
                                      reading order; erase the text; OCR;
                                      size the lettering per page
 translator (the whole chapter)
   get_script, view_pages  ◄──        the chapter as a script (by panel, each
                                      bubble's length budget) and the art
   set_glossary, update_notes
   set_script              ──►        letter every page; the lines that don't fit
 editor (the English alone)
   get_script, set_script             the script without the Japanese
 critic (every rendered page)
   start_review            ◄──        the English, what the studio measured, the
                                      pages and their originals, in one result
   review                  ──►        accept, or reject regions, each with why
 letterer (a batch of rejected regions)
   start_fixes             ◄──        each region, why, original beside rendered
   set_translations        ──►        re-render; size, fill, margin, problems,
   (styles), fix_regions              and the regions close up as they are now
   finish_fixes                       back to the critic, two rounds at most
 coordinator
   project_status, check_consistency
   export_project          ──►        script.md, .cbz, what's still unresolved
```

No language model runs in the studio (but for the [offline mode](#offline-mode-no-agent)). Everything that needs judgment is left to the agent:
translation, voice, names, which lettering a bubble calls for, whether a detection is really text,
and whether a page reads well. The studio does what models do reliably (detection, inpainting, OCR)
and reports exact measurements back, so the agent never has to guess whether its text fits.

The workflow the agents follow is in [`mangatl/studio/playbook.md`](mangatl/studio/playbook.md),
given to each role by the server (`get_playbook(role)`, and the `translate_folder` prompt). It
works like a scanlation team:
1. The **coordinator** starts the chapter (the studio drafts it), launches the others and exports.
   It reads no pages.
2. One **translator** reads the whole chapter (the script and the art), fixes the reading order and
   the OCR, writes the glossary and the notes for letterers, and translates every line in one
   voice, using each bubble's room (its characters and, where it is narrow, its longest word),
   rewording what doesn't fit.
3. An **editor** reads the English alone, start to finish, and rewrites the lines that read stiff
   or translated (text only, so it costs little).
4. The studio letters every page by itself, and **critics** judge the result as a reader would: 18
   pages each in one look, three to an image, beside the originals and with their English. They
   reject the regions that aren't good enough, each with what to change; the studio adds those that
   measure as plainly wrong (they don't fit, cross their outline, cover other text, run off the
   page).
5. **Letterers** fix the rejected regions, and only those: presets, sizes, line breaks, placement,
   cleaning. The critic then checks each fix against what it asked, close up; what it still rejects
   after two rounds is listed for you at the end.

[`docs/agents/`](docs/agents) has a Claude Code agent definition for each role, limited to the studio
tools it needs: an agent then starts without Claude Code's general-purpose tools and their
instructions, which it would re-read on every turn. Link them into your user-level agents so every
Claude Code session has them, and edits here reach them:

```bash
mkdir -p ~/.claude/agents && ln -sf "$PWD"/docs/agents/*.md ~/.claude/agents/
claude --agent manga-coordinator      # a session for studio runs; then: translate /path/to/chapter
```

The coordinator is the session you talk to, and it re-reads everything that session loads on every
turn (7k tokens started like this; 52k in an everyday session with plugins and other MCP servers),
so start it as above rather than in your everyday session; `--strict-mcp-config --mcp-config <config with mangatl-studio>` keeps your
other MCP servers out of it too. [`eval/usage.py`](eval/usage.py) reports what a run cost from Claude
Code's transcripts (advisor calls apart).

## Offline mode: no agent

`offline.py` takes a folder of pages and writes the finished ones to another, with no agent, no MCP client and
no network:

```bash
uv run offline.py raws/chapter-06 translated/chapter-06
uv run offline.py raws/chapter-07 translated/chapter-07 --glossary translated/chapter-06/glossary.json
uv run offline.py --resume chapter-06-k3f9      # go on with a run that was stopped
uv run offline.py --runs                        # what runs there are
```

The studio's part is the same code; a local model (Gemma 4 12B with its vision projector, run by llama.cpp,
all of it on the same card) does the reading and writing, and measured rules do the judging:

| Agents | Offline |
|---|---|
| translator reads the pages | **meet**: the model looks through the whole chapter and lists who is in it; **look**: then each page: what happens, who of them speaks and what each text is; texts the OCR passes disagree on are read again close up |
| glossary and notes | **notes**: the story, the people and how they talk, the terms; then the script is proofread with them, and speakers corrected where the words prove who it is ("my attack") |
| translator writes the script | **translate**: page after page, with what came before in view. A line that breaks a rule (left in Japanese, cut short, a name not as in the glossary, a comment) goes back with the reason, up to `--retries` times |
| sound effects | a table of some 670 effects ([`effects.py`](mangatl/offline/effects.py)), also used to correct misread ones |
| editor | **edit**: the English as a whole, stiff lines rewritten |
| critic | what the studio measures: small, crossing its outline, covering other text, off the page, lettered too quietly |
| letterers | each of these has its remedies (padding, hyphens, size, a move, a bigger box); every one is rendered and the best kept. Where none helps, the model writes shorter words, up to `--retries` rounds |

### Runs

Every start is a new run, from nothing, with a name of its own: the folder's and four random characters. What it has
done is kept as it goes in `offline_data/<run>/`, with what it was asked for, so that one that was stopped (Ctrl-C, a
crash, a power cut) goes on where it was with `--resume <run>` and nothing else. The beginning of a name is enough
where only one run has it, and `--resume` alone takes the last that isn't finished. When a folder is started again
that has an unfinished run, it says so.

With `--resume`, `--model`, `--llm-url` and `--retries` may be others than before; the folders, `--glossary` and `--set`
are those the run began with. A finished run can be gone on with too: after a correction in `stories.txt`, or for pages
that failed. About 1 MB a page is kept; delete the folders of runs you are done with.

### Collections

A gallery may hold a hundred stories of eight pages. Kept as one, they would share a cast of hundreds and every
question would carry the notes of all stories before it, so each is translated by itself, with its own people,
notes and terms: the last one comes out as the first would alone. In a folder of more than 24 pages the model
looks for where stories begin (contact sheets, then the pages around each candidate closer), and writes it to
`stories.txt` in the output folder, a line for the first page of each:

```
001.jpg
009.jpg
017.jpg
```

Is one wrong, correct the file and `--resume` the run: only the stories that changed are done again. It
can also be written beforehand, and a new run into the same output folder goes by it; with the first page alone, the folder is one story. The first page of a subfolder
is always looked at, as it may be a story or the next chapter of one.

Finding them takes half a second a page. Measured on nine books, 433 pages: one after the other, 7 of the 8 borders
were found; cut into 57 pieces and shuffled, 48 of 56 (those missed were pieces that start in mid-story). Of seven
books looked at alone, 36 to 143 pages long, five stayed whole, one lost the adverts at its end to a story of their
own, and the longest was cut twice: at a change of scene in the middle, and before its last four pages. Two stories
taken for one still read well, but lines of one may be given to people of the other; a line in `stories.txt` parts
them.

### What it shows

```
chapter-06, 18 pages

✓  Draft the pages                                   18 pages  55s
✓  Start the model                                              3s
✓  Find the stories     one                                     0s
✓  Meet the characters  5 seen                                  9s
⠹  Look at each page    ━━━━━━━━━━━━━━━╺━━━━━━━━━━  11/18 pages  28s
   Write the notes
   Translate
   Edit the English
   Letter the pages
   Fix the lettering

012.jpg: The demon begs for his life while the boy looks down at him.

━━━━━━━━━━━━━━━━━╺━━━━━━━━━━━━━━━━━━━━━━━━  43%  1:35, about 2:05 left
```

Every step goes through all pages before the next one starts (drafting one by one, most others several at a
time), so the finished pages come together, at the end. Ctrl-C stops it at once. What else there is to know of a run is in `logs/mangatranslator.log`.

Beside the pages it writes `script.md`, `glossary.json` (in a collection each name and term says which story it is
of) and `report.json` (what was fixed, what is left). A run's project opens in the studio, to look at or to touch
up: `uv run python studio.py --workspace offline_data/chapter-06-k3f9`.

It needs `llama-server` in `bin/llama.cpp/` and three files in `models/llm/`, from
[unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF): the weights
(`gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, 6.4 GB), the vision projector (`mmproj-F16.gguf`) and the small model
that guesses ahead for it (`mtp-gemma-4-12B-it.gguf`, 0.2 GB: more than twice the speed). `--model` takes another
one ([`llm.py`](mangatl/offline/llm.py)) or any `.gguf`, `--llm-url` a server that runs already.

Measured on an RTX 4070 Ti (12 GB):

- a 16-page chapter from nothing in 3.7 minutes (14 s a page), 53 s of it drafting; 18 drafted pages translated and
  lettered in 2.4 minutes. Nothing is paid per page.
- a collection of 96 pages (12 stories) from nothing in 22 minutes, 13.8 s a page.
- lettering close to the agents': of 18 pages, 2 texts were left smaller than they should be; of the other 16, 5.
- who says a line as the agents had it for 94 of 116 (a man and the demon he turns into counted as one; the
  slower 26B model: 103). Where it isn't, the line is mostly right all the same, in
  the wrong voice.
- the English is plain and mostly right, below the agents' in two things: idioms ("ついてねえ", "no luck", came
  out as "I'm not being helpful") and, now and then, whose "his" or "your" it is. Read `script.md` once
  before you publish a chapter; what needs a better line can be changed in the studio.

## The tools

| Area | Tools |
|---|---|
| Project | `get_playbook` (one role's part), `start_chapter` (open a folder, draft it, wait), `list_projects`, `redraft`, `project_status` |
| Reading | `get_script` (by panel, with length budgets; one speaker; or the English alone), `view_pages` (3 or 12 pages per image), `view_page` (a layer, or original beside rendered for review), `view_regions` (several close up in one image), `get_page`, `region_history` |
| Translating | `set_script` (several pages: order, corrected source, speakers, links, dismissals, translations, presets), `set_translations` (with speakers and styles), `annotate_regions`, `set_order` |
| Regions | `fix_regions` (text on the art: add what the detector missed, split, merge; bring back art the cleaning took, clean up leftover lettering) |
| Lettering | `preview_region` (up to four variants side by side, nothing saved), `get_style_sheet`, `set_style_sheet`, `list_fonts` |
| Chapter | `get_notes`, `update_notes` (chapter or page notes), `set_glossary`, `check_consistency` (glossary misses, name variants, honorifics, lines without a speaker) |
| Workflow | `start_review`, `review` (the critic: accept, or reject regions with why), `start_fixes`, `finish_fixes` (a letterer's batch of rejected regions), `export_project` (script, CBZ) |

**Lettering.** Each project has a style sheet of presets. By default:

| Preset | Lettering |
|---|---|
| `dialogue` | CC Wild Words, capitals |
| `shout` | bold, 1.3× size |
| `thought` | italic |
| `whisper` | 0.85× size |
| `narration` | Anime Ace |

Text on the art gets `dialogue` when it has a speaker, and otherwise the automatic lettering (Bangers
for sound effects), unless the sheet
defines an `outside` preset (the example run's coordinator added one: Bangers, black with a white
outline). Any region can override its preset with font, size or scale, capitals, bold or italic,
alignment, line spacing, rotation, a stacked layout, colour, outline, a text box or offset, and
padding.
Inline `*italic*` and `**bold**` work for single words, and `--` is drawn as an em dash. Styles are
saved in the page document and survive re-rendering. Lettering decisions are the agent's, made by
looking at the source as a letterer would (which preset a bubble calls for, whether a word drawn
in a tall column is stacked with `layout: "stacked"`); the studio only fits the size, hyphenates a
word too wide for a narrow bubble, sets text that would come out small closer to its bubble's edge,
letters short text that would sit small in a big bubble bigger, and, where nobody chose otherwise,
letters a sound effect as big as it was drawn, turned down its column when it would be a small
caption across.

## Inspector UI

![The studio inspector](docs/studio.jpg)

`http://127.0.0.1:7870` shows the work as it happens:
- each page's progress, state (drafted, rejected, fixed, approved),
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

A local model can also drive the studio through any open-source MCP agent.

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
offline.py            entry point: a folder in, finished pages out, no agent
mangatl/settings.py   the settings (`--set`) and the default style sheet
mangatl/studio/       tools.py (MCP tools), workspace.py (projects: drafts, edits, renders), book.py
                      (a project's files, claims, reviews, notes, glossary), report.py (what agents
                      are told), images.py (what they are shown), web.py + static/ (UI), playbook.md
mangatl/offline/      run.py (the steps), script.py (what the model is asked), prompts.md, words.py (rules for a
                      line), effects.py (sound effects), lettering.py (remedies), llm.py (llama.cpp),
                      progress.py (what the terminal shows)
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

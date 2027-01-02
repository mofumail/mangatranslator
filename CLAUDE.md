# mangatranslator

A manga translation studio driven by agents. `studio.py` runs a local server (UI on 7870, MCP at
`/mcp`): it drafts pages (detect, clean, OCR, size the lettering), and an agent (e.g. a separate
Claude Code instance with the MCP added) translates and letters them. The agent-side workflow is
`mangatl/studio/playbook.md`. No LLM runs in the studio. `offline.py` is the exception: a folder in, finished
pages out, with a local model (llama.cpp) in place of the agents (`mangatl/offline/`, below).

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
uv run python -m pytest -q --ignore=tests/test_pipeline_gpu.py --ignore=tests/test_studio_gpu.py
uv run python -m pytest -q tests/test_pipeline_gpu.py tests/test_studio_gpu.py   # GPU, ~2 min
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
  reached 415k context): the playbook has agents batch independent calls into one turn, long books
  get a translator per section. A false
  problem costs twice: its text is re-read, and agents rework what was fine (run 5's "small
  text" on text on the art was a quarter of all result text). Run 6 (18 pages, 6.8M: translator
  48%, coordinator 41%): small text in the translator's `set_script` results drove a fifth of
  its turns (now only the critic and the letterers see it, but for `tiny text`), and the coordinator lettering pages
  itself was an eighth of the run. Run 7 (36 pages, 12.7M: letterers 50%, coordinator 35%,
  translator 15%) is why there is a critic loop, below.
  `eval/usage.py` lists Claude Code's advisor calls apart; they aren't the studio's.
- The page document is the working page: `pipeline/work.py` `load` turns its blobs into arrays and
  `save` turns them back, so a new `Region` field is stored by being declared (`project/model.py`);
  `tests/test_project.py` fails until its round-trip test sets it. `eval/rebuild_check.py` proves
  that every page renders the same from its project file alone.
- Project files: a draft and an edit put their blobs inside `Project.batch()`, written with the
  page in one commit (a commit per blob, each a sync to disk, was most of a draft's time). Blobs
  are PNGs encoded by Pillow: pyoxipng holds the GIL while it works (seconds on a big page),
  stalling every other thread; an edit re-encodes only what changed (`Project.encoded`). Output
  pages are optimised by oxipng in a child process, on a temp file beside the page then moved
  over it (`common/images.py` `_oxipng`): no bytes through pipes, whose 4 KB writes each wait for
  the GIL while other threads are busy.
- What an agent sets on a region (`store.HISTORY`) is kept in the page's history, by comparing the
  page with the one stored: every save with a label is an entry (`Project.region_history`).
- A page follows its project's current settings, not those it was drafted with (`WorkPage` is given
  them on every load).
- Editing a drafted page never re-sorts its reading order (the translator's fixes stand): new
  regions are inserted where they belong (`pipeline/regions.py` `add_text`).
- Fonts `fonts/CC Wild Words` and `fonts/Anime Ace` are licensed, user-supplied and gitignored; the
  studio's default style sheet uses them. Comic Neue and Bangers are bundled (OFL).
- The studio's lettering defaults (presets, em dash, synthetic styles, `grow_short_text`,
  `hyphenate_narrow`, `tighten_narrow`) are off in the harness (`PLAIN`) and the studio GPU test, so a
  page can be compared pixel for pixel with the harness output; `ref-grow` covers
  `grow_short_text`.
- Narrow bubbles: text that would come out under `SMALL_TEXT` (0.75) of its cap gets a word of 6+
  letters broken with a hyphen when each break makes it 1.2x bigger, and its trailing marks on their
  own line for the same gain ("AHH/...") (`hyphenate_narrow`, `typeset/layout.py`); everything else
  lays out as without it. Kept `\n` lines aren't hyphenated;
  a hint names the size it would get without its breaks (`without line breaks: 28px`). Names the
  English dictionary can't break go by romaji syllables (`typeset/text.py` `_romaji_breaks`). A style's
  `hyphenate: false` wins. Where it is still small it is set closer to the outline
  (`tighten_narrow`, `typeset/page.py` `_in_bubble`), unless its style has a `padding` or a `box`.
- Problems and hints are short codes with their numbers (`small text: 11px of 22px`, `crosses the
  outline`, `touches the edge`): what to do about each is the playbook's, not the result's.
  `crosses the outline` is measured on the ink as drawn (box, offset, rotation) against the
  detected bubble, with ~3 px of tolerance (`typeset/draw.py` `_crosses`); `covers r2`, `runs off the
  page` and `crosses its panel's border` on the ink of text on the art (`typeset/page.py` `_misplaced`).
  One is told to the translator too, as fixing it then costs a line instead of a round of critic and
  letterer: `tiny text` (under 0.56 of its cap: critics rejected 8 of run 9's 11, and none of the 11 above it;
  never of text at the page's dialogue size or above). `quiet` is the critic's (an effect or title drawn large, under 0.4
  of the source lettering's length, its separately detected pieces included: run 9's critics rejected them up to
  0.397 and accepted them from 0.403; only lettering 1.5x the page's size counts, so not small print,
  and speech on the art isn't measured; `typeset/page.py` `_quiet`).
- Lettering decisions belong to the agent, as to a professional letterer: the studio measures and
  fits sizes, it doesn't choose presets or stack letters on its own (`LetterStyle.layout`), but for
  text on the art with a speaker, which is `dialogue`, katakana nobody says in a bubble, which is `sfx`
  (`style.default_preset`), and a sound effect or title drawn loud: up to 6 source letters are set as big
  as they were drawn, one or two English words are turned down their column where that makes them 1.5x
  bigger, and an effect over a bubble moves off it. Print too wide for its column goes down it. A `size`, `scale`, `box`, `rotation`
  or `layout` of the agent's replaces that. A
  bubble keeps the agent's `\n` lines as written (`Setting.keep_breaks`) and only
  wraps them further when they don't fit at the minimum size, reported as `line breaks re-wrapped`;
  text on the art wraps inside long lines (run 5's one-utterance-per-line blocks).
- Prose quality (#37): the playbook treats `~N` as room, not a cap, and puts
  rebreaking and room before cutting words (cuts made run 6 stiff). An editor reads the English
  alone (`get_script(source=false)`).
- The critic loop (#49): the studio letters every page, a critic rejects regions, letterers fix only
  those (`Book.review` / `finish_fixes`: page states drafted, rejected, fixed, approved; two rounds).
  Before it, half of a run was letterers going over every page with something flagged. Each role's
  first call returns all it needs (`start_review`, `start_fixes`), and an edit returns its regions
  close up, so that nobody spends a turn on looking. The studio rejects by itself only what is
  plainly wrong (`report.plainly_wrong`); small text is the critic's to judge, and an edit's result
  doesn't name it on accepted regions. The coordinator reads only its own part of the playbook, and
  runs as `claude --agent manga-coordinator`. Run 8, the first with it: 3.0M for run 7's 36 pages, 84k per
  page (translator 54%, letterers 24%, coordinator 13%, critics 7%).
- What run 8 got wrong (#50): critics saw only the rendered pages, so they accepted effects set small,
  one left in Japanese and a drawing painted over: each image of three pages now comes with one of
  their originals (18 pages per critic, which keeps a result at twelve images). They asked for sizes a
  bubble can't hold, and a letterer spent 14% of the run on them: the studio's size is already the
  biggest its words allow, so critics never name one. Breaks no letterer would make are a problem
  (`typeset/text.py` `bad_breaks`), letterers get even shares (`Book.batch_to_fix`), and a page whose art
  a letterer changed comes back to the critic whole.
- What run 9 got wrong (#51): 5.2M for the same 36 pages, 145k per page, half of it letterers and the
  reviews of their fixes; 17 of 39 rejections were cleaning. Letters are found in part on big brush strokes,
  so a solid shape that is mostly letters is erased whole, out of its box only when it is a brush's or
  nearly all letters (`detect/glyphs.py` `letters_in`: thin ones are as often a line of the drawing), and
  comes back whole where the original lettering stays (`typeset/page.py` `_strokes_back`).
  `fix_regions(clean=...)` had looked for letters again and found none, so boxes were sent three to five
  times: now what is mostly in the box goes (plain paper), or the box is redrawn (art). `restore` brings
  the original back (a staff had been restored with five regions of "WWWW"), `backing` is a solid
  box under text on the art, and fills have the paper's exact colour (246 isn't white).
- What run 10 got wrong (#52): 3.8M for the same 36 pages, 106k per page, 24 rejections, 14 of them of
  regions rejected in runs 8 or 9 too: defects of the studio's, so each cause became a rule, with a test
  that names its page.
  Cleaning (`clean/outside_text.py`): letters on plain paper are painted over, not redrawn by LaMa
  (`ALL_PAPER`); dark letters on a light ground are erased a little past their box, with the small
  readings it cuts (`_reach`, `_whole_marks`); lines and frames of the drawing in a text's box stay,
  a staff too (`_dark_rules`, not on a dark ground); a
  text on dark strips gets their colour as its `backing` (`_plate`); a bubble's thin outline survives
  its fill (`clean/bubbles.py` `_rim`); a text's colour is that of its letters before what their
  outlines tell (`clean/text_color.py` `_seen`).
  Lettering (`typeset/page.py`): a turned text in a bubble is fitted at its angle (`_laid_out`), loud
  speech on the art is as big as its source (`measure_on_art`, up to 1.6x the dialogue) with room taken
  beside it, no break leaves "-ED" or a lone letter after dots.
  A cleaning rule is judged on before/after sheets of every reference set, not on the test chapter:
  erased past their box too, the pink moans of djn came back with their rings filled in white
  (`_dark_ink`). Not solvable in code: a line too long for a 49 px lobe (005), a dash that is as likely
  part of the drawing (029).
- What run 11 got wrong (#53): 3.8M again, 106k per page, though rejections fell to 16 and the letterers'
  cost halved: the translator's rose to 1.95M, 1.55M of it in nine turns after the script was written, in
  which it sized, turned and moved text and looked at the lettered pages, as the playbook had it do for
  `quiet` effects. The critics rejected what it made; the studio's own lettering of the same words was
  better. So `set_script` takes `presets` by name and nothing else of a style, leaves out what it doesn't
  know and says so (`ignored`: one wrong preset had the script of six pages sent twice), and doesn't tell
  of `quiet`. New rules (`typeset/page.py`): an effect's size is the room each letter has when it is
  measured in brush strokes (`STROKES`), text bigger than the dialogue keeps a margin in keeping with its
  size (`BIG_PADDING`), big speech on the art is bold. A small blank piece of an effect (ッ), or one linked
  to it, isn't "not translated" (`_whole_of`). `clean` over text with a `backing` is refused: between its
  strips is art (034's cat ear). Letters are drawn on a layer of their own (`typeset/draw.py`): the art
  around a turned text was resampled with it, most of a page for a tall one. Tried and dropped: erasing white brush strokes whole, as is done with dark
  ones; it took white hair and cloth with it (009).
- A flat fill covers its region's whole box, which is grown past the detected text, but for the art in it
  (`clean/outside_text.py` `_around_art`, kept in `Fill.keep_out`). It isn't turned with the text: a turned one
  left the source lettering beside it.
- skia's bundled fontconfig prints "Fontconfig error" lines at start; entry points call
  `mangatl.typeset.fontconfig.start_fontconfig_quietly()` first. Never pipe fd 2 through a Python
  thread (it deadlocks on the GIL).
- Harness reference: `eval/runs/ref` (drafted + lettered with `eval/fixtures/`). Settings are stored
  in every project file and validated on load (extra fields forbidden): removing a setting makes
  older projects and runs unloadable, so take a new `ref` after settings changes.
- The MCP SDK is v2 (`mcp.server.mcpserver.MCPServer`, not FastMCP); sync tools run in worker threads.

## Offline mode (`offline.py`, `mangatl/offline/`)
- It drives the studio's own code (`StudioProject`: draft, edit, `try_variants`) and adds only what agents did.
  A change to drafting or lettering reaches it by itself; don't fork either for it.
- The model (Gemma 4 12B, no thinking) is asked small questions whose answer is held to a JSON schema, and its
  answers are checked by rules (`words.py`), a table (`effects.py`) or a render (`lettering.py`). Judge a change on a
  chapter's whole script beside the agents' (`script.md`), not on one line.
- Speed is all of the model on the card: the 12B with its draft model (MTP) writes 120 tokens a second, 230 over
  four questions at once (`together`), against 40 for the 26B, which doesn't fit 12 GB at any quant (2-bit: 9.5 GB
  and its context; slower than the 12B, and it mixed speakers up). `--fit` left some of it off the card (1.5x
  slower), hence `-ngl 99`. Drafting leaves 334 MB of CUDA on the card, which ended a run from nothing when the
  context was 16-bit: test on a folder that isn't drafted yet. A server that dies is started again, partly on the CPU.
- Every answer has a `max_tokens` fitted to its question: the 12B runs in circles now and then (8,000 tokens, a minute).
- Who speaks, as the agents had it on ch6 (116 lines, a man and the demon he turns into counted as one; the 26B: 103). Looking page by page and naming people as they come:
  91 or 30, by luck, as two men got one label. So the chapter is looked through first, pages side by side
  (`script.meet`), and its people are the choices for every page: 94 and 95. Tried and dropped: thinking (4,000-5,000
  tokens and no answer, twice), a second look once the names are known, whom each name belongs to by its pages,
  whether two speakers are one person in two shapes (it has the proof and says no: harmless, they talk the same way).
- Looking, the model takes the nearest face for the speaker; reading the lines alone it knows who *must* have said
  them but guesses where they don't tell. So words win only with proof (`script.who_says`: "my attack", a name
  called, whose pronoun it is). That pass's literal reading of each line (`Line.means`) goes to the translator and the
  editor: without it "his" and "your" were mixed up, and described ("asks why he is alive") it did the same.
- Sound effects: read close up without a list, the model makes them up (ガッ as シュッ five times), and overrules
  right reads. It chooses among look-alikes of what the OCR read (`effects.may_be`), and a read that is in the table
  stands. The edit pass must quote the line it changes (`now`), or its rewrites slip to neighbours.
- The terminal is `offline/progress.py`'s (rich) while a run goes: `log_message(show=True)` is the line under the
  steps (draft and start only), `warn=True` stays above them, and prints of libraries go to the log. A new step
  goes in `STEPS` with its usual seconds, which the time left is guessed from. `together` doesn't wait for its
  answers when it is stopped, and the server is in a session of its own: at Ctrl-C it stopped answering without
  ending, and the run hung on it.
- State is in `offline_data/<run>/` (`runs.py`): run.json (what was asked, how far it is), the studio project, and in
  its `offline/` a file per story named by a hash of its pages, written whole after each step. Every start is a new
  run; `--resume <run>` goes on with one, so after changing a prompt start anew. Tested with `kill -9` in drafting,
  looking and translating. The server dies with its run (`llm._bound`): after a `kill -9` it had kept 9 GB of the card.
  Test runs leave their folder in offline_data/: delete those you started, and no other.
- Collections (`stories.py`): nothing the model is told goes from one story to another, and a step has all stories
  asked about side by side (`together`) before the next step starts. A missed border (two
  stories share a cast, and lines of one may go to the people of the other: 057 of the test collection) costs less than
  a false one (the second half doesn't know the first). On contact sheets alone title pages of chapters and changes
  of scene begin stories, some by both of their sheets (14 false cuts in nine books); the closer look at every
  candidate, which has to say first who is on both sides, leaves 2. Tried and dropped: 6 pages in a row (faces too small), 8 pages on each
  side in the closer look (finds fewer), cutting without it where both sheets agree.
- The questions asked side by side share one context, and when they outgrow it the server fails all of them, which
  ended the run: each waits until what it may come to is free (`llm.Room`), and is asked again alone if that was
  guessed too low.
- One card: the studio's models are unloaded (`Engine.release`) before the language model loads, and it takes
  about 9 GB. Don't run it beside the GPU tests or the harness.

## Layout
- `mangatl/offline/`: run.py (the steps), runs.py (each run's folder, name and lock), stories.py (where a collection's stories begin), script.py (what the
  model is asked), prompts.md, words.py, effects.py,
  lettering.py (a problem's remedies, tried and kept when they measure better), llm.py (llama-server),
  progress.py (what the terminal shows)
- `mangatl/studio/`: tools.py (MCP tools: names, checks, what a result shows), workspace.py (projects:
  drafts, edits, renders with outcomes, export), book.py (a project's files without its pages:
  state, claims, reviews, notes, glossary, activity), report.py (what agents are told about a
  page), images.py (what they are shown), web.py + static/ (inspector UI), playbook.md (split by
  role: coordinator, translator, editor, critic, letterer); `docs/agents/` (a Claude Code agent
  definition per role)
- `mangatl/pipeline/`: draft.py (drafting a file, long strips cut into sections by strip.py),
  work.py (`WorkPage`: a page being worked on, loaded and saved), regions.py (regions edited by hand:
  text on the art added, split or merged as drafting would have found it; cleaning touch-ups)
- `mangatl/typeset/`: page.py (a page measured and rendered: caps, areas, frames), layout.py
  (`Setting` -> `Layout`: fitting one text), draw.py (drawing and measuring it), text.py (lines
  and hyphens), shaping.py, fonts.py, style.py (per-region lettering), sfx_labels.py
- `mangatl/engine/`: models, VRAM budget, priority GPU slot, jobs; `mangatl/ml/`: the networks
  that aren't in a library
- `mangatl/project/`: page document, blobs, the SQLite project file
- `mangatl/detect/`, `ocr/` (reads.py: rules without models), `clean/`
- Options nobody used were removed: what isn't in `mangatl/settings.py` is a constant beside its
  use. The studio translates Japanese to English only.

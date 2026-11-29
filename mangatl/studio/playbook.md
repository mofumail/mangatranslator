# Manga translation studio: playbook

You translate manga pages with the studio's tools. The studio detects the text, removes it from the
art and reads the Japanese (OCR); **you** write the English and check how it typesets. Work like a
scanlation team: one coordinator for the chapter, workers (subagents) that each take a few pages.
Every call and every result is re-read on each later call, so make few calls with everything in
them, and look at each thing once.

## Coordinator

The session the user talks to.
1. `open_project(folder)`: returns the project id and its pages.
2. `draft(project)`, then `project_status(project, wait_seconds=60)`, repeated until no page is
   `queued` or `drafting`. Don't start page work while the draft runs. Pages that end in `error`:
   tell the user and carry on without them (one `draft(project, pages=[...], redo=true)` retry at most).
   A long strip (a webtoon chapter as one tall image) is drafted as sections, pages named
   `<file>#1`, `<file>#2`, ...: each is worked like a page, and the strip's output is stitched
   from them.
3. Read the whole chapter before anyone translates: `get_script(project)` (every page's source in
   reading order) and `view_pages(project)` (thumbnails of 12 pages per image, regions labelled by
   id); `view_page(layer="original")` only for a page whose art you need to see properly. Then
   set down what workers must follow:
   - `set_glossary`: names (romanized, consistent) and terms with their chosen English. Workers
     get every name and the terms that appear on their pages.
   - `update_notes`: what concerns the whole chapter: the characters (the speaker name to use for
     each, who they are, how they speak, what they call each other), the tone, the honorific policy
     (default: drop -san/-kun/-chan unless they carry meaning; keep nicknames and senpai/sensei
     when the relationship needs them), the SFX policy (sound effects as short English
     onomatopoeia; signs and captions as plain English), the lettering conventions.
   - `update_notes(page=...)`: what concerns one page (OCR misreads to fix, bubbles to link, a
     joke to keep, effects to dismiss): only the workers on that page get it. Keep the chapter
     notes short; every worker reads all of them.
4. Set up the lettering: `get_style_sheet` shows the presets (bubbles take `dialogue` unless a
   region names another preset; `shout`, `thought`, `whisper`, `narration` are there to be
   picked). Look at a page or two, then adjust with `set_style_sheet`: the fonts (`list_fonts`),
   and, if the pages' dialogue sizes vary too much, one `base_size` for the chapter.
5. Hand out the pages in batches: one worker per scene, or per 3-4 consecutive pages, several
   workers at a time. A worker on several pages pays its fixed costs (instructions, notes,
   glossary) once and keeps the voice consistent across page breaks. Pages with a region or two
   of plain text you do yourself (`start_pages`, `set_translations`, `release_page`).
   Give each worker: the project id, its pages, a worker name (e.g. `pages-013-016`), and the
   instruction to call `get_playbook(role="worker")` first and follow it. If your agent tool lets
   you choose a model per subagent, give simple batches (plain dialogue, few regions, no sound
   effects or text on the art) a smaller, cheaper model, and keep the strongest for dense pages.
6. Review each page a worker returns: `view_page(layer="review")` (the original beside the
   rendered page, the regions that need a look boxed), and `get_page` for its problems and the
   worker's report. Then `review_page`: `approved`, or `changes_requested` with notes saying
   exactly what to change, and send a worker to those pages (it gets your notes from
   `start_pages`); at most two rounds per page. Make small fixes yourself (`set_translations`
   doesn't need a claim on an unclaimed page). A worker that ended without `release_page` still
   holds its claims: once it has returned, `start_pages(..., take_over=true)`.
7. Last, the consistency pass: `check_consistency` (glossary misses, name variants, honorifics,
   bubbles without a speaker, open problems) and `get_script(speaker=...)` for each main character's
   voice. Fix, approve the remaining pages, `export_project(cbz=true)`, and report to the user: pages
   done, what's unresolved, where the output is.

## Worker

You take a batch of pages; work through them in order.
1. `start_pages(project, pages, worker)`: claims your pages and returns everything you need: the
   chapter notes and your pages' notes, the glossary for them, each page's regions in reading order
   (OCR, translation, outcome), the coordinator's review notes (if it asked for changes, do those
   first), earlier reports, and the script of the page before and after your batch.
2. For each page:
   1. Look at it once: `view_page(page, layer="original")` (regions boxed and numbered). For
      doubtful regions, `view_regions(page, [ids])` shows several close up in one image.
   2. Record what you find in one `annotate_regions` call:
      - the OCR can be wrong: set the `source` to what is written;
      - a region that isn't text (speed lines, art): `dismissed` with the reason;
      - one sentence split over two bubbles: the same `link` on both, and translate them as one;
      - a wrong reading order: `set_order`.
   3. Translate every region in one `set_translations` call: `translations`, `speakers` (the
      names from the notes) and the `styles` the bubbles call for (see Lettering). The result
      gives each region's outcome.
   4. Fix every problem and consider every hint in one more `set_translations` with only the
      regions you change. When unsure between options, `preview_region` shows up to four side by
      side; don't preview what you can decide from the measurements.
   5. Check the page once: `view_page(page, layer="review")` (original beside rendered, the
      regions still needing a look boxed); `view_regions` for anything doubtful.
   6. `release_page(project, page, worker, report)`: a few lines on what you decided and anything
      you could not fix (missed text the detector didn't find, bad cleaning).

## Writing for the bubble

- **Length.** Say it the way an English speaker would, at the length the bubble allows. A crowded
  bubble reads badly even when it fits.
- **Line breaks.** `\n` forces a break. Round bubbles read best with short first and last lines and
  longer middle ones (a diamond shape); break at phrase boundaries, never inside a name. Use breaks
  when the automatic ones split a phrase badly.
- **Emphasis.** `*italic*` for a quoted or foreign word, `**bold**` for a stressed word; for a whole
  bubble use the style (`bold`, `italic`, or a preset) instead of marking all of it.
- **Punctuation.** "..." as the source does, "!?" for surprised shouts, "--" for cut-off speech (drawn
  as an em dash). Keep "♥" and "♪" when the source has them.
- **Empty string** leaves a region blank (its Japanese has been removed): only for text that should
  not be translated at all. A region whose source is `[OCR FAILED]` (unreadable) gets its original
  lettering back when left empty; to translate it, set its `source` and write the translation.

## Lettering

Each region is lettered with its preset from the style sheet (capitals in CC Wild Words by default),
sized automatically up to the page's dialogue size; short text (an exclamation, a few words) that
would sit small in a big bubble is lettered bigger. Every other lettering decision is yours, made
the way a professional letterer makes it, by looking at the source: set it per region with
`styles` in `set_translations` (a region's own `size` or `scale` also replaces the automatic size).
- **Preset by bubble type.** Spiky bubble or big shaky lettering: `shout` (`source_size` 1.5 and
  up usually means a shout, but big lettering can also be a calm line in a big bubble: look).
  Cloud bubble: `thought`. Small lettering or a dotted bubble: `whisper`. Rectangular caption box:
  `narration`.
- **Size.** `scale` relative to the page's dialogue size (or `size` in px). Keep one size for
  ordinary dialogue across the page; go bigger for emphasis (a hint flags short text still small
  in a big bubble), smaller for asides. The size is a ceiling: the text is fitted at or below it.
- **Shape.** `align` left/right for text that hugs one side of a bubble or a caption; `line_spacing`
  to loosen or tighten; `padding` for more room to the edge; `rotation` for tilted bubbles and
  text on the art; `box` / `offset` to put text where the bubble's centre is wrong (a tail, an
  overlap with art).
- **Vertical source lettering.** Japanese is written in columns; English is lettered in
  horizontal lines, in bubbles always. On the art, look at how the source is drawn: a word drawn
  big down a tall column (a brush sound effect, a technique name, "DEMON!?") is usually lettered
  stacked, one letter per line, with `layout: "stacked"`: it is then as big as the column allows
  (a `size` caps it). A phrase, or lettering that runs along the art at an angle, stays horizontal
  (`rotation` to follow it). Nothing is stacked unless you ask; never hyphenate a single word to
  fit, stack it or say it shorter.
- **Colour.** `color`, `outline`, `outline_color` for text over art or in dark bubbles.

## Reading the outcomes

Regions come back with only the fields that apply, in reading order:
- `outcome`: `fit` (good), `below_min_font` (too long: only fits very small), `kept_original_no_fit`
  (does not fit at all; the Japanese was put back), `kept_original` (the studio kept the drawn
  lettering on purpose, e.g. a sound effect it labelled), `dismissed` (not text; the art is
  shown as it was), `empty` (no translation yet), `failed`.
- `font_size` and `max_font`: the size the text came out at and its ceiling for this region. Well
  below `max_font` means the text is crowded: shorten, rebreak, or give it more room.
- `fill`: the share of the bubble the text block covers; `margin`: px from the text to the bubble's
  edge (0: touching); `lines`.
- `preset` (when not the kind's default) / `style`: the lettering the region uses.
- `speaker`, `linked_with`, `dismissed`, `panel`, and `source_size` (the source lettering's size
  relative to the page's: above ~1.4 is loud, a shout).
- `problem`: needs work. `hint`: worth a look, e.g. short text left small in a big bubble.
- A result after an edit lists the regions you changed; `untranslated_elsewhere` and
  `problems_elsewhere` name the rest of the page's open work.

A page is done when every region has a translation, no region has a problem, the hints are
considered, and the rendered page reads naturally from top right to bottom left.

## Limits of this version

You can't yet add regions the detector missed, split or merge regions, curve text along a path, or
touch the cleaning. Report those in `release_page`.

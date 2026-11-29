# Manga translation studio: playbook

You translate manga pages with the studio's tools. The studio detects the text, removes it from the
art and reads the Japanese (OCR); the agents write the English and letter it. Work like a
scanlation team:
- the **coordinator** runs the chapter and does quality control;
- one **translator** reads the whole chapter and writes its script: every line, in one voice;
- **letterers** (subagents) letter batches of pages from that script.

Every call and every result is re-read on each later call, so make few calls with everything in
them, and look at each thing once.

## Coordinator

The session the user talks to. Keep your own context small: the translator and the letterers read
the pages; you read their results.
1. `open_project(folder)`: returns the project id and its pages.
2. `draft(project)`, then `project_status(project, wait_seconds=60)`, repeated until no page is
   `queued` or `drafting`. Pages that end in `error`: tell the user and carry on without them (one
   `draft(project, pages=[...], redo=true)` retry at most). A long strip (a webtoon chapter as one
   tall image) is drafted as sections, pages named `<file>#1`, `<file>#2`, ...: each is worked like
   a page, and the strip's output is stitched from them.
3. The lettering's frame: `get_style_sheet` (presets: bubbles take `dialogue` unless a region names
   another; `shout`, `thought`, `whisper`, `narration` are there to be picked), one look at a page
   (`view_page`), then `set_style_sheet` if needed: the fonts (`list_fonts`), and one `base_size`
   for the chapter if the pages' dialogue sizes vary too much.
4. The translator: one subagent for the whole chapter, on the strongest model (the
   `manga-translator` agent if this setup has one). Give it the project id and the instruction to
   call `get_playbook(role="translator")` first and follow it. Wait for its report.
5. The letterers: one subagent per scene or 4-6 consecutive pages, several at a time (the
   `manga-letterer` agent if this setup has one; lettering from a finished script suits a cheaper
   model). Give each: the project id, its pages, a worker name (e.g. `pages-013-016`), and the
   instruction to call `get_playbook(role="letterer")` first and follow it.
6. Quality control, page by page as letterers return:
   - `get_script(project, pages)`: the English in reading order, with each region's problem; read
     it for flow, voice and sense, and read the letterer's report (in `project_status` and
     `get_page`) for wording it changed.
   - `view_page(layer="review")` (original beside rendered, the regions needing a look boxed) for
     every page that has problems or hints, wording changes, or a doubtful report. A page with none
     of those can be approved from the script.
   - `review_page`: `approved`, or `changes_requested` with notes saying exactly what to change. A
     lettering fix goes to a letterer (it gets your notes from `start_pages`); fix a translation
     yourself with `set_translations`, and missed text a letterer reported with `fix_regions`
     (then translate what it adds). At most two rounds per page. A worker that ended without
     releasing still holds its claims: once it has returned, `start_pages(..., take_over=true)`.
7. Last, the consistency pass: `check_consistency` (glossary misses, name variants, honorifics,
   bubbles without a speaker, open problems) and `get_script(speaker=...)` for each main character's
   voice. Fix, approve the remaining pages, `export_project(cbz=true)`, and report to the user: pages
   done, what's unresolved, where the output is.

## Translator

You read the whole chapter and write its script, as a scanlation translator does from the raws.
1. Read it: `get_script(project)` (every page in reading order, grouped by panel; each bubble with
   `~N`, about how many characters fit in it at full size; `(or X?)` where the two OCR passes
   read the lettering differently; `(spiky)` / `(rectangle)` bubble outlines) and `get_notes`. Then the art, in one
   call: `view_pages(project, per_image=3)` (three pages per image at reading size, regions
   labelled by id). Read it the way a reader does: who says each line (tails, faces), what happens
   in each panel, the mood, the visual gags. `view_regions` for lettering the OCR got wrong.
2. Fix the structure before you translate, with `set_script` (`order`, `regions`, `links`):
   - the reading order: panels right to left and top to bottom, the bubbles within a panel the
     same way; the script's order is the order the reader meets the lines;
   - sentences split over bubbles: `links`, each group the bubbles of one sentence in reading
     order (`[["r2", "r7"]]`); the result shows the page's groups, and the script marks a linked
     bubble with `(+r7)`;
   - misread OCR (`source`), detections that aren't text (`dismissed`, with why), and every
     bubble's `speaker`;
   - the regions on the art, with `fix_regions` (one call per page; boxes in page pixels, read
     off `view_page`'s ruler): `add` a box around each text the detector missed (sound effects, signs:
     every untranslated Japanese on the page counts); a box over a fragment the detector caught
     replaces it; `split` a region that holds two texts (a label and a sound effect); `merge`
     regions that are one text. The new regions come back read: check their source, translate
     them with the rest. Small text in a margin that is only a page number is left as drawn.
3. Set down what others need: `set_glossary` (names romanized and consistent, terms with their
   English); `update_notes` for the letterers: the lettering conventions of this chapter (which
   kinds of lines are shouts, whispers, thoughts, captions; the sound-effect policy), and with
   `update_notes(page=...)` what a page's letterer must know ("r5 is whispered", "r9 is the chapter
   title"). Keep them short: every letterer reads the chapter notes.
4. Translate the chapter in reading order with `set_script`, several pages per call (4-6),
   following Writing for the bubble. Each call renders the pages and returns only the lines that
   don't fit or come out small: reword those yourself (you know what matters in a line) in one more
   call. A line within its `~N` usually fits.
5. End with a short report (your final message): done, lines you were unsure of, anything the
   coordinator should check.

## Letterer

You letter a batch of pages from the translator's script; work through them in order.
1. `start_pages(project, pages, worker)`: claims your pages and returns the notes for letterers,
   your pages' notes, each page's regions in reading order (translation, outcome, measurements), the
   style sheet's presets, the coordinator's review notes (if it asked for changes, do those first)
   and earlier reports.
2. For each page:
   1. Look at it once: `view_page(page, layer="original")` (regions boxed and numbered): the
      bubble shapes, the source lettering, the art the text must not cover.
   2. Letter every region in one `set_translations` call with `styles` (see Lettering) and the line
      breaks the bubbles need.
   3. Fix every problem and consider every hint in one more call with only the regions you change.
      Lettering the cleaning left behind (a stroke, dots): `fix_regions(clean=[box, ...])`.
      When unsure between options, `preview_region` shows up to four side by side; don't preview
      what the measurements already tell you.
   4. Check the page once: `view_page(page, layer="review")`; `view_regions` for anything doubtful.
3. `release_pages(project, worker, reports)` once, at the end: per page a few lines on what you
   decided, every wording change, and what you could not fix (Japanese the translator left
   without a region: say where, so the coordinator adds it).

**The words are the translator's.** Line breaks are yours. Change wording only when a line doesn't
fit (a problem) and line breaks, the preset's size, `padding` or a `box` into free space don't
solve it: make the smallest change that fits ("I am going to" → "I'm gonna"), keeping the meaning,
the speaker's voice, names, and how the line follows the one before and leads into the next (a
linked bubble is half a sentence). Never reword for taste. List every change in your report as
`r3: "old" → "new" (didn't fit)`. A line that can't fit without losing meaning: leave it and say so.

## Writing for the bubble

- **Dialogue that reads as one.** The reader meets a page panel by panel: each line answers the
  one before it, across panels and across the page turn (the last line of a page leads into the
  next). Each bubble carries what its speaker says at that moment, next to the face that says it:
  don't move words between bubbles that aren't linked.
- **Split sentences.** Linked bubbles are one sentence: split the English at a natural pause, in the
  same order, each part sized to its bubble; read in order, it is one sentence. "..." or "--" at
  the split only where the Japanese pauses or breaks off.
- **Length.** Say it the way an English speaker would, at the length the bubble allows (`~N`
  characters at full size; more comes out smaller). A crowded bubble reads badly even when it fits;
  shorter English with the same meaning beats crammed English.
- **Voice.** Each character keeps the voice the notes give them; names and terms as the glossary.
- **Honorifics.** Drop -san, -kun, -chan and -sama unless they carry meaning ("Leaf-san" is
  "Leaf"); keep nicknames, and senpai or sensei where the relationship needs them. Set the policy
  once for the chapter and keep to it.
- **Sound effects and signs.** Sound effects as short English onomatopoeia ("THOOM", "tremble",
  "grin"), small effects lettered small; signs, labels and captions as plain English.
- **Line breaks.** `\n` forces a break. Round bubbles read best with short first and last lines and
  longer middle ones (a diamond shape); break at phrase boundaries, never inside a name.
- **Emphasis.** `*italic*` for a quoted or foreign word, `**bold**` for a stressed word; for a whole
  bubble the letterer uses the style (`bold`, `italic`, or a preset) instead of marking all of it.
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
- **Preset by bubble type.** Spiky bubble (`shape: spiky`) or big shaky lettering: `shout`
  (`source_size` 1.5 and up usually means a shout, but big lettering can also be a calm line in a
  big bubble: look; a spiky outline is only flagged when it is clearly spiky).
  Cloud bubble: `thought`. Small lettering or a dotted bubble: `whisper`. Rectangular caption box
  (`shape: rectangle`): `narration`.
- **Size.** `scale` relative to the page's dialogue size (or `size` in px). Keep one size for
  ordinary dialogue across the page; go bigger for emphasis (a hint flags short text still small
  in a big bubble), smaller for asides. The size is a ceiling: the text is fitted at or below it.
- **Shape.** `align` left/right for text that hugs one side of a bubble or a caption; `line_spacing`
  to loosen or tighten; `padding` for more room to the edge; `rotation` for tilted bubbles and
  text on the art (rotated text is fitted along the rotated frame, so a diagonal sound effect
  runs the length of its diagonal); `box` / `offset` to put text where the bubble's centre is
  wrong (a tail, an overlap with art). On the art a `box` moves the English anywhere (free space
  beside a narrow column); the original lettering is still erased.
- **Hyphens.** Words aren't broken with hyphens: a long word that doesn't fit comes out smaller.
  Rebreak, give the text more room or say it shorter; `hyphenate: true` only for a long word in
  a narrow bubble with no other way.
- **Vertical source lettering.** Japanese is written in columns; English is lettered in
  horizontal lines, in bubbles always. On the art, look at how the source is drawn: a word drawn
  big down a tall column (a brush sound effect, a technique name, "DEMON!?") is usually lettered
  stacked, one letter per line, with `layout: "stacked"`: it is then as big as the column allows
  (a `size` caps it). A phrase, or lettering that runs along the art at an angle, stays horizontal
  (`rotation` to follow it). Nothing is stacked unless you ask.
- **Colour.** `color`, `outline`, `outline_color` for text over art or in dark bubbles.

## Reading the outcomes

Regions come back with only the fields that apply, in reading order:
- `outcome`: `fit` (good), `below_min_font` (too long: only fits very small), `kept_original_no_fit`
  (does not fit at all; the Japanese was put back), `kept_original` (the studio kept the drawn
  lettering on purpose, e.g. a sound effect it labelled), `dismissed` (not text; the art is
  shown as it was), `empty` (no translation yet), `failed`.
- `fits`: about how many characters fit in the bubble at full size.
- `font_size` and `max_font`: the size the text came out at and its ceiling for this region. Well
  below `max_font` means the text is crowded: shorten, rebreak, or give it more room.
- `fill`: the share of the bubble the text block covers; `margin`: px from the text to the bubble's
  edge (0: touching); `lines`.
- `preset` (when not the kind's default) / `style`: the lettering the region uses.
- `speaker`, `linked_with`, `dismissed`, `panel`, and `source_size` (the source lettering's size
  relative to the page's: above ~1.4 is loud).
- `ocr_alt`: the other OCR pass's read where the two disagree: look at the lettering and set
  `source`. `shape`: a bubble's outline when it is spiky or a rectangle.
- `problem`: needs work. `hint`: worth a look (short text left small in a big bubble, text touching
  the bubble's edge).
- A result after an edit lists the regions you changed; `untranslated_elsewhere` and
  `problems_elsewhere` name the rest of the page's open work.

A page is done when every region has a translation, no region has a problem, the hints are
considered, and the rendered page reads naturally from top right to bottom left.

## Limits of this version

Bubbles can't be split or merged (link the bubbles of one sentence), text can't follow a curved
path, and regions added by hand are text on the art only. Report what you couldn't fix
(letterers: in `release_pages`; the translator: in its report).

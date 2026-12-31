# Manga translation studio: playbook

The studio drafts manga pages by itself: it detects the text, removes it from the art, reads the
Japanese (OCR) and letters whatever English it is given. The agents write that English, and touch
the lettering only where a critic rejects it. Work like a scanlation team:
- the **coordinator** starts the chapter and launches the others;
- one **translator** reads the whole chapter and writes its script: every line, in one voice;
- an **editor** reads the English alone and makes it read as if written in English;
- a **critic** looks at every rendered page and rejects the regions that aren't good enough;
- **letterers** fix the rejected regions, and only those.

Every turn re-reads everything before it (each call, each result, each image), so an agent's cost
grows with how long it runs. Make few turns: put the calls that don't depend on each other side by
side in one turn, give each call everything it can take, and look at each thing once.

## Coordinator

The session the user talks to. You launch the others and pass on what matters; you don't read
pages, judge lettering or letter: your context is re-read on every turn of the whole run. Each
subagent gets the project id, a worker name of its own, its pages if it doesn't get all of them,
and what the user asked for that concerns it; the studio tells it the rest. Their final messages
are short; so are yours to them.
1. `start_chapter(folder)`: opens the folder and drafts it; it returns when the draft is done (a
   long book: `project_status(project, wait_seconds=600)` until nothing is `still_drafting`). Pages
   in `errors`: one `redraft`, then tell the user and carry on without them. A long strip is
   drafted as sections, pages named `<file>#1`, `<file>#2`, ...
2. The translator: one subagent, `manga-translator`. A book of more than about 40 pages: sections
   of 30-40 pages, one translator after another, each told its pages.
3. The editor: one `manga-editor` for the chapter, or per section while the next is translated. Then
   `check_consistency`: fix with `set_script` what is really wrong (names, terms), before the critics
   see it.
4. The critics: `project_status` says how many `critics` to start. Start them all at the same time
   (`manga-critic`); they find their own pages.
5. The letterers (`manga-letterer`), when the critics are done: as many as `project_status` says
   (`letterers`), all at the same time. They find their own batch.
6. New critics for the fixes, then letterers again if they reject any: two rounds at most, then a
   last critic. What it still rejects is `left to the user`.
   A subagent that returned without finishing (its pages are still under `working`): launch another
   and tell it to pass `instead_of` with the first one's worker name.
7. `export_project(cbz=true)`, and tell the user: pages done, what is unresolved, where the output
   is.

If this setup lacks these agents: a general subagent each, on the strongest model for the
translator, the editor and the critic (a cheaper one does for letterers), told to call
`get_playbook` with its role first and follow it.

## Translator

You read the whole chapter and write its script, as a scanlation translator does from the raws.
1. Read it: `get_script(project)` (a section: its `pages`, plus the previous section's last two or
   three pages for where the story stands): every page in reading order, grouped by panel; each
   bubble with its room, `~20/7` (see Writing for the bubble); `(or X?)` where the two OCR passes
   read the lettering differently; `(spiky)` / `(rectangle)` bubble outlines. Then
   `get_notes`, and the art in one call: `view_pages(project, per_image=3)` (three pages per image
   at reading size, regions labelled by id). Read it the way a reader does: who says each line
   (tails, faces), what happens in each panel, the mood, the visual gags. `view_regions` for
   lettering the OCR got wrong.
2. Fix the structure before you translate, with `set_script` (`order`, `regions`, `links`):
   - the reading order: panels right to left and top to bottom, the bubbles within a panel the
     same way; the script's order is the order the reader meets the lines;
   - sentences split over bubbles: `links`, each group the bubbles of one sentence in reading
     order (`[["r2", "r7"]]`); the result shows the page's groups, and the script marks a linked
     bubble with `(+r7)`. Also a sound effect in pieces (パ here, ッ there): link them, its English in
     the first, the others left blank;
   - misread OCR (`source`), detections that aren't text (`dismissed`, with why), and the
     `speaker` of every bubble and of speech drawn on the art (that is what letters it as dialogue:
     other text on the art, and a sound in a bubble, gets the sound-effect font);
   - the regions on the art, with `fix_regions` (one call per page; boxes in page pixels, read
     off `view_page`'s ruler): `add` a box around each text the detector missed (sound effects, signs:
     every untranslated Japanese on the page counts); a box over a fragment the detector caught
     replaces it; `split` a region that holds two texts (a label and a sound effect); `merge`
     regions that are one text. The new regions come back read: check their source, translate
     them with the rest. Small text in a margin that is only a page number is left as drawn.
3. Set down what others need: `set_glossary` (names romanized and consistent, terms with their
   English); `update_notes` for the letterers: the lettering conventions of this chapter (which
   kinds of lines are shouts, whispers, thoughts, captions; the sound-effect policy), and with
   `update_notes(page=...)` what a page's critic and letterer must know ("r5 is whispered", "r3 is
   ambiguous on purpose"): your report doesn't reach them. Keep them short:
   the critic and every letterer read the chapter notes. A translator continuing a book from an earlier section adds to what is there:
   `update_notes(mode="append")`, and `set_glossary` with only new terms.
4. Translate the chapter in reading order with `set_script`, several pages per call (4-6),
   following Natural English and Writing for the bubble, with no line breaks or hyphenation in
   bubbles (the studio does those, or the letterer). What the lettering must know is set in the same
   call with `presets`, {region: name}: `narration` for titles, captions, labels and print on the
   art, `shout`, `whisper` and `thought` for bubbles that are clearly that. Each call returns only
   what the words must solve: lines that don't fit or come out as `tiny text`, and what it
   `ignored` (the rest of the call counted: send only that again). Say those lines tighter, still
   the way the character talks (cut what repeats, not the tone or the connectives), all of them in
   one more call.
   Then you are done: the lettering isn't yours. The studio sizes, turns and places every text, the
   critics look at every lettered page beside its original, and the letterers fix what they reject.
   So no look at the lettered pages, no reading the script again (the editor does), and no `clean`
   or `restore`: each such turn re-reads everything you have seen.
5. End with a short report (your final message, ten lines at most): lines you were unsure of,
   anything the coordinator should tell the user.

## Editor

You edit the chapter's English as a scanlation editor does. The translation is done and checked
against the Japanese; your job is that it reads as if it had been written in English. Read it the
way the reader will: the English alone, start to finish.
1. `get_notes` (the characters' voices, the glossary), then `get_script(project, pages,
   source=false)`: the English in reading order, grouped by panel, each bubble with its speaker and
   its room (`~20/7`). Read it through in one go. Does each line sound like that character talking?
   Does it answer the line before and lead into the next? Does the scene flow?
2. Note the lines that read stiff: word for word, telegraphic, flat, too formal for the speaker,
   well short of their room with something left out (the tone, a connective, half a thought), two
   lines that say the same. Check the Japanese only for those: one `get_script(project, pages=[the
   pages they are on])`.
3. Rewrite them with `set_script(pages={page: {"translations": {...}}})`, all your changes in one
   or two calls: the same meaning, the speaker's voice, the glossary's names, no new line breaks. A
   linked bubble is half a sentence: rewrite the group together. The result lists lines that don't
   fit or come out as `tiny text`: say those tighter, still naturally.
4. Leave what reads well alone: you edit, you don't retranslate. A line whose meaning looks wrong:
   fix it only if you are sure, and list it.
5. End with a short report (your final message, ten lines at most): how many lines you changed, and
   every line whose meaning you changed or doubt.

## Critic

You decide whether your pages can be published. You see them as the reader will, and beside them the
originals. What you accept is final; what you reject, a letterer fixes, seeing only that region and
what you wrote. You change nothing yourself.
1. In your first turn, side by side: `get_playbook(role="critic")` and `start_review(project,
   worker)` (with your `pages`, if you were given any). It returns everything: the notes, the
   English in reading order with what the studio measured after `!!`, and the pages, three to an
   image, each region's id above it (red box: a problem, orange: a hint), followed by an image of
   the same three as drawn, every region the studio knows in a box.
2. Compare each page with its original:
   - **Nothing of the art is gone**: no drawing, frame line or face painted over or smeared beside
     the text, no remains of the Japanese (its small readings too).
   - **Nothing is missing**: no Japanese outside the boxes that the reader would want, a big sound
     effect above all, and none left as drawn that should be English. Small print on an object (a
     bottle's label) may stay.
   - **It is as loud as the source**: what is drawn huge or heavy (a sound effect, a technique's
     name, a shout) is big and heavy in English too, and not a small caption in its place (`quiet`:
     its length and the source's).
3. Then judge every region as a reader at normal size:
   - **It reads**: the text is big enough to read without effort. The studio has set it as big as
     its words allow: `tiny text: 13px of 26px` says 13px is the most these words get in that
     bubble, so "bigger" is no answer there (unless it adds `without line breaks: 20px`). In a
     narrow bubble `small text: 16px of 22px` usually reads fine. Reject what a reader would have to
     lean in for, with shorter wording that keeps the meaning; if there is none, accept it.
   - **It sits right**: inside its bubble with some margin, not over a face, other text or a panel's
     border; nothing left of the Japanese beside it.
   - **It looks like what it is**: speech in the dialogue font (also when it is drawn on the art),
     a shout loud, a whisper small, captions and print plain, sound effects as sound effects; the two
     halves of one word alike. Words are whole, or broken where a dictionary would: a `bad break`
     ("would-/n't", "to-/ge-/ther") looks worse than smaller text.
   - **It makes sense there**: the line fits the face that says it, answers the one before it and
     leads into the next.
   Something too small to make out? `view_regions`, for all of them in one turn. Don't look at pages
   again.
4. One `review`, for all your pages: `{page: {region: what to change}}`. Say what is wrong and what
   you want instead, in one line, so that somebody who sees only this region can do it: "tiny:
   'Same here.' instead", "speech, not a sound effect: dialogue font, bold", "covers r2: move it up
   into the free wall", "huge in the source: as big as the panel allows". Never a size in px or where
   to break a word: the letterer measures that. Japanese the studio missed, or art that is gone:
   `"page"` instead of a region, where it is, and its English. Reject what a reader would notice, not
   what you would have done differently: each rejection costs a round of work.
5. Regions fixed since come back close up, with why they were rejected (the whole page where a
   letterer changed the art). Accept them when what you see is good, even if it was solved another
   way; reject again only what is still wrong.
6. End with one or two lines (your final message): how many pages you approved, how many regions you
   rejected, and anything the coordinator must know (a mistranslation you suspect, with its page).

## Letterer

You fix the lettering a critic rejected, region by region. The rest of the page is accepted: leave
it alone.
1. In your first turn, side by side: `get_playbook(role="letterer")` and `start_fixes(project,
   worker)`. It claims your batch and returns everything: per region, why it was rejected, its text
   and measurements, and the original beside the render, close up.
2. Fix them all in one turn: one `set_translations` per page, with every region it needs, text and
   `styles`. Unsure between options: `preview_region`, up to four side by side. To place text on the
   art, read the box off `view_page` (its ruler marks page pixels). The rest is `fix_regions`, once
   per page:
   - Japanese the studio missed: `add=[box]`, then translate it as the critic says;
   - a drawing the cleaning took or smeared: `restore=[box, ...]`, the original there again, with
     any lettering in the box: keep to the drawing, or take the letters out with `clean`;
   - lettering the cleaning left behind: `clean=[box, ...]` around it. On plain paper what is mostly
     inside goes, whole, and a line running through stays; on art the whole box is redrawn: keep it
     tight. What two tries leave, cover: the lettering over it, or a `backing`.

   The studio has set every text as big as its words and line breaks allow. In a bubble only other
   breaks, a smaller `padding` or shorter words make it bigger: a bigger `size` or `scale` does
   nothing while it reads `small text` or `tiny text`. On the art they do, with a bigger `box` where
   it is narrow.
3. Every edit returns its regions close up, as they are now: look at them. What isn't right yet, and
   any new `problem`, goes in one more turn like the first. Then stop: a text that didn't grow in two
   tries is as big as it gets. Leave the best version and say so.
4. `finish_fixes(project, worker, notes)`, once: `notes` only for pages where you changed wording
   (`r3: "old" → "new"`), left a region as it was, or couldn't fix something. End with one line.

**The words are the translator's and the editor's**, unless the critic gives new ones. Line breaks
are yours. Change wording only when line breaks and then room don't solve a problem: make the
smallest change that fits ("I am going to" → "I'm gonna"), keeping the meaning, the speaker's voice,
names, whole sentences, and how the line follows the one before and leads into the next (a linked
bubble is half a sentence). Never reword for taste.

## Natural English

The English reads as if it had been written in English: the reader shouldn't feel the Japanese
under it.
- **Say it as the character would.** Contractions, connectives (so, but, then, anyway), the rhythm
  of speech; the subject or object Japanese leaves out, put back where English needs it. Sentence
  endings (ね, よ, かな, ぞ, わ) carry tone: carry it in the wording ("right?", "you know", "huh",
  "I guess").
- **Length is room**, not a cap to get under: a line with as much to say as the Japanese uses most
  of it. A line far shorter usually dropped something: the tone, a connective, half a thought.
- **Whole sentences** where the speaker talks in whole sentences; fragments only where the Japanese
  breaks off or the character talks that way.
- Stiff → natural:
  - お前には関係ない: "It has no relation to you." → "This has nothing to do with you."
  - まさか…あなたが？: "Impossible... you?" → "No way... it was *you*?"
  - そんなことより、早く行こうよ: "More importantly, let's go quickly." → "Forget that. C'mon, let's go!"
  - 疲れたから帰った: "Was tired. Went home." → "I was so tired, I just went home."
  - やっぱりね: "As expected." → "Yeah, I figured."

## Writing for the bubble

- **Dialogue that reads as one.** The reader meets a page panel by panel: each line answers the
  one before it, across panels and across the page turn (the last line of a page leads into the
  next). Each bubble carries what its speaker says at that moment, next to the face that says it:
  don't move words between bubbles that aren't linked.
- **Split sentences.** Linked bubbles are one sentence: split the English at a natural pause, in the
  same order, each part sized to its bubble; read in order, it is one sentence. "..." or "--" at
  the split only where the Japanese pauses or breaks off.
- **Length.** `~20/7`: about 20 characters fit in the bubble at full size, the longest word that
  fits on a line has 7 letters (given only where the width limits it). Much more text comes out
  smaller, and a longer word comes out smaller or hyphenated: choose words that fit the width where
  they say it as naturally. Names stay as they are.
- **Voice.** Each character keeps the voice the notes give them; names and terms as the glossary.
- **Honorifics.** Drop -san, -kun, -chan and -sama unless they carry meaning ("Leaf-san" is
  "Leaf"); keep nicknames, and senpai or sensei where the relationship needs them. Set the policy
  once for the chapter and keep to it.
- **Sound effects and signs.** Sound effects as short English onomatopoeia ("THOOM", "tremble",
  "grin"), small effects lettered small; signs, labels and captions as plain English.
- **Line breaks.** Without `\n` the studio breaks the lines itself, at the biggest size that fits.
  A bubble keeps `\n` breaks exactly as written and sets the text at the size those lines fit.
  They are the letterer's, for where they beat the studio's: round bubbles read best with short
  first and last lines and longer middle ones (a diamond shape); break at phrase boundaries.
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
- **Preset on the art.** Text on the art gets the sound-effect font by default (Bangers, or the
  sheet's `outside` preset), and `dialogue` when it has a speaker, bold where it is drawn big. A sound
  in a bubble, katakana nobody says, gets `sfx`, turned down a narrow one. Titles, teasers, captions, labels
  and print need `narration` (a title also `bold` and a `size`).
- **Size.** `scale` relative to the page's dialogue size (or `size` in px). Keep one size for
  ordinary dialogue across the page; go bigger for emphasis, smaller for asides. The size is a
  ceiling: the text is fitted at or below it.
- **Never rotate or stack speech in a bubble**, however tall it is. `rotation` there is for a bubble
  drawn tilted, or for a label or an effect found as a bubble: it is fitted at that angle, no `box` needed.
- **Inside the outline.** A `box` on a bubble stays inside its outline: `box` / `offset` are for where
  the bubble's centre is wrong (a tail, an overlap with art).
- **Shape.** `align` left/right for text that hugs one side of a bubble or a caption; `line_spacing`
  to loosen or tighten; `padding`: the margin to the edge (smaller gives more room).
- **Hyphens.** A name or long word broken once at a syllable ("SAC-/CHAN") is better than tiny text;
  a contraction, a short everyday word or a word in three pieces ("WOULD-/N'T", "A-/GREED",
  "TO-/GE-/THER") is worse than smaller text. The
  studio does it in bubbles where the text would come out small, but not in text with `\n`: there,
  write the hyphen yourself (`SAC-\nCHAN`).
- **Placing text on the art.** A `box` moves the English anywhere (free space beside a narrow
  column); the original lettering is still erased. `rotation` follows lettering at an angle (a
  diagonal sound effect runs the length of its diagonal). A word drawn big down a tall column is
  turned down it by the studio, and so is print whose words don't fit across; `layout: "stacked"`
  sets it one letter per line instead, as big as the column allows (a `size` caps it).
- **Loud on the art.** What is drawn huge is lettered huge. The studio sets a short effect or title
  as big as it was drawn, turns it down a tall column and moves it off a bubble; your own `size`, `box`, `rotation` or
  `layout` replaces that. What still reads `quiet: 113px long, source 521px`: a wider `box`, with a
  `size` as tall as the source's letters; `bold` for a title.
- **Colour.** On the art, letter as the source is drawn: white lettering with a dark outline
  stays white with a dark outline, a coloured outline (a pink moan) keeps its colour; `color`,
  `outline`, `outline_color`. In dark bubbles, light text. Text drawn on a strip or a label of its
  own (white on black bars) has its `backing` from the start, the strip's colour under the text and
  over what is left of the strips: never `clean` those away.

## Reading the outcomes

Regions come back with only the fields that apply, in reading order:
- `outcome`: `fit` (good), `below_min_font` (only fits very small), `kept_original_no_fit` (does not
  fit; the Japanese was put back), `kept_original` (the drawn lettering kept on purpose, e.g. a
  sound effect it labelled), `dismissed` (not text; shown as drawn), `empty` (no translation yet),
  `failed`. `piece_of: r9`: blank on purpose, its English is in r9.
- `fits`, `longest_word`: the script's `~20/7`: about how many characters fit in the bubble at full
  size, and the letters of the longest word that fits on a line.
- `font_size` and `max_font`: the size the text came out at and its ceiling for this region.
- `fill`: the share of the bubble the text block covers; `margin`: px from the text to the bubble's
  edge (0: touching); `lines`.
- `preset` (when not the kind's default) / `style`: the lettering the region uses.
- `speaker`, `linked_with`, `dismissed`, `panel`, and `source_size` (the source lettering's size
  relative to the page's: above ~1.4 is loud).
- `ocr_alt`: the other OCR pass's read where the two disagree: look at the lettering and set
  `source`. `shape`: a bubble's outline when it is spiky or a rectangle.
- `problem`: needs work (two are separated by `;`). Besides the outcomes that aren't `fit`:
  - `small text: 11px of 22px`: crowded, well below its ceiling. First the line breaks (take yours
    out, or hyphenate in them), then room inside the bubble (`padding`, `box`), and only then fewer
    words. `tiny text`: half its ceiling or less, which nearly always takes fewer words.
  - `quiet: 113px long, source 521px`: an effect or title much smaller than it was drawn (Loud on the
    art).
  - `crosses the outline`: the text reaches past its bubble. Always fix it: a `box` inside the
    outline, less `offset`, a smaller `size`, other breaks.
  - `bad break: a-/greed`: a word broken by hand where no letterer would. Set it whole, smaller if
    need be, or change the words.
  - `covers r2`: text on the art whose letters touch r2's: move it (`box`, `offset`) or make it
    smaller. `runs off the page`: the same.
  - `line breaks re-wrapped`: a line written with `\n` is too wide even at the minimum size, so the
    studio broke it again: rebreak.
- `hint`: worth a look. `without line breaks: 28px`: your `\n` cost size, usually take them
  out. `touches the edge`: rebreak, or more `padding`. `fills 12% at full size`: small in a big
  bubble, a bigger `scale` may suit it. `crosses its panel's border`: move it back in, unless the
  source crosses it too.
- `cleaned`: per box of `fix_regions(clean=...)`, the share of it that `changed`. `nothing changed`:
  there is nothing to erase in that box; look where it is, don't repeat it.
- A result after an edit lists the regions you changed; `untranslated_elsewhere` and
  `problems_elsewhere` name the rest of the page's open work.

## Limits of this version

Bubbles can't be split or merged (link the bubbles of one sentence), text can't follow a curved
path, and regions added by hand are text on the art only. Report what you couldn't fix
(letterers: in `finish_fixes`; the translator: in its report).

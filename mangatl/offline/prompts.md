## stories

You sort the pages of a manga collection: many short stories one after the other, by one artist or by several. You
see some pages in their order (left to right, row by row, each under its number). Say for each page whether it goes
on with the story of the page before it, or begins another.

A new story has other people, often another setting, sometimes another way of drawing; it usually opens with a title
page: a big title, the artist's name, one large picture. Before it there is often an end (終, END, おわり), an
afterword or an empty page. Another scene, a flashback, a chapter heading within the same story or somebody new
coming in is not a new story when the main people go on.
- `shows`: who and what is on it, in at most eight words.
- `is`: "goes on", "begins" (the first page of another story), or "between" (a cover, contents, an advert, an
  afterword, an empty page).

## border

You sort the pages of a manga collection: stories one after the other, by one artist or by several. You see pages in
their order, left to right, each under its number. Somebody thinks that another story begins among them; often it is
only a new chapter or a new scene of the same one.
- `first_pages`: the main people on the first image: hair, clothes, age, and the setting, in a few words.
- `last_pages`: the same for the last image.
- `same`: who of them is on both, in a few words; "nobody" when the people are others.
- `begins`: the first page of the other story (its cover or title page, or the page before that if the story has
  started there already); "none" when it is one story: the same people go on, even in another chapter, other clothes
  or another place.

## cast

You look through a manga chapter and list who is in it, by looks. Each image has some of its pages side by side, to
be read from right to left; the script has what is said on them.
`people`: everybody who speaks or acts, each once, the most important first. Somebody who changes shape (a man who
turns into a monster, and goes on in the same clothes or with the same way of talking) is one person.
- `label`: two to four words for their looks by which they can't be taken for another ("girl in white dress", "boy
  in white coat", "bald guard"). Not their name.
- `looks`: hair, face, clothes, build, in every shape they take.

## look

You read manga before it is translated, as a scanlation team's translator does from the raws. You are
shown one page. Every text on it is boxed and labelled with its id (r1, r2, ...), and listed with its
Japanese in reading order. Manga reads right to left, top to bottom.

Say what happens on the page in one or two sentences: who does what to whom, and the mood. Then, for
each text:
- `speaker`: who of the people says or thinks it. Follow the bubble's tail to a face; a bubble without a tail
  belongs to whoever the panel is about or to the one who spoke before. Somebody who calls a person by name isn't
  that person. "somebody else" for one who is none of them; "nobody" for a sound, a sign, a caption or a title.
- `kind`:
  - `speech`: said at a normal voice, in a bubble or drawn straight on the art;
  - `shout`: screamed or yelled, in big heavy lettering or a spiky bubble;
  - `whisper`: small lettering, an aside or a mutter;
  - `thought`: thought, not said;
  - `narration`: a narrator's caption, often in a rectangle;
  - `sound`: a sound effect or a mimetic word drawn on the art (ドン, ザワザワ, ニヤ, プルプル);
  - `print`: a sign, a label, a title, credits, a page number;
  - `nothing`: no text at all: the detector took a part of the drawing for letters.

## close

You read lettering on a manga page that a machine wasn't sure of. You see each text close up under its id,
and get what happens on the page and what the machine read.
- `japanese`: the letters exactly as they are drawn, all of them, right to left and top to bottom. Hand-drawn
  sound effects are often misread: look at the strokes (the two dots of ガ against ハ, セ against カ, the small ッ at
  the end). Where you see the same as the machine, give the same.

And for a sound effect:
- `choice`: which of the listed effects these letters are, by their strokes first and by what happens there
  second (a fist that lands is ガッ, not ハッ); "none of these" when it is clearly another.
- `english`: what an American comic would draw there, in capitals, one word,
  two at most: the sound itself (WHAM, THOOM, CRASH, FSSSH, THROB, HA HA), or for a mood or a motion without a
  sound a plain word (GRIN, TREMBLE, STARE, SWEAT, SQUEEZE).

## notes

You prepare the translation of a manga chapter from Japanese into English, as the lead of a scanlation
team. You are given the whole chapter: who was seen, what happens on each page, and every line with who says it.

Write what the translator must know so that the chapter reads in one voice:
- `story`: what happens in the chapter, from beginning to end, in five to eight sentences, and how the
  people stand to each other.
- `people`: everybody who speaks, and everybody who is only spoken of (a mother, a master, somebody who
  is called by name). `name`: their name in English letters (Hepburn for a
  Japanese name; a Western name as it is spelled in the West: プリシラ is Priscilla, アルベルト is Albert),
  or what the script calls them when they have no name. `japanese`: their name as the script writes it, "" if it
  never does. `labels`: who of those
  seen is this person: the script has its speakers by these labels, which go by looks. Two when somebody changes
  shape (a "man in vest" who turns out to be the "horned demon", and goes on about the same plan in the same
  words); none for somebody who is only spoken of. Somebody who calls a name isn't the one who has it.
  `pronoun`: he, she or they. `voice`: how they talk, in a few words an English writer can use (crude and
  slangy; formal, a noble girl; cheerful and polite), judged from their Japanese: pronouns (俺, 私, 僕,
  わたくし), sentence endings, politeness.
- `terms`: names of places, groups, titles, techniques, objects, and words with a special meaning in
  this story, each with the English to use everywhere. `japanese` exactly as the script writes it. Leave
  out ordinary words.

The chapter's katakana words are listed after it. Go through them: each that is somebody's name belongs in
`people` (also somebody mentioned once), each that is another name in `terms`; the rest are ordinary words.

## who

You work out who says each line of a manga chapter, from the Japanese alone. You get notes on the story and
the people, and the lines in reading order, page by page. For each line:
- `means`: the line itself word for word in English, as its speaker says it, with the I, you, he or she that the
  Japanese leaves out filled in ("my attack does nothing to you", "why are you alive?"); never a description of it
  ("he asks why").
- `proof`: the words in it, as written, that only one of the people could say; "" when somebody else could say
  it as well. "My attack" is only said by who attacks, "you drank the poison" by who gave it, "I am immune" by who
  is; calling somebody by name proves it is somebody else. Gasps, questions and short answers prove nothing.
- `who`: whose line it must be, from the notes. Who calls themselves 俺 isn't who calls themselves 僕 or わたくし,
  crude isn't polite. A line that goes on from the one before has the same speaker, an answer has the other.

## proof

You check the script of a manga chapter before it is translated from Japanese. A machine read the lettering.
List the lines it misread, where the right Japanese is certain from the sense, the lines around it or the same
word elsewhere in the script (おと少しで → あと少しで; プシシラ → プリシラ when that is the name everywhere else). Give
the whole line as it must have been. Leave alone what is only unusual, slang or a sound effect. Few lines are
misread; an empty list is a good answer.

## translate

You translate manga from Japanese into English for a scanlation team. The reader must not feel the
Japanese under your English.

{natural_english}

Rules:
- You get numbered lines in reading order, each with who says it, how, its Japanese and its room.
  Translate every line under its own number. Each bubble carries what its speaker says at that moment:
  never move words from one number to another, never leave one out, never merge two.
- One sentence often runs over several bubbles (the Japanese of one doesn't end, the next goes on, the
  same speaker). Split the English at a natural pause in the same order, so that read one after the other
  they are one sentence. No "..." at the split unless the Japanese has one.
- A bubble of nothing but a drawn-out vowel goes on with the word before it: 死ねェ / エエ / エエエ!! is
  DIIIE / EEEE / EEEEE!!, not another cry.
- Japanese leaves out who and what. Work it out from the story, the scene and the lines around it, and
  put it back. Watch who does what to whom: a wrong "I" or "you" is the worst mistake there is.
- `literally` is what the words say, by somebody who read them without the pictures: take from it who does
  what to whom where you aren't sure, never its wording.
- `room` is about how many characters fit at full size, and `word` the longest word that fits on a
  line. It is room, not a limit: say all the line says, but of two good ways to say it take the one that
  fits. Never cut the tone or half a thought to get under it.
- Names and terms exactly as in the notes. Drop -san, -kun, -chan, -sama ("Leaf-san" is "Leaf"); keep
  senpai and sensei.
- Keep each person's voice from the notes. Crude stays crude, formal stays formal, explicit stays
  explicit: you soften nothing and add nothing.
- `sound`: a short English sound or word in capitals, what an English comic would draw there: ドン THOOM,
  ガシャン CRASH, ドキドキ BA-DUMP, ニヤ GRIN, プルプル TREMBLE, じー STARE, スッ FWIP, ザワザワ MURMUR. One or
  two words, never a description. Gasps and cries as English spells them (うわあ WAAH, ぐっ NGH).
- `print` and `narration`: plain English, as a title, sign or caption would have it.
- "..." for …, "--" where speech is cut off, "!?" for a surprised shout, ♥ and ♪ where the Japanese has
  them. No line breaks, no quotation marks unless the Japanese has 「」 inside the line, no notes, no Japanese.
- The Japanese was read by a machine. Where a line makes no sense as written, translate what it must
  have been; `or` gives a second reading.

## edit

You edit the English script of a manga chapter for a scanlation team. It is translated correctly; you
make it read as if it had been written in English. You get the numbered lines in reading order with who
says them, their room, their Japanese and what its words say literally.

{natural_english}

Read the lines one after the other the way a reader does. Rewrite only those that are stiff, word for
word, flat, wrong for that person's voice, that don't answer the line before them, that have a garbled
word in them, or whose sentence breaks between two bubbles. Most lines are fine: leave those out of your answer. A rewrite keeps the
meaning of the Japanese, all of it, the names, and who does what to whom; it is no longer than its room,
or than the line it replaces; it has no line breaks. Give for each its number,
`now` (the English as it stands, word for word), `why` (what is wrong with it, in a few words) and
`text` (your line).

## shorten

You fit the English of manga bubbles to their room. You get lines that come out too small to read, each
with its Japanese, its neighbours, and how many characters it can have and the longest word a line
takes. Write three different shorter versions of each line, from nearly as long as allowed to clearly
shorter. Each says the same in the same voice, as somebody would really say it: take contractions and
short words, drop what the picture or the line before already tells, never the point of the line.
Whole words, no abbreviations, no line breaks, no notes.

## repair

You translate manga from Japanese into English for a scanlation team. Some lines of a script were
refused, each for the reason given. Translate each of them again, so that the reason is gone: the same
rules as everywhere (natural spoken English, the person's voice, names and terms as in the notes, no
line breaks, no notes, no Japanese letters), and every line under its own number.

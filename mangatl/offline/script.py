"""The chapter's English, written by a local model in the order a translator works: look at every page
(what happens, who speaks, what each text is), note down the people and the terms, translate page
after page with what came before in view, then edit the English as a whole.

The model never has the last word. Every answer is held to a shape (mangatl.offline.llm) and every
line to the rules of mangatl.offline.words; a line that breaks one goes back with the reason, a few
times at most, a little freer each time."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from copy import deepcopy
from difflib import SequenceMatcher
from functools import cache
from itertools import pairwise
from pathlib import Path
from typing import Any, Protocol

from PIL import Image

from mangatl.common.log import log_message
from mangatl.offline.effects import draws_out, in_two, kana, known, may_be
from mangatl.offline.llm import BadAnswer, Tick, together
from mangatl.offline.words import LABEL, MAX_EFFECT, Line, dropped, letters, refused, tidy, wordless

KINDS = ("speech", "shout", "whisper", "thought", "narration", "sound", "print", "nothing")
SECTION_LINES = 350  # of the script, read at once for the notes: about a third of the context (llm.py)
BATCH_LINES = 28  # translated in one answer: more, and lines slip to their neighbours' numbers
EDIT_LINES = 60
BEFORE_LINES = 30  # of the script so far, seen while translating
AFTER_LINES = 8  # of what comes next
MISREAD, MISREAD_SHORT = 0.6, 0.5  # how alike a read and its correction are (a short line: less)
KATAKANA, KATAKANA_WORDS = re.compile(r"[ァ-ヴ][ァ-ヴー]{2,}"), 60
MISREAD_LINES = 8  # one line in this many is misread, at most
WHO_LINES = 40
CAST_MOST = 12  # people met at once
SOMEBODY_ELSE, NOBODY = "somebody else", "nobody"
NOTES_TOKENS = 4000
SAME_READ = 0.6  # how alike a closer read is to what the OCR read, to be one of the same letters
MAX_CHOICES, NONE_OF_THESE = 10, "none of these"
PRONOUNS = {"俺": re.compile("俺|オレ"), "僕": re.compile("僕|ボク|ぼく"), "わたくし": re.compile("わたくし")}
PRONOUNS |= {
    "私": re.compile("私|わたし|ワタシ"),
    "あたし": re.compile("あたし|アタシ"),
    "わし": re.compile("ワシ|儂"),
}
OWNED = 2 / 3
WARMER = 0.35  # temperature added with every try


class Asks(Protocol):
    """What the passes need of a model (mangatl.offline.llm.Llm)."""

    def ask(
        self,
        system: str,
        question: str,
        schema: dict[str, Any],
        images: Sequence[Image.Image] = (),
        temperature: float = 0.0,
        max_tokens: int = 8192,
    ) -> Any: ...


@cache
def _sections(file: Path) -> dict[str, str]:
    parts = re.split(r"(?m)^## ", file.read_text())[1:]
    return {title.strip(): body.strip() for title, _, body in (p.partition("\n") for p in parts)}


@cache
def prompt(name: str) -> str:
    """A pass's instructions, with what they share with the agents' playbook."""
    here = Path(__file__).parent
    natural = _sections(here.parent / "studio" / "playbook.md")["Natural English"]
    return _sections(here / "prompts.md")[name].replace("{natural_english}", natural)


# --- shapes of answers ----------------------------------------------------------------------------
TEXT = {"type": "string"}


def _tokens(lines: int, each: int = 120) -> int:
    """What an answer on so many lines may take: twice what it needs. A model that runs in circles is
    stopped there, and asked again."""
    return 400 + each * lines


def _short(read: str) -> dict[str, Any]:
    """A text about as long as `read`."""
    return {"type": "string", "maxLength": 2 * len(read) + 8}


def object_of(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def _list(item: dict, most: int | None = None) -> dict[str, Any]:
    return {"type": "array", "items": item, **({"maxItems": most} if most else {})}


def _line(**properties: Any) -> dict[str, Any]:
    return object_of(line={"type": "integer"}, **properties)


NOTES = object_of(
    story=TEXT,
    people=_list(object_of(name=TEXT, japanese=TEXT, labels=_list(TEXT), pronoun=TEXT, voice=TEXT)),
    terms=_list(object_of(japanese=TEXT, english=TEXT)),
)
REWRITES = object_of(rewrites=_list(_line(now=TEXT, why=TEXT, text=TEXT)))


def _numbered(numbers: Iterable[int], item: dict) -> dict[str, Any]:
    return object_of(**{str(n): item for n in numbers})


# --- looking at the pages -------------------------------------------------------------------------
def meet(llm: Asks, images: Sequence[Image.Image], lines: list[Line], cast: dict[str, str]) -> None:
    """Who is in these pages is added to `cast` (label: looks). Seen side by side, somebody is the same
    from page to page; met one page at a time, two men got one label."""
    known = "\n".join(f"- {label}: {looks}" for label, looks in cast.items())
    question = f"# Known from the pages before (leave them out)\n{known}\n\n" if known else ""
    question += f"# The script\n{_script(lines, {}, room=False)}"
    shape = object_of(people=_list(object_of(label=TEXT, looks=TEXT), CAST_MOST))
    answer = llm.ask(prompt("cast"), question, shape, images, max_tokens=_tokens(CAST_MOST))
    for person in answer["people"]:
        if person["label"].strip():
            cast.setdefault(person["label"].strip(), person["looks"].strip())


def look(llm: Asks, image: Image.Image, lines: list[Line], cast: dict[str, str], before: list[Line]) -> str:
    """Show the model a page: who says each line and what it is are set on `lines`. `before`: the last
    lines of the page before. Returns what happens on the page."""
    people = "\n".join(f"- {label}: {looks}" for label, looks in cast.items()) or "(not known)"
    texts = "\n".join(
        f"{line.region} ({'on the art' if line.art else 'bubble'}): {line.source}" for line in lines
    )
    question = f"# The people\n{people}\n\n# Said just before\n"
    question += "\n".join(line.source for line in before) or "(the story starts here)"
    question += f"\n\n# The texts of this page\n{texts or '(none)'}"
    about = object_of(
        speaker={"type": "string", "enum": [*cast, SOMEBODY_ELSE, NOBODY]},
        kind={"type": "string", "enum": list(KINDS)},
    )
    shape = object_of(scene=TEXT, texts=object_of(**{line.region: about for line in lines}))
    answer = llm.ask(prompt("look"), question, shape, [image], max_tokens=_tokens(len(lines)))
    for line in lines:
        told = answer["texts"][line.region]
        line.kind, line.speaker = told["kind"], told["speaker"]
        if not line.spoken or line.speaker in (SOMEBODY_ELSE, NOBODY):
            line.speaker = ""
    return answer["scene"].strip()


def read_close(llm: Asks, image: Image.Image, lines: list[Line], scene: str) -> None:
    """Show the model texts close up that the OCR may have got wrong (`doubtful` says which). It reads a
    title well, and makes up half of the sound effects, so for these it chooses among what the letters
    may be; only for one that is none of them its own read and English count."""
    choices = {x.region: may_be(x.source, x.alt) for x in lines if _effect(x)}
    # blows that come one after the other are drawn alike: they are what every one of them may be
    short = [x.region for x in lines if _effect(x) and kana(x.source) < 2 and choices[x.region]]
    common = (
        [effect for effect in choices[short[0]] if all(effect in choices[r] for r in short)] if short else []
    )
    if common:
        choices |= dict.fromkeys(short, common)
    rows, shapes = [], {}
    for x in lines:
        rows.append(f"{x.region}: " + " or ".join(filter(None, (x.source, x.alt))))
        japanese = _short(max(x.source, x.alt or "", key=len))
        shapes[x.region] = object_of(japanese=japanese)
        if _effect(x):
            listed = choices[x.region][:MAX_CHOICES]
            rows[-1] += f" (one of: {', '.join(listed)})" if listed else ""
            choice = {"type": "string", "enum": [*listed, NONE_OF_THESE]}
            english = {"type": "string", "maxLength": MAX_EFFECT}
            shapes[x.region] = object_of(japanese=japanese, choice=choice, english=english)
    question = f"# The page\n{scene}\n\n# What the machine read\n" + "\n".join(rows)
    answer = llm.ask(prompt("close"), question, object_of(**shapes), [image], max_tokens=_tokens(len(lines)))
    for line in lines:
        told = answer[line.region]
        seen = told["japanese"].strip()
        if not _effect(line):
            if any(_alike(read, seen) >= SAME_READ for read in (line.source, line.alt) if read):
                line.source, line.alt = seen, None
        elif told["choice"] != NONE_OF_THESE:
            line.source, line.alt = told["choice"], None
        elif known(line.source):
            pass  # (an effect there is, against one that the model makes up)
        elif known(seen):
            line.source, line.alt = seen, None
        elif kana(line.source) or kana(seen) > 1:  # not in the table: the model's word, if it passes
            line.english = tidy(told["english"], line)
            line.english = "" if refused(line) else line.english


def doubtful(line: Line) -> bool:
    """Whether a text needs a closer look: an effect that the table doesn't have or of a single letter
    (ハッ is as likely ガッ), a text that the two OCR passes read differently."""
    if _effect(line):
        words = known(line.source)
        other = known(line.alt) if line.alt else None
        return kana(line.source) < 2 or words is None or (other is not None and other != words)
    return line.alt is not None and letters(line.source) > 0


def word_effects(lines: Iterable[Line]) -> None:
    """The English of a page's sound effects, from the table; the same one again takes the next word,
    and one that only draws its neighbour out (ジャア, アアア) the rest of its word (SPLAA, AASH)."""
    turns: Counter[tuple[str, ...]] = Counter()
    effects = [line for line in lines if _effect(line)]
    for line in effects:
        if words := known(line.source):
            line.english = words[turns[words] % len(words)]
            turns[words] += 1
    for k, line in enumerate(effects):
        beside = [x for x in (*effects[max(0, k - 1) : k], *effects[k + 1 : k + 2]) if x.panel == line.panel]
        if whole := next((x for x in beside if x.english and draws_out(line.source, x.source)), None):
            whole.english, line.english = in_two(whole.english)


def _effect(line: Line) -> bool:
    return line.kind == "sound" or (line.kind == "nothing" and line.art)


def _alike(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


# --- the notes ------------------------------------------------------------------------------------
def take_notes(
    llm: Asks, lines: list[Line], scenes: dict[str, str], cast: dict[str, str], known: dict[str, Any]
) -> dict[str, Any]:
    """The story, the people (name, labels, pronoun, voice) and the terms of the chapter, a section at a time; `known`: what there is already (an earlier chapter's), which stands. Names and terms the
    script doesn't have are left out: a model likes to add what it knows of a series."""
    notes = {"story": "", **deepcopy({k: known.get(k, []) for k in ("people", "terms")})}
    for mine in batches(lines, SECTION_LINES):
        question = f"# What you noted before\n{notes_text(notes, None) or '(nothing)'}\n\n"
        seen = "\n".join(f"- {name}: {looks}" for name, looks in cast.items())
        question += f"# Who was seen\n{seen or '(nobody)'}\n\n"
        question += f"# The chapter\n{_script(mine, scenes, room=False)}\n\n"
        question += f"# Its katakana words\n{_katakana(mine, notes) or '(none)'}"
        try:
            shape = json.loads(json.dumps(NOTES))
            labels = shape["properties"]["people"]["items"]["properties"]["labels"]
            labels["items"] = {"type": "string", "enum": [*cast] or [""]}
            answer = llm.ask(prompt("notes"), question, shape, max_tokens=NOTES_TOKENS)
        except BadAnswer as e:
            log_message(f"Notes on {mine[0].page} to {mine[-1].page}: {e}", warn=True)
            continue
        notes["story"] = " ".join(filter(None, (notes["story"], answer["story"].strip())))
        _merge(notes, answer, "".join(line.source for line in lines))
    return notes


def _katakana(lines: list[Line], notes: dict[str, Any]) -> str:
    """The katakana words of what is said that the notes don't have: the names a model passes over are
    among them (somebody mentioned once)."""
    known = {p.get("japanese") for p in notes["people"]} | {t["japanese"] for t in notes["terms"]}
    words = Counter(w for line in lines if line.kind != "sound" for w in KATAKANA.findall(line.source))
    return "、".join(word for word, _ in words.most_common(KATAKANA_WORDS) if word not in known)


def _merge(notes: dict[str, Any], answer: dict[str, Any], script: str) -> None:
    for person in answer["people"]:
        person = {k: v.strip() if isinstance(v, str) else v for k, v in person.items()}
        if not person["name"]:
            continue
        if person["japanese"] not in script:
            person["japanese"] = ""
        same = next((p for p in notes["people"] if p["name"].lower() == person["name"].lower()), None)
        if same is None:
            notes["people"].append(person)
        else:
            same["japanese"] = same.get("japanese") or person["japanese"]
            same["labels"] = list(dict.fromkeys([*same.get("labels", []), *person["labels"]]))
    have = {t["japanese"] for t in notes["terms"]} | {p["japanese"] for p in notes["people"]}
    for term in answer["terms"]:
        # ("Demon / Demon race", "Detox (a treatment)": one wording, which every line can be held to)
        first = re.split(r"\s*(?:/|;|\()", term["english"].strip())[0]
        source, english = term["japanese"].strip(), tidy(first, Line("", "", ""))
        if source and english and source in script and source not in have:
            have.add(source)
            notes["terms"].append({"japanese": source, "english": english})


def glossary(notes: dict[str, Any]) -> list[dict[str, str]]:
    """The notes' names and terms as a studio project keeps them."""
    names = [
        {"source": p["japanese"], "english": p["name"], "kind": "name", "note": p.get("voice", "")}
        for p in notes["people"]
        if p.get("japanese") and not re.search(r"[぀-ヿ一-鿿]", p["name"])
    ]
    terms = [{"source": t["japanese"], "english": t["english"], "kind": "term"} for t in notes["terms"]]
    return [*names, *terms]


def _labels(people: list[dict[str, Any]]) -> dict[str, str]:
    """Whom each label stands for: the first who has it (one only spoken of is often given one too)."""
    return {label: p["name"] for p in reversed(people) for label in p.get("labels", [])}


def name_speakers(lines: list[Line], people: list[dict[str, Any]]) -> None:
    """Each line's speaker by name, where the notes have one for the label. Somebody in two shapes may
    stay two people, which costs nothing: they talk the same way."""
    names = _labels(people)
    for line in lines:
        line.speaker = names.get(line.speaker, line.speaker)


def notes_text(notes: dict[str, Any], lines: Sequence[Line] | None) -> str:
    """The notes as the model reads them; with `lines`, only the terms these have."""
    out = [notes["story"]] if notes.get("story") else []
    for p in notes["people"]:
        japanese = f" ({p['japanese']})" if p.get("japanese") else ""
        out.append(f"- {p['name']}{japanese}, {p.get('pronoun', '')}: {p.get('voice', '')}")
    sources = None if lines is None else "".join(line.source for line in lines)
    terms = [t for t in notes["terms"] if sources is None or t["japanese"] in sources]
    out += [f"- {t['japanese']} → {t['english']}" for t in terms]
    return "\n".join(out)


# --- the script read as a whole -------------------------------------------------------------------
def who_says(llm: Asks, lines: list[Line], notes: dict[str, Any]) -> list[str]:
    """Correct the speakers by the words. Looking at a page, the model takes a face nearby for the one
    who speaks; reading the lines alone, it knows who must have said them, but guesses where they don't
    tell. So the words win where they prove it ("my attack"), and take the lines beside them along that
    both saw the same way. What each line means is kept for the translator (`Line.means`). Returns what
    was changed."""
    seen_people = set(_labels(notes["people"]).values())
    names = [p["name"] for p in notes["people"] if p["name"] in seen_people or not seen_people]
    changed = []
    spoken = [line for line in lines if line.spoken and letters(line.source)]
    called = {p["name"]: p["japanese"] for p in notes["people"] if p.get("japanese")}
    owner = _pronoun_owners(spoken)

    def heard_in(batch: list[Line]) -> dict[str, Any] | None:
        rows, page = [], None
        for n, line in enumerate(batch, 1):
            rows += [f"## Page {line.page}"] if line.page != page else []
            rows, page = [*rows, f"{n}. {line.source}"], line.page
        answers = object_of(means=TEXT, proof=TEXT, who={"type": "string", "enum": names or [""]})
        question = f"# Notes\n{notes_text(notes, batch)}\n\n# The lines\n" + "\n".join(rows)
        try:
            shape = _numbered(range(1, len(batch) + 1), answers)
            return llm.ask(prompt("who"), question, shape, max_tokens=_tokens(len(batch)))
        except BadAnswer as e:  # (the speakers stay as they were seen)
            log_message(f"Speakers of {batch[0].page} to {batch[-1].page}: {e}", warn=True)
            return None

    parts = list(batches(spoken, WHO_LINES))
    for batch, answer in zip(parts, together(heard_in, parts), strict=True):
        if answer is None:
            continue
        told = [answer[str(n)] for n in range(1, len(batch) + 1)]
        for line, its in zip(batch, told, strict=True):
            line.means = its["means"].strip()
        # lines next to each other on a page, seen as one person's and heard as another's
        runs: list[list[int]] = []
        for k, line in enumerate(batch):
            last = batch[runs[-1][-1]] if runs else None
            same = last and (last.page, last.speaker) == (line.page, line.speaker) and runs[-1][-1] == k - 1
            if same and told[k]["who"] == told[k - 1]["who"]:
                runs[-1].append(k)
            else:
                runs.append([k])
        for run in runs:
            heard, seen = told[run[0]]["who"], batch[run[0]].speaker
            proven = any(
                _proves(batch[k], told[k]["proof"])
                or called.get(seen, "\0") in batch[k].source
                or (own := _pronoun(batch[k].source))
                and owner.get(own) == heard
                for k in run
            )
            if heard == seen or not heard or not proven:
                continue
            for k in run:
                changed.append(f"{batch[k].page} {batch[k].region} {batch[k].source}: {seen} → {heard}")
                batch[k].speaker = heard
    return changed


def _proves(line: Line, proof: str) -> bool:
    words = re.split(r"[(（]", proof)[0].strip("「」 ")  # "オレの攻撃 (my attack)"
    return letters(words) > 1 and words in line.source


def _pronoun(source: str) -> str | None:
    """What a line's speaker calls themselves, if it says so: one person keeps to one of them."""
    return next((name for name, written in PRONOUNS.items() if written.search(source)), None)


def _pronoun_owners(lines: list[Line]) -> dict[str, str]:
    """Who calls themselves what, where nearly every line with it is one person's."""
    uses: dict[str, Counter[str]] = {}
    for line in lines:
        if (own := _pronoun(line.source)) and line.speaker:
            uses.setdefault(own, Counter())[line.speaker] += 1
    tops = {own: (*count.most_common(1)[0], count.total()) for own, count in uses.items()}
    return {own: who for own, (who, n, of) in tops.items() if n >= OWNED * of and of > 1}


def proofread(llm: Asks, lines: list[Line], scenes: dict[str, str], notes: dict[str, Any]) -> list[str]:
    """Misread Japanese put right from the sense of the whole script. Returns what was changed."""
    changed = []
    for section in batches(lines, SECTION_LINES):
        numbers = {id(line): n for n, line in enumerate(section, 1)}
        # (without a limit it is tempted to go through all of them)
        shape = object_of(misread=_list(_line(japanese=TEXT), len(section) // MISREAD_LINES + 1))
        question = f"# Notes\n{notes_text(notes, section)}\n\n# The script\n"
        question += _script(section, scenes, numbers, room=False)
        try:
            answer = llm.ask(prompt("proof"), question, shape, max_tokens=NOTES_TOKENS)
        except BadAnswer as e:  # (the script stands as it was read)
            log_message(f"Proofreading {section[0].page} to {section[-1].page}: {e}", warn=True)
            continue
        for found in answer["misread"]:
            line = section[found["line"] - 1] if 1 <= found["line"] <= len(section) else None
            if line and line.kind != "sound" and _same_line(line.source, found["japanese"].strip()):
                changed.append(f"{line.page} {line.region}: {line.source} → {found['japanese'].strip()}")
                line.source, line.alt = found["japanese"].strip(), None
    return changed


def _same_line(read: str, corrected: str) -> bool:
    """Whether a corrected read is the same line with a letter or two put right, not another line."""
    if not corrected or read == corrected:
        return False
    return _alike(read, corrected) >= (MISREAD if letters(read) > 4 else MISREAD_SHORT)


# --- the script, as the model reads it ------------------------------------------------------------
def _row(
    line: Line, number: int | None = None, room: bool = True, english: bool = False, means: bool = False
) -> str:
    about = [line.speaker or ("?" if line.spoken else ""), "" if line.kind == "speech" else line.kind]
    if room and line.room:
        about += [f"room {line.room}", f"word {line.word}" if line.word else ""]
    told = ", ".join(filter(None, about))
    row = f"{number}. " if number is not None else "- "
    row += f"[{told}] " if told else ""
    row += line.source + (f" (or {line.alt})" if line.alt else "")
    row += f" (literally: {line.means})" if means and line.means else ""
    return f"{row} → {line.english or '(blank)'}" if english else row


def _script(
    lines: Sequence[Line],
    scenes: dict[str, str],
    numbers: dict[int, int] | None = None,
    room: bool = True,
    english: bool = False,
    means: bool = False,
) -> str:
    """Lines under their pages, each page with what happens on it. numbers: id(line) → its number."""
    rows, page = [], None
    for line in lines:
        if line.page != page:
            page = line.page
            rows.append(f"## Page {page}: {scenes.get(page, '')}".rstrip(": "))
        rows.append(_row(line, numbers[id(line)] if numbers else None, room, english, means))
    return "\n".join(rows)


def batches(lines: Sequence[Line], most: int) -> Iterator[list[Line]]:
    """Whole pages together, up to `most` lines; a page with more is cut."""
    batch: list[Line] = []
    pages: dict[str, list[Line]] = {}
    for line in lines:
        pages.setdefault(line.page, []).append(line)
    for page in pages.values():
        if batch and len(batch) + len(page) > most:
            yield batch
            batch = []
        batch += page
        while len(batch) > most * 1.5:
            yield batch[:most]
            batch = batch[most:]
    if batch:
        yield batch


# --- translating ----------------------------------------------------------------------------------
def translate(
    llm: Asks,
    lines: list[Line],
    scenes: dict[str, str],
    notes: dict[str, Any],
    tries: int,
    todo: Sequence[Line] | None = None,
) -> Iterator[list[Line]]:
    """Every line's English (`todo`: of these alone), a few pages at a time; each batch is given back
    when it is done. Lines that break a rule are asked for again, up to `tries` times."""
    terms = glossary(notes)
    told = []
    for line in lines if todo is None else todo:
        if (plain := wordless(line.source)) is not None:
            line.english = plain
        elif _effect(line) and not (kana(line.source) or line.english):
            pass  # a stray ッ of an effect drawn elsewhere: it stays as it is
        elif not (line.english and line.kind == "sound"):  # the table had it
            told.append(line)
    at = {id(line): n for n, line in enumerate(lines)}
    for batch in batches(told, BATCH_LINES):
        first, last = at[id(batch[0])], at[id(batch[-1])]
        before = lines[max(0, first - BEFORE_LINES) : first]
        after = lines[last + 1 : last + 1 + AFTER_LINES]
        numbers = {id(line): n for n, line in enumerate(batch, 1)}
        question = f"# Notes\n{notes_text(notes, batch)}\n\n"
        if before:
            question += f"# The script so far\n{_script(before, {}, room=False, english=True)}\n\n"
        question += f"# Translate these {len(batch)} lines\n{_script(batch, scenes, numbers, means=True)}"
        if after:
            question += f"\n\n# What comes after (not to translate)\n{_script(after, {}, room=False)}"
        try:
            shape = _numbered(numbers.values(), TEXT)
            answer = llm.ask(prompt("translate"), question, shape, max_tokens=_tokens(len(batch)))
        except BadAnswer as e:  # (left blank, every line of it is asked for again)
            log_message(f"Translating {batch[0].page} to {batch[-1].page}: {e}", warn=True)
            answer = dict.fromkeys(map(str, numbers.values()), "")
        for line in batch:
            line.english = tidy(answer[str(numbers[id(line)])], line)
        repair(llm, batch, lines, notes, terms, tries)
        yield batch


def repair(
    llm: Asks,
    batch: Sequence[Line],
    lines: list[Line],
    notes: dict[str, Any],
    terms: list[dict],
    tries: int,
) -> None:
    """Ask again for the lines that break a rule, each with the reason, until none does or the tries
    are over; what still can't be printed then is left blank."""
    at = {id(line): n for n, line in enumerate(lines)}
    for n in range(1, tries + 1):
        wrong = [(line, why) for line in batch if (why := refused(line, terms))]
        if not wrong:
            return
        rows = []
        for k, (line, why) in enumerate(wrong, 1):
            i = at[id(line)]
            rows += [_row(x, english=True, room=False) for x in lines[max(0, i - 2) : i]]
            rows += [f"{_row(line, k)}\n   refused: {line.english or '(nothing)'}\n   because {why}"]
            rows += [*(_row(x, room=False) for x in lines[i + 1 : i + 2]), ""]
        question = f"# Notes\n{notes_text(notes, [w for w, _ in wrong])}\n\n"
        question += "# The refused lines (numbered), each between its neighbours\n" + "\n".join(rows)
        try:
            shape = _numbered(range(1, len(wrong) + 1), TEXT)
            answer = llm.ask(prompt("repair"), question, shape, (), WARMER * n, _tokens(len(wrong)))
        except BadAnswer as e:
            log_message(f"Repair {n}: {e}", warn=True)
            continue
        for k, (line, _) in enumerate(wrong, 1):
            was, line.english = line.english, tidy(answer[str(k)], line)
            if was and refused(line, terms) and not dropped(Line("", "", "", english=was)):
                line.english = was  # no better: the first answer saw more of the story
    for line in batch:
        if why := refused(line, terms):
            log_message(f"{line.page} {line.region}: after {tries} tries, {why}: {line.english!r}", warn=True)
            if dropped(line):
                line.english = ""


# --- editing --------------------------------------------------------------------------------------
def edit(
    llm: Asks, lines: list[Line], scenes: dict[str, str], notes: dict[str, Any], tick: Tick | None = None
) -> list[tuple[Line, str, str]]:
    """Have the stiff lines rewritten; returns (line, its English before, why). A rewrite that breaks
    a rule, or says the same, isn't taken, nor one of a part of a sentence: it is rewritten as if it
    stood alone, and no longer goes on from the other bubble."""
    terms, changed = glossary(notes), []
    told = [line for line in lines if line.english and letters(line.source) and line.kind != "sound"]
    split = {id(x) for a, b in pairwise(told) if _goes_on(a, b) for x in (a, b)}

    def rewritten(batch: list[Line]) -> list[dict[str, Any]]:
        numbers = {id(line): n for n, line in enumerate(batch, 1)}
        question = f"# Notes\n{notes_text(notes, batch)}\n\n# The script\n"
        question += _script(batch, scenes, numbers, english=True, means=True)
        try:
            answer = llm.ask(prompt("edit"), question, REWRITES, max_tokens=_tokens(len(batch)))
            return answer["rewrites"]
        except BadAnswer as e:
            log_message(f"Editing {batch[0].page} to {batch[-1].page}: {e}", warn=True)
            return []

    parts = list(batches(told, EDIT_LINES))
    for batch, rewrites in zip(parts, together(rewritten, parts, tick), strict=True):
        for rewrite in rewrites:
            if not 1 <= rewrite["line"] <= len(batch):
                continue
            line = batch[rewrite["line"] - 1]
            if id(line) in split or _bare(rewrite["now"]) != _bare(line.english):  # (slipped to another line)
                continue
            was, line.english = line.english, tidy(rewrite["text"], line)
            if _bare(line.english) == _bare(was):
                line.english = was
                continue
            if refused(line, terms):
                line.english = was
            else:
                changed.append((line, was, rewrite["why"]))
    return changed


def _goes_on(line: Line, after: Line) -> bool:
    """Whether a sentence runs over from one bubble into the next: "I saw you..." "...drink it!"."""
    start = after.english.lstrip("-. ")[:1]
    return (line.page, line.speaker) == (after.page, after.speaker) and (
        start.islower() or line.english[-1:].isalpha() or line.english.endswith(",")
    )


def _bare(text: str) -> str:
    """The words alone, to tell a change from a restyling."""
    return re.sub(r"[\W_]+", "", LABEL.sub("", text).lower())


def shorter(
    llm: Asks, wanted: list[tuple[Line, int, int | None]], lines: list[Line], notes: dict[str, Any], n: int
) -> list[list[str]]:
    """Three shorter wordings for each line that came out too small: (line, characters it can have,
    the longest word). Only those that pass the rules come back."""
    at = {id(line): k for k, line in enumerate(lines)}
    rows = []
    for k, (line, room, word) in enumerate(wanted, 1):
        i = at[id(line)]
        limit = f"at most {room} characters" + (f", words of at most {word} letters" if word else "")
        rows += [_row(x, english=True, room=False) for x in lines[max(0, i - 2) : i]]
        rows += [f"{_row(line, k, room=False, english=True)}\n   {limit}"]
        rows += [*(_row(x, english=True, room=False) for x in lines[i + 1 : i + 2]), ""]
    question = f"# Notes\n{notes_text(notes, [line for line, *_ in wanted])}\n\n"
    question += "# The lines to shorten (numbered), each between its neighbours\n" + "\n".join(rows)
    three = {"type": "array", "items": TEXT, "minItems": 3, "maxItems": 3}
    try:
        shape = _numbered(range(1, len(wanted) + 1), three)
        answer = llm.ask(prompt("shorten"), question, shape, (), WARMER * n, _tokens(len(wanted), 200))
    except BadAnswer as e:
        log_message(f"Shorter words, round {n}: {e}", warn=True)
        return [[] for _ in wanted]
    terms, out = glossary(notes), []
    for k, (line, *_) in enumerate(wanted, 1):
        kept = []
        for text in answer[str(k)]:
            trial = Line(**{**line.__dict__, "english": tidy(text, line)})
            if _adds_name(trial, line, terms):
                continue
            if trial.english and trial.english != line.english and not refused(trial, terms):
                kept.append(trial.english)
        out.append(kept)
    return out


def _adds_name(new: Line, old: Line, terms: list[dict]) -> bool:
    """Whether a wording has a name that the line didn't: short of words, a model fills in names."""
    return any(
        t["english"].lower() in new.english.lower() and t["english"].lower() not in old.english.lower()
        for t in terms
        if t["source"] not in old.source
    )

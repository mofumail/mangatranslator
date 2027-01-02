"""The offline mode without its models: the rules an English line has to pass, the passes held to
them with a stand-in for the language model, and the lettering remedies with one for the studio."""

import http.server
import io
import json
import os
import re
import sys
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("PIL")

from PIL import Image  # noqa: E402
from rich.console import Console  # noqa: E402

import offline  # noqa: E402
from mangatl.common.log import log_message  # noqa: E402
from mangatl.offline import runs, script, stories  # noqa: E402
from mangatl.offline.effects import WORDS, draws_out, in_two, kana, known, look_alikes, may_be  # noqa: E402
from mangatl.offline.lettering import cost, drawn_out, put_right, remedies  # noqa: E402
from mangatl.offline.llm import (  # noqa: E402
    CONTEXT,
    MODELS,
    BadAnswer,
    Files,
    Llm,
    LlmError,
    Room,
    command,
    files,
    together,
)
from mangatl.offline.progress import Progress  # noqa: E402
from mangatl.offline.words import Line, refused, tidy, wordless  # noqa: E402

TERMS = [{"source": "リーフ", "english": "Leaf"}, {"source": "リーフ草", "english": "leafwort"}]


def line(source: str = "頼む", english: str = "", **kw) -> Line:
    return Line(kw.pop("page", "1.png"), kw.pop("region", "r1"), source, english=english, **kw)


# --- runs -----------------------------------------------------------------------------------------
@pytest.fixture
def start(tmp_path, monkeypatch):
    """Runs offline.py with these arguments; `start.does`: what its translating does."""
    monkeypatch.setattr(runs, "RUNS", tmp_path / "offline_data")
    monkeypatch.setattr("signal.signal", lambda *_: None)
    monkeypatch.setattr("os.environ", dict(os.environ))
    (tmp_path / "raws").mkdir()
    done = {"pages": [], "notes": {}, "stories": ["1.jpg"], "left": {}, "fixed": [], "blank": []}

    def main(*args: str) -> int:
        monkeypatch.setattr("sys.argv", ["offline.py", *args])
        return offline.main()

    def whole(run, download, progress):
        (tmp_path / "out").mkdir(exist_ok=True)
        main.seen.append(run)
        with progress.step("draft", 4) as step:
            step.add()
            main.does()
        return {**done, "errors": {}, "seconds": {}}

    main.seen, main.does = [], lambda: None
    main.folders = (str(tmp_path / "raws"), str(tmp_path / "out"))
    monkeypatch.setattr(offline, "translate", whole)
    return main


def stop() -> None:
    raise KeyboardInterrupt


def test_every_start_is_a_run_of_its_own(start):
    assert start(*start.folders) == start(*start.folders) == 0
    first, second = start.seen
    assert (
        first.id != second.id
        and first.id.startswith("raws-")
        and {first.id, second.id} == {run.id for run in runs.every() if run.finished}
    )


def test_a_stopped_run_is_gone_on_with_as_it_was_asked_for(start, tmp_path, capsys):
    (names := tmp_path / "glossary.json").write_text('{"people": [], "terms": [{"japanese": "魔界"}]}')
    start.does = stop
    asked = ("--glossary", str(names), "--set", "ocr.passes=1", "--retries", "0", "--model", "m.gguf")
    assert start(*start.folders, *asked) == 130
    stopped = runs.every()[0]
    assert f"--resume {stopped.id}" in capsys.readouterr().err and 0 < stopped.far < 1
    names.unlink()
    start.does = lambda: None
    assert start("--resume") == 0  # the last that isn't finished
    first, again = start.seen
    assert (again.id, again.settings, again.known) == (first.id, ["ocr.passes=1"], first.known)
    assert again.retries == 0 and again.model == str(Path("m.gguf").resolve()) and runs.every()[0].finished
    assert start("--resume", first.id[:-1], "--model", "gemma-26b") == 0  # a finished one, by name
    assert start.seen[-1].model == "gemma-26b"


def test_a_new_start_tells_of_the_run_that_was_stopped(start, capsys):
    start.does = stop
    start(*start.folders)
    stopped = runs.every()[0].id
    capsys.readouterr()
    start.does = lambda: None
    start(*start.folders)
    assert f"--resume {stopped}" in capsys.readouterr().out


def test_a_run_that_did_nothing_leaves_nothing(start, monkeypatch):
    monkeypatch.setattr(offline, "translate", lambda *_: stop())
    assert start(*start.folders) == 130 and runs.every() == []


def test_what_cant_be_gone_on_with_is_told(start, capsys):
    def refused(*args: str) -> str:
        with pytest.raises(SystemExit):
            start(*args)
        return capsys.readouterr().err

    assert "no run that isn't finished" in refused("--resume") and "no run nope" in refused(
        "--resume", "nope"
    )
    start(*start.folders)
    start(*start.folders)
    first, second = runs.every()
    assert "may be" in refused("--resume", "raws")
    assert "leave them out" in refused("--resume", first.id, "--set", "ocr.passes=1")
    with first.held():
        assert "running already" in refused("--resume", first.id) and "running" in str(first)
        assert start(*start.folders) == 0 and f"{first.id} is running too" in capsys.readouterr().err
        runs.every()[0].discard()
    assert not first.running and "needed" in refused()
    (second.dir / "run.json").write_text('{"of": "another version"}')
    assert [run.id for run in runs.every()] == [first.id]


def test_what_is_kept_is_whole_or_as_it_was(tmp_path):
    runs.keep(file := tmp_path / "done.json", {"a": "あ"})
    with pytest.raises(TypeError):
        runs.keep(file, {"a": object()})
    assert json.loads(file.read_text()) == {"a": "あ"}


# --- stories --------------------------------------------------------------------------------------
class Sorter:
    """Tells stories apart by the colour of their pages; `titles`: pages that seem to begin one."""

    def __init__(self, colors: str, titles: tuple[int, ...] = ()):
        self.colors, self.titles, self.closer = colors, titles, []

    def ask(self, system, question, schema, images=(), temperature=0.0, max_tokens=8192):
        pages = [int(n) - 1 for n in re.findall(r"p(\d+)", question)]
        new = [k for k in pages[1:] if self.colors[k] != self.colors[k - 1]]
        if "begins" in schema["properties"]:
            self.closer.append(pages)
            return {"begins": f"p{new[0] + 1}" if new else "none"}
        return {f"p{k + 1}": {"is": "begins" if k in new or k in self.titles else "goes on"} for k in pages}


def found(sorter: Sorter, pages: list[str] | None = None) -> list[int]:
    pages = pages or [f"{k}.jpg" for k in range(len(sorter.colors))]
    return [pages.index(p) for p in stories.find(sorter, pages, lambda _: Image.new("RGB", (20, 30)))]


def test_a_collection_is_cut_into_its_stories():
    assert found(Sorter("a" * 8 + "b" * 10 + "c" * 16)) == [0, 8, 18]


def test_a_chapters_title_page_is_no_other_story():
    sorter = Sorter("a" * 40, titles=(20,))
    assert found(sorter) == [0] and sorter.closer == [[*range(16, 24)]]


def test_a_chapter_is_one_story_without_asking():
    sorter = Sorter("a" * 8 + "b" * 10)
    assert found(sorter) == [0] and not sorter.closer


def test_a_folder_is_a_story_only_when_its_people_are_others():
    names = [f"{folder}/{k}.jpg" for folder in "xyz" for k in range(6)]
    sorter = Sorter("a" * 12 + "b" * 6)
    assert found(sorter, names) == [0, 12] and sorted(pages[4] for pages in sorter.closer) == [6, 12]


def test_a_few_pages_are_no_story_of_their_own():
    assert stories.grouped([0, 2, 20, 22, 40], 42) == [0, 20]  # a first picture, its title; a colophon
    assert stories.grouped([0, 2, 4, 6, 8], 10) == [0, 4]  # gags of two pages
    assert stories.grouped([0], 3) == [0]


def test_what_is_looked_at_closer():
    on, new, between = "goes on", "begins", "between"
    votes = {1: [on, on], 2: [new, on], 3: [new, new], 4: [on, on], 9: [between, between], 10: [between] * 2}
    assert stories.candidates(votes) == [3, 9]
    assert stories.candidates(votes, [4]) == [4, 9]


def test_the_stories_file_is_the_users_to_correct(tmp_path):
    pages, file = ["cover.jpg", "#1.jpg", "a b/2.jpg", "a b/3.jpg"], tmp_path / "stories.txt"
    stories.write(file, ["#1.jpg", "a b/2.jpg"])
    assert stories.read(file, pages) == ["#1.jpg", "a b/2.jpg"]
    assert stories.cut(pages, ["a b/2.jpg"]) == [pages[:2], pages[2:]]
    file.write_text("# mine\n\n a b/3.jpg \n9.jpg\n")
    with pytest.raises(ValueError, match="9.jpg"):
        stories.read(file, pages)


# --- words ----------------------------------------------------------------------------------------
def test_marks_alone_need_no_model():
    assert wordless("！？") == "!?" and wordless("．．．") == "..." and wordless("……!!") == "......!!"
    assert wordless("♡") == "♥" and wordless("ーー") == "----"
    assert wordless("え?") is None and wordless("OK") is None


def test_english_is_tidied_for_the_fonts():
    assert tidy("“Leaf-san…\nwait！”", line()) == "Leaf... wait!"
    assert tidy('He said "no".', line()) == 'He said "no".'
    assert tidy("Senpai, Leaf-sama", line()) == "Senpai, Leaf"
    assert tidy("A 'Closed-eye' isn't", line("「閉じ眼」")) == 'A "Closed-eye" isn\'t'
    assert tidy("'Cause I'm the boss o' 'em", line()) == "'Cause I'm the boss o' 'em"
    assert tidy("(gulp)", line(kind="sound")) == "gulp" and tidy("*THUD*", line(kind="sound")) == "THUD"
    assert tidy("T-that's", line()) == "T-that's"
    assert tidy("What are you--...?", line()) == "What are you...?" and tidy("Why?!", line()) == "Why!?"
    assert tidy("[Leaf, shout, room 20] Run!", line()) == "Run!"
    assert tidy("Run, damn it! 2. [Leaf, shout] No!! 3. [Rudak, shout]!!", line()) == "Run, damn it!"


def test_a_line_that_breaks_a_rule_says_why():
    assert refused(line(english="Please.")) is None
    assert "without English" in (refused(line()) or "")
    assert "Japanese was left" in (refused(line(english="頼む, please")) or "")
    assert "comments" in (refused(line(english="Please. (Note: polite)")) or "")
    long = "師匠との修業であらゆる毒に免疫がついちゃって"
    assert "most of the Japanese" in (refused(line(long, "My master.")) or "")
    assert refused(line(long, "Training with my master made me immune to every poison.")) is None
    assert "much more" in (refused(line("え?", "What on earth is going on here, tell me now!")) or "")
    effect = line("ドン", "a loud crash behind him", kind="sound")
    assert "one or two" in (refused(effect) or "")


def test_names_are_the_glossarys():
    assert "Leaf" in (refused(line("リーフさん!?", "Reef!?"), TERMS) or "")
    assert refused(line("リーフさん!?", "LEAF'S!?"), TERMS) is None
    assert refused(line("リーフ草だ", "It's leafwort."), TERMS) is None  # the longer term has it


def test_a_stray_piece_of_an_effect_may_stay_blank():
    assert refused(line("ッ", kind="sound", art=True)) is None
    assert refused(line("ッ", kind="sound")) is not None  # a bubble never
    assert refused(line("[OCR FAILED]")) is None  # its original lettering stays


# --- sound effects ---------------------------------------------------------------------------------
def test_an_effect_is_found_however_it_is_stretched():
    assert known("ドクッ") == known("どくっ") == ("THROB",)
    assert known("ニヤァァ...") == known("ニヤ") and known("シュウウウ") == known("シュウ")
    assert known("ゴゴゴゴゴ") == ("RUMBLE",) != known("ゴッ")  # said again and again isn't said once
    assert known("カポーン") == ("KA-POOON",) and known("じーっ") == ("STARE",)
    assert known("神経毒") is None and known("!?") is None and known("") is None
    assert kana("ハッ") == 1 and kana("プルプルッ") == 4
    assert all(len(word) <= 20 and word == word.upper() for words in WORDS.values() for word in words)


def test_a_read_that_is_no_effect_is_one_that_looks_like_it():
    assert look_alikes("アカ")[0] == look_alikes("アヤ")[0] == "アセ"
    assert look_alikes("ゲゲ") == ["ググ"] and look_alikes("神経毒") == []


def test_an_effect_that_goes_on_shares_its_word():
    assert draws_out("アアァ", "ジャァ") and not draws_out("アッ", "ドン") and not draws_out("ドド", "ド")
    assert in_two("SPLAAASH") == ("SPLAA", "AASH") and in_two("FSSSH") == ("FSS", "SSH")
    assert in_two("BOOM") == ("BOO", "OOM") and in_two("CRASH") == ("CRAA", "AASH")
    for order in (("ジャァ", "アアァ", "ドン"), ("アアァ", "ジャァ", "ドン")):
        lines = [line(x, kind="sound", art=True, region=x) for x in order]
        script.word_effects(lines)
        assert {x.source: x.english for x in lines} == {"ジャァ": "SPLAA", "アアァ": "AASH", "ドン": "THOOM"}


def test_shorter_words_bring_in_no_names():
    lines = [line("...わっ、すごい", "...Whoa, that's amazing!")]
    told = {"1": ["Leaf...!", "Whoa, amazing!", "Whoa!"]}
    assert script.shorter(Model(told), [(lines[0], 9, None)], lines, NOTES, 1) == [
        ["Whoa, amazing!", "Whoa!"]
    ]


def test_a_stray_mark_of_an_effect_stays_as_it_is():
    lines = [line("ッ", kind="sound", art=True), line("走れ", region="r2")]
    list(script.translate(Model({"1": "Run!"}), lines, {}, NOTES, 1))
    assert [x.english for x in lines] == ["", "Run!"]


def test_the_same_effect_again_takes_the_next_word():
    lines = [line("ガッ", kind="sound", region=f"r{n}") for n in range(4)] + [line("ガッ", kind="shout")]
    script.word_effects(lines)
    assert [x.english for x in lines] == ["WHAM", "BAM", "THWACK", "WHAM", ""]


# --- the passes -----------------------------------------------------------------------------------
class Model:
    """Answers each question with the next of its answers (a function of the schema, or data)."""

    def __init__(self, *answers: Any):
        self.answers, self.asked, self.shapes = list(answers), [], []

    def ask(self, system, question, schema, images=(), temperature=0.0, max_tokens=8192):
        self.asked.append((question, temperature))
        self.shapes.append(schema)
        answer = self.answers.pop(0)
        return answer(schema) if isinstance(answer, Callable) else answer


NOTES = {"story": "", "people": [{"name": "Leaf", "japanese": "リーフ"}], "terms": []}


def test_every_prompt_is_complete():
    for name in ("look", "close", "notes", "cast", "who", "proof", "translate", "edit", "shorten", "repair"):
        assert script.prompt(name) and "{" not in script.prompt(name)
    assert "Say it as the character would" in script.prompt("translate")  # shared with the playbook


def test_a_refused_line_goes_back_with_the_reason():
    lines = [line("リーフさん"), line("!?", region="r2"), line("逃げろ", region="r3")]
    model = Model({"1": "Reef", "2": "Run!"}, {"1": "Leaf-san"})
    assert [len(batch) for batch in script.translate(model, lines, {}, NOTES, 3)] == [2]
    assert [x.english for x in lines] == ["Leaf", "!?", "Run!"]
    question, temperature = model.asked[1]
    assert 'リーフ is "Leaf"' in question and "逃げろ" not in question and temperature > 0


def test_after_the_tries_the_first_answer_stands_unless_it_cant_be_printed():
    lines = [line("リーフさん"), line("逃げろ", region="r2")]
    bad = {"1": "Reef", "2": "逃げろ"}
    list(script.translate(Model(bad, bad, bad), lines, {}, NOTES, 2))
    assert [x.english for x in lines] == ["Reef", ""]


def test_an_unusable_answer_costs_its_batch_a_try_not_the_run():
    def fails(schema):
        raise BadAnswer("cut off")

    lines = [line("逃げろ"), line("うん", region="r2")]
    list(script.translate(Model(fails, {"1": "Run!", "2": "Yeah."}), lines, {}, NOTES, 2))
    assert [x.english for x in lines] == ["Run!", "Yeah."]
    assert script.take_notes(Model(fails), lines, {}, {}, {})["people"] == []
    assert (
        script.proofread(Model(fails), lines, {}, NOTES) == []
        and script.edit(Model(fails), lines, {}, NOTES) == []
    )
    assert script.shorter(Model(fails), [(lines[0], 4, None)], lines, NOTES, 1) == [[]]


def test_an_answer_cut_off_is_asked_for_again_a_little_freer(monkeypatch, tmp_path):
    told = [("{", "length"), ("{", "stop"), ('{"a": 1}', "stop")]
    asked = []

    def post(url, body):
        text, reason = told[len(asked) % 3]
        asked.append(body["temperature"])
        return {"choices": [{"message": {"content": text}, "finish_reason": reason}]}

    monkeypatch.setattr("mangatl.offline.llm._post", post)
    llm = Llm("x", tmp_path / "log", "http://x")
    assert llm.ask("", "", {}) == {"a": 1} and asked == sorted(set(asked)) and len(asked) == 3
    told = [("{", "length")] * 3
    with pytest.raises(BadAnswer):
        llm.ask("", "", {})


def test_the_server_does_without_the_parts_of_a_model_that_are_missing(monkeypatch, tmp_path):
    monkeypatch.setattr("mangatl.offline.llm.LLM_DIR", tmp_path)
    with pytest.raises(LlmError, match="no model"):
        files("gemma-12b")
    (tmp_path / MODELS["gemma-12b"].gguf).touch()
    assert "--no-mmproj" in command(files("gemma-12b"), 1, True) and "-md" not in command(
        files("gemma-12b"), 1, True
    )
    for part in (MODELS["gemma-12b"].mmproj, MODELS["gemma-12b"].draft):
        (tmp_path / str(part)).touch()
    assert {"--mmproj", "-md", "draft-mtp"} <= set(command(files("gemma-12b"), 1, True))


SERVER = """#!{python}
import http.server, json, os, sys
class Answers(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def do_GET(self): self.say({{}})
    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if "-ngl" in sys.argv: os._exit(1)  # all of it on the card: it ran full
        self.say({{"choices": [{{"message": {{"content": '{{"a": "yes"}}'}}, "finish_reason": "stop"}}]}})
    def say(self, answer):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps(answer).encode())
http.server.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Answers).serve_forever()
"""


def test_a_server_that_dies_is_started_again_with_less_on_the_card(tmp_path, monkeypatch):
    server = tmp_path / "server"
    server.write_text(SERVER.format(python=sys.executable))
    server.chmod(0o755)
    monkeypatch.setattr("mangatl.offline.llm.BINARY", server)
    model = Files(tmp_path / "m.gguf", None, tmp_path / "d.gguf")
    monkeypatch.setattr("mangatl.offline.llm.files", lambda _: model)
    with Llm("m", tmp_path / "log") as llm:
        answers = together(lambda q: llm.ask("", q, {}), ["1", "2", "3"])
    assert answers == [{"a": "yes"}] * 3


def test_questions_side_by_side_wait_for_room_in_the_context():
    room, held, most = Room(100), [], []

    def ask(tokens: int) -> None:
        with room.hold(tokens):
            held.append(tokens)
            most.append(sum(held))
            threading.Event().wait(0.005)
            held.remove(tokens)

    together(ask, [60, 60, 30, 1000, 10, 60])  # (one longer than the context has all of it)
    assert len(most) == 6 and max(most) <= 1000 and not held
    assert all(total <= 100 or total == 1000 for total in most)


def test_questions_that_came_to_more_than_the_context_are_asked_again_alone(tmp_path):
    asked = []

    class Server(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            question = self.rfile.read(int(self.headers["Content-Length"])).decode()
            asked.append(question)
            full = "endless" in question or len(asked) == 1
            answer = '{"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}'
            self.send_response(500 if full else 200)
            self.end_headers()
            self.wfile.write(b"Context size has been exceeded." if full else answer.encode())

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        llm = Llm("m", tmp_path / "log", f"http://127.0.0.1:{server.server_port}")
        assert llm.ask("", "short", {}) == {} and len(asked) == 2
        with pytest.raises(BadAnswer, match="longer than the context"):
            llm.ask("", "endless" * CONTEXT, {})
        server.shutdown()


def test_batches_asked_side_by_side_keep_to_their_own_lines():
    class Echo(Model):
        def ask(self, system, question, schema, images=(), temperature=0.0, max_tokens=8192):
            told = question.partition("# The lines")[2]
            names = {m[1]: m[2] for m in re.finditer(r"(?m)^(\d+)\. (.*)$", told)}
            return {n: {"means": source, "proof": "", "who": "Leaf"} for n, source in names.items()}

    lines = [line(f"毒{n}", page=f"{n // 9}.png", region=f"r{n}") for n in range(150)]
    script.who_says(Echo(), lines, NOTES)
    assert all(x.means == x.source for x in lines)


def test_notes_keep_to_the_script():
    lines = [line("リーフは薬師だ"), line("ルダク", region="r2")]
    answer = {
        "story": "A story.",
        "people": [
            {
                "name": "Leaf",
                "japanese": "リーフ",
                "labels": ["boy in coat"],
                "pronoun": "he",
                "voice": "calm",
            },
            {"name": "Zed", "japanese": "ゼド", "labels": [], "pronoun": "he", "voice": ""},
        ],
        "terms": [
            {"japanese": "薬師", "english": "apothecary / pharmacist"},
            {"japanese": "魔界", "english": "Hell"},
        ],
    }
    model = Model(answer)
    notes = script.take_notes(model, lines, {"1.png": "A boy."}, {"boy in coat": "short hair"}, {})
    words = model.asked[0][0].partition("# Its katakana words")[2]
    assert "リーフ" in words and "ルダク" in words  # so that no name is passed over
    assert [(e["source"], e["english"]) for e in script.glossary(notes)] == [
        ("リーフ", "Leaf"),
        ("薬師", "apothecary"),
    ]


def test_labels_become_the_names_of_the_people():
    lines = [line("俺だ", speaker=who, region=who) for who in ("boy in coat", "a guard")]
    # (the master is only spoken of: the label is his who is seen)
    people = [{"name": "Leaf", "labels": ["boy in coat"]}, {"name": "Master", "labels": ["boy in coat"]}]
    script.name_speakers(lines, people)
    assert [x.speaker for x in lines] == ["Leaf", "a guard"]
    model = Model({str(n): {"means": "", "proof": "", "who": "Leaf"} for n in (1, 2)})
    script.who_says(model, lines, {"people": people, "terms": []})
    assert model.shapes[0]["properties"]["1"]["properties"]["who"]["enum"] == ["Leaf"]


def test_who_speaks_is_chosen_from_the_people_of_the_chapter():
    lines = [line("俺だ"), line("ドン", region="r2"), line("誰だ", region="r3")]
    told = {"r1": ("boy", "speech"), "r2": ("boy", "sound"), "r3": (script.SOMEBODY_ELSE, "speech")}
    model = Model({"scene": "S", "texts": {r: {"speaker": who, "kind": k} for r, (who, k) in told.items()}})
    assert script.look(model, None, lines, {"boy": "short hair"}, []) == "S"  # pyright: ignore
    assert [x.speaker for x in lines] == ["boy", "", ""]
    texts = model.shapes[0]["properties"]["texts"]["properties"]
    assert texts["r1"]["properties"]["speaker"]["enum"][0] == "boy" and len(texts) == 3


def test_a_corrected_read_is_the_same_line():
    lines = [line("おと少しで"), line("逃げろ", region="r2", speaker="Leaf")]
    found = [{"line": 1, "japanese": "あと少しで"}, {"line": 2, "japanese": "もう遅い、諦めろ"}]
    model = Model({"misread": found})
    changed = script.proofread(model, lines, {}, NOTES)
    assert [x.source for x in lines] == ["あと少しで", "逃げろ"] and len(changed) == 1


def test_a_closer_look_chooses_among_what_the_letters_may_be():
    none = script.NONE_OF_THESE
    told = {"r0": ("オク", "ビュッ", "ドク"), "r1": ("エウ", "ドッ", none), "r2": ("エウ", "ユウ", none)}
    lines = [line(read, kind="sound", region=r) for r, (read, _, _) in told.items()]
    title = line("第1話プシシラを救え", alt="第6話プリシラを救え", kind="print", region="t")
    other = line("俺だ", alt="俺た", region="u")
    answer = {r: {"japanese": seen, "choice": c, "english": "WHOOSH"} for r, (_, seen, c) in told.items()}
    answer |= {"t": {"japanese": "第6話プリシラを救え!"}, "u": {"japanese": "全然違う"}}
    assert all(script.doubtful(x) for x in [*lines, title, other])
    assert not script.doubtful(line("プルプル", kind="sound")) and not script.doubtful(line("俺だ"))
    script.read_close(Model(answer), None, [*lines, title, other], "")  # type: ignore[arg-type]
    assert [x.source for x in lines] == ["ドク", "ドッ", "エウ"] and lines[2].english == "WHOOSH"
    assert title.source == "第6話プリシラを救え!" and other.source == "俺だ"


def test_blows_in_a_row_are_what_each_of_them_may_be():
    asked = {}

    def choose(schema):
        asked.update({r: x["properties"]["choice"]["enum"][:-1] for r, x in schema["properties"].items()})
        return {r: {"japanese": "シュッ", "choice": c[0], "english": "FWIP"} for r, c in asked.items()}

    reads = [("ハッ", None), ("キッ", "ハッ"), ("ザッ", "サッ")]
    lines = [line(read, alt=alt, kind="sound", region=f"r{n}") for n, (read, alt) in enumerate(reads)]
    script.read_close(Model(choose), None, lines, "")  # type: ignore[arg-type]
    assert [x.source for x in lines] == ["ガッ"] * 3 and asked["r0"] == ["ガッ"]
    assert may_be("ハッ", None)[0] == "ハッ" and "ガッ" in may_be("ハッ", None)


def test_words_that_prove_who_speaks_win_over_what_was_seen():
    people = [{"name": "Leaf"}, {"name": "Rudak"}]
    notes = {"story": "", "people": people, "terms": []}
    said = ["なに!?", "オレの攻撃が効かない", "コイツ", "毒が入ってた?"]
    lines = [line(text, speaker="Leaf", region=f"r{n}") for n, text in enumerate(said)]
    heard = [("Rudak", ""), ("Rudak", "オレの攻撃"), ("Rudak", ""), ("Leaf", "")]
    answer = {str(n): {"means": "", "proof": p, "who": who} for n, (who, p) in enumerate(heard, 1)}
    assert len(script.who_says(Model(answer), lines, notes)) == 3
    assert [x.speaker for x in lines] == ["Rudak", "Rudak", "Rudak", "Leaf"]
    answer = {n: {**told, "proof": "俺の剣", "who": "Leaf"} for n, told in answer.items()}  # not in the line
    assert not script.who_says(Model(answer), lines, notes)


def test_an_edit_that_breaks_a_rule_isnt_taken():
    lines = [line("リーフさん", "Leaf!"), line("逃げろ", "Escape.", region="r2")]
    answer = [
        {"line": 1, "now": "Leaf!", "why": "", "text": "Hey!"},
        {"line": 1, "now": "Escape.", "why": "", "text": "Leaf, run!"},  # another line's number
        {"line": 2, "now": "Escape.", "why": "stiff", "text": "Run for it!"},
        {"line": 9, "now": "", "why": "", "text": "x"},
    ]
    changed = script.edit(Model({"rewrites": answer}), lines, {}, NOTES)
    assert [x.english for x in lines] == ["Leaf!", "Run for it!"] and len(changed) == 1


def test_a_sentence_over_two_bubbles_isnt_edited():
    english = ["I saw you...", "...drink it!", "Why!?"]
    lines = [line(f"毒を飲んだ{n}", text, region=f"r{n}") for n, text in enumerate(english)]
    answer = [{"line": n, "now": x, "why": "stiff", "text": f"New {n}!"} for n, x in enumerate(english, 1)]
    script.edit(Model({"rewrites": answer}), lines, {}, NOTES)
    assert [x.english for x in lines] == ["I saw you...", "...drink it!", "New 3!"]


def test_batches_keep_pages_whole():
    lines = [line(page=p, region=f"r{n}") for p in "abc" for n in range(4)]
    assert [len(b) for b in script.batches(lines, 8)] == [8, 4]
    assert [len(b) for b in script.batches([line(region=str(n)) for n in range(20)], 8)] == [8, 12]


# --- lettering ------------------------------------------------------------------------------------
class Page:
    """A page of one bubble whose text comes out as `render(text, style)` says."""

    def __init__(self, render: Callable[[str, dict], dict], text: str = "I am going to run", **region):
        self.render, self.text, self.style = render, text, {}
        self.region = {"id": "r1", "kind": "bubble", "bbox": [0, 0, 100, 100], "fits": 20, **region}

    def page_info(self, page_id: str) -> dict:
        shown = {"translation": self.text, "style": self.style, **self.try_variants("", "", [{}])[0]}
        region = {k: v for k, v in {**self.region, **shown}.items() if v is not None}
        problems = {"r1": region["problem"]} if "problem" in region else {}
        return {"regions": [region], "problems": problems, "size": [1000, 1000]}

    def page(self, page_id: str) -> dict:
        return {"outcomes": {"r1": self.try_variants("", "", [{}])[0]}}

    def try_variants(self, page_id: str, region_id: str, variants) -> list[dict]:
        tried = [(v.get("text", self.text), {**self.style, **v.get("style", {})}) for v in variants]
        return [{"problem": None, "hint": None, "others": {}, **self.render(*t)} for t in tried]

    def edit(self, page_id: str, worker: str, *, translations: dict, styles: dict) -> dict:
        self.text = translations.get("r1", self.text)
        self.style = {**self.style, **styles.get("r1", {})}
        return {}


def test_the_mildest_remedy_that_works_is_taken():
    def render(text, style):
        return {"font_size": 20, "problem": None if style.get("padding", 0) >= 9 else "crosses the outline"}

    page = Page(render)
    report = put_right(page, ["p"], lambda wordy, n: [[] for _ in wordy], 3)
    assert page.style == {"padding": 9.0} and not report.left and len(report.fixed) == 1


def test_a_scream_is_as_long_as_its_bubble_has_room_for():
    assert list(drawn_out("Die now!")) == [] and list(drawn_out("GAAAAH"))[0] == "GAAAH"
    assert "No!\nGAAA\nAAA\nAAAH!!" in list(drawn_out("No! GAAAAAAAAAH!!"))

    def render(text, style):
        size = min(40, 200 / max(map(len, text.split())))
        small = f"small text: {size:.0f}px of 40px" if size < 30 else None
        return {"font_size": size, "max_font": 40, "problem": small}

    page = Page(render, "GAAAAAAAAAH!!")
    assert not put_right(page, ["p"], lambda wordy, n: [[] for _ in wordy], 3).left
    assert page.text == "GAAH!!"


def test_words_get_shorter_only_when_no_remedy_helps():
    def render(text, style):
        size = min(20, 200 / len(text))
        tiny = size < 15
        return {"font_size": size, "max_font": 20, "problem": "tiny text: 11px of 20px" if tiny else None}

    asked = []

    def reword(wordy, n):
        asked.append((n, wordy[0].room))
        return [["I am gonna run now"] if n == 1 else ["I'm gonna go", "Run"]]

    page = Page(render)
    report = put_right(page, ["p"], reword, 3)
    assert page.text == "I'm gonna go" and [n for n, _ in asked] == [1, 2] and asked[1][1] < asked[0][1]
    assert not report.left


def test_what_cant_be_solved_is_reported_after_the_tries():
    asked = []
    page = Page(lambda text, style: {"font_size": 5, "max_font": 20, "problem": "tiny text: 5px of 20px"})
    report = put_right(page, ["p"], lambda wordy, n: [asked.append(n) or [] for _ in wordy], 3)
    assert asked == [1, 2, 3] and report.left == {"p": {"r1": "tiny text: 5px of 20px"}}


def test_a_remedy_that_harms_another_text_costs_more_than_it_gains():
    small = {"problem": "small text: 14px of 20px", "font_size": 14, "max_font": 20}
    harm = {"problem": None, "others": {"r2": "covers r1"}}
    assert cost(harm, {}) > cost(small, {}) > cost({"problem": None}, {}) == 0
    assert cost(harm, {"r2": "covers r1"}) == 0  # it was so before


def test_text_moves_off_what_it_covers_and_stays_on_the_page():
    region = {"id": "r1", "kind": "outside", "bbox": [0, 0, 50, 50], "problem": "covers r2"}
    page = {"size": [200, 200], "regions": [region, {"id": "r2", "bbox": [40, 0, 90, 60]}]}
    outcome = {"text_box": [0, 0, 50, 50], "font_size": 20}
    moves = [change["offset"] for change in remedies(region, outcome, page) if "size" not in change]
    assert moves == [[0, 64], [94, 0]]  # below it, or past it: to the left or above is off the page


def shown(progress: Progress) -> str:
    """What is on the screen now."""
    console = Console(file=(out := io.StringIO()), width=80)
    console.print(progress._shown())
    return out.getvalue()


def test_progress_shows_the_step_that_runs_and_what_it_is_at():
    out = io.StringIO()
    with Progress(Console(file=out, force_terminal=True, width=80)) as progress:
        progress.title = "chapter-06, 18 pages"
        with progress.step("draft", 18):
            print("a library's chatter")
            log_message("routine", show=True)
        with progress.step("look", 18, 6) as step:
            step.add("007.jpg: [somebody] runs")
            log_message("the card is full", warn=True)
            screen = shown(progress)
        after = shown(progress)
    assert (
        re.search("✓ +Draft the pages", screen)
        and "7/18 pages" in screen
        and "007.jpg: [somebody] runs" in screen
    )
    assert "18 pages" in after and "007.jpg" not in after
    assert max(map(len, screen.splitlines())) <= 80 and "…" not in screen
    assert "! the card is full" in out.getvalue()
    assert "chatter" not in out.getvalue() and "routine" not in out.getvalue()
    print("seen again")  # (the screen is given back)


def test_progress_shows_where_a_run_was_stopped():
    progress = Progress(Console(file=io.StringIO()))
    with pytest.raises(KeyboardInterrupt), progress, progress.step("look", 18, 6):
        raise KeyboardInterrupt
    assert re.search("✗ +Look at each page .* 6/18 pages", shown(progress))


def test_progress_goes_up_and_guesses_the_time_left_by_this_runs_pace(monkeypatch):
    now = [0.0]
    monkeypatch.setattr("mangatl.offline.progress.time.monotonic", lambda: now[0])
    progress = Progress(Console(file=io.StringIO()))
    assert progress.far() == (0.0, None)
    shares = {key: step.share for key, step in progress.steps.items()}
    with progress.step("draft", 10) as step:  # at twice the usual time
        for done in range(1, 11):
            now[0] += shares["draft"] * 2 / 10
            step.at(done)
    part, left = progress.far()
    assert left is not None and left == pytest.approx(2 * (sum(shares.values()) - shares["draft"]))
    with progress.step("start the model"):  # can't be counted: it fills with time, but not to the end
        now[0] += shares["start the model"]
        assert part < progress.far()[0]
        now[0] += 1000
        assert progress.far()[0] < 1
    with progress.step("look", 10, 10):
        pass  # done by an earlier run: it took no time, which says nothing of this one's pace
    again = progress.far()[1]
    assert again is not None and again > left * 0.5


def test_progress_without_a_terminal_is_a_line_per_step():
    out = io.StringIO()
    with Progress(Console(file=out)) as progress, progress.step("edit", 1, counted=False) as step:
        step.result = "3 lines rewritten"
    assert out.getvalue() == "Edit the English: 3 lines rewritten, 0s\n"

"""The local language model of the offline mode: a llama.cpp server of its own, started for a run and
stopped after it, and questions to it that come back as JSON of a given shape.

Every question carries a JSON schema the server holds the model to, so an answer always parses and
has every line that was asked for: what it says is checked by the caller (mangatl.offline.words).
"""

from __future__ import annotations

import base64
import json
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import Image

from mangatl.common.log import log_message
from mangatl.settings import ROOT
from mangatl.studio.images import encode, fit

BINARY = ROOT / "bin" / "llama.cpp" / "llama-server"
LLM_DIR = ROOT / "models" / "llm"
CONTEXT = 32768  # tokens, of all questions at once: one on a 40-page section's script, or AT_ONCE small ones
AT_ONCE = 4  # questions answered side by side: twice the tokens a second of one after the other
DRAFTED = 4  # tokens the draft model guesses ahead; four in five are right
VRAM_MARGIN_MB = 1200  # left free on the card: the desktop's, and what an image takes to read
START_TIMEOUT_S = 600  # 14 GB from a hard disk take two minutes
READ_BYTES = 1 << 24
ANSWER_TIMEOUT_S = 900
ANSWER_TRIES, WARMER = 3, 0.3  # an answer that runs in circles is asked for again, this much freer
DYING_S = 10  # until a server that stopped answering is gone, its last words written
IMAGE_SIDE = 1568  # px: the longer side of a page as the model sees it...
IMAGE_BATCH = 1536  # tokens: an image is read in one piece, and comes to some more than it is asked to
IMAGE_TOKENS = 1120  # ...and in how many tokens: the most Gemma takes, for small faces and lettering
OVERFULL = "Context size has been exceeded"  # what the server says then
LATIN_PER_TOKEN = 3  # letters; of the Japanese every one may be a token


Tick = Callable[[int, int], object]  # told how many of how many are done


class LlmError(RuntimeError):
    """The model can't be started, or doesn't answer."""


class BadAnswer(LlmError):
    """The model answers, but this question with nothing that can be used: what it was asked for can
    be done without."""


class Overfull(LlmError):
    """The questions asked side by side came to more than the context: the server fails all of them."""


@dataclass(frozen=True)
class Weights:
    gguf: str
    mmproj: str | None  # the vision projector (None: it reads text only)
    draft: str | None = None  # a small model that guesses its next tokens for it to check: 2.4x as fast


MODELS = {
    # all of it on a 12 GB card, which the larger ones aren't: 134 tokens a second against 40
    "gemma-12b": Weights("gemma-4-12B-it-qat-UD-Q4_K_XL.gguf", "mmproj-F16.gguf", "mtp-gemma-4-12B-it.gguf"),
    "gemma-26b": Weights("gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf", "gemma-4-26B-A4B-mmproj-F16.gguf"),
    "qwen-35b": Weights("Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", None),
}


@dataclass(frozen=True)
class Files:
    """The files of a model; what it can do without is None when it isn't there."""

    gguf: Path
    mmproj: Path | None = None
    draft: Path | None = None

    def read(self) -> None:
        """Have the system keep them in memory, so that the server finds them there."""
        for path in filter(None, (self.gguf, self.mmproj, self.draft)):
            with open(path, "rb", buffering=0) as f:
                while f.read(READ_BYTES):
                    pass


def files(name: str) -> Files:
    """The files of a model in MODELS, or of a .gguf given by its path."""
    known = MODELS.get(name)
    gguf = LLM_DIR / known.gguf if known else Path(name).expanduser().resolve()
    if not gguf.is_file():
        raise LlmError(f"no model {gguf}; known: {', '.join(MODELS)}, or the path of a .gguf")
    if known is None:
        return Files(gguf)
    mmproj, draft = (LLM_DIR / part if part else None for part in (known.mmproj, known.draft))
    if mmproj and not mmproj.is_file():
        log_message(f"No vision projector {mmproj}: the model won't see the pages", warn=True)
        mmproj = None
    if draft and not draft.is_file():
        log_message(f"No draft model {draft}: the model writes half as fast", warn=True)
        draft = None
    return Files(gguf, mmproj, draft)


def command(model: Files, port: int, whole: bool) -> list[str]:
    """llama-server's command line. `whole`: all of it on the card; else as many layers as fit beside
    VRAM_MARGIN_MB, the rest in memory (1.5x as slow for the few that --fit leaves out of a model that
    would fit). No thinking, which costs minutes a page and doesn't translate better. Questions share
    the context, and nothing of one is kept for the next: copying it took longer than reading it again.
    The context is stored in 8 bits: 1.1 GB less, as fast, and room for what else is on the card."""
    flags = f"-c {CONTEXT} -np {AT_ONCE} -kvu -fa on -b 2048 -ub {IMAGE_BATCH} --cache-ram 0"
    flags += " -ctk q8_0 -ctv q8_0"
    flags += " -ngl 99 --fit off" if whole else f" --fit on --fit-target {VRAM_MARGIN_MB}"
    flags += " --reasoning off --no-webui"
    size = str(IMAGE_TOKENS)
    sees = ["--mmproj", str(model.mmproj), "--image-min-tokens", size, "--image-max-tokens", size]
    drafts = ["-md", str(model.draft), "--spec-type", "draft-mtp", "--spec-draft-n-max", str(DRAFTED)]
    return [
        *(str(BINARY), "-m", str(model.gguf)),
        *(sees if model.mmproj else ["--no-mmproj"]),
        *(drafts if model.draft else []),
        *("--host", "127.0.0.1", "--port", str(port)),
        *flags.split(),
    ]


def _bound() -> list[str]:
    """What has the system stop the server when this process is gone, however it ended: killed, it can't do
    that itself, and the server would keep the card from the run that goes on. (It goes by the thread
    that starts it, and the others end before the run does.)"""
    setpriv = shutil.which("setpriv")
    lasts = threading.current_thread() is threading.main_thread()
    return [setpriv, "--pdeathsig", "KILL"] if setpriv and lasts else []


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class Usage:
    calls: int = 0
    read: int = 0  # tokens
    written: int = 0
    seconds: float = 0.0


class Room:
    """The context, which the questions asked side by side share: each waits, in turn, until what it may
    come to is free."""

    def __init__(self, tokens: int):
        self._free = self._all = tokens
        self._turn = threading.Condition()
        self._waiting: deque[object] = deque()

    @contextmanager
    def hold(self, tokens: int) -> Iterator[None]:
        tokens, me = min(tokens, self._all), object()
        with self._turn:
            self._waiting.append(me)
            try:
                self._turn.wait_for(lambda: self._waiting[0] is me and self._free >= tokens)
                self._free -= tokens
            finally:  # (stopped while it waits, it isn't in the others' way)
                self._waiting.remove(me)
                self._turn.notify_all()
        try:
            yield
        finally:
            with self._turn:
                self._free += tokens
                self._turn.notify_all()


@dataclass
class Llm:
    """A model to ask. `url`: an OpenAI-compatible server that is running already (then nothing is
    started or stopped)."""

    name: str
    log: Path
    url: str | None = None
    sees: bool = True  # whether it can be shown images
    usage: Usage = field(default_factory=Usage)
    _room: Room = field(default_factory=lambda: Room(CONTEXT))
    _process: subprocess.Popen | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _starting: threading.Lock = field(default_factory=threading.Lock)

    def warm(self) -> None:
        """Start reading the weights from disk, while the card is still in use."""
        if self.url is None:
            threading.Thread(target=files(self.name).read, daemon=True).start()

    def __enter__(self) -> Llm:
        if self.url is None:
            self._start()
        return self

    def __exit__(self, *_: object) -> None:
        process, self._process = self._process, None  # (first: a question it fails doesn't start another)
        if process is not None:
            process.kill()  # (it has nothing to lose, and told to stop it finishes its answers first)
            process.wait()

    def _start(self) -> None:
        if not BINARY.is_file():
            raise LlmError(f"no llama-server at {BINARY}")
        model = files(self.name)
        self.sees = model.mmproj is not None
        log_message(f"Starting {model.gguf.stem} (log: {self.log})", show=True)
        since = time.monotonic()
        self.log.unlink(missing_ok=True)
        try:
            # (one that has a draft model fits a 12 GB card, if little else is on it)
            if model.draft is None or not self._up(model, whole=True):
                if model.draft:
                    log_message("The card is too full for all of the model: it will be slower", warn=True)
                if not self._up(model, whole=False):
                    raise LlmError(f"llama-server stopped: see {self.log}")
        except BaseException:
            self.__exit__()
            raise
        log_message(f"{model.gguf.stem} ready in {time.monotonic() - since:.0f}s", show=True)

    def _up(self, model: Files, whole: bool) -> bool:
        """Start the server and wait for it; False: it stopped."""
        port, since = free_port(), time.monotonic()
        url = f"http://127.0.0.1:{port}"
        with open(self.log, "a") as out:
            # (out of reach of Ctrl-C, at which it would stop answering without an end: __exit__ stops it)
            flags = [*_bound(), *command(model, port, whole)]
            self._process = subprocess.Popen(flags, stdout=out, stderr=out, start_new_session=True)
        while not _healthy(url):
            if self._process.poll() is not None:
                return False
            if time.monotonic() - since > START_TIMEOUT_S:
                raise LlmError(f"llama-server isn't ready after {START_TIMEOUT_S} s: see {self.log}")
            time.sleep(0.5)
        self.url = url
        return True

    def _again(self, url: str) -> bool:
        """Start a server that died (the card ran full) with less of the model on the card. Whether
        there is one to ask now, in place of the one at `url`."""
        with self._starting:
            if self.url != url:  # (another question saw to it)
                return True
            if (process := self._process) is None:
                return False
            try:
                process.wait(timeout=DYING_S)
            except subprocess.TimeoutExpired:  # it lives: the question failed for another reason
                return False
            if self._process is not process:  # it was stopped
                return False
            log_message("The model's server stopped: started again, with less of it on the card", warn=True)
            return self._up(files(self.name), whole=False)

    def ask(
        self,
        system: str,
        question: str,
        schema: dict[str, Any],
        images: Sequence[Image.Image] = (),
        temperature: float = 0.0,
        max_tokens: int = 8192,
    ) -> Any:
        """The model's answer, as data of `schema`. A higher temperature for a question asked again:
        at 0 it says the same. BadAnswer when it can't give one."""
        content: list[dict] = [
            {"type": "image_url", "image_url": {"url": _data_url(fit(image, IMAGE_SIDE))}}
            for image in (images if self.sees else ())
        ]
        body = {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": [*content, {"type": "text", "text": question}]},
            ],
            "top_p": 0.95,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": True,
        }
        # (an answer's most is twice what it needs: script._tokens)
        need = _tokens(system + question) + len(content) * IMAGE_TOKENS + max_tokens // 2
        for n in range(ANSWER_TRIES):
            text, whole = self._answer({**body, "temperature": temperature + WARMER * n}, need)
            try:
                if whole:
                    return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                pass
            log_message(f"An answer of no use ({'not JSON' if whole else 'cut off'}): {text!r:.200}")
        raise BadAnswer(f"no usable answer in {ANSWER_TRIES} tries")

    def _answer(self, body: dict, need: int) -> tuple[str, bool]:
        """What the model says, and whether it came to an end within its tokens. `need`: the part of the
        context it may take."""
        try:
            answer, seconds = self._asked(body, need)
        except Overfull:  # one of those beside it came to more than was thought: now alone
            try:
                answer, seconds = self._asked(body, CONTEXT)
            except Overfull as e:
                raise BadAnswer(f"the question is longer than the context: {e}") from e
        told, choice = answer.get("usage") or {}, answer["choices"][0]
        with self._lock:
            self.usage.calls += 1
            self.usage.read += told.get("prompt_tokens", 0)
            self.usage.written += told.get("completion_tokens", 0)
            self.usage.seconds += seconds
        return choice["message"]["content"], choice.get("finish_reason") != "length"

    def _asked(self, body: dict, need: int) -> tuple[dict, float]:
        """The server's answer and its seconds; of one that died, the next one's."""
        with self._room.hold(need):
            since = time.monotonic()
            try:
                answer = _post(f"{(url := self.url)}/v1/chat/completions", body)
            except (BadAnswer, Overfull):
                raise
            except LlmError:
                if not self._again(url or ""):
                    raise
                answer = _post(f"{self.url}/v1/chat/completions", body)
            return answer, time.monotonic() - since


def _tokens(text: str) -> int:
    """How many tokens a text has, at most."""
    latin = sum(map(str.isascii, text))
    return len(text) - latin + latin // LATIN_PER_TOKEN


def together[A, B](do: Callable[[A], B], questions: Sequence[A], tick: Tick | None = None) -> list[B]:
    """What `do` gives for each, in their order, asked side by side: for what doesn't build on each other."""
    answers, pool = [], ThreadPoolExecutor(AT_ONCE)
    try:
        for answer in pool.map(do, questions):
            answers.append(answer)
            if tick:
                tick(len(answers), len(questions))
    finally:  # (stopped in the middle, it doesn't wait for the answers: the server is stopped next)
        pool.shutdown(wait=len(answers) == len(questions), cancel_futures=True)
    return answers


def _data_url(image: Image.Image) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(encode(image, quality=90)).decode()


def _healthy(url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2) as r:
            return r.status == 200
    except (urllib.error.URLError, OSError):
        return False


def _post(url: str, body: dict) -> dict:
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=ANSWER_TIMEOUT_S) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        said = e.read().decode(errors="replace")[:400]
        refused = BadAnswer if e.code < 500 else LlmError  # (the question's fault, or the server's)
        refused = Overfull if OVERFULL in said else refused
        raise refused(f"the model refused the question: {said}") from e
    except (urllib.error.URLError, OSError) as e:
        raise LlmError(f"the model doesn't answer: {e}") from e

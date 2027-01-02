"""Translate a folder of manga pages with no agent and no network: the studio's own pipeline, with a
local language model (llama.cpp) in place of the agents.

    uv run offline.py raws/chapter-01 translated/chapter-01
    uv run offline.py --resume chapter-01-k3f9      go on with a run that was stopped
    uv run offline.py --runs                        what runs there are

Reads every jpg / png / webp in the input folder (subfolders included) and writes the finished pages to
the output folder under the same names, as PNG, with the script (script.md), the names and terms
(glossary.json) and what was fixed or left open (report.json).

Every start is a new run, from nothing. Its work is kept in offline_data/<run> as it goes, with what it was
asked for: stopped at any moment, --resume goes on where it was (without a name: the last that isn't
finished). The studio opens it to look or touch up: studio.py --workspace offline_data/<run>.

For the next chapter, pass this one's names on: --glossary translated/chapter-01/glossary.json

A folder of more than 24 pages may be a collection of stories: where each begins is found, and every one
is translated by itself. They are listed in <output>/stories.txt: if one is wrong, correct it and --resume.
"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path

from mangatl.offline import runs
from mangatl.offline.progress import Progress

ROOT = Path(__file__).resolve().parent
MODEL, RETRIES = "gemma-12b", 3


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, nargs="?", help="folder of page images")
    p.add_argument("output", type=Path, nargs="?", help="folder for the finished pages")
    p.add_argument(
        "--resume",
        nargs="?",
        const="",
        metavar="RUN",
        help="go on with a run (the last unfinished, or by name)",
    )
    p.add_argument("--runs", action="store_true", help="list the runs there are")
    p.add_argument("--model", help=f"{MODEL} (default), gemma-26b, qwen-35b, or a .gguf")
    p.add_argument("--llm-url", help="an OpenAI-compatible server that is running already, instead")
    p.add_argument(
        "--retries", type=int, help=f"how often a refused line or bad lettering is redone ({RETRIES})"
    )
    p.add_argument(
        "--glossary", type=Path, help="glossary.json of an earlier chapter: its names and terms stand"
    )
    p.add_argument(
        "--set", action="append", default=[], metavar="PATH=VALUE", help="settings override (see studio.py)"
    )
    p.add_argument("--download", action="store_true", help="fetch the studio's models that are missing")
    args = p.parse_args()
    if args.runs:
        print("\n".join(map(str, runs.every())) or "no runs yet")
        print(f"(each is a folder in {runs.RUNS}: delete those you are done with)")
        return 0

    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        YOLO_OFFLINE="1",
        DO_NOT_TRACK="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",  # before CUDA starts
    )
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
    if not args.download:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for sign in (signal.SIGTERM, signal.SIGHUP):  # killed, or its terminal closed: as Ctrl-C, which
        signal.signal(sign, lambda *_: sys.exit(1))  # stops the model's server with it

    run = begun(p, args) if args.resume is None else resumed(p, args)
    if others := [other.id for other in runs.every() if other.running]:
        print(f"{', '.join(others)} is running too: both may run out of memory on one card", file=sys.stderr)
    progress = Progress(began=run.at)
    try:
        with run.held(), progress:
            report = translate(run, args.download, progress)
        told(run, report)
        run.finish()
        return 1 if report["errors"] else 0
    except (Stopped, runs.RunError) as e:
        print(f"offline: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    finally:
        if not run.finished:
            run.at(run.step, max(run.far, progress.far()[0]))
            if args.resume is None and not run.far:  # (not a page drafted)
                run.discard()
            else:
                print(f"Stopped. To go on from here: uv run offline.py --resume {run.id}", file=sys.stderr)


def begun(p: argparse.ArgumentParser, args: argparse.Namespace) -> runs.Run:
    """A new run, as it was asked for."""
    if args.input is None or args.output is None:
        p.error("an input and an output folder are needed, or --resume")
    source, output = args.input.expanduser().resolve(), args.output.expanduser().resolve()
    if not source.is_dir():
        p.error(f"not a folder: {source}")
    if output == source or source in output.parents:
        p.error("the output folder can't be inside the input folder: its pages would be read as raws")
    try:
        known = json.loads(args.glossary.read_text()) if args.glossary else None
    except (OSError, ValueError) as e:
        p.error(f"--glossary: {e}")
    stopped = [x for x in runs.every() if x.input == str(source) and not x.finished and not x.running]
    run = runs.new(
        source,
        output,
        model=named(args.model or MODEL),
        llm_url=args.llm_url,
        retries=RETRIES if args.retries is None else args.retries,
        settings=args.set,
        known=known,
    )
    print(f"Run {run.id}", flush=True)  # (into a file too, before the run may be killed)
    if stopped:
        last = max(stopped, key=lambda x: x.far)
        print(f"It starts from nothing. {last.id}, of the same folder, was stopped {last.far:.0%} done:")
        print(f"to go on with that one instead, Ctrl-C and: uv run offline.py --resume {last.id}")
    return run


def resumed(p: argparse.ArgumentParser, args: argparse.Namespace) -> runs.Run:
    """The run to go on with. What its work so far was made with stays; the model may be another."""
    if args.input or args.glossary or args.set:
        p.error(
            "--resume goes on with the folders, --glossary and --set the run was started with: leave them out"
        )
    try:
        run = runs.find(args.resume)
    except runs.RunError as e:
        p.error(f"{e} (--runs lists them)")
    if not Path(run.input).is_dir():
        p.error(f"the input folder of {run.id} is gone: {run.input}")
    run.model, run.llm_url = named(args.model or run.model), args.llm_url or run.llm_url
    run.retries = run.retries if args.retries is None else args.retries
    run.finished = None
    print(f"Run {run.id}: {run.input}", flush=True)
    return run


def named(model: str) -> str:
    """A model as it is found from any folder."""
    return str(Path(model).expanduser().resolve()) if model.endswith(".gguf") else model


def told(run: runs.Run, report: dict) -> None:
    """What came of it, in the output folder and on the terminal."""
    output, notes = Path(run.output), report.pop("notes")
    (output / "glossary.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    left = sum(len(regions) for regions in report["left"].values())
    print(f"{len(report['pages'])} pages in {output} ({sum(report['seconds'].values()) / 60:.1f} min)")
    again = f"uv run offline.py --resume {run.id}"
    if len(report["stories"]) > 1:
        print(
            f"{len(report['stories'])} stories. Is one cut wrong? Correct {output / 'stories.txt'}, then: {again}"
        )
    print(f"{len(report['fixed'])} lettering problems fixed, {left} left, {len(report['blank'])} texts blank")
    for page, error in report["errors"].items():
        print(f"not drafted: {page}: {error}", file=sys.stderr)
    if report["errors"]:
        print(f"To try these again: {again}", file=sys.stderr)


class Stopped(Exception):
    """The run can't go on, for a reason worth telling without a traceback."""


def translate(run: runs.Run, download: bool, progress: Progress) -> dict:
    # (here, as loading torch takes seconds, and is a start to be seen too)
    from mangatl.engine import Engine
    from mangatl.offline.llm import Llm, LlmError
    from mangatl.offline.run import translate_folder
    from mangatl.project.store import close_projects
    from mangatl.typeset.fontconfig import start_fontconfig_quietly

    start_fontconfig_quietly()
    Path(run.output).mkdir(parents=True, exist_ok=True)
    engine = Engine(ROOT / "models", offline=not download)
    llm = Llm(run.model, run.dir / "llama-server.log", run.llm_url)
    try:
        return translate_folder(
            Path(run.input),
            Path(run.output),
            run.dir,
            engine,
            llm,
            overrides=run.settings,
            tries=run.retries,
            known=run.known,
            progress=progress,
        )
    except (LlmError, ValueError) as e:
        raise Stopped(e) from e
    finally:
        engine.close()
        close_projects()


if __name__ == "__main__":
    sys.exit(main())

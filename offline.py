"""Translate a folder of manga pages with no agent and no network: the studio's own pipeline, with a
local language model (llama.cpp) in place of the agents.

    uv run python offline.py raws/chapter-01 translated/chapter-01

Reads every jpg / png / webp in the input folder (subfolders included) and writes the finished pages to
the output folder under the same names, as PNG, with the script (script.md), the names and terms
(glossary.json) and what was fixed or left open (report.json). The work is kept in <output>/.mangatl:
the same command goes on where a stopped run was, and the studio opens it to look or touch up
(studio.py --workspace <output>/.mangatl).

For the next chapter, pass this one's names on: --glossary translated/chapter-01/glossary.json

A folder of more than 24 pages may be a collection of stories: where each begins is found, and every one
is translated by itself. They are listed in <output>/stories.txt, to be corrected if one is wrong.
"""

import argparse
import json
import os
import signal
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mangatl.offline.progress import Progress

ROOT = Path(__file__).resolve().parent


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", type=Path, help="folder of page images")
    p.add_argument("output", type=Path, help="folder for the finished pages")
    p.add_argument(
        "--model", default="gemma-12b", help="gemma-12b (default), gemma-26b, qwen-35b, or a .gguf"
    )
    p.add_argument("--llm-url", help="an OpenAI-compatible server that is running already, instead")
    p.add_argument(
        "--retries", type=int, default=3, help="how often a refused line or bad lettering is redone"
    )
    p.add_argument(
        "--glossary", type=Path, help="glossary.json of an earlier chapter: its names and terms stand"
    )
    p.add_argument(
        "--set", action="append", default=[], metavar="PATH=VALUE", help="settings override (see studio.py)"
    )
    p.add_argument("--download", action="store_true", help="fetch the studio's models that are missing")
    args = p.parse_args()
    source, output = args.input.expanduser().resolve(), args.output.expanduser().resolve()
    if not source.is_dir():
        p.error(f"not a folder: {source}")
    if output == source or source in output.parents:
        p.error("the output folder can't be inside the input folder: its pages would be read as raws")

    os.environ.update(
        HF_HUB_DISABLE_TELEMETRY="1",
        YOLO_OFFLINE="1",
        DO_NOT_TRACK="1",
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",  # before CUDA starts
    )
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "24")
    if not args.download:
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(ROOT))

    from mangatl.offline.progress import Progress

    for sign in (signal.SIGTERM, signal.SIGHUP):  # killed, or its terminal closed: as Ctrl-C, which
        signal.signal(sign, lambda *_: sys.exit(1))  # stops the model's server with it
    output.mkdir(parents=True, exist_ok=True)
    known = json.loads(args.glossary.read_text()) if args.glossary else None
    try:
        with Progress() as progress:
            report = run(args, source, output, known, progress)
    except Stopped as e:
        print(f"offline: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Stopped. The same command goes on from here.", file=sys.stderr)
        return 130
    notes = report.pop("notes")
    (output / "glossary.json").write_text(json.dumps(notes, ensure_ascii=False, indent=1))
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
    left = sum(len(regions) for regions in report["left"].values())
    print(f"{len(report['pages'])} pages in {output} ({sum(report['seconds'].values()) / 60:.1f} min)")
    if len(report["stories"]) > 1:
        print(
            f"{len(report['stories'])} stories; is one cut wrong? Correct {output / 'stories.txt'}, run again"
        )
    print(f"{len(report['fixed'])} lettering problems fixed, {left} left, {len(report['blank'])} texts blank")
    for page, error in report["errors"].items():
        print(f"not drafted: {page}: {error}", file=sys.stderr)
    return 1 if report["errors"] else 0


class Stopped(Exception):
    """The run can't go on, for a reason worth telling without a traceback."""


def run(
    args: argparse.Namespace, source: Path, output: Path, known: dict | None, progress: "Progress"
) -> dict:
    # (here, as loading torch takes seconds, and is a start to be seen too)
    from mangatl.engine import Engine
    from mangatl.offline.llm import Llm, LlmError
    from mangatl.offline.run import translate_folder
    from mangatl.project.store import close_projects
    from mangatl.typeset.fontconfig import start_fontconfig_quietly

    start_fontconfig_quietly()
    engine = Engine(ROOT / "models", offline=not args.download)
    llm = Llm(args.model, output / "llama-server.log", args.llm_url)
    try:
        return translate_folder(
            source,
            output,
            engine,
            llm,
            overrides=args.set,
            tries=args.retries,
            known=known,
            progress=progress,
        )
    except (LlmError, ValueError) as e:
        raise Stopped(e) from e
    finally:
        engine.close()
        close_projects()


if __name__ == "__main__":
    sys.exit(main())

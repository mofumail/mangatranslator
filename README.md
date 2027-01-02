# mangatl studio

Translates manga pages from Japanese to English and letters them, the way a scanlation team works. A local
server, the studio, does the image work: it finds the text, erases it, reads it and fits the English into the
bubbles. The translating is done in one of two ways:

| | With agents | Offline |
|---|---|---|
| Translator | Claude Code, Codex or any MCP client | a local model (Gemma 4 12B) |
| How | a translator, an editor, critics who look at the finished pages, and letterers who fix what they reject | one command: a folder in, finished pages out |
| Quality | the better one | plain and mostly right; weaker on idioms and on who is speaking |
| Cost | about 106k tokens a page, 83% of them cache reads | free, about 14 seconds a page |

## Examples

Japanese original on the left, the agents' version on the right (Claude Code with Opus 5.5), with no human edits.

![Dialogue: original and translated](docs/examples/dialogue.jpg)

![Action page: original and translated](docs/examples/action.jpg)

*Tojime no Siora*, from the [OpenMantra dataset](https://github.com/mantra-inc/open-mantra-dataset) (Hinami et al.,
AAAI 2021; CC BY-NC 4.0).

## Setup

You need an NVIDIA GPU (developed on an RTX 4070 Ti, 12 GB), [uv](https://docs.astral.sh/uv/) and Python 3.13.

- **Models** are downloaded on first use. In offline mode, pass `--download` the first time.
- **Text outside bubbles** (narration, signs, sound effects) needs a gated model: accept the terms of
  [`deepghs/AnimeText_yolo`](https://huggingface.co/deepghs/AnimeText_yolo), then run `hf auth login` or set
  `HF_TOKEN`. Without it, only bubbles are translated.
- **Fonts**: CC Wild Words and Anime Ace can't be redistributed. Put them in `fonts/CC Wild Words/` and
  `fonts/Anime Ace/`, with -Regular, -Bold and -Italic in the file names. To use the bundled Comic Neue instead,
  ask the agent to switch the style sheet, or offline pass `--set "typesetting.presets.dialogue.font=Comic Neue"`,
  and the same for `shout`, `thought`, `whisper` and `narration`.

## With agents

```bash
uv run python studio.py                                                   # web page: http://127.0.0.1:7870
claude mcp add --transport http mangatl-studio http://127.0.0.1:7870/mcp  # once
mkdir -p ~/.claude/agents && ln -sf "$PWD"/docs/agents/*.md ~/.claude/agents/  # once
claude --agent manga-coordinator
```

Then ask it to *translate /path/to/chapter*. It also works from an ordinary Claude Code session, with
`/mcp__mangatl-studio__translate_folder /path/to/chapter`, but costs more there: an agent re-reads everything its
session has loaded on every turn.

The web page shows each page's progress, the original beside the result, and everything the agents did. Finished
pages are in `studio_data/<chapter>-<hash>/out/`. How the agents work is written in the
[playbook](mangatl/studio/playbook.md); [`eval/usage.py`](eval/usage.py) tells what a run cost.

## Offline

```bash
uv run offline.py raws/chapter-06 translated/chapter-06
```

This needs `llama-server`, from a recent [llama.cpp](https://github.com/ggml-org/llama.cpp) built for CUDA, in
`bin/llama.cpp/`, and three files from
[unsloth/gemma-4-12B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-12B-it-qat-GGUF) in `models/llm/`:
`gemma-4-12B-it-qat-UD-Q4_K_XL.gguf`, `mmproj-F16.gguf` and `mtp-gemma-4-12B-it.gguf`. About 9 GB of the card must be
free.

The output folder gets the pages, the script (`script.md`), the names and terms (`glossary.json`) and a list of what
still needs a look (`report.json`). Read the script once before you publish. To keep names the same in the next
chapter, pass `--glossary translated/chapter-06/glossary.json`.

**Stopping and resuming.** Every start is a new run with a name of its own. All pages are finished together at the
end, but the work is saved as it goes, so Ctrl-C is safe:

```bash
uv run offline.py --resume chapter-06-k3f9   # continue a run; without a name, the last unfinished one
uv run offline.py --runs                     # list the runs
```

Runs are kept in `offline_data/`, about 1 MB a page; delete those you are done with. To touch one up by hand, open it
in the studio: `uv run python studio.py --workspace offline_data/chapter-06-k3f9`.

**Collections.** A folder of more than 24 pages is searched for separate stories, and each is translated with its own
characters and terms. Now and then it misses one, or cuts one in two. The first page of each is listed in
`stories.txt` in the output folder: correct it and resume the run, and only the stories that changed are redone.

## How pages are processed

| Step | Models |
|---|---|
| Find text, bubbles and panels | YOLOv8 and RT-DETR for bubbles, YOLO for panels and for text on the art, comic-text-detector |
| Read | Hayai OCR v2.5 Nova, checked against manga-ocr |
| Erase | flat fill in bubbles; SAM-TS-L masks and LaMa-manga on the art |
| Letter | Skia and HarfBuzz |

Long strips (webtoons) are cut into sections and put together again at the end. Not possible yet: splitting or merging
bubbles, curved text, editing in the web page.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run --group dev python -m pyright
uv run python -m pytest -q --ignore=tests/test_pipeline_gpu.py --ignore=tests/test_studio_gpu.py   # light tests
uv run python -m pytest -q tests/test_pipeline_gpu.py tests/test_studio_gpu.py                     # on the GPU
uv run python eval/harness.py check --against ref --name x --force    # rendered pages against a reference
```

[`CLAUDE.md`](CLAUDE.md) has the layout of the code and why things are as they are; [`eval/README.md`](eval/README.md)
explains the reference check.

## License and credits

AGPL-3.0 (`LICENSE`): if you distribute a changed version, or let others use it over a network, publish your changes
under the same licence. The image pipeline is derived from
[MangaTranslator](https://github.com/meangrinch/MangaTranslator), which keeps its Apache-2.0 licence
(`mangatl/LICENSE-MangaTranslator`, `mangatl/NOTICE`). Hayai OCR is Apache-2.0, the comic-text-detector weights are
GPL-3.0, and the symbol font is DejaVu Sans (`assets/symbols/LICENSE-DejaVu.txt`).

# Evaluation

`in/` holds 10 pages from the [OpenMantra dataset](https://github.com/mantra-inc/open-mantra-dataset)
(Hinami et al., "Towards Fully Automated Manga Translation", AAAI 2021), with `annotation.json`
containing the professional English/Chinese reference translations.
OpenMantra is licensed **CC BY-NC 4.0**: non-commercial use only, keep this attribution.

## Regression harness

Every change to detection, cleaning, OCR or typesetting is checked with `eval/harness.py`: it drafts
the eval pages through the studio, letters them with fixed translations and shows exactly what
changed against a saved run.

```bash
uv run python eval/harness.py check --against ref --name x --force --only om10   # quick (~45 s)
uv run python eval/harness.py check --against ref --name x --force               # every set (~4.5 min)
uv run python eval/harness.py run --name ref --force        # a new reference, when a change is meant
uv run python eval/harness.py compare A B                   # report on two existing runs
uv run python eval/rebuild_check.py eval/runs/x             # every page rebuilt from its project == its PNG
```

- Sets: `om10` (the pages in `in/`), `strip` (om10 pages stacked into one long strip, built on
  demand into `runs/_inputs/`; drafting cuts it into sections), `ch6` and `djn` (local only, skipped
  when missing).
- A run drafts each page as the studio does, then sets every region's translation (and style) from
  `fixtures/<unit>.json` through the studio's `set_translations`, so pages render the way an
  agent's edit renders them. Fixture regions are matched to drafted regions by id and box; one that
  no longer matches is reported, so a detection change shows up as such.
- Each unit keeps `out/` (rendered pages), `cleaned/` (text removed, nothing drawn), `text/<page>.json`
  (every region: id, kind, box, OCR, translation, outcome, font size) and the studio project. The
  report (`runs/<run>/report.md`) lists only what changed: per page, the changed-pixel share of the
  rendered and the cleaned page with side-by-side images (reference | run | changes in red), which
  regions the changes fall in, and region differences (boxes, OCR, translation, outcome).
  Exit code 0 means no differences.
- Every unit's draft is queued at the start and each page is lettered as soon as its draft is
  over, while the rest draft: a unit's time in the report is what it added to the run, not
  comparable with runs of the harness from before that.
- `check` reruns with the reference's `--set` overrides and fixtures. Variants are runs with
  overrides, each checked against its own reference, e.g.
  `run --name ref-redraw --sets ch6,djn --set typesetting.sfx=redraw`,
  `run --name ref-keep --sets djn --set ocr.keep_other_language=true --fixtures eval/fixtures/keep`
  (keeping the other-language block changes the translations, so this variant has its own fixtures),
  `run --name ref-budget --sets om10,ch6 --set runtime.vram_budget_mb=1200`,
  `run --name ref-grow --sets om10,ch6 --set typesetting.grow_short_text=true`.
- Take a new reference with `run`, not by renaming a run: its projects hold the absolute paths of their
  pages, and `rebuild_check.py` then finds none.
- The studio's lettering defaults (presets, em dash, synthetic styles, growing short text,
  breaking words and thinner margins in narrow bubbles) are off in harness runs, so the fixtures decide all styling; `ref-grow` turns growing short text on.
  Pages are written without PNG optimisation (`output.png_compression=0`): they are compared by
  their pixels.
- `fixtures --from RUN` writes the fixtures from a run's projects (one region per line). The
  fixtures of `om10` and `strip` are in git; those of the local-only sets (`ch6`, `djn`, and
  `keep/djn`) are not.
- `meta.json` in each run records the git commit, whether the tree was dirty, the overrides, the
  fixtures and the model files with their sizes. Runs live in `runs/` (git-ignored).

## Token usage of a studio run

`eval/usage.py` reads a Claude Code session transcript (the coordinator's, with its subagents'
transcripts beside it) and adds up what the run cost: per agent the requests, total tokens,
cache reads, output, the startup context (system prompt, tools, task) and final context, and per
tool what its results cost, including their re-reads on every later request.

```bash
uv run python eval/usage.py ~/.claude/projects/<project-dir>/<session>.jsonl
```


"""What a studio run actually cost in tokens, from Claude Code's session transcripts.

Claude Code records every API request's usage (input, cache writes, cache reads, output) in the
session transcript, and each subagent's in <session>/subagents/agent-*.jsonl. This adds them up
per agent (the coordinator and each worker), with each agent's startup (its first request's
context: system prompt, tools, the task) and final context, and its studio calls.

    uv run python eval/usage.py ~/.claude/projects/<project>/<session>.jsonl
    uv run python eval/usage.py SESSION.jsonl --json      # machine-readable

"total" is every token the requests carried (input + cache writes + cache reads + output), the
number Claude Code shows per agent; "weighted" prices them relative to uncached input (cache
reads 0.1x, cache writes 1.25x for 5 minutes / 2x for 1 hour; output is listed separately).

An advisor call (Claude Code's advisor tool, a setting of the session, not of the studio) is
recorded as one response holding the agent's request before it and the one after: they count as
two requests. The advisor's own tokens (the whole transcript as uncached input, and its output)
are listed apart, in "advisor", and not in "total".
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import Counter
from pathlib import Path

CHARS_PER_TOKEN = 3.2  # tool results: JSON with Japanese


def _image_tokens(data: str) -> int:
    """An image's tokens: w*h/750 after the API's resize (long side <= 1568, <= 1.15 MP)."""
    from PIL import Image

    w, h = Image.open(io.BytesIO(base64.b64decode(data))).size
    s = min(1.0, 1568 / max(w, h), (1_150_000 / (w * h)) ** 0.5)
    return round(w * s * h * s / 750)


def _requests(path: Path) -> tuple[list[dict], Counter, dict[str, list[int]], list[dict]]:
    """One usage per API request (a response is written as one row per content block, all with
    the same message id and usage; one with an advisor call holds two requests, its
    `iterations`), the tools the agent called, per tool what its results cost: [calls, text
    chars, image tokens, re-read tokens], the re-read being the result's estimated tokens times
    the requests after it (each request re-reads the conversation), and the advisor calls'
    usages."""
    seen: set[str] = set()
    requests: list[dict] = []
    advisor: list[dict] = []
    tools: Counter = Counter()
    names: dict[str, str] = {}
    results: list[tuple[int, str, int, int]] = []  # (requests before it, tool, chars, image tokens)
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        message = row.get("message") or {}
        if row.get("type") == "assistant":
            usage = message.get("usage")
            mid = message.get("id") or row.get("requestId") or row.get("uuid")
            if usage and mid not in seen:
                seen.add(mid)
                for step in usage.get("iterations") or [usage]:
                    if step.get("type") == "advisor_message":
                        advisor.append(step)
                    else:
                        requests.append(
                            {"usage": step, "model": message.get("model"), "t": row.get("timestamp")}
                        )
            for block in message.get("content") or []:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    name = block["name"].removeprefix("mcp__mangatl-studio__")
                    tools[name] += 1
                    names[block["id"]] = name
        elif row.get("type") == "user" and isinstance(message.get("content"), list):
            for block in message["content"]:
                if not isinstance(block, dict) or block.get("type") != "tool_result":
                    continue
                content = block.get("content")
                parts = (
                    content if isinstance(content, list) else [{"type": "text", "text": str(content or "")}]
                )
                chars = sum(len(x.get("text", "")) for x in parts if x.get("type") == "text")
                images = sum(
                    _image_tokens(x["source"]["data"])
                    for x in parts
                    if x.get("type") == "image" and (x.get("source") or {}).get("data")
                )
                results.append((len(requests), names.get(block.get("tool_use_id"), "?"), chars, images))
    per_tool: dict[str, list[int]] = {}
    for before, name, chars, images in results:
        t = per_tool.setdefault(name, [0, 0, 0, 0])
        t[0] += 1
        t[1] += chars
        t[2] += images
        t[3] += round((chars / CHARS_PER_TOKEN + images) * (len(requests) - before))
    return requests, tools, per_tool, advisor


def summarize(path: Path, name: str, meta: dict | None = None) -> dict:
    requests, tools, per_tool, advisor = _requests(path)
    total = {"input": 0, "cache_write_5m": 0, "cache_write_1h": 0, "cache_read": 0, "output": 0}
    contexts = []
    for r in requests:
        u = r["usage"]
        write = u.get("cache_creation") or {}
        w5 = write.get("ephemeral_5m_input_tokens", 0)
        w1 = write.get("ephemeral_1h_input_tokens", 0)
        if not write:
            w5 = u.get("cache_creation_input_tokens", 0)
        total["input"] += u.get("input_tokens", 0)
        total["cache_write_5m"] += w5
        total["cache_write_1h"] += w1
        total["cache_read"] += u.get("cache_read_input_tokens", 0)
        total["output"] += u.get("output_tokens", 0)
        contexts.append(
            u.get("input_tokens", 0)
            + u.get("cache_creation_input_tokens", 0)
            + u.get("cache_read_input_tokens", 0)
        )
    out = {
        "agent": name,
        "description": (meta or {}).get("description", ""),
        "model": (meta or {}).get("model") or (requests[0]["model"] if requests else None),
        "requests": len(requests),
        **total,
        "total": sum(total.values()),
        "weighted_input": round(
            total["input"]
            + 0.1 * total["cache_read"]
            + 1.25 * total["cache_write_5m"]
            + 2 * total["cache_write_1h"]
        ),
        "advisor_calls": len(advisor),
        "advisor": sum(a.get("input_tokens", 0) + a.get("output_tokens", 0) for a in advisor),
        "advisor_output": sum(a.get("output_tokens", 0) for a in advisor),
        "startup_context": contexts[0] if contexts else 0,
        "final_context": contexts[-1] if contexts else 0,
        "tools": dict(tools.most_common()),
        "results": per_tool,
    }
    return out


def session(path: Path) -> list[dict]:
    agents = [summarize(path, "main")]
    sub = path.with_suffix("") / "subagents"
    for f in sorted(sub.glob("agent-*.jsonl")) if sub.is_dir() else []:
        meta_path = f.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        agents.append(summarize(f, f.stem.removeprefix("agent-"), meta))
    return agents


def report(agents: list[dict]) -> str:
    cols = [
        "requests",
        "total",
        "cache_read",
        "output",
        "weighted_input",
        "startup_context",
        "final_context",
        "advisor",
    ]
    lines = ["| agent | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a in agents:
        label = a["description"] or a["agent"]
        lines.append(f"| {label} | " + " | ".join(f"{a[c]:,}" for c in cols) + " |")
    workers = [a for a in agents if a["agent"] != "main"]
    keys = ["total", "cache_read", "output", "weighted_input"]
    sums = {k: sum(a[k] for a in agents) for k in [*keys, "advisor", "advisor_calls", "advisor_output"]}
    lines.append(
        f"| **all** | {sum(a['requests'] for a in agents):,} | "
        + " | ".join(f"{sums[k]:,}" for k in keys)
        + f" | | | {sums['advisor']:,} |"
    )
    if workers:
        n = len(workers)
        startup = sum(a["startup_context"] for a in workers) / n
        lines += [
            "",
            f"main: {agents[0]['total']:,} total; {n} subagents: {sum(a['total'] for a in workers):,} total "
            f"({sum(a['total'] for a in workers) / n:,.0f} each), startup context {startup:,.0f} each "
            f"(x {sum(a['requests'] for a in workers) / n:.0f} requests each)",
            f"cache reads are {sums['cache_read'] / max(1, sums['total']):.0%} of all tokens; output "
            f"{sums['output']:,}",
        ]
    if sums["advisor_calls"]:
        lines.append(
            f"advisor (the session's, not in total): {sums['advisor_calls']} calls, {sums['advisor']:,} "
            f"tokens ({sums['advisor_output']:,} output)"
        )
    for title, group in (("main", agents[:1]), ("subagents", workers)):
        merged: dict[str, list[int]] = {}
        for a in group:
            for name, vals in a["results"].items():
                m = merged.setdefault(name, [0, 0, 0, 0])
                for k in range(4):
                    m[k] += vals[k]
        if not merged:
            continue
        startup = sum(a["startup_context"] * a["requests"] for a in group)
        lines += [
            "",
            f"### {title}: what each tool's results cost",
            f"(startup context re-read on every request: {startup:,} tokens)",
            "| tool | calls | text chars | image tokens | re-read tokens |",
            "|---|---|---|---|---|",
        ]
        for name, (n, chars, images, reread) in sorted(merged.items(), key=lambda kv: -kv[1][3]):
            lines.append(f"| {name} | {n} | {chars:,} | {images:,} | {reread:,} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="a session transcript (.jsonl)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    agents = session(args.session.expanduser())
    print(json.dumps(agents, indent=1) if args.json else report(agents))


if __name__ == "__main__":
    main()

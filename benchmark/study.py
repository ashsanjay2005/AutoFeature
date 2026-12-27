"""A paired 2x2 experiment on public data. Finalization is a separate operation."""

import argparse
import json
import random
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from autoresearch_tabular.config import AgentConfig
from autoresearch_tabular.controller import Controller, Limits
from autoresearch_tabular.evaluation import Step

from .data import SEED, SOURCES

ARMS = ["loop-off", "loop-on", "tools-off", "tools-on"]
TRIALS = 3
MODEL = "claude-haiku-5-5"
TOOLS = [
    "inspect_memory",
    "query_data",
    "propose_hypothesis",
    "run_experiment",
    "get_status",
]
RULES = """Run one tabular feature engineering trial for a fixed 100-tree XGBoost model.
Choose one specific, plausible hypothesis. Append 1-3 new numeric features to the selected recipe.
Operations: product, ratio (a divided by b), sum, difference, abs_diff each require a,b.
Unary log_abs and square take just a. Use exact raw names or earlier features named af_1, af_2 etc.
Numbering continues from the selected recipe. Avoid redundant trials if history is available.
Predict a nonnegative improvement in metric units. Keep the rationale under 180 characters.
Always test a nonempty proposal even when the incumbent is perfect. Predict zero if a tie is likely.
No shell, files, web, other tools, delegation or outside information. Use only the supplied task.
"""
PROMPT = """Return only one JSON object with keys text (hypothesis), predicted_delta (number)
and steps (array of objects with op, a and optionally b). The harness will test it."""
TOOL_PROMPT = """Use the autofeature MCP tools. Read get_status, then inspect_memory if enabled.
You may query_data for training correlations. Call propose_hypothesis once then run_experiment
for the returned ID exactly once. Return just the word done afterwards. Do not start another trial."""


def configuration(root, name, meta):
    return AgentConfig(
        data_path=str(root / f"{name}.csv"),
        target="target",
        metric=meta["metric"],
        random_seed=SEED,
        n_folds=3,
        min_delta=0,
        time_budget_minutes=60,
    )


def create(root, name, arm, meta):
    path = root / "runs" / name / arm
    cfg = configuration(root, name, meta)
    if (path / "memory_graph.json").exists():
        return Controller(path)
    return Controller.create(
        path,
        cfg,
        Limits(trials=TRIALS, queries=TRIALS, failures=TRIALS),
        memory=arm.endswith("-on"),
    )


class RejectedProposal(Exception):
    """A client supplied an invalid candidate without starting a fit."""


def checked_status(run):
    # get_status reloads one consistent graph snapshot under the controller lock.
    status = run.get_status()
    completed = len(run.mg.get_experiment_history(TRIALS + 2)) - 1
    if completed != TRIALS - status["trials_left"]:
        raise RuntimeError("A trial was consumed without a persisted experiment")
    if status["pending"]:
        raise RuntimeError("Pending hypothesis needs operator inspection")
    return status


def invoke(run, name, arm, meta):
    tools = arm.startswith("tools")
    status = checked_status(run)
    prompt = (
        RULES
        + json.dumps(
            {
                "dataset": name,
                "inputs": meta["columns"],
                "metric": meta["metric"],
                "trial": TRIALS - status["trials_left"] + 1,
                "total": TRIALS,
                "memory": status["memory"],
            }
        )
        + "\n"
    )
    cmd = [
        "claude",
        "-p",
        "--model",
        MODEL,
        "--strict-mcp-config",
        "--setting-sources",
        "",
        "--no-session-persistence",
        "--tools",
        "",
        "--system-prompt",
        "You are a tabular ML researcher. Follow the trial instructions exactly.",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if tools:
        args = ["-m", "autoresearch_tabular.server", "serve", str(run.root)]
        config = {
            "mcpServers": {"autofeature": {"command": sys.executable, "args": args}}
        }
        cmd.extend(
            [
                "--mcp-config",
                json.dumps(config),
                "--allowedTools",
                ",".join("mcp__autofeature__" + name for name in TOOLS),
            ]
        )
        prompt += TOOL_PROMPT
    else:
        # The ordinary loop supplies its state as text. Each proposal is a fresh context.
        prompt += json.dumps(status) + "\n"
        if status["memory"]:
            prompt += json.dumps(run.inspect_memory()) + "\n"
        prompt += PROMPT
    with tempfile.TemporaryDirectory() as tmp:
        res = subprocess.run(
            cmd,
            check=False,
            input=prompt,
            text=True,
            cwd=tmp,
            capture_output=True,
            timeout=180,
        )
    events = [
        json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")
    ]
    result = next((e for e in events if e.get("type") == "result"), {})
    text = result.get("result", "")
    if res.returncode or result.get("is_error") or not result:
        raise RuntimeError(text[:350] or res.stderr[-350:] or "Missing agent result")
    calls = [
        block["name"].removeprefix("mcp__autofeature__")
        for e in events
        if e.get("type") == "assistant"
        for block in e["message"]["content"]
        if block.get("type") == "tool_use"
    ]
    if not tools:
        try:
            payload = json.loads(text[text.index("{") : text.rindex("}") + 1])
            ident = run.propose_hypothesis(
                payload["text"],
                payload["predicted_delta"],
                [Step(**step) for step in payload["steps"]],
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RejectedProposal(str(exc)) from exc
        run.run_experiment(ident["hypothesis_id"])
    after = checked_status(run)
    consumed = status["trials_left"] - after["trials_left"]
    if (
        tools
        and consumed == 0
        and "propose_hypothesis" in calls
        and "run_experiment" not in calls
    ):
        raise RejectedProposal("MCP proposal was not accepted")
    if consumed != 1:
        raise RuntimeError(f"Expected one completed trial, got {calls} {text[:240]}")
    usage = result["usage"]
    return {
        "calls": calls,
        "model": list(result["modelUsage"]),
        "usage": {
            k: usage.get(k, 0)
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_read_input_tokens",
                "cache_creation_input_tokens",
            )
        },
    }


def search(root, name, arm, meta):
    run = create(root, name, arm, meta)
    log = run.root / "timings.jsonl"
    before = checked_status(run)
    recorded = len(log.read_text().splitlines()) if log.exists() else 0
    if recorded != TRIALS - before["trials_left"]:
        raise RuntimeError("Trial log and completed experiments disagree")
    while not before["stop"]:
        start = time.monotonic()
        for attempt in range(1, 4):
            try:
                stats = invoke(run, name, arm, meta)
                break
            except RejectedProposal as exc:
                # Retry only malformed proposals that never started a fit.
                after = checked_status(run)
                if attempt == 3 or before["trials_left"] != after["trials_left"]:
                    raise
                print(name, arm, "invalid proposal", str(exc)[:100], flush=True)
        stats.update(attempts=attempt, seconds=round(time.monotonic() - start, 2))
        with log.open("a") as f:
            print(json.dumps(stats), file=f)
        before = checked_status(run)
        print(
            name,
            arm,
            before["trials_left"],
            stats["seconds"],
            stats["calls"],
            flush=True,
        )

    if before["trials_left"]:
        raise RuntimeError(f"Search stopped early: {before['stop']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", choices=list(SOURCES))
    args = parser.parse_args()
    root = args.directory.resolve()
    meta = json.loads((root / "datasets.json").read_text())
    runs = [
        (name, arm)
        for name in SOURCES
        for arm in ARMS
        if not args.only or name == args.only
    ]
    random.Random(SEED).shuffle(runs)
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [pool.submit(search, root, name, arm, meta[name]) for name, arm in runs]
        try:
            for task in tasks:
                task.result()
        except BaseException:
            for task in tasks:
                task.cancel()
            raise


if __name__ == "__main__":
    main()

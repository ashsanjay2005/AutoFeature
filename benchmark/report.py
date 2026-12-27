"""Validate every search first, then score and export a public, replayable artifact."""

import argparse
import json
from pathlib import Path

from autoresearch_tabular.controller import Controller
from autoresearch_tabular.memory_graph import MemoryGraph

from .data import CAP, SEED, SOURCES
from .study import ARMS, MODEL, TRIALS, configuration


def snapshot(root, name, arm, meta):
    path = root / "runs" / name / arm
    graph = MemoryGraph(path / "memory_graph.json")
    state = graph.graph.graph.get("session")
    cfg = configuration(root, name, meta)
    if (
        not state
        or state["trials"] != TRIALS
        or state["limits"]["trials"] != TRIALS
        or state["pending"]
        or state["memory"] != arm.endswith("-on")
        or state["config"] != cfg.model_dump()
        or state["source"] != meta["sha256"]
        or Controller._fingerprint(cfg) != meta["sha256"]
    ):
        raise ValueError(f"Incomplete or mismatched search for {name} {arm}")
    trials = []
    timings = [
        json.loads(line) for line in (path / "timings.jsonl").read_text().splitlines()
    ]
    history = sorted(
        graph.get_experiment_history(TRIALS + 2), key=lambda x: x["exp_id"]
    )
    if len(history) != TRIALS + 1 or len(timings) != TRIALS:
        raise ValueError(f"Incomplete trial records for {name} {arm}")
    baseline, *experiments = history
    recipe = []
    for i, (exp, timing) in enumerate(zip(experiments, timings, strict=True), 1):
        hypothesis = graph.graph.nodes[f"hyp_{i}"]
        calls = timing["calls"]
        if (
            timing["model"] != [MODEL]
            or hypothesis.get("created_at_experiment") != exp["exp_id"]
            or (
                arm.startswith("tools")
                and ("run_experiment" not in calls or "propose_hypothesis" not in calls)
            )
            or (arm.startswith("loop") and calls)
        ):
            raise ValueError(
                f"Unexpected model, hypothesis or tools for {name} {arm} trial {i}"
            )
        if exp["kept"]:
            recipe.extend(hypothesis["steps"])
        trials.append(
            {
                "text": hypothesis["text"],
                "predicted": hypothesis["predicted_delta"],
                "steps": hypothesis["steps"],
                "cv": exp["cv_score"],
                "std": exp["cv_std"],
                "delta": exp["delta"],
                "kept": exp["kept"],
                "seconds": timing["seconds"],
                "attempts": timing["attempts"],
                "calls": calls,
            }
        )
    if (
        state["recipe"] != recipe
        or json.loads((path / "candidate/recipe.json").read_text()) != recipe
    ):
        raise ValueError(f"Inconsistent selected recipe for {name} {arm}")
    return baseline["cv_score"], {"trials": trials, "recipe": recipe}


def build(root):
    manifest = json.loads((root / "datasets.json").read_text())
    data = {}
    for name in SOURCES:
        meta = manifest[name]
        arms = {}
        baseline = None
        for arm in ARMS:
            cv, arms[arm] = snapshot(root, name, arm, meta)
            if baseline is not None and cv != baseline:
                raise ValueError(f"Different baseline CV scores for {name}")
            baseline = cv
        data[name] = dict(**meta, baseline_cv=baseline, arms=arms)

    # Every arm has now exhausted its trial budget. No agent is invoked below.
    for name, row in data.items():
        for arm, run in row["arms"].items():
            final = Controller(root / "runs" / name / arm).finalize()
            if row.setdefault("raw", final["raw"]) != final["raw"]:
                raise ValueError(f"Different raw holdout scores for {name}")
            row["test_rows"] = final["rows"]
            run["score"] = final["selected"]
    return {
        "model": MODEL,
        "seed": SEED,
        "cap": CAP,
        "trials": TRIALS,
        "datasets": data,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = build(args.directory.resolve())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {len(result['datasets'])} datasets to {args.output}")


if __name__ == "__main__":
    main()

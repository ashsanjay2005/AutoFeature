"""Replay the recorded hypotheses without an agent or access to agent credentials."""

import argparse
import json
from math import isclose
from pathlib import Path

from autoresearch_tabular.controller import Controller
from autoresearch_tabular.evaluation import Evaluation, Step
from autoresearch_tabular.prepare import load_dataset

from .data import CAP, SEED, SOURCES
from .study import ARMS, TRIALS, configuration


def check(actual, expected, label):
    if not isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-8):
        raise ValueError(f"{label}: got {actual}, expected {expected}")


def verify_dataset(root, name, row):
    cfg = configuration(root, name, row)
    if Controller._fingerprint(cfg) != row["sha256"]:
        raise ValueError(f"{name} CSV checksum mismatch")
    frame = load_dataset(cfg, raw_predictors=True)
    if len(frame) != row["rows"] or list(frame.columns[:-1]) != row["columns"]:
        raise ValueError(f"{name} dataset schema mismatch")
    ev = Evaluation.split(frame, cfg)
    check(len(ev.test[0]), row["test_rows"], name)
    baseline = ev.cross_validate([])["cv_score"]
    check(baseline, row["baseline_cv"], name)
    if set(row["arms"]) != set(ARMS):
        raise ValueError(f"{name} needs exactly the four paired arms")
    selected = {}
    for arm, run in row["arms"].items():
        recipe, best = [], baseline
        label = f"{name} {arm}"
        if len(run["trials"]) != TRIALS:
            raise ValueError(f"Incomplete trials for {label}")
        for i, trial in enumerate(run["trials"], 1):
            proposed = recipe + [Step(**step) for step in trial["steps"]]
            result = ev.cross_validate(proposed)
            delta = (result["cv_score"] - best) * (1 if cfg.is_higher_better else -1)
            for key, value in (
                ("cv", result["cv_score"]),
                ("std", result["cv_std"]),
                ("delta", delta),
            ):
                check(value, trial[key], f"{label} trial {i} {key}")
            if (delta > 0) != trial["kept"]:
                raise ValueError(f"Selection mismatch for {label} trial {i}")
            if trial["kept"]:
                recipe, best = proposed, result["cv_score"]
        if recipe != [Step(**step) for step in run["recipe"]]:
            raise ValueError(f"Recipe mismatch for {label}")
        selected[arm] = recipe
    check(ev.holdout([]), row["raw"], f"{name} raw holdout")
    for arm, recipe in selected.items():
        check(ev.holdout(recipe), row["arms"][arm]["score"], f"{name} {arm} holdout")


def replay(root, result):
    if (result["seed"], result["cap"], result["trials"]) != (SEED, CAP, TRIALS):
        raise ValueError("Protocol differs from the recorded study")
    if set(result["datasets"]) != set(SOURCES):
        raise ValueError("Expected the complete dataset suite")
    for name, row in result["datasets"].items():
        verify_dataset(root, name, row)
        print(f"{name}: verified CV, decisions, recipes and holdout", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--results", type=Path, default=Path("docs/results.json"))
    args = parser.parse_args()
    replay(args.directory.resolve(), json.loads(args.results.read_text()))

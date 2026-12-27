"""Exercise publication and replay on synthetic data without an agent or network."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from autoresearch_tabular.evaluation import Step
from autoresearch_tabular.memory_graph import MemoryGraph
from benchmark import replay, report, study


def test_paired_study_requires_complete_trials_and_detects_drift(tmp_path, monkeypatch):
    monkeypatch.setattr(report, "SOURCES", {"tiny": "fixture"})
    monkeypatch.setattr(replay, "SOURCES", {"tiny": "fixture"})
    source = tmp_path / "tiny.csv"
    x = np.arange(-40, 40)
    pd.DataFrame({"x": x, "target": x**2}).to_csv(source, index=False)
    meta = {
        "metric": "rmse",
        "columns": ["x"],
        "rows": len(x),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    (tmp_path / "datasets.json").write_text(json.dumps({"tiny": meta}))
    paths = []
    for arm in study.ARMS:
        run = study.create(tmp_path, "tiny", arm, meta)
        paths.append(run.path)
        if arm == study.ARMS[-1]:
            with pytest.raises(ValueError, match="Incomplete"):
                report.build(tmp_path)
            assert not any(
                MemoryGraph(p).graph.graph["session"]["sealed"] for p in paths
            )
        timings = []
        for op in ("square", "log_abs", "square"):
            proposal = run.propose_hypothesis(
                "Test curvature", 0.1, [Step(op=op, a="x")]
            )
            run.run_experiment(**proposal)
            calls = (
                ["get_status", "inspect_memory", "propose_hypothesis", "run_experiment"]
                if arm.startswith("tools")
                else []
            )
            timings.append(
                json.dumps(
                    {
                        "model": [study.MODEL],
                        "seconds": 0.5,
                        "attempts": 1,
                        "calls": calls,
                    }
                )
            )
        (run.root / "timings.jsonl").write_text("\n".join(timings))
    results = report.build(tmp_path)
    assert all(MemoryGraph(p).graph.graph["session"]["sealed"] for p in paths)
    assert results == report.build(tmp_path)
    assert str(tmp_path) not in json.dumps(results)
    replay.replay(tmp_path, results)
    trial = results["datasets"]["tiny"]["arms"]["tools-on"]["trials"][0]
    trial["kept"] = not trial["kept"]
    with pytest.raises(ValueError, match="Selection mismatch"):
        replay.replay(tmp_path, results)
    source.write_text("modified")
    with pytest.raises(ValueError, match="checksum"):
        replay.replay(tmp_path, results)


@pytest.fixture
def one_trial(tmp_path, monkeypatch):
    monkeypatch.setattr(study, "TRIALS", 1)
    pd.DataFrame({"x": range(50), "target": range(50)}).to_csv(
        tmp_path / "tiny.csv", index=False
    )
    meta = {"metric": "rmse", "columns": ["x"]}
    return tmp_path, "tiny", "tools-on", meta


def fake_cli(monkeypatch, call):
    from types import SimpleNamespace

    def respond(*args, **kwargs):
        calls = call()
        events = [
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {"type": "tool_use", "name": "mcp__autofeature__" + c}
                        for c in calls
                    ]
                },
            },
            {
                "type": "result",
                "result": "done",
                "usage": {},
                "modelUsage": {study.MODEL: {}},
            },
        ]
        return SimpleNamespace(returncode=0, stdout="\n".join(map(json.dumps, events)))

    monkeypatch.setattr(study, "subprocess", SimpleNamespace(run=respond))


def test_mcp_invalid_proposal_retries_without_spending_a_trial(monkeypatch, one_trial):
    run = study.create(*one_trial)
    attempts = []

    def client():
        attempts.append(1)
        if len(attempts) == 1:
            with pytest.raises(ValueError):
                run.propose_hypothesis("invalid", 0, [])
            return ["propose_hypothesis"]
        ident = run.propose_hypothesis("square", 0, [Step(op="square", a="x")])
        run.run_experiment(**ident)
        return ["propose_hypothesis", "run_experiment"]

    fake_cli(monkeypatch, client)
    study.search(*one_trial)
    assert json.loads((run.root / "timings.jsonl").read_text())["attempts"] == 2
    assert run.get_status()["trials_left"] == 0


def test_mcp_tool_failure_cannot_be_counted_as_a_completed_trial(
    monkeypatch, one_trial
):
    run = study.create(*one_trial)

    def fail(steps):
        raise ValueError("failed fit")

    monkeypatch.setattr(run.evaluation, "cross_validate", fail)

    def client():
        ident = run.propose_hypothesis("square", 0, [Step(op="square", a="x")])
        with pytest.raises(ValueError, match="failed fit"):
            run.run_experiment(**ident)
        return ["propose_hypothesis", "run_experiment"]

    fake_cli(monkeypatch, client)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="without a persisted experiment"):
            study.search(*one_trial)
    assert not (run.root / "timings.jsonl").exists()


def test_no_proposal_is_not_retried(monkeypatch, one_trial):
    calls = []

    def client():
        calls.append(1)
        return ["get_status"]

    fake_cli(monkeypatch, client)
    with pytest.raises(RuntimeError, match="Expected one completed"):
        study.search(*one_trial)
    assert len(calls) == 1

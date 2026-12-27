import json

import pytest

from autoresearch_tabular.config import AgentConfig
from autoresearch_tabular.controller import Controller, Limits
from autoresearch_tabular.evaluation import Evaluation, Step
from autoresearch_tabular.memory_graph import MemoryGraph


@pytest.fixture
def create(tmp_path, sample_df):
    source = tmp_path / "inputs.csv"
    sample_df.to_csv(source, index=False)
    cfg = AgentConfig(
        data_path=str(source),
        target="score",
        n_folds=2,
        metric="rmse",
        exclude_columns=["flag"],
    )

    def start(memory=True, **budgets):
        return Controller.create(tmp_path / "search", cfg, Limits(**budgets), memory)

    return start


def propose(run, name="age"):
    return run.propose_hypothesis("Nonlinear effect", 0.1, [Step(op="square", a=name)])[
        "hypothesis_id"
    ]


def force_score(run, score, monkeypatch):
    result = run.evaluation.cross_validate([])
    result.update(cv_score=score, composite_score=score, feature_shap={"af_1": 0.7})
    monkeypatch.setattr(run.evaluation, "cross_validate", lambda steps: result)


def test_budget_and_memory_persist_across_clients(create, monkeypatch):
    run = create(trials=2, queries=1)
    assert run.get_status()["recipe"] == []
    for col in ("score", "flag", "missing"):
        with pytest.raises(ValueError):
            run.query_data([col])
    data = run.query_data(["age", "income"])
    assert data["training_rows"] == 40
    assert "income" in data["correlations"]["age"]
    other = Controller(run.root)
    with pytest.raises(ValueError, match="Query limit"):
        other.query_data(["age"])
    ident = propose(other)
    with pytest.raises(ValueError, match="pending"):
        propose(run)
    with pytest.raises(ValueError, match="pending"):
        run.run_experiment(ident + 1)
    initial = run._git("rev-parse", "HEAD")
    force_score(run, 1000, monkeypatch)
    assert not run.run_experiment(ident)["kept"]
    assert run._git("rev-parse", "HEAD") == initial
    assert json.loads(run.file.read_text()) == []
    assert other.get_status()["consecutive_failures"] == 1
    assert other.inspect_memory()["failures"]
    assert "age" not in other.inspect_memory()["unexplored"]
    force_score(other, 0, monkeypatch)
    assert other.run_experiment(propose(run, "income"))["kept"]
    assert run._git("rev-parse", "HEAD^") == initial
    assert json.loads(run.file.read_text()) == run.get_status()["recipe"]
    assert run.inspect_memory()["shap"] == {"af_1": 0.7}
    assert run.mg.graph.has_edge("feat_af_1", "col_income")
    assert not run.mg.graph.has_edge("feat_af_1", "col_age")
    assert run.get_status()["stop"] == "trial limit"
    with pytest.raises(ValueError, match="trial limit"):
        propose(run)


def test_disabled_history_and_stagnation(create, monkeypatch):
    run = create(memory=False, failures=1)
    force_score(run, 1000, monkeypatch)
    run.run_experiment(propose(run))
    assert Controller(run.root).inspect_memory() == {"memory": False}
    assert run.get_status()["stop"] == "stagnation"
    with pytest.raises(ValueError, match="stagnation"):
        run.query_data(["income"])


def test_deadline_checked_again_before_training(create, monkeypatch):
    run = create()
    ident = propose(run)
    monkeypatch.setattr("autoresearch_tabular.controller.time.time", lambda: 1e12)
    with pytest.raises(ValueError, match="time limit"):
        run.run_experiment(ident)


def test_seal_before_scoring_and_cache_across_restarts(create, monkeypatch):
    run = create()
    seen = []

    def holdout(self, steps):
        assert MemoryGraph(run.path).graph.graph["session"]["sealed"]
        seen.append(steps)
        return 0.876

    monkeypatch.setattr(Evaluation, "holdout", holdout)
    force_score(run, 0, monkeypatch)
    ident = propose(run)
    with pytest.raises(ValueError, match="pending"):
        run.finalize()
    run.run_experiment(ident)
    assert not seen
    result = run.finalize()
    assert result == {"raw": 0.876, "selected": 0.876, "rows": 20}
    assert Controller(run.root).finalize() == result
    assert len(seen) == 2
    assert not seen[0] and len(seen[1]) == 1
    for state in (run.get_status(), run.inspect_memory()):
        assert "final" not in state and "holdout" not in state
    with pytest.raises(ValueError, match="sealed"):
        propose(run)


def test_changed_source_rejected_even_with_cached_folds(create, tmp_path):
    run = create()
    (tmp_path / "inputs.csv").write_text("different")
    with pytest.raises(ValueError, match="Dataset changed"):
        run.finalize()


def test_dirty_work_is_preserved_and_parent_git_env_ignored(
    create, monkeypatch, tmp_path
):
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "outside"))
    run = create()
    run.file.write_text("manual")
    with pytest.raises(ValueError, match="checkout changed"):
        run.run_experiment(propose(run))
    assert run.file.read_text() == "manual"
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize("point", ["fit", "snapshot"])
def test_failure_consumes_trial_and_restores_checkout(create, monkeypatch, point):
    run = create(trials=2)
    original = run._git("rev-parse", "HEAD")
    ident = propose(run)
    if point == "fit":

        def fail(*args):
            raise RuntimeError("fit failed")

        monkeypatch.setattr(run.evaluation, "cross_validate", fail)
    else:
        force_score(run, 0, monkeypatch)
        save = MemoryGraph.save

        def broken_save(graph):
            if not graph._batching and graph.graph.has_node("exp_2"):
                raise RuntimeError("snapshot failed")
            save(graph)

        monkeypatch.setattr(MemoryGraph, "save", broken_save)
    with pytest.raises(RuntimeError, match="failed"):
        run.run_experiment(ident)
    assert run._git("rev-parse", "HEAD") == original
    assert run._git("status", "--porcelain") == ""
    assert json.loads(run.file.read_text()) == []
    status = Controller(run.root).get_status()
    assert status["trials_left"] == 1
    assert status["consecutive_failures"] == 1
    assert status["recipe"] == [] and status["pending"] is None


@pytest.mark.parametrize("point", ["fit", "before_ref", "after_ref"])
def test_hard_exit_recovery(create, point):
    """Kill a separate client without running cleanup or Python finally blocks."""
    import subprocess
    import sys

    run = create(trials=2)
    ident = propose(run)
    initial = run._git("rev-parse", "HEAD")
    code = """
import os
import sys
from pathlib import Path
from autoresearch_tabular.controller import Controller
run = Controller(Path(sys.argv[1]))
point = sys.argv[2]
run.get_status()
def score(steps):
    if point == "fit":
        os._exit(47)
    return dict(cv_score=0.0, cv_std=0.0, n_features=4, composite_score=0.0)
run.evaluation.cross_validate = score
git = run._git
def interrupt(*args, **kwargs):
    if args[0] == "update-ref" and point == "before_ref":
        os._exit(47)
    result = git(*args, **kwargs)
    if args[0] == "update-ref" and point == "after_ref":
        os._exit(47)
    return result
run._git = interrupt
run.run_experiment(int(sys.argv[3]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code, str(run.root), point, str(ident)],
        check=False,
        timeout=30,
    )
    assert result.returncode == 47
    resumed = Controller(run.root)
    status = resumed.get_status()
    assert status["trials_left"] == 1
    assert json.loads(resumed.file.read_text()) == status["recipe"]
    assert resumed._git("status", "--porcelain") == ""
    assert "publish" not in MemoryGraph(run.path).graph.graph["session"]
    if point == "fit":
        assert resumed._git("rev-parse", "HEAD") == initial
        assert status["recipe"] == []
    else:
        assert resumed._git("rev-parse", "HEAD^") == initial
        assert len(status["recipe"]) == 1
    resumed.run_experiment(propose(resumed))
    assert resumed.get_status()["stop"] == "trial limit"


def test_temporal_refit_preserves_accepted_numeric_recipe(tmp_path, monkeypatch):
    import math

    import pandas as pd

    path = tmp_path / "temporal.csv"
    features = [str(i % 10) for i in range(100)]
    features[70] = "unknown"  # Last validation window, outside every training fold.
    features[90] = "missing"  # Future holdout value.
    pd.DataFrame({"day": range(100), "reading": features, "y": range(100)}).to_csv(
        path, index=False
    )
    cfg = AgentConfig(
        data_path=str(path), target="y", date_col="day", metric="rmse", n_folds=3
    )
    run = Controller.create(tmp_path / "temporal", cfg, Limits(trials=1))
    assert pd.isna(run.evaluation.folds[-1][1].loc[70, "reading"])
    force_score(run, 0, monkeypatch)
    assert run.run_experiment(propose(run, "reading"))["kept"]
    result = Controller(run.root).finalize()
    assert result["rows"] == 20 and math.isfinite(result["selected"])
    assert Controller(run.root).finalize() == result

"""The controlled path never fits or selects on the final partition."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from autoresearch_tabular.config import AgentConfig
from autoresearch_tabular.evaluation import Evaluation, Step, transform


def config(**kwargs):
    return AgentConfig(data_path="unused", target="y", n_folds=3, **kwargs)


def test_operations_are_row_local_and_do_not_modify_inputs():
    raw = pd.DataFrame({"a": [3, -4], "b": [0, 2]}, index=[30, 5])
    steps = [
        Step(op="ratio", a="a", b="b"),
        Step(op="square", a="af_1"),
        Step(op="abs_diff", a="a", b="b"),
        Step(op="log_abs", a="a"),
    ]
    result = transform(raw, steps)
    pd.testing.assert_frame_equal(result.loc[[5]], transform(raw.loc[[5]], steps))
    assert list(raw) == ["a", "b"]
    assert np.isnan(result.loc[30, "af_1"])
    np.testing.assert_allclose(result.loc[5].iloc[2:], [-2, 4, 6, np.log(5)])


@pytest.mark.parametrize(
    "step",
    [
        dict(op="eval", a="a"),
        dict(op="sum", a="a"),
        dict(op="square", a="a", b="b"),
        dict(op="product", a="a", b="y"),
        dict(op="square", a="af_1"),
        dict(op="square", a="a", extra="a"),
        dict(op="log_abs", a="category"),
    ],
)
def test_recipe_is_closed(step):
    with pytest.raises((ValidationError, ValueError)):
        transform(pd.DataFrame({"a": [1], "b": [2], "category": ["a"]}), [Step(**step)])


def test_temporal_refit_uses_full_search_pool_and_no_test_rows(monkeypatch):
    df = pd.DataFrame({"t": range(100), "x": range(100), "y": range(100)})
    ev = Evaluation.split(df, config(date_col="t", metric="rmse"))
    seen = []

    def fit(fold, recipe, with_shap):
        x, val, y, truth = fold
        assert list(x.index) == list(y.index)
        assert list(val.index) == list(truth.index)
        seen.append((list(x.index), list(val.index), with_shap))
        return 1.0, {}

    monkeypatch.setattr(ev, "_fit", fit)
    ev.cross_validate([])
    assert len(seen) == 3
    assert all(
        max(train) < min(val) <= max(val) < 80 and shap for train, val, shap in seen
    )
    ev.holdout([])
    assert seen[-1] == (list(range(80)), list(range(80, 100)), False)


def test_test_targets_cannot_influence_selection():
    df = pd.DataFrame({"x": range(100), "y": range(100)})
    cfg = config(metric="rmse", feature_penalty_weight=0.1)
    original = Evaluation.split(df, cfg)
    df.loc[original.test[0].index, "y"] += 10_000
    changed = Evaluation.split(df, cfg)
    assert original.cross_validate([]) == changed.cross_validate([])
    assert original.holdout([]) < 100 < changed.holdout([])


@pytest.mark.parametrize("metric", ["accuracy", "auc", "logloss", "f1"])
def test_multiclass_scores(metric):
    df = pd.DataFrame({"x": np.arange(90) % 3, "y": list("cab") * 30})
    ev = Evaluation.split(df, config(metric=metric))
    assert np.isfinite(ev.cross_validate([])["cv_score"])
    assert np.isfinite(ev.holdout([]))


def test_holdout_token_cannot_change_training_schema(tmp_path):
    from autoresearch_tabular.controller import Controller, Limits

    csv = tmp_path / "data.csv"
    df = pd.DataFrame(
        {"t": range(50), "x": [f"{i:03}" for i in range(50)], "y": range(50)}
    )
    cfg = config(metric="rmse", date_col="t")
    cfg.data_path = str(csv)
    df.to_csv(csv, index=False)
    clean = Controller.create(tmp_path / "clean", cfg, Limits())
    original = clean.query_data(["x", "t"])
    df.loc[49, "x"] = "unknown"
    df.to_csv(csv, index=False)
    noisy = Controller.create(tmp_path / "noisy", cfg, Limits())
    assert noisy.query_data(["x", "t"]) == original
    assert "x" in original["correlations"]
    for (a, b, *_), (x, y, *_) in zip(
        clean.evaluation.folds, noisy.evaluation.folds, strict=True
    ):
        pd.testing.assert_frame_equal(a, x)
        pd.testing.assert_frame_equal(b, y)
    assert clean.evaluation.cross_validate([]) == noisy.evaluation.cross_validate([])
    step = Step(op="square", a="x")
    noisy.propose_hypothesis("nonlinear", 0.1, [step])
    assert np.isfinite(noisy.evaluation.holdout([step]))


def test_auc_requires_holdout_coverage_before_starting(tmp_path):
    from autoresearch_tabular.controller import Controller, Limits

    csv = tmp_path / "data.csv"
    pd.DataFrame({"x": range(20), "y": [0] * 18 + [1, 1]}).to_csv(csv, index=False)
    cfg = AgentConfig(data_path=str(csv), target="y", n_folds=2, metric="auc")
    root = tmp_path / "run"
    with pytest.raises(ValueError, match="AUC.*holdout"):
        Controller.create(root, cfg, Limits())
    assert not (root / "memory_graph.json").exists()
    cfg.metric = "accuracy"
    assert Controller.create(root, cfg, Limits()).get_status()["trials_left"] == 10

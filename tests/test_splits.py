import numpy as np
import pandas as pd
import pytest

from autoresearch_tabular import prepare
from autoresearch_tabular.config import AgentConfig


@pytest.mark.parametrize("key,other", [("n_folds", 3), ("random_seed", 23)])
def test_evaluation_settings_change_graph_identity(tmp_path, key, other):
    cfg = AgentConfig(data_path="sample.csv", target="y", metric="rmse")
    path = tmp_path / cfg.data_path
    df = pd.DataFrame({"a": [1], "y": [2]})
    df.to_csv(path, index=False)
    changed = cfg.model_copy(update={key: other})
    assert (
        prepare._dataset_signature(cfg, path, df)[0]
        != prepare._dataset_signature(changed, path, df)[0]
    )


def test_temporal_splits_order_real_dates_and_keep_equal_times_together():
    dates = pd.date_range("2024-12-26", periods=14).strftime("%m/%d/%Y")
    df = pd.DataFrame({"ts": dates.repeat([3, 1] * 7), "y": range(28)})
    folds, test, _ = prepare.create_temporal_splits(
        df.sample(frac=1, random_state=3), "y", "ts", 3, 42
    )
    assert len(folds) == 3
    seen = set(folds[0][0].index)
    for train, val, _, _ in folds:
        assert seen == set(train.index)
        assert pd.to_datetime(train.ts).max() < pd.to_datetime(val.ts).min()
        assert pd.to_datetime(val.ts).max() < pd.to_datetime(test.ts).min()
        seen.update(val.index)
    assert len(seen) + len(test) == len(df)


@pytest.mark.parametrize("dates", [[1] * 12, [1, 2, 3, 4, None], ["bad"] * 9])
def test_invalid_temporal_data_fails_before_training(dates):
    df = pd.DataFrame({"ts": dates, "y": range(len(dates))})
    with pytest.raises(ValueError):
        prepare.create_temporal_splits(df, "y", "ts", 3, 42)


def test_low_cardinality_regression_with_rare_values():
    df = pd.DataFrame({"x": range(100), "y": [0] * 99 + [3]})
    folds, test, _ = prepare.create_random_splits(
        df, "y", 5, 42, is_classification=False
    )
    assert len(folds) == 5 and len(test) == 20


def test_multiclass_stratification_preserves_more_than_twenty_classes():
    df = pd.DataFrame({"x": range(210), "y": np.repeat(np.arange(21), 10)})
    folds, _, test = prepare.create_random_splits(
        df, "y", 4, 42, is_classification=True
    )
    assert test.value_counts().eq(2).all()
    for _, _, _, val in folds:
        assert len(val.unique()) == 21


def test_changed_config_reinitializes_cached_splits(tmp_path, monkeypatch, empty_graph):
    csv = tmp_path / "source.csv"
    pd.DataFrame({"x": range(100), "y": range(100)}).to_csv(csv, index=False)
    cfg = AgentConfig(data_path=str(csv), target="y", metric="mae")
    for attr in ("_folds", "_config", "_X_test", "_y_test"):
        monkeypatch.setattr(prepare, attr, None)
    monkeypatch.setattr(prepare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(prepare, "load_config", lambda: cfg)
    monkeypatch.setattr(prepare, "load_graph", lambda: empty_graph)
    first = prepare.get_folds()
    assert len(first) == 5
    assert empty_graph.graph.nodes["col_x"]["mean"] == first[0][0].x.mean()
    cfg = cfg.model_copy(update={"n_folds": 3})
    assert len(prepare.get_folds()) == 3
    assert len(list(tmp_path.glob("memory_graph.*.json"))) == 1


@pytest.mark.parametrize("metric", ["accuracy", "f1", "logloss", "auc"])
def test_rare_class_can_be_missing_from_validation_except_for_auc(metric):
    from autoresearch_tabular.train import compute_metric

    df = pd.DataFrame({"x": range(100), "y": [0] * 95 + [1] * 5})
    with pytest.warns(UserWarning, match="least populated"):
        folds, _, _ = prepare.create_random_splits(
            df, "y", 5, 42, is_classification=True
        )
    assert all(train.nunique() == 2 for _, _, train, _ in folds)
    val = next(val for _, _, _, val in folds if val.nunique() == 1)
    predictions = np.zeros(len(val))
    if metric == "auc":
        with pytest.raises(ValueError, match="AUC"):
            compute_metric(val, predictions, metric, n_classes=2)
    else:
        assert np.isfinite(compute_metric(val, predictions, metric, n_classes=2))


def test_missing_training_class_is_rejected():
    df = pd.DataFrame({"x": range(6), "y": [0] * 4 + [1] * 2})
    with (
        pytest.warns(UserWarning, match="least populated"),
        pytest.raises(ValueError, match="training fold"),
    ):
        prepare.create_random_splits(df, "y", 2, 42, is_classification=True)

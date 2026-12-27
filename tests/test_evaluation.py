from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from autoresearch_tabular import train
from autoresearch_tabular.config import AgentConfig


@pytest.fixture
def experiment(monkeypatch, tmp_path, empty_graph):
    frame = pd.DataFrame({"x": np.arange(90, dtype=float)})
    frame.loc[81, "x"] = np.nan
    monkeypatch.setattr(train, "RESULTS_FILE", tmp_path / "results.tsv")
    monkeypatch.setattr(train, "load_graph", lambda: empty_graph)
    monkeypatch.setattr(
        train.prepare, "get_test_set", lambda: pytest.fail("accessed holdout")
    )

    def run(metric, labels):
        cfg = AgentConfig(data_path="unused", target="y", metric=metric)
        target = pd.Series(np.resize(labels, 90))
        fold = frame[:60], frame[60:], target[:60], target[60:]
        monkeypatch.setattr(train.prepare, "get_folds", lambda: [fold])
        monkeypatch.setattr(train.prepare, "load_config", lambda: cfg)
        return train.run_experiment()

    return run


@pytest.mark.parametrize("metric", ["f1", "accuracy", "logloss", "auc"])
@pytest.mark.parametrize("labels", [[1, 2], [-1, 1], [10, 20, 40], ["yes", "no"]])
def test_classification_labels(experiment, metric, labels):
    assert np.isfinite(experiment(metric, labels)["cv_score"])


def test_train_only_imputation(experiment, monkeypatch):
    original = train._compute_fold_shap

    def inspect(model, validation):
        assert validation.loc[81, "x"] == 29.5
        return original(model, validation)

    monkeypatch.setattr(train, "_compute_fold_shap", inspect)
    experiment("mae", [1, 2])


def test_nonfinite_scores_are_never_kept(experiment, monkeypatch, empty_graph):
    monkeypatch.setattr(train, "compute_metric", lambda *args, **kwargs: np.nan)
    with pytest.raises(ValueError, match="finite"):
        experiment("mae", [1, 2])
    assert not empty_graph.get_experiment_history()


def test_misaligned_rows_rejected(experiment, monkeypatch):
    def transform(a, b, c, y_train):
        assert c.empty
        return a, b.iloc[::-1], c

    monkeypatch.setattr(
        train,
        "_import_features_module",
        lambda: SimpleNamespace(engineer_features=transform),
    )
    with pytest.raises(ValueError, match="index"):
        experiment("rmse", [1, 2])


def test_temporal_metric_with_missing_classes():
    y = pd.Series([0, 1])
    predictions = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    assert train.compute_metric(y, predictions, "logloss", 3) == pytest.approx(-np.log(0.8))
    with pytest.raises(ValueError, match="AUC"):
        train.compute_metric(y, predictions, "auc", 3)
    with pytest.raises(ValueError, match="absent"):
        train.prepare.encode_classes(y, pd.Series([2]))

import pytest

from autoresearch_tabular import inspect_graph
from autoresearch_tabular.config import AgentConfig


@pytest.mark.parametrize("metric, expected", [("rmse", 0.81), ("accuracy", 0.79)])
def test_feature_penalty_is_opt_in(metric, expected):
    cfg = AgentConfig(data_path="unused", target="y", metric=metric)
    assert cfg.composite_score(0.8, 10) == 0.8
    cfg.feature_penalty_weight = 0.001
    assert cfg.composite_score(0.8, 10) == pytest.approx(expected)


@pytest.mark.parametrize("weight", [-1, float("inf"), float("nan")])
def test_invalid_weights(weight):
    with pytest.raises(ValueError):
        AgentConfig(
            data_path="unused",
            target="y",
            metric="accuracy",
            feature_penalty_weight=weight,
        )


def test_shap_report_for_regression(empty_graph, capsys, monkeypatch):
    cfg = AgentConfig(data_path="unused", target="y", metric="rmse")
    monkeypatch.setattr("autoresearch_tabular.config.load_config", lambda: cfg)
    for score, feature in [(5, "worse"), (2, "better")]:
        empty_graph.record_experiment(
            score, 0, 0, 1, score, True, feature_shap={feature: 0.2}
        )
    inspect_graph.report_shap(empty_graph.graph)
    report = capsys.readouterr().out.split("Cross-experiment consensus")[0]
    assert "better" in report and "worse" not in report


def test_missing_shap_does_not_report_a_different_experiment(empty_graph):
    empty_graph.record_experiment(0.5, 0, 0, 1, 0.5, True)
    empty_graph.record_experiment(0.3, 0, 0, 1, 0.3, False, feature_shap={"loser": 0.2})
    assert inspect_graph.get_shap_ranking(empty_graph.graph) == []

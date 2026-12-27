"""Exercise graph updates across separate loads, as the CLI would."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

from autoresearch_tabular import train
from autoresearch_tabular.config import AgentConfig
from autoresearch_tabular.memory_graph import MemoryGraph


def test_kept_and_rejected_features_survive_reload(tmp_path, monkeypatch):
    df = pd.DataFrame({"a": range(100), "b": range(100, 200)})
    target = df.a * 2
    cfg = AgentConfig(data_path="unused", target="y", metric="rmse")
    path = tmp_path / "graph.json"
    MemoryGraph(path).populate_source_columns(df)
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "RESULTS_FILE", tmp_path / "results.tsv")
    monkeypatch.setattr(train, "load_graph", lambda: MemoryGraph(path))
    monkeypatch.setattr(train.prepare, "load_config", lambda: cfg)
    monkeypatch.setattr(
        train.prepare,
        "get_folds",
        lambda: [(df[:80], df[80:], target[:80], target[80:])],
    )
    monkeypatch.setattr(train.prepare, "get_test_set", lambda: (df[:0], target[:0]))
    src = tmp_path / "src/autoresearch_tabular/features.py"
    src.parent.mkdir(parents=True)

    def run(name):
        src.write_text(f'df["{name}"] = df["a"] * 2\n')

        def engineer(*frames, y_train):
            return tuple(f.assign(**{name: f.a * 2}) for f in frames)

        monkeypatch.setattr(
            train,
            "_import_features_module",
            lambda: SimpleNamespace(engineer_features=engineer),
        )
        return train.run_experiment(name)

    assert run("kept")["kept"]
    graph = MemoryGraph(path).graph
    assert graph["feat_kept"]["col_a"]["rel"] == "DERIVED_FROM"
    assert graph["feat_kept"]["exp_1"]["rel"] == "USED_IN"
    assert graph["feat_a"]["feat_b"]["rel"] == "CORRELATED_WITH"
    assert not run("rejected")["kept"]
    mg = MemoryGraph(path)
    assert mg.graph["feat_rejected"]["exp_2"]["rel"] == "USED_IN"
    assert {f["name"] for f in mg.get_active_features()} == {"a", "b", "kept"}


def test_interrupted_write_keeps_last_graph(empty_graph, monkeypatch):
    empty_graph.save()
    prior = empty_graph.path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(json, "dump", fail)
    with pytest.raises(OSError):
        empty_graph.save()
    assert empty_graph.path.read_bytes() == prior


def test_improvement_chain_survives_overlap(graph_with_experiments):
    mg = graph_with_experiments
    best = mg.get_best_experiment()
    node = f"exp_{best['exp_id']}"
    prior = next(iter(mg.graph.successors(node)))
    train._register_outperforms(mg, best["exp_id"], best["features_used"], True)
    assert MemoryGraph(mg.path).graph[node][prior]["rel"] == "IMPROVED_OVER"


def test_failed_batch_is_not_published(empty_graph):
    empty_graph.save()
    with pytest.raises(ValueError):
        with empty_graph.batch_update():
            empty_graph.add_hypothesis("temporary", predicted_direction="+")
            raise ValueError("abort")
    assert not empty_graph.graph.nodes
    assert not MemoryGraph(empty_graph.path).graph.nodes


def test_legacy_repair_uses_last_kept_features(empty_graph):
    from autoresearch_tabular.inspect_graph import repair_graph

    for name, kept in [("current", True), ("discarded", False)]:
        empty_graph.record_experiment(1, 0, 0, 1, 1, kept, features_used=[name])
    assert repair_graph(empty_graph)
    assert not repair_graph(empty_graph)
    assert [f["name"] for f in MemoryGraph(empty_graph.path).get_active_features()] == [
        "current"
    ]


def test_reset_moves_results_with_graph(tmp_path, monkeypatch):
    prepare = train.prepare
    for attr in ("_folds", "_config", "_X_test", "_y_test"):
        monkeypatch.setattr(prepare, attr, None)
    monkeypatch.setattr(prepare, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(train, "PROJECT_ROOT", tmp_path)
    results = tmp_path / "results.tsv"
    graph = tmp_path / "db" / "memory_graph.json"
    monkeypatch.setattr(prepare, "load_graph", lambda: MemoryGraph(graph))
    monkeypatch.setattr(train, "load_graph", lambda: MemoryGraph(graph))
    monkeypatch.setattr(train, "RESULTS_FILE", results)
    csv = tmp_path / "example.csv"
    pd.DataFrame({"x": range(100), "y": range(100)}).to_csv(csv, index=False)
    cfg = AgentConfig(data_path=str(csv), target="y", metric="rmse", n_folds=2)
    monkeypatch.setattr(prepare, "load_config", lambda: cfg)
    train.run_experiment("first")
    train.run_experiment("same protocol")
    original = results.read_bytes()
    cfg = cfg.model_copy(update={"feature_penalty_weight": 0.25})
    train.run_experiment("changed penalty")
    current = pd.read_csv(results, sep="\t")
    assert current.experiment_id.tolist() == [1]
    assert current.description.tolist() == ["changed penalty"]
    (archived,) = graph.parent.glob("memory_graph.*.json")
    assert archived.with_suffix(".tsv").read_bytes() == original
    assert len(MemoryGraph(archived).get_experiment_history()) == 2


def test_failed_reset_restores_results(empty_graph, tmp_path, monkeypatch):
    empty_graph.ensure_dataset_signature("first")
    results = tmp_path / "results.tsv"
    results.write_text("prior runs")

    def fail():
        raise OSError("save failed")

    monkeypatch.setattr(empty_graph, "save", fail)
    with pytest.raises(OSError, match="save failed"):
        empty_graph.ensure_dataset_signature("second", results_path=results)
    assert results.read_text() == "prior runs"
    assert MemoryGraph(empty_graph.path).graph.graph["dataset_signature"] == "first"
    assert empty_graph.graph.graph["dataset_signature"] == "first"

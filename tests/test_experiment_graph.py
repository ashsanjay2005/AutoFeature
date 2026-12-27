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

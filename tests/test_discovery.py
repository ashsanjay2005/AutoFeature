import numpy as np
import pandas as pd
import pytest

from autoresearch_tabular import discover
from autoresearch_tabular.config import AgentConfig


def test_boolean_profiling_and_arithmetic(empty_graph):
    frame = pd.DataFrame({"left": [True, False], "right": [False, True]})
    empty_graph.populate_source_columns(frame)
    discover.profile_columns(frame, empty_graph)
    assert not discover._enumerate_derived_columns(frame, {}, "target")


@pytest.mark.parametrize("with_numeric", [True, False])
def test_string_entity_keys_and_nonzero_labels(with_numeric):
    frame = pd.DataFrame(
        {"id": pd.Series([f"key{i % 60}" for i in range(600)], dtype="string")}
    )
    if with_numeric:
        frame["value"] = np.arange(len(frame)) % 13
    keys = discover._identify_entity_keys(frame, "y")
    assert [k["columns"] for k in keys] == [("id",)]
    labels = pd.Series(np.tile([1, 2], 300))
    cfg = AgentConfig(data_path="unused", target="y", metric="accuracy")
    icc = discover._compute_residual_icc(frame, labels, keys, cfg)
    if with_numeric:
        assert np.isfinite(icc[("id",)])
    else:
        assert icc == {}


def test_key_is_not_its_own_discovery():
    df = pd.DataFrame({"key": np.repeat([1, 2], 12)})
    assert discover._variance_scan(df, [], [{"columns": ("key",)}]) == []

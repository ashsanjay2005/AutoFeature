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

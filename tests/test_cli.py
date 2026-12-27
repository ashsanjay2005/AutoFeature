"""Run setup in a disposable checkout, never in the developer's working tree."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import yaml


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    shutil.copytree(Path(__file__).parents[1] / "src", root / "src",
                    ignore=shutil.ignore_patterns("__pycache__"))
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.invalid")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def test_demo_through_first_experiment(checkout):
    # Replace just the network call. Exercise the real setup, discovery, XGBoost
    # training and graph serialization against a housing-shaped dataset.
    script = """
from types import SimpleNamespace
import numpy as np
import pandas as pd
import sklearn.datasets
from autoresearch_tabular import cli, train

x = np.linspace(0, 1, 200)
frame = pd.DataFrame({'MedInc': x, 'HouseAge': x * 10, 'MedHouseVal': x**2})
sklearn.datasets.fetch_california_housing = lambda as_frame: SimpleNamespace(frame=frame)
cli.cmd_demo(None)
cli.cmd_discover(None)
result = train.run_experiment('passthrough')
assert result['kept'] and result['n_features'] == 2 and np.isfinite(result['cv_score'])
"""
    subprocess.run([sys.executable, "-c", script], cwd=checkout, check=True)


def test_setup_preserves_git_state_and_csv_path(checkout, tmp_path):
    (checkout / ".gitignore").write_text("private-data/\n")
    (checkout / "unrelated").touch()
    subprocess.run(["git", "add", "unrelated"], cwd=checkout, check=True)
    csv = tmp_path / "input #1.csv"
    csv.write_text("x,yes\n" + "".join(f"{i},{i % 2}\n" for i in range(100)))
    subprocess.run([sys.executable, "-m", "autoresearch_tabular.cli", "setup",
                    csv.name, "--target", "yes", "--metric", "accuracy"],
                   cwd=tmp_path, check=True)
    config = yaml.safe_load((checkout / "config.yaml").read_text())
    assert config["target"] == "yes"
    assert Path(config["data_path"]) == csv
    assert "private-data/" in (checkout / ".gitignore").read_text().splitlines()
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only"],
                                     text=True, cwd=checkout)
    assert staged.strip() == "unrelated"

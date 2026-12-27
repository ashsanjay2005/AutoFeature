"""Prepare a fixed public suite. Store CSV inputs outside the repository."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import certifi
from sklearn import datasets

SEED = 20261227
CAP = 3000
SOURCES = {
    "iris": "load_iris",
    "wine": "load_wine",
    "breast-cancer": "load_breast_cancer",
    "diabetes": "load_diabetes",
    "california": "fetch_california_housing",
    "balance": 11,
    "banknote": 1462,
    "transfusion": 1464,
    "concrete": 44959,
    "jungle": 41027,
}
REGRESSION = {"diabetes", "california", "concrete"}


def prepare(directory: Path):
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    directory.mkdir(parents=True, exist_ok=True)
    meta = {}
    for name, source in SOURCES.items():
        if isinstance(source, int):
            data = datasets.fetch_openml(
                data_id=source,
                as_frame=True,
                parser="pandas",
                data_home=str(directory / "cache"),
            )
            url = f"https://www.openml.org/d/{source}"
        else:
            kwargs = {"scaled": False} if name == "diabetes" else {}
            data = getattr(datasets, source)(as_frame=True, **kwargs)
            url = f"https://scikit-learn.org/stable/modules/generated/sklearn.datasets.{source}.html"
        df = data.data.copy()
        df.columns = [
            str(c).replace(" ", "_").replace("-", "_").replace("(", "").replace(")", "")
            for c in df
        ]
        df["target"] = data.target
        if len(df) > CAP:
            df = df.sample(CAP, random_state=SEED)
        path = directory / f"{name}.csv"
        df.to_csv(path, index=False, lineterminator="\n")
        meta[name] = {
            "rows": len(df),
            "columns": list(df.columns[:-1]),
            "source": url,
            "metric": "rmse" if name in REGRESSION else "accuracy",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        print(name, len(df), meta[name]["metric"])
    (directory / "datasets.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    prepare(parser.parse_args().directory.resolve())

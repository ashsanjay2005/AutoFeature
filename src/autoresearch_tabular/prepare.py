"""prepare.py — Fixed evaluation harness: data loading and splitting.

THIS FILE IS PART OF THE FIXED HARNESS. THE AGENT NEVER TOUCHES IT.

Responsibilities:
    1. Load and validate config.yaml via AgentConfig
    2. Load CSV dataset
    3. Drop exclude_columns and validate target
    4. Auto-detect or use explicit categorical/numeric columns
    5. Create train/val/test splits (temporal or random stratified)
    6. Populate Column nodes in memory graph on first run
    7. Export get_folds() and get_test_set()

Design:
    - Temporal splits when date_col is set (train on past, val on future)
    - Random splits when date_col is null, stratified for classification
    - Hold-out test set is NEVER scored by the agent
    - Module-level state is initialized once on first get_folds() call
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import json
from hashlib import sha256
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from autoresearch_tabular.config import AgentConfig, load_config
from autoresearch_tabular.memory_graph import load_graph

__all__ = [
    "get_folds",
    "get_test_set",
    "load_config",
    "FoldData",
    "SplitResult",
]

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
FoldData = tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
SplitResult = tuple[list[FoldData], pd.DataFrame, pd.Series]

PROJECT_ROOT = Path(__file__).parent.parent.parent


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_dataset(config: AgentConfig, *, raw_predictors: bool = False) -> pd.DataFrame:
    """Load the CSV dataset and apply initial preprocessing.

    Steps:
        1. Read CSV from config.data_path
        2. Drop columns in config.exclude_columns
        3. Validate config.target exists

    Args:
        config: Validated AgentConfig.

    Returns:
        Raw DataFrame with excluded columns removed.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If the target column is not present.
    """
    data_path = Path(config.data_path)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    # The controlled evaluator infers feature types inside each training
    # partition. Preserve lexical values (including leading zeros) until then.
    dtypes = None
    if raw_predictors:
        header = pd.read_csv(data_path, nrows=0)
        dtypes = {c: "string" for c in header if c not in (config.target, config.date_col)}
    df = pd.read_csv(data_path, dtype=dtypes)

    # Drop excluded columns (silently skip missing ones)
    if config.exclude_columns:
        to_drop = [c for c in config.exclude_columns if c in df.columns]
        df = df.drop(columns=to_drop)

    # Validate target
    if config.target not in df.columns:
        raise ValueError(
            f"Target column '{config.target}' not found in dataset. "
            f"Available: {list(df.columns)}"
        )

    # Validate date_col if set
    if config.date_col and config.date_col not in df.columns:
        raise ValueError(
            f"date_col '{config.date_col}' not found in dataset. "
            f"Available: {list(df.columns)}"
        )

    # Validate categorical_columns if explicitly specified
    if config.categorical_columns:
        missing = [c for c in config.categorical_columns if c not in df.columns]
        if missing:
            logger.warning(
                "categorical_columns specified but not found in dataset: %s", missing
            )

    return df


def _dataset_signature(config: AgentConfig, data_path: Path, df: pd.DataFrame) -> tuple[str, dict[str, Any]]:
    """Compute a dataset+config signature used to decide whether to reset memory graph."""
    try:
        st = data_path.stat()
        file_info = {"size": int(st.st_size), "mtime_ns": int(st.st_mtime_ns)}
    except Exception:
        file_info = {"size": None, "mtime_ns": None}

    meta: dict[str, Any] = {
        "data_path": str(data_path),
        "target": config.target,
        "metric": config.metric,
        "split_version": 2,
        "feature_penalty_weight": config.feature_penalty_weight,
        "n_folds": config.n_folds,
        "random_seed": config.random_seed,
        "date_col": config.date_col,
        "exclude_columns": list(config.exclude_columns or []),
        "categorical_columns": list(config.categorical_columns or []),
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "file": file_info,
    }
    blob = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8")
    sig = sha256(blob).hexdigest()
    return sig, meta


def detect_column_types(
    df: pd.DataFrame,
    target: str,
    categorical_columns: list[str],
) -> tuple[list[str], list[str]]:
    """Detect which columns are categorical and which are numeric.

    If categorical_columns is provided, uses that list directly.
    Otherwise auto-detects based on dtype and cardinality heuristics:
        - object/category/bool dtype → categorical
        - int/float with cardinality < 20 → categorical
        - everything else → numeric

    Args:
        df: DataFrame without the target column.
        target: Name of target column (excluded from detection).
        categorical_columns: Explicit list from config; empty for auto-detect.

    Returns:
        Tuple of (categorical_col_names, numeric_col_names).
    """
    feature_cols = [c for c in df.columns if c != target]

    if categorical_columns:
        cat_cols = [c for c in categorical_columns if c in feature_cols]
        num_cols = [c for c in feature_cols if c not in cat_cols]
        return cat_cols, num_cols

    cat_cols: list[str] = []
    num_cols: list[str] = []
    for col in feature_cols:
        dtype = df[col].dtype
        if dtype == "object" or dtype.name == "category" or dtype == "bool":
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(dtype):
            if df[col].nunique() < 20:
                cat_cols.append(col)
            else:
                num_cols.append(col)
        else:
            cat_cols.append(col)

    return cat_cols, num_cols


# ---------------------------------------------------------------------------
# Splitting strategies
# ---------------------------------------------------------------------------


def encode_classes(y_train: pd.Series, y_val: pd.Series | None = None):
    """Fit consecutive XGBoost class IDs using training labels only."""
    encoder = LabelEncoder().fit(y_train)
    if len(encoder.classes_) < 2:
        raise ValueError("Classification needs at least two classes in each training fold")
    encoded = pd.Series(encoder.transform(y_train), index=y_train.index)
    if y_val is None:
        return encoded
    if not y_val.isin(encoder.classes_).all():
        raise ValueError("Validation contains classes absent from this training window")
    return encoded, pd.Series(encoder.transform(y_val), index=y_val.index)


def create_temporal_splits(
    df: pd.DataFrame,
    target: str,
    date_col: str,
    n_folds: int,
    random_seed: int,
) -> SplitResult:
    """Create temporal train/val splits using an ordered date column.

    Strategy: expanding window — each fold uses all data up to the
    validation boundary as training, the next chunk as validation.
    Approximately the last 20% of rows is held out as the test set.

    Args:
        df: Full DataFrame including target.
        target: Name of target column.
        date_col: Name of the date/datetime column.
        n_folds: Number of folds.
        random_seed: Unused (present for API consistency).

    Returns:
        Tuple of (folds, X_test, y_test).
    """
    dates = df[date_col]
    if not pd.api.types.is_numeric_dtype(dates):
        dates = pd.to_datetime(dates, format="mixed", utc=True, errors="raise")
    if dates.isna().any():
        raise ValueError(f"Missing timestamps in {date_col}")

    # Keep the original column values for feature engineering. Move each
    # boundary to the start of a time group and reserve a group for every split.
    groups, unique = pd.factorize(dates, sort=True)
    if len(unique) < n_folds + 2:
        raise ValueError(f"Temporal evaluation needs at least {n_folds + 2} distinct timestamps")
    ordered = df.iloc[np.argsort(groups, kind="stable")].reset_index(drop=True)
    starts = np.r_[0, np.cumsum(np.bincount(groups))[:-1]]
    cutoff = int(np.argmin(np.abs(starts - len(df) * 0.8)))
    cutoff = max(n_folds + 1, cutoff)
    test_start = starts[cutoff]
    X, y = ordered.drop(columns=target), ordered[target]

    folds: list[FoldData] = []
    boundaries = [0]
    for i in range(1, n_folds + 1):
        desired = test_start * i // (n_folds + 1)
        boundary = int(np.searchsorted(starts, desired))
        boundary = min(max(boundaries[-1] + 1, boundary), cutoff - (n_folds + 1 - i))
        boundaries.append(boundary)
    boundaries.append(cutoff)
    for start_group, end_group in zip(boundaries[1:-1], boundaries[2:], strict=True):
        start, end = starts[start_group], starts[end_group]
        folds.append((X.iloc[:start], X.iloc[start:end], y.iloc[:start], y.iloc[start:end]))
    return folds, X.iloc[test_start:], y.iloc[test_start:]


def create_random_splits(
    df: pd.DataFrame,
    target: str,
    n_folds: int,
    random_seed: int,
    *,
    is_classification: bool,
) -> SplitResult:
    """Hold out 20% of rows, stratifying only classification by actual labels."""
    X, y = df.drop(columns=target), df[target]
    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_seed,
        stratify=y if is_classification else None,
    )
    splitter = StratifiedKFold if is_classification else KFold
    cv = splitter(n_splits=n_folds, shuffle=True, random_state=random_seed)
    folds = [
        (X_pool.iloc[tr], X_pool.iloc[va], y_pool.iloc[tr], y_pool.iloc[va])
        for tr, va in cv.split(X_pool, y_pool if is_classification else None)
    ]
    if is_classification:
        # Accuracy, F1 and log loss tolerate missing validation classes.
        # AUC validates class coverage separately when computing the metric.
        n_classes = y.nunique()
        if n_classes < 2 or any(train.nunique() != n_classes for _, _, train, _ in folds):
            raise ValueError("Each training fold must contain all classes and at least two labels")
    return folds, X_test, y_test


# ---------------------------------------------------------------------------
# Module-level state (lazy initialization)
# ---------------------------------------------------------------------------

_folds: list[FoldData] | None = None
_X_test: pd.DataFrame | None = None
_y_test: pd.Series | None = None
_config: AgentConfig | None = None


def _initialize() -> None:
    """Load config, create splits, and populate memory graph. Called once."""
    global _folds, _X_test, _y_test, _config

    config = load_config()
    if _folds is not None and _config == config:
        return

    logger.info("Initializing data pipeline ...")
    print("Initializing data pipeline ...")

    _folds = _X_test = _y_test = None
    _config = config
    logger.info("Config loaded: target='%s', metric='%s'", _config.target, _config.metric)
    print(f"   Config: target='{_config.target}', metric='{_config.metric}'")

    df = load_dataset(_config)
    logger.info("Dataset loaded: %d rows × %d columns", df.shape[0], df.shape[1])
    print(f"   Dataset: {df.shape[0]} rows × {df.shape[1]} columns")

    target = _config.target
    if df[target].isna().any():
        raise ValueError("Missing target values are not supported")
    cat_cols, num_cols = detect_column_types(
        df, target, _config.categorical_columns
    )
    print(f"   Column types: {len(cat_cols)} categorical, {len(num_cols)} numeric")

    date_col = _config.date_col
    if date_col and date_col in df.columns:
        print(f"   Using temporal splits on '{date_col}'")
        folds, X_test, y_test = create_temporal_splits(
            df, target, date_col, _config.n_folds, _config.random_seed
        )
    else:
        print("   Using random splits")
        folds, X_test, y_test = create_random_splits(
            df, target, _config.n_folds, _config.random_seed,
            is_classification=_config.is_classification,
        )

    print(f"   Created {len(folds)} folds, test set: {len(X_test)} rows")

    # Populate Column nodes in memory graph
    mg = load_graph()
    data_path = Path(_config.data_path)
    if not data_path.is_absolute():
        data_path = PROJECT_ROOT / data_path
    sig, meta = _dataset_signature(_config, data_path, df)
    reset = mg.ensure_dataset_signature(
        sig, meta=meta, results_path=PROJECT_ROOT / "results.tsv"
    )
    if reset:
        logger.info("Dataset signature changed; reset memory graph.")
    # Use the same training rows as discovery, never validation or holdout rows.
    mg.populate_source_columns(folds[0][0])

    _folds, _X_test, _y_test = folds, X_test, y_test
    print("   Data pipeline initialized.\n")


def get_folds() -> list[FoldData]:
    """Return the list of (X_train, X_val, y_train, y_val) fold tuples.

    Initializes data on first call.

    Returns:
        List of fold tuples.
    """
    _initialize()
    assert _folds is not None
    return _folds


def get_test_set() -> tuple[pd.DataFrame, pd.Series]:
    """Return the held-out test set.

    Reserved for final evaluation outside the feature search.

    Returns:
        Tuple of (X_test, y_test).
    """
    _initialize()
    assert _X_test is not None and _y_test is not None
    return _X_test, _y_test


# ---------------------------------------------------------------------------
# CLI entry point (python -m autoresearch_tabular.prepare)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _initialize()
    print("Data pipeline ready.")
    cfg = _config
    assert cfg is not None
    folds_n = len(_folds) if _folds is not None else 0
    test_rows = len(_X_test) if _X_test is not None else 0
    print(f"Folds: {folds_n}, test rows: {test_rows}")

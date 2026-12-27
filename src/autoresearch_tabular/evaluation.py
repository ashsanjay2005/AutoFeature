"""Shared split, scoring and final refit for controlled feature searches."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from . import prepare, train
from .config import AgentConfig


class Step(BaseModel):
    """A row-local operation on named columns. Never evaluate agent code."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    op: Literal[
        "product", "ratio", "sum", "difference", "abs_diff", "log_abs", "square"
    ]
    a: str
    b: str | None = None


def transform(frame: pd.DataFrame, recipe: list[Step]) -> pd.DataFrame:
    out = frame.copy()
    for i, step in enumerate(recipe, 1):
        name = f"af_{i}"
        if name in out:
            raise ValueError(f"Reserved column {name} already exists")
        unary = step.op in ("log_abs", "square")
        if unary != (step.b is None):
            raise ValueError(
                "Use only a for log_abs and square. All other operations need a and b."
            )
        for col in (step.a,) if unary else (step.a, step.b):
            if col not in out or not pd.api.types.is_numeric_dtype(out[col]):
                raise ValueError(f"Expected a numeric feature, got {col!r}")
        a = out[step.a].astype(float)
        if not unary:
            b = out[step.b].astype(float)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            match step.op:
                case "product":
                    values = a * b
                case "ratio":
                    values = a / b.replace(0, np.nan)
                case "sum":
                    values = a + b
                case "difference":
                    values = a - b
                case "abs_diff":
                    values = (a - b).abs()
                case "log_abs":
                    values = np.log1p(a.abs())
                case "square":
                    values = a**2
        out[name] = values.where(values.abs() < np.finfo(np.float32).max)
    return out


def _apply_types(template, frame):
    """Apply a training schema to later rows without inferring new feature types."""
    out = frame.copy()
    for name in template:
        if pd.api.types.is_numeric_dtype(template[name]):
            out[name] = pd.to_numeric(frame[name], errors="coerce").astype(float)
        else:
            out[name] = frame[name].astype("string")
    return out


def _typed_pair(training, other, categorical):
    """Learn numeric conversions on training rows only. Invalid future numbers are missing."""
    left = training.copy()
    for name in training:
        if name not in categorical:
            try:
                numeric = pd.to_numeric(training[name], errors="raise")
            except (TypeError, ValueError):
                pass
            else:
                left[name] = numeric.astype(float)
                continue
        left[name] = training[name].astype("string")
    return left, _apply_types(left, other)


@dataclass
class Evaluation:
    config: AgentConfig
    folds: list[prepare.FoldData]
    test: tuple[pd.DataFrame, pd.Series]

    @classmethod
    def split(cls, frame: pd.DataFrame, config: AgentConfig):
        if frame[config.target].isna().any():
            raise ValueError("Target cannot contain missing values")
        if config.date_col:
            folds, x, y = prepare.create_temporal_splits(
                frame,
                config.target,
                config.date_col,
                config.n_folds,
                config.random_seed,
            )
        else:
            folds, x, y = prepare.create_random_splits(
                frame,
                config.target,
                config.n_folds,
                config.random_seed,
                is_classification=config.is_classification,
            )
        # The last fold spans the entire training pool, including in temporal mode.
        if config.is_classification:
            _, _, train_y, val_y = folds[-1]
            classes = set(train_y) | set(val_y)
            if not set(y) <= classes:
                raise ValueError("Holdout contains unseen classes")
            if config.metric == "auc" and set(y) != classes:
                raise ValueError("AUC requires every training class in the holdout")
        typed = [
            (*_typed_pair(train_x, val_x, config.categorical_columns), train_y, val_y)
            for train_x, val_x, train_y, val_y in folds
        ]
        return cls(config, typed, (x, y))

    def _fit(self, fold, recipe, with_shap):
        x, val, y, truth = fold
        classes = None
        if self.config.is_classification:
            y, truth = prepare.encode_classes(y, truth)
            classes = y.nunique()
        x, enc = train.guard_dataframe(transform(x, recipe), 0, "train")
        val, _ = train.guard_dataframe(
            transform(val, recipe), 0, "val", enc, x.median()
        )
        metric = self.config.metric
        model = train._fit_xgboost(x, y, metric)
        if metric in ("auc", "logloss"):
            pred = model.predict_proba(val)
            if pred.shape[1] == 2:
                pred = pred[:, 1]
        else:
            pred = model.predict(val)
        score = train.compute_metric(truth, pred, metric, n_classes=classes)
        if not np.isfinite(score):
            raise ValueError("Non-finite metric")
        return score, train._compute_fold_shap(model, val) if with_shap else {}

    def cross_validate(self, recipe: list[Step]) -> dict:
        scores, weights = zip(*(self._fit(fold, recipe, True) for fold in self.folds))
        shap, std = train._aggregate_fold_shap(list(weights))
        width = self.folds[0][0].shape[1] + len(recipe)
        mean = float(np.mean(scores))
        return dict(
            cv_score=mean,
            cv_std=float(np.std(scores)),
            n_features=width,
            composite_score=self.config.composite_score(mean, width),
            feature_shap=shap,
            feature_shap_std=std,
        )

    def holdout(self, recipe: list[Step]) -> float:
        # Retain the last training schema. A nonnumeric token first seen in
        # the final validation window must stay missing during the full refit.
        train, val, y_train, y_val = self.folds[-1]
        test, truth = self.test
        fold = (
            pd.concat([train, val]),
            _apply_types(train, test),
            pd.concat([y_train, y_val]),
            truth,
        )
        return self._fit(fold, recipe, False)[0]

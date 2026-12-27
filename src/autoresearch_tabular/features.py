"""Feature engineering — edit this function to create new features."""
import pandas as pd


def engineer_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Start with raw columns. Fit any new transforms on the training fold only."""
    return X_train.copy(), X_val.copy(), X_test.copy()

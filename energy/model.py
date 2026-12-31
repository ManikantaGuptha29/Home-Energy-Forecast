"""Compare a small, fixed set of tree models using only validation errors."""

import os

# Process-local only. Avoid a Windows WMIC lookup on laptops without WMIC.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits

from .features import latest_features

SEED = 42
CANDIDATES = [
    ("squared_error", 7),
    ("squared_error", 15),
    ("absolute_error", 7),
    ("absolute_error", 15),
]


def errors(actual, predicted) -> dict[str, float]:
    return {
        "mae_wh": float(mean_absolute_error(actual, predicted)),
        "rmse_wh": float(root_mean_squared_error(actual, predicted)),
    }


def select_model(train: pd.DataFrame, validation: pd.DataFrame, columns: list[str]):
    """Keep the winning fitted estimator. Never refit it on validation or test."""
    scores = []
    best_key = (float("inf"), float("inf"))
    best_model = None
    for loss, leaves in CANDIDATES:
        model = HistGradientBoostingRegressor(
            loss=loss,
            max_leaf_nodes=leaves,
            min_samples_leaf=40,
            learning_rate=0.07,
            max_iter=100,
            early_stopping=False,  # no random internal validation partition
            random_state=SEED,
        )
        model.fit(train[columns], train["actual_wh"])
        predicted = model.predict(validation[columns])
        score = errors(validation["actual_wh"], predicted)
        scores.append({"loss": loss, "max_leaf_nodes": leaves, **score})
        key = (score["mae_wh"], score["rmse_wh"])
        if key < best_key:
            best_model, best_key = model, key
    return best_model, scores


def predict_hour(model: HistGradientBoostingRegressor, history: pd.Series) -> dict[str, float]:
    """Run inference without requiring labels or any observations after t."""
    features = latest_features(history)
    with threadpool_limits(limits=1):
        prediction = model.predict(features)[0]
    return {
        "model_wh": float(prediction),
        "baseline_wh": float(features["last_hour_wh"].iloc[0]),
    }

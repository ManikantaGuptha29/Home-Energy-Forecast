"""One feature recipe for training, replay and forecasting from a prefix."""

import numpy as np
import pandas as pd

from .data import DAY, HORIZON, HOUR, STEP

# Fixed calendar cutoffs, independent of meter values and model scores.
VALIDATION_START = pd.Timestamp("2016-04-16 00:00")
TEST_START = pd.Timestamp("2016-05-07 00:00")


def check_grid(meter: pd.Series) -> None:
    index = meter.index
    if not isinstance(index, pd.DatetimeIndex) or index.empty:
        raise ValueError("Expected a nonempty DatetimeIndex from prepare_meter().")
    if index.tz is not None or index.hasnans or index[0] != index[0].floor(STEP):
        raise ValueError("Expected timezone-naive dates on the 10-minute grid.")
    if not (index[1:] - index[:-1] == STEP).all():
        raise ValueError("Expected consecutive 10-minute slots. Call prepare_meter() first.")


def make_features(meter: pd.Series) -> pd.DataFrame:
    """Row t can use the observation at t, which has just arrived."""
    check_grid(meter)
    t = meter.index
    hour_wh = meter.rolling(HOUR).sum()
    angle = 2 * np.pi * (t.hour * 60 + t.minute) / (24 * 60)
    features = pd.DataFrame(
        {
            "current_10m_wh": meter,
            "lag_10m_wh": meter.shift(1),
            "lag_20m_wh": meter.shift(2),
            "lag_1h_wh": meter.shift(HOUR),
            "lag_24h_wh": meter.shift(DAY),
            "last_hour_wh": hour_wh,
            "previous_hour_wh": hour_wh.shift(HOUR),
            "peak_10m_last_hour_wh": meter.rolling(HOUR).max(),
            "last_3h_wh": meter.rolling(3 * HOUR).sum(),
            "last_24h_wh": meter.rolling(DAY).sum(),
            # At 14:00 today, this is yesterday's 14:10 through 15:00.
            "same_hour_yesterday_wh": hour_wh.shift(DAY - HOUR),
            "time_sin": np.sin(angle),
            "time_cos": np.cos(angle),
            "weekend": (t.dayofweek >= 5).astype(int),
        },
        index=t,
    )
    # lag_24h and last_24h together require all 145 readings from t-24h to t.
    return features.dropna()


def next_hour_wh(meter: pd.Series) -> pd.Series:
    """Label only. Move the complete sum ending at t+60 back to row t."""
    check_grid(meter)
    return meter.rolling(HOUR).sum().shift(-HOUR).rename("actual_wh")


def build_examples(meter: pd.Series) -> tuple[pd.DataFrame, list[str]]:
    """Keep features separate from labels, timestamps and partition metadata."""
    features = make_features(meter)
    rows = features.join(next_hour_wh(meter)).dropna()
    rows["target_start"] = rows.index + STEP
    rows["target_end"] = rows.index + HORIZON
    return rows, list(features.columns)


def split_examples(
    rows: pd.DataFrame,
    validation_start: pd.Timestamp = VALIDATION_START,
    test_start: pd.Timestamp = TEST_START,
) -> pd.Series:
    """Keep the last target reading strictly before the next split's origin."""
    if validation_start >= test_start:
        raise ValueError("Validation must start before test.")
    split = pd.Series("purged", index=rows.index, name="split")
    split.loc[rows.target_end < validation_start] = "train"
    split.loc[(rows.index >= validation_start) & (rows.target_end < test_start)] = "validation"
    split.loc[rows.index >= test_start] = "test"
    if not {"train", "validation", "test"}.issubset(split.unique()):
        raise ValueError("All three partitions need complete examples after purging.")
    return split


def latest_features(history: pd.Series) -> pd.DataFrame:
    """Do not silently predict at an earlier origin if the latest row is invalid."""
    features = make_features(history.iloc[-(DAY + 1):])
    if features.empty or features.index[-1] != history.index[-1]:
        raise ValueError("Need 145 consecutive, complete readings through the origin.")
    return features.tail(1)

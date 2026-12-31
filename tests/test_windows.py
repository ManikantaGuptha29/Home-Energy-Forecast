"""Small hand-checkable data make off-by-one errors visible."""

import numpy as np
import pandas as pd
import pytest

from energy.data import DAY, HOUR, STEP, prepare_meter
from energy.features import (
    build_examples, latest_features, make_features, next_hour_wh, split_examples,
)
from energy.model import errors


def example_data(n=400):
    return pd.DataFrame({
        "date": pd.date_range("2016-01-01", periods=n, freq=STEP),
        "Appliances": np.arange(n, dtype=float),
    })


def test_energy_is_a_sum_in_wh_and_excludes_origin():
    raw = example_data()
    raw["Appliances"] = 100.0
    raw.loc[DAY, "Appliances"] = 900.0
    meter = prepare_meter(raw)
    rows, columns = build_examples(meter)
    t = meter.index[DAY]
    assert rows.loc[t, "last_hour_wh"] == 5 * 100 + 900
    assert rows.loc[t, "actual_wh"] == 600
    assert rows.loc[t, "actual_wh"] / 1000 == 0.6
    assert rows.loc[t, "target_start"] == t + STEP
    assert rows.loc[t, "target_end"] == t + 6 * STEP
    assert {"actual_wh", "target_start", "target_end", "split"}.isdisjoint(columns)
    assert rows.index[0] == t
    assert rows.index[-1] == meter.index[-7]
    assert next_hour_wh(meter).tail(6).isna().all()


def test_exact_lags_and_yesterday_alignment():
    meter = prepare_meter(example_data())
    t = meter.index[200]
    features = make_features(meter).loc[t]
    assert features.current_10m_wh == 200
    assert features.lag_10m_wh == 199
    assert features.lag_20m_wh == 198
    assert features.lag_1h_wh == 194
    assert features.lag_24h_wh == 56
    assert features.last_hour_wh == sum(range(195, 201))
    assert features.previous_hour_wh == sum(range(189, 195))
    assert features.peak_10m_last_hour_wh == 200
    assert features.last_3h_wh == sum(range(183, 201))
    assert features.last_24h_wh == sum(range(57, 201))
    assert features.same_hour_yesterday_wh == sum(range(57, 63))
    assert next_hour_wh(meter).loc[t] == sum(range(201, 207))


def test_changing_all_future_values_cannot_change_features():
    meter = prepare_meter(example_data())
    t = meter.index[230]
    changed = meter.copy()
    changed.loc[changed.index > t] += 5000
    pd.testing.assert_frame_equal(make_features(meter).loc[:t], make_features(changed).loc[:t])
    assert next_hour_wh(changed).loc[t] - next_hour_wh(meter).loc[t] == 6 * 5000
    pd.testing.assert_frame_equal(latest_features(meter.loc[:t]), make_features(meter).loc[t:t])


@pytest.mark.parametrize("missing", ["timestamp", "reading"])
def test_gap_invalidates_exactly_the_affected_windows(missing):
    raw = example_data()
    gap = raw.loc[200, "date"]
    if missing == "timestamp":
        raw = raw.drop(index=200)
    else:
        raw.loc[200, "Appliances"] = np.nan
    meter = prepare_meter(raw.iloc[::-1])
    assert meter.index.is_monotonic_increasing and pd.isna(meter.loc[gap])
    rows, _ = build_examples(meter)
    assert gap - 7 * STEP in rows.index
    assert rows.loc[gap - 6 * STEP:gap + DAY * STEP].empty
    assert gap + (DAY + 1) * STEP in rows.index
    with pytest.raises(ValueError, match="145"):
        latest_features(meter.loc[:gap + STEP])
    with pytest.raises(ValueError, match="consecutive"):
        make_features(meter.dropna())


@pytest.mark.parametrize("bad", ["duplicate", "off_grid", "no_time", "negative", "infinite"])
def test_invalid_input_is_rejected(bad):
    raw = example_data()
    if bad == "duplicate":
        raw.loc[9, "date"] = raw.loc[8, "date"]
    if bad == "off_grid":
        raw.loc[9, "date"] += pd.Timedelta(seconds=1)
    if bad == "no_time":
        raw.loc[9, "date"] = pd.NaT
    if bad in ("negative", "infinite"):
        raw.loc[9, "Appliances"] = -1 if bad == "negative" else np.inf
    with pytest.raises(ValueError):
        prepare_meter(raw)


def test_strict_purge_at_both_boundaries():
    meter = prepare_meter(example_data())
    rows, _ = build_examples(meter)
    val, test = meter.index[[210, 310]]
    split = split_examples(rows, val, test)
    assert (split == "purged").sum() == 2 * HOUR
    for cutoff, left, right in [(val, "train", "validation"), (test, "validation", "test")]:
        assert (split.loc[cutoff - 6 * STEP:cutoff - STEP] == "purged").all()
        assert rows.loc[split == left, "target_end"].max() == cutoff - STEP
        assert rows.index[split == right].min() == cutoff
        assert rows.loc[split == right, "target_start"].min() == cutoff + STEP


def test_metrics_are_in_wh():
    score = errors([0, 1000], [300, 600])
    assert score["mae_wh"] == 350
    assert score["rmse_wh"] == pytest.approx(np.sqrt(125000))

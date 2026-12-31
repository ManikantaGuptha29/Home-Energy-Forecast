"""Integration checks against the saved UCI run. Run train.py to rebuild it."""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from energy.data import ARTIFACTS, HOUR, STEP, load_meter
from energy.features import TEST_START, VALIDATION_START, build_examples, split_examples
from energy.model import predict_hour


@pytest.fixture(scope="module")
def run():
    meter = load_meter()
    rows, columns = build_examples(meter)
    rows["split"] = split_examples(rows)
    report = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    model = joblib.load(ARTIFACTS / "model.joblib")
    return meter, rows, columns, report, model


def predictions(split):
    return pd.read_csv(
        ARTIFACTS / f"{split}_predictions.csv", index_col="origin",
        parse_dates=["origin", "target_start", "target_end"],
    )


def test_source_and_calendar_boundaries(run):
    meter, rows, columns, report, model = run
    assert len(meter) == 19735 and meter.notna().all()
    assert len(rows) == 19735 - 144 - 6
    assert list(model.feature_names_in_) == columns == report["features"]
    assert (rows.split == "purged").sum() == 12
    assert rows.loc[rows.split == "train", "target_end"].max() < VALIDATION_START
    assert rows.loc[rows.split == "validation", "target_end"].max() < TEST_START
    assert rows.index[rows.split == "test"].min() == TEST_START
    for name, saved in report["splits"].items():
        selected = rows.loc[rows.split == name]
        assert len(selected) == saved["origins"]
        assert selected.index[0] == pd.Timestamp(saved["first_origin"])
        assert selected.index[-1] == pd.Timestamp(saved["last_origin"])
        assert selected.target_end.max() == pd.Timestamp(saved["last_target_reading"])


def test_selected_by_validation_and_reproducible_from_train_alone(run):
    from sklearn.base import clone

    _, rows, columns, report, model = run
    winner = min(report["validation_candidates"], key=lambda s: (s["mae_wh"], s["rmse_wh"]))
    assert (model.loss, model.max_leaf_nodes) == (winner["loss"], winner["max_leaf_nodes"])
    assert model.early_stopping is False and model.random_state == 42
    train = rows.loc[rows.split == "train"]
    val = rows.loc[rows.split == "validation"]
    with threadpool_limits(limits=1):
        replica = clone(model).fit(train[columns], train.actual_wh)
        np.testing.assert_allclose(replica.predict(val[columns]), model.predict(val[columns]))


@pytest.mark.parametrize("split", ["validation", "test"])
def test_all_saved_forecasts_and_both_error_metrics(run, split):
    meter, rows, columns, report, model = run
    saved = predictions(split)
    selected = rows.loc[rows.split == split]
    assert saved.index.equals(selected.index)
    assert (saved.target_start == saved.index + STEP).all()
    assert (saved.target_end == saved.index + HOUR * STEP).all()
    # Independently sum six timestamp lookups rather than using rolling or shift.
    actual = sum(meter.loc[saved.index + k * STEP].to_numpy() for k in range(1, 7))
    baseline = sum(meter.loc[saved.index - k * STEP].to_numpy() for k in range(6))
    np.testing.assert_array_equal(saved.actual_wh, actual)
    np.testing.assert_array_equal(saved.baseline_wh, baseline)
    with threadpool_limits(limits=1):
        np.testing.assert_allclose(saved.model_wh, model.predict(selected[columns]))
    for method in ["baseline", "model"]:
        residual = actual - saved[f"{method}_wh"]
        np.testing.assert_allclose(residual.abs(), saved[f"{method}_abs_error_wh"], atol=1e-9)
        metrics = report[split][method]
        assert metrics["mae_wh"] == pytest.approx(residual.abs().mean())
        assert metrics["rmse_wh"] == pytest.approx(np.sqrt((residual**2).mean()))


def test_prefix_inference_matches_saved_test_rows_and_works_without_future(run):
    meter, _, _, _, model = run
    saved = predictions("test")
    for t in saved.index[[0, 72, len(saved) // 2, -1]]:
        result = predict_hour(model, meter.loc[:t])
        assert result["model_wh"] == pytest.approx(saved.loc[t, "model_wh"])
        assert result["baseline_wh"] == saved.loc[t, "baseline_wh"]
    assert np.isfinite(predict_hour(model, meter)["model_wh"])

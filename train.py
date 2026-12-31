"""Reproduce the experiment offline with python train.py."""

import json
import platform
from importlib.metadata import version

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from energy.data import ARTIFACTS, CSV_SHA256, load_meter
from energy.features import TEST_START, VALIDATION_START, build_examples, split_examples
from energy.model import SEED, errors, select_model
from energy.plots import save_plots


def describe_split(rows: pd.DataFrame) -> dict:
    return {
        "origins": len(rows),
        "first_origin": str(rows.index.min()),
        "last_origin": str(rows.index.max()),
        "first_target_reading": str(rows.target_start.min()),
        "last_target_reading": str(rows.target_end.max()),
    }


def evaluate(model, rows, columns):
    predictions = rows[["target_start", "target_end", "actual_wh"]].copy()
    predictions["baseline_wh"] = rows["last_hour_wh"]
    predictions["model_wh"] = model.predict(rows[columns])
    metrics = {}
    for name in ("baseline", "model"):
        predicted = predictions[f"{name}_wh"]
        metrics[name] = errors(predictions.actual_wh, predicted)
        predictions[f"{name}_abs_error_wh"] = (predictions.actual_wh - predicted).abs()
    return predictions, metrics


def main():
    meter = load_meter()
    rows, columns = build_examples(meter)
    rows["split"] = split_examples(rows)
    train = rows.loc[rows.split == "train"]
    validation = rows.loc[rows.split == "validation"]
    model, scores = select_model(train, validation, columns)

    # Only the single winner reaches the test set.
    test = rows.loc[rows.split == "test"]
    test_predictions, test_metrics = evaluate(model, test, columns)
    validation_predictions, validation_metrics = evaluate(model, validation, columns)
    report = {
        "dataset": "UCI 374, Luis Candanedo (2017), CC BY 4.0",
        "csv_sha256": CSV_SHA256,
        "grid": {
            "slots": len(meter), "missing": int(meter.isna().sum()),
            "first": str(meter.index.min()), "last": str(meter.index.max()),
        },
        "seed": SEED,
        "python": platform.python_version(),
        "versions": {p: version(p) for p in ("numpy", "pandas", "scikit-learn", "joblib")},
        "features": columns,
        "target": "Sum Appliances in Wh at t+10, +20, +30, +40, +50, +60 minutes",
        "cutoffs": {"validation": str(VALIDATION_START), "test": str(TEST_START)},
        "complete_examples": len(rows),
        "purged_origins": [str(t) for t in rows.index[rows.split == "purged"]],
        "splits": {
            "train": describe_split(train),
            "validation": describe_split(validation),
            "test": describe_split(test),
        },
        "selection": "Minimum validation MAE, then RMSE, then candidate order",
        "validation_candidates": scores,
        "selected": model.get_params(),
        "validation": validation_metrics,
        "test": test_metrics,
    }
    ARTIFACTS.mkdir(exist_ok=True)
    rows.to_csv(ARTIFACTS / "examples.csv")
    test_predictions.to_csv(ARTIFACTS / "test_predictions.csv")
    validation_predictions.to_csv(ARTIFACTS / "validation_predictions.csv")
    joblib.dump(model, ARTIFACTS / "model.joblib", compress=3)
    summary = json.dumps(report, indent=2, allow_nan=False)
    (ARTIFACTS / "metrics.json").write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)
    save_plots(test_predictions, test_metrics, ARTIFACTS)
    print(f"Saved the fitted model, predictions, examples, metrics and plots in {ARTIFACTS}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

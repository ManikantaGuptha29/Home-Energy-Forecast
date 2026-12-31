"""Make a one-hour estimate from a history ending at a specified reading."""

import argparse

import joblib
import pandas as pd

from energy.data import ARTIFACTS, HORIZON, STEP, load_meter
from energy.features import TEST_START
from energy.model import predict_hour


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--at", help='UCI timestamp, e.g. "2016-05-07 12:00". Default: last reading.')
    args = parser.parse_args()
    meter = load_meter()
    try:
        origin = pd.Timestamp(args.at) if args.at else meter.index[-1]
    except ValueError:
        parser.error("Use a date and time like 2016-05-07 12:00.")
    if origin not in meter.index:
        parser.error("That timestamp is not a UCI reading on the 10-minute grid.")
    if origin < TEST_START:
        parser.error(f"Choose an origin from the held-out period, starting {TEST_START}.")
    path = ARTIFACTS / "model.joblib"
    if not path.exists():
        parser.error("Run python train.py first.")
    # Only load trusted local models. No future observations enter predict_hour.
    model = joblib.load(path)
    try:
        result = predict_hour(model, meter.loc[:origin])
    except ValueError as error:
        parser.error(str(error))
    print(f"Origin: {origin} | Next six readings: {origin + STEP} to {origin + HORIZON}")
    print(f"Model: {result['model_wh']:.2f} Wh ({result['model_wh'] / 1000:.3f} kWh)")
    print(f"Last-hour baseline: {result['baseline_wh']:.2f} Wh")
    if origin + HORIZON > meter.index[-1]:
        print("No complete outcome in the archive. This estimate is unscored.")


if __name__ == "__main__":
    main()

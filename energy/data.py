"""Read UCI dataset 374 locally. The model needs only the appliance meter."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data" / "appliances+energy+prediction.zip"
ARTIFACTS = ROOT / "artifacts"
CSV_NAME = "energydata_complete.csv"
CSV_SHA256 = "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d"
STEP = pd.Timedelta(minutes=10)
HOUR = 6  # readings
DAY = 24 * HOUR
HORIZON = STEP * HOUR


def prepare_meter(raw: pd.DataFrame) -> pd.Series:
    """Sort and insert missing times as NaN so a shift never jumps a gap."""
    times = pd.to_datetime(raw["date"], format="%Y-%m-%d %H:%M:%S", errors="raise")
    if times.empty or times.isna().any() or times.dt.tz is not None:
        raise ValueError("Expected nonempty, timezone-naive UCI timestamps.")
    if times.duplicated().any():
        raise ValueError("Duplicate timestamp. Check the source before continuing.")
    if (times != times.dt.floor(STEP)).any():
        raise ValueError("Timestamps must lie on the 10-minute clock grid.")

    readings = pd.to_numeric(raw["Appliances"], errors="raise").astype(float)
    if (readings < 0).any() or np.isinf(readings).any():
        raise ValueError("Appliance energy must be finite and nonnegative or missing.")
    meter = pd.Series(readings.to_numpy(), index=times, name="appliances_wh")
    return meter.sort_index().asfreq(STEP).rename_axis("origin")


def load_meter(path: Path = ARCHIVE) -> pd.Series:
    """Check the original CSV bytes, even if the ZIP was repackaged."""
    with ZipFile(path) as archive:
        contents = archive.read(CSV_NAME)
    if sha256(contents).hexdigest() != CSV_SHA256:
        raise ValueError("Unexpected CSV checksum. Use the unmodified UCI 374 archive.")
    raw = pd.read_csv(BytesIO(contents), usecols=["date", "Appliances"])
    return prepare_meter(raw)

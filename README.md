# Home Energy Forecast

**How much electricity will the appliances in this house use over the next hour?** This second-year BTech project turns ten-minute meter readings into a regression problem, compares a tree model with a simple rule, and lets you replay real forecasts in a local Streamlit dashboard.

**Research prototype.** The data cover one low-energy house from January to May 2016. The project has no live meter connection or product validation. It makes no promise of savings.

| Held-out test · 2,983 forecast origins | MAE (Wh) ↓ | RMSE (Wh) ↓ |
| --- | ---: | ---: |
| Repeat the last hour | 193.37 | 374.58 |
| **Histogram gradient boosting** | **152.00** | **312.73** |

The model reduced average absolute error by **41.37 Wh (21.39%)** in this test period. It was closer on 1,775 of the 2,983 forecasts. These numbers measure prediction quality. No change in household consumption was measured.

[Run the demo](#run-the-demo-on-windows) · [Check an example](#check-one-forecast-by-hand) · [See the experiment](#how-the-experiment-works) · [Present it](PRESENTATION.md) · [Inspect the saved metrics](artifacts/metrics.json)

![Three days of test forecasts with measured usage, the previous hour and the model](artifacts/forecast.png)

## Run the demo on Windows

The original ZIP, fitted model and outputs are included. **You can run the demo without training again.** Use Windows PowerShell from this computer. The commands use its existing Anaconda Python 3.13.9 directly because the default `python` alias did not start a working interpreter here.

```powershell
Set-Location -LiteralPath "$HOME\OneDrive\Documents\Skydive\home-energy-forecast"
$py = "$HOME\anaconda3\python.exe"
& $py --version
& $py -m streamlit run .\app.py --server.address=127.0.0.1 --server.port=8501
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) in a browser on the same PC. The project keeps the server local and disables automatic browser opening and Streamlit usage statistics. Press **Ctrl+C** in PowerShell to stop it. If the port is busy, change `8501` to `8502` in both places.

1. In **Forecast replay**, start at **7 May 2016, 12:00**. Switch **Show actual usage** off to see the previous 24 hours and the two estimates.
2. Switch it on. Read the measured total and inspect the six readings and 14 inputs below the chart. Every point is a new one-hour forecast issued at the time on the horizontal axis.
3. In **Test results**, compare errors, look at the difficult days and download the test CSV. Try **26 May, 16:20** to see a large miss.
4. In **History & method**, inspect daily totals for complete days, the time split and the validation scores.

### Reproduce the experiment

Stop the demo first. These PowerShell commands rebuild the artifacts from the local ZIP, run the full test suite and demonstrate two forecasts. Training overwrites the generated files in `artifacts\`. It never edits the ZIP.

```powershell
Set-Location -LiteralPath "$HOME\OneDrive\Documents\Skydive\home-energy-forecast"
$py = "$HOME\anaconda3\python.exe"
& $py .\train.py
& $py -m pytest -q
& $py .\predict.py --at "2016-05-07 12:00"
& $py .\predict.py
```

The first prediction replays noon. With no `--at` argument, the origin is the **last reading** at 18:00 on 27 May. The model gives 1,344.64 Wh and the baseline gives 1,400 Wh. The archive ends there, so that estimate has **no outcome or score**. The last *scored* origin is 17:00.

The [requirements file](requirements.txt) pins the versions used here, including scikit-learn 1.7.2, pandas 2.3.3 and Streamlit 1.51.0. All required packages were already installed. On a different PC, point `$py` at a Python environment with those dependencies and change the folder path. The project has no automatic installer or downloader. Only open a trusted `model.joblib`. If the artifact is missing or incompatible, rebuild it from source with the matching environment.

## Check one forecast by hand

A **forecast origin** `t` is the instant just after receiving the reading stamped `t`. Assume each timestamp identifies the end of a ten-minute interval and the reading is immediately available. The dataset's clock is used as written, without a timezone conversion. `Appliances` measures combined appliance **energy in watt-hours (Wh)** per interval. It excludes the separate `lights` column. A watt (W) is a unit of power. Here the energy has already been measured for each interval.

Let `E[t]` be the Wh reading at `t`. In the formulas, one step is ten minutes.

```text
Baseline at t = E[t-5] + E[t-4] + E[t-3] + E[t-2] + E[t-1] + E[t]
Target at t   = E[t+1] + E[t+2] + E[t+3] + E[t+4] + E[t+5] + E[t+6]
Energy in kWh = energy in Wh / 1000
```

For **7 May 2016 at noon**, the archived values are as follows.

| Window | Six ten-minute readings in Wh | Total |
| --- | --- | ---: |
| Known at noon, 11:10–12:00 | 120 + 100 + 260 + 250 + 100 + 90 | 920 Wh |
| Observed later, 12:10–13:00 | 80 + 100 + 80 + 90 + 80 + 80 | 510 Wh |

The fitted model estimated **579.84 Wh** (about **0.580 kWh**). It overestimated by 69.84 Wh. Repeating the last hour overestimated by 410 Wh. We sum the readings directly because each already represents energy. Averaging the six or multiplying by six again would give the wrong target.

## How the experiment works

### 1. Validate the time series

[energy/data.py](energy/data.py) checks the CSV fingerprint, selects only `date` and `Appliances`, parses and sorts timestamps, and rejects duplicates, missing dates, off-grid timestamps, invalid numbers, infinities and negative readings. The original file has **19,735 readings**, from **2016-01-11 17:00** through **2016-05-27 18:00**. The observed spacing was ten minutes throughout, with no missing appliance values.

The preprocessing function reindexes to a ten-minute grid. A gap becomes a missing slot. It never substitutes zero or fills from the future. We skip an origin if any one of its 145 required history readings or six target readings is absent. Inference requires only the history and rejects an incomplete latest window. Synthetic tests exercise both a missing timestamp and a missing value.

### 2. Turn history into 14 inputs and a separate label

[energy/features.py](energy/features.py) implements the following recipe. Lags are individual readings. Rolling sums and the peak include the reading at the origin unless shifted.

| Input names | What the model sees at `t` |
| --- | --- |
| `current_10m_wh` | The reading just received |
| `lag_10m_wh`, `lag_20m_wh`, `lag_1h_wh`, `lag_24h_wh` | Individual readings 1, 2, 6 and 144 steps ago |
| `last_hour_wh`, `previous_hour_wh` | Six readings ending at `t` and the six immediately before them |
| `peak_10m_last_hour_wh` | Largest single reading in the last six |
| `last_3h_wh`, `last_24h_wh` | Sums over 18 and 144 readings |
| `same_hour_yesterday_wh` | Yesterday's version of the upcoming hour. At noon, yesterday's 12:10–13:00 total |
| `time_sin`, `time_cos`, `weekend` | Clock time on a circle, so 23:50 is close to midnight, plus a Saturday/Sunday flag |

The 24-hour lag requires the reading exactly one day ago, plus the 144 readings that follow it through `t`. Yesterday's corresponding hour is a six-reading total shifted back 138 steps. No room, weather, lighting or random-variable columns enter the estimator.

The only forward shift is in the **label** function. `meter.rolling(6).sum().shift(-6)` takes the six-reading total ending at `t+60 minutes` and aligns it with `t`. The feature list is captured separately. The target, timestamps and split name never enter the model. The demo and CLI call the same feature function on history cut off at the selected origin.

### 3. Split by time and purge the boundaries

We fixed the two calendar boundaries before training, near a 70/15/15 split. All dates below are in **2016**. Each timestamp denotes a forecast origin except the last column.

| Partition | First origin | Last origin | Origins | Last target reading |
| --- | --- | --- | ---: | --- |
| Train | 12 Jan 17:00 | 15 Apr 22:50 | 13,572 | 15 Apr 23:50 |
| Validation | 16 Apr 00:00 | 6 May 22:50 | 3,018 | 6 May 23:50 |
| Test | 7 May 00:00 | 27 May 17:00 | 2,983 | 27 May 18:00 |

Starting from 19,735 slots, 144 lack enough history and six lack future outcomes. That leaves **19,585 complete examples**. We then remove 12 more origins, leaving **19,573** across the three partitions.

An earlier partition must satisfy `target_end < next_partition_start`. We omit 23:00–23:50 on 15 April and 6 May. For example, a forecast at 23:00 would use the next partition's midnight reading in its label. The last retained origin at 22:50 finishes at 23:50.

Each test forecast uses readings observed up to its own origin, including earlier test readings as time progresses. The fitted model stays frozen. This reproduces a rolling forecast issued every ten minutes. **Adjacent targets within a split share five readings.** They are correlated and must never be added together to estimate a day's usage. The dashboard's daily chart sums raw readings only.

### 4. Fit on train and select on validation

[energy/model.py](energy/model.py) uses scikit-learn's `HistGradientBoostingRegressor`. A tree learns rules such as whether the last hour was unusually high for that time of day. Boosting starts with a constant estimate and adds small trees that correct the previous estimate. Grouping feature values into bins keeps training efficient. Trees can learn nonlinear patterns without feature scaling.

All four candidates used **seed 42**, 100 iterations, learning rate 0.07, at least 40 training examples per leaf and one computational thread for the experiment. Internal early stopping was disabled to avoid a random validation subset. Absolute-error loss targets a conditional median. Squared-error loss targets a conditional mean and gives large misses more weight.

| Training loss | Maximum leaves | Validation MAE (Wh) | Validation RMSE (Wh) |
| --- | ---: | ---: | ---: |
| Squared error | 7 | 186.55 | 326.63 |
| Squared error | 15 | 187.43 | 327.64 |
| **Absolute error** | **7** | **168.97** | **338.99** |
| Absolute error | 15 | 169.31 | 334.83 |
| Last-hour comparison | — | 231.29 | 429.35 |

The preselected rule minimized validation MAE, then RMSE in case of a tie. Mean absolute error is easy to explain in household energy units. The winning seven-leaf model had the lowest validation MAE even though another candidate had lower validation RMSE. We kept that **training-only fit**, with no refit on validation or test. Only the chosen model and baseline were evaluated on the held-out test period.

### 5. Understand the test results

For each forecast, subtract the actual Wh from the prediction. **MAE** averages the absolute values of those differences. **RMSE** squares the differences, averages them and takes the square root. Both are in Wh. Smaller values are better.

![Held-out MAE and RMSE for baseline and model](artifacts/errors.png)

The model's MAE was **152.00 Wh**, about **0.152 kWh** of average absolute error. Its RMSE of **312.73 Wh** was much larger, which signals some large misses. On **26 May at 16:20**, actual usage reached **3,610 Wh**. The model predicted **970.88 Wh** and the baseline **1,130 Wh**. The baseline was closer on this occasion. The aggregate meter cannot tell us which device caused the spike.

## Project map and evidence

| Path | Purpose |
| --- | --- |
| [data/](data/README.md) | Original UCI ZIP, attribution, fingerprints and recovery steps |
| [energy/data.py](energy/data.py) · [features.py](energy/features.py) | Validate chronology, build inputs, label and purge |
| [energy/model.py](energy/model.py) · [train.py](train.py) | Candidate fitting, validation selection, scoring and saving |
| [predict.py](predict.py) · [app.py](app.py) | Command-line inference and local Streamlit replay |
| [energy/charts.py](energy/charts.py) · [energy/plots.py](energy/plots.py) | Interactive charts and presentation PNGs |
| [dashboard.css](dashboard.css) · [.streamlit/config.toml](.streamlit/config.toml) | Styling and project-local server settings |
| [tests/](tests/) | Hand-checked windows, leakage tests, saved run checks and Streamlit interaction |
| [artifacts/examples.csv](artifacts/examples.csv) | Every complete origin, the 14 features, label, target timestamps and split, including purged rows |
| [artifacts/metrics.json](artifacts/metrics.json) | Full scores, candidate settings, split dates, purged origins and runtime versions |
| [Validation predictions](artifacts/validation_predictions.csv) · [Test predictions](artifacts/test_predictions.csv) | Actuals, both estimates, target timestamps and absolute errors |
| [artifacts/model.joblib](artifacts/model.joblib) | Selected fitted estimator with feature names |
| [Forecast figure](artifacts/forecast.png) · [Error figure](artifacts/errors.png) | Ready-to-use plots for a presentation |

**Quick audit.** In `examples.csv`, filter `origin` to `2016-05-07 12:00:00`. Compare `last_hour_wh`, `actual_wh` and the target timestamps with the worked example. Match that origin in `test_predictions.csv`. Then filter `split` to `purged` to inspect both boundaries.

**Verification.** Two offline training runs produced identical test prediction CSVs. All 18 pytest cases passed in the existing environment. They include future-value perturbation, exact unit sums, missing slots, both split boundaries, rebuilding the chosen estimator from training data alone, independent checks of every saved validation and test prediction and metric, prefix-only inference, and a Streamlit replay through the last available origin.

## Limitations and next experiments

- Four and a half months from one house cannot establish performance for another household, climate or season. This historical prototype uses one fixed test period and assumes immediate meter delivery.
- A sudden change in appliance use can be unpredictable from prior totals. The forecast is a point estimate, with no uncertainty interval, device identification, tariff calculation or guarantee of savings.
- The next study could evaluate several rolling validation periods, quantify uncertainty and test additional homes with permission. Keep a new, later evaluation period untouched when changing the design after seeing these results.

## Data and method credit

Luis Candanedo (2017), [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction), UCI Machine Learning Repository, [DOI 10.24432/C5VC8G](https://doi.org/10.24432/C5VC8G), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ZIP is unmodified. The features, next-hour totals, predictions and plots are project derivatives. See [data notes](data/README.md).

The [scikit-learn lagged-features example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html) inspired the use of historical shifts, rolling summaries, gradient boosting and chronological evaluation. This project uses pandas, a six-observation sum and fixed purged splits. See the [presentation and viva guide](PRESENTATION.md) for a short walkthrough.

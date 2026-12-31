"""Offline Streamlit replay. Run with python -m streamlit run app.py."""

import json
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from energy.charts import daily_chart, day_chart, error_chart, meter_chart
from energy.data import ARCHIVE, ARTIFACTS, DAY, HORIZON, HOUR, ROOT, STEP, load_meter
from energy.features import latest_features
from energy.model import predict_hour

st.set_page_config(page_title="Home Energy Forecast", page_icon=":material/bolt:", layout="wide")
st.html(ROOT / "dashboard.css")


@st.cache_data(show_spinner=False)
def read_run(file_times):
    """File timestamps invalidate the cache when training replaces the outputs."""
    report = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
    predictions = pd.read_csv(
        ARTIFACTS / "test_predictions.csv", index_col="origin",
        parse_dates=["origin", "target_start", "target_end"],
    )
    return load_meter(), predictions, report


@st.cache_resource(show_spinner=False)
def read_model(file_time):
    # Only load the locally trained artifact. Never accept uploaded joblib files.
    return joblib.load(ARTIFACTS / "model.joblib")


def chart(figure):
    st.plotly_chart(figure, theme=None, width="stretch",
                    config={"displayModeBar": False, "scrollZoom": False})


def panel(title, note):
    st.html(f'<div class="panel-title">{title}</div><div class="panel-note">{note}</div>')


def card(kind, label, value, detail):
    number = f'{value:,.1f} <span class="unit">Wh</span>' if value is not None else "—"
    return f"""
    <div class="reading {kind}">
      <div class="label"><span class="dot"></span>{label}</div>
      <div class="number">{number}</div><div class="detail">{detail}</div>
    </div>"""


def inspect_readings(history, outcome):
    prior = history.tail(HOUR)
    table = {
        "Known at origin": prior.index.strftime("%d %b · %H:%M"),
        "Previous Wh": prior.to_numpy(),
    }
    if outcome is not None:
        table["Observed later"] = outcome.index.strftime("%d %b · %H:%M")
        table["Next Wh"] = outcome.to_numpy()
    with st.expander("Check the six readings behind each total"):
        st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
        st.write(f"Last hour = **{prior.sum():,.0f} Wh**")
        if outcome is not None:
            st.write(f"Actual next hour = **{outcome.sum():,.0f} Wh**")
        st.caption("Each row is energy for ten minutes. Add the six Wh values directly.")
    with st.expander("Inspect the 14 model inputs at this origin"):
        features = latest_features(history).iloc[0].rename("Value")
        st.dataframe(features.rename_axis("Feature").reset_index(), hide_index=True,
                     width="stretch", height=535)
        st.caption("All inputs come from the appliance meter through the selected time or the calendar.")


def replay(meter, forecasts, model):
    days = forecasts.index.normalize().unique()
    date_col, time_col, switch = st.columns([1.25, 1, 1], vertical_alignment="bottom")
    day_name = date_col.selectbox("Test date", days.strftime("%a, %d %b %Y"))
    date = days[days.strftime("%a, %d %b %Y") == day_name][0]
    day = forecasts.loc[forecasts.index.normalize() == date]
    times = day.index.strftime("%H:%M").tolist()
    clock = time_col.selectbox("Forecast origin", times, index=times.index("12:00"))
    reveal = switch.toggle("Show actual usage", value=True)
    t = day.index[times.index(clock)]
    history = meter.loc[:t]
    result = predict_hour(model, history)
    saved = day.loc[t]
    if not all(np.isclose(value, saved[name]) for name, value in result.items()):
        st.error("The local model and test file disagree. Rebuild both with python train.py.")
        st.stop()

    actual = saved.actual_wh if reveal else None
    predicted = result["model_wh"]
    baseline = result["baseline_wh"]
    end = t + HORIZON
    end_label = end.strftime("%H:%M" if end.day == t.day else "%d %b %H:%M")
    details = [
        card("model", "Next-hour forecast", predicted, f"{predicted / 1000:.3f} kWh · by {end_label}"),
        card("baseline", "Last-hour baseline", baseline, "Sum of the last six readings"),
        card("actual", "Actual next hour", actual,
             f"Model error · {abs(actual - predicted):,.1f} Wh" if reveal else "Reveal to check the forecast"),
    ]
    st.html('<div class="cards">' + "".join(details) + "</div>")
    st.caption(
        f"Using data through {clock}, the model predicts the total of the six readings from "
        f"{t + STEP:%H:%M} through {end_label}."
    )
    with st.container(border=True, key="replay_plot"):
        if reveal:
            panel(f"Forecasts for {t:%A, %d %B}",
                  f"Each point predicts the next hour from that time. The dotted line marks {clock}.")
            chart(day_chart(day, t))
            st.caption(f"At {clock} the model missed by {abs(actual - predicted):,.1f} Wh "
                       f"and the baseline missed by {abs(actual - baseline):,.1f} Wh. "
                       "Adjacent forecasts share five readings, so their totals cannot be added.")
        else:
            panel("What the meter showed", "The last 24 hours of ten-minute readings, ending at the origin.")
            chart(meter_chart(history.tail(DAY)))
            st.caption("Turn on Show actual usage to compare the forecast with what happened next.")
    inspect_readings(history, meter.loc[t + STEP:end] if reveal else None)


def results(forecasts, report):
    metrics = report["test"]
    model, baseline = metrics["model"], metrics["baseline"]
    reduction = 1 - model["mae_wh"] / baseline["mae_wh"]
    wins = int((forecasts.model_abs_error_wh < forecasts.baseline_abs_error_wh).sum())
    st.subheader(f"{len(forecasts):,} held-out forecasts")
    st.write(f"The model’s mean absolute error was **{reduction:.1%} lower** than the baseline’s. "
             f"It was closer on **{wins:,}** individual forecasts. This comparison measures prediction error only.")
    scores = pd.DataFrame([model, baseline], index=["Model", "Last hour"]).rename(
        columns={"mae_wh": "MAE (Wh)", "rmse_wh": "RMSE (Wh)"}
    )
    st.table(scores.map(lambda value: f"{value:,.2f}"))
    st.caption("MAE is the average size of a miss. RMSE gives large misses more weight. "
               "Lower is better for both. The model was frozen before this period.")
    with st.container(border=True, key="results_plot"):
        panel("Which days were difficult?", "Average absolute error by forecast date. The last day ends at 17:00.")
        chart(error_chart(forecasts))
    t = forecasts.model_abs_error_wh.idxmax()
    worst = forecasts.loc[t]
    st.info(f"Try {t:%d %B at %H:%M} in Forecast replay. The largest miss was "
            f"{worst.model_abs_error_wh:,.1f} Wh. The model predicted {worst.model_wh:,.1f} Wh "
            f"and appliances used {worst.actual_wh:,.0f} Wh. Sudden changes can be hard to anticipate.")
    st.download_button("Download test predictions", (ARTIFACTS / "test_predictions.csv").read_bytes(),
                       file_name="test_predictions.csv", mime="text/csv", icon=":material/download:")


def method(meter, report):
    with st.container(border=True, key="history_plot"):
        panel("Daily appliance energy", f"{len(meter):,} readings across one house. "
              "Only complete days with 144 observations appear below.")
        chart(daily_chart(meter))
    st.subheader("How the forecast works")
    st.write("At each ten-minute mark the newest reading is available. The model uses recent readings, "
             "rolling totals, the corresponding hour yesterday, time of day and a weekend flag. "
             "No weather, room or future meter readings enter the model.")
    st.write("Gradient boosting starts with a simple estimate. Each new tree corrects part of the "
             "previous estimate’s error. Four candidates learned from training data only. "
             "Validation MAE chose the winner, which stayed fixed for testing.")
    splits = pd.DataFrame(report["splits"]).T
    st.dataframe(splits[["origins", "first_origin", "last_origin", "last_target_reading"]].rename(
        columns={"origins": "Forecasts", "first_origin": "First origin", "last_origin": "Last origin",
                 "last_target_reading": "Final label reading"}), width="stretch")
    st.caption("Six origins were removed before each boundary so no target reaches the next partition. "
               "Later forecasts may use earlier readings as soon as they are observed.")
    with st.expander("Compare validation scores"):
        st.dataframe(pd.DataFrame(report["validation_candidates"]).rename(columns={
            "loss": "Loss", "max_leaf_nodes": "Max leaves", "mae_wh": "MAE (Wh)", "rmse_wh": "RMSE (Wh)"
        }), hide_index=True, width="stretch")
        winner = report["selected"]
        st.write(f"Selected loss **{winner['loss']}** with at most **{winner['max_leaf_nodes']} leaves** per tree.")
    st.subheader("Where it can fail")
    st.write("One low-energy house, about 4½ months and one test period give limited evidence. "
             "A different home, season or appliance schedule may change the errors. "
             "These are point estimates for all appliances together. They cannot identify a particular device.")


def main():
    st.html("""
    <div class="masthead">
      <span class="mark" aria-hidden="true"></span>
      <div class="brand"><h1>Home Energy Forecast</h1>
      <p>How much electricity will appliances use in the next hour?</p></div>
      <span class="prototype">Research prototype</span>
    </div>""")
    try:
        files = [ARCHIVE, ARTIFACTS / "metrics.json", ARTIFACTS / "test_predictions.csv"]
        meter, forecasts, report = read_run(tuple(path.stat().st_mtime_ns for path in files))
        model = read_model((ARTIFACTS / "model.joblib").stat().st_mtime_ns)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        st.error("Check the UCI ZIP in data/ and run python train.py before starting the demo.")
        st.code(str(error))
        st.stop()
    replay_tab, scores_tab, method_tab = st.tabs(["Forecast replay", "Test results", "History & method"])
    with replay_tab:
        replay(meter, forecasts, model)
    with scores_tab:
        results(forecasts, report)
    with method_tab:
        method(meter, report)
    st.divider()
    st.caption("Historical replay of one low-energy home in 2016. No live meter connection, product validation "
               "or guaranteed savings. Data by Luis Candanedo · "
               "[UCI Appliances Energy Prediction](https://doi.org/10.24432/C5VC8G) · "
               "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)")


if __name__ == "__main__":
    main()

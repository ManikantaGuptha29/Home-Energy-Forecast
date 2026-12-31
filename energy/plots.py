"""Presentation figures. Use a non-interactive backend to run without a GUI."""

import os

from .data import ROOT

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

INK = "#172F49"
TEAL = "#00796C"
AMBER = "#C0641F"


def style_axis(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.grid(axis="y", color="#DFE7ED", lw=0.8)
    ax.set_axisbelow(True)
    ax.set_ylim(bottom=0)


def save_plots(predictions, metrics, directory):
    first = predictions.index[0]
    sample = predictions.loc[predictions.index < first + pd.Timedelta(days=3)]
    fig, ax = plt.subplots(figsize=(11, 4.6), layout="constrained")
    ax.plot(sample.index, sample.actual_wh, label="Actual", color=INK, lw=1.8)
    ax.plot(sample.index, sample.baseline_wh, label="Last hour", color=AMBER, lw=1.4, ls="--")
    ax.plot(sample.index, sample.model_wh, label="Model", color=TEAL, lw=2)
    ax.set_title("Next-hour appliance energy   /   First 72 hours of testing",
                 loc="left", weight="bold", color=INK, pad=18, fontsize=15)
    ax.set_ylabel("Next-hour energy (Wh)")
    ax.set_xlabel(f"Forecast origin   /   {first.year}")
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.legend(ncols=3, frameon=False, loc="upper right")
    ax.margins(x=0.01, y=0.2)
    style_axis(ax)
    fig.savefig(directory / "forecast.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    for method, display, shift, color in [
        ("baseline", "Last hour", -0.18, AMBER), ("model", "Model", 0.18, TEAL)
    ]:
        values = [metrics[method][key] for key in ("mae_wh", "rmse_wh")]
        bars = ax.bar([shift, 1 + shift], values, width=0.32, color=color, label=display)
        ax.bar_label(bars, fmt="%.2f", padding=5, color=INK, weight="bold")
    ax.set_xticks([0, 1], ["MAE", "RMSE"])
    ax.set_ylabel("Error (Wh)")
    ax.set_title(f"Test error   /   {len(predictions):,} forecasts   /   Lower is better",
                 loc="left", weight="bold", color=INK, pad=16, fontsize=14)
    ax.margins(y=0.27)
    ax.legend(ncols=2, frameon=False, loc="upper left")
    style_axis(ax)
    fig.savefig(directory / "errors.png", dpi=160)
    plt.close(fig)

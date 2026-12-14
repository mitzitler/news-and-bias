"""Render the small aggregate report JSON; no raw observations are loaded here."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODEL = "#087f8c"
COMPARATOR = "#9ba8b5"
TEXT = "#172a3a"


def save(fig, folder, name):
    for extension in ("png", "pdf"):
        fig.savefig(folder / f"{name}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)


def render(report: dict, folder: Path):
    folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 12,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    targets = report["targets"]
    labels = ["All disaster tags", "High-confidence tags"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, metric, title in zip(
        axes,
        ["rmse", "mean_poisson_deviance"],
        ["RMSE · articles per state-day-hazard", "Mean Poisson deviance"],
        strict=True,
    ):
        x = np.arange(2)
        for offset, key, color, name in (
            (-0.19, f"naive_{metric}", COMPARATOR, "Constant-share comparator"),
            (0.19, metric, MODEL, "Poisson model"),
        ):
            bars = ax.bar(
                x + offset, [t["metrics"][key] for t in targets], 0.36, color=color, label=name
            )
            ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set_xticks(x, labels)
        ax.set_title(title, fontsize=12)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.15)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.15)
    axes[0].legend(loc="upper right", fontsize=9, frameon=False)
    fig.suptitle("Modest improvement; no clear RMSE advantage", fontsize=20, x=0.04, ha="left")
    fig.text(
        0.04, 0.90, "Held-out July 25–31, 2025 · 4,639 observations per target · lower is better"
    )
    fig.text(
        0.04,
        0.025,
        "Both models fit on July 3–24. Comparator uses training article share "
        "× same-day news volume.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.86))
    save(fig, folder, "01_holdout_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    for ax, target, label in zip(axes, targets, labels, strict=True):
        daily = target["daily"]
        dates = [r["coverage_date"][5:] for r in daily]
        ax.plot(
            dates,
            [r["comparator_rmse"] for r in daily],
            "o--",
            color=COMPARATOR,
            label="Constant-share comparator",
        )
        ax.plot(dates, [r["rmse"] for r in daily], "o-", color=MODEL, label="Poisson model")
        ax.set_title(label)
        ax.tick_params(axis="x", rotation=30)
        ax.grid(axis="y", alpha=0.15)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Daily RMSE (articles)")
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle("Performance varies across the held-out week", fontsize=20, x=0.04, ha="left")
    fig.text(
        0.04,
        0.02,
        "Daily RMSE is not averaged to obtain overall RMSE; "
        "overall metrics use every held-out observation.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.92))
    save(fig, folder, "02_daily_error")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    for ax, target, label in zip(axes, targets, labels, strict=True):
        bins = target["calibration"]
        x = np.arange(len(bins))
        ax.plot(x, [r["observed_mean"] for r in bins], "o-", color=TEXT, label="Observed mean")
        ax.plot(x, [r["predicted_mean"] for r in bins], "o--", color=MODEL, label="Predicted mean")
        ax.set_xticks(x, [r["prediction_bin"][4:] + f"\nn={r['rows']:,}" for r in bins])
        ax.set_xlabel("Predicted article count bin")
        ax.set_title(label)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Mean articles per observation")
    axes[0].legend(fontsize=9, frameon=False)
    fig.suptitle("Calibration checks where predictions miss", fontsize=20, x=0.04, ha="left")
    fig.text(
        0.04,
        0.02,
        "Fixed bins of held-out predictions. Agreement of means does not imply "
        "accuracy for individual disasters.",
        fontsize=10,
    )
    fig.tight_layout(rect=(0.02, 0.08, 1, 0.92))
    save(fig, folder, "03_calibration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(json.loads(args.input.read_text()), args.output)

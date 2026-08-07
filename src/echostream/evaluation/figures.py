"""Headless, data-driven figures for research evaluation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def _save(figure: Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(figure)


def _message_figure(path: Path, title: str, message: str) -> None:
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.set_title(title)
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()
    _save(figure, path)


def create_evaluation_figures(
    output_directory: Path,
    aggregate: pd.DataFrame,
    per_case: pd.DataFrame,
    robustness: pd.DataFrame,
    threshold_sweep: pd.DataFrame,
    pareto: pd.DataFrame,
    calibration: pd.DataFrame,
    risk_coverage: pd.DataFrame,
    example: dict[str, np.ndarray] | None,
) -> tuple[Path, ...]:
    """Create every required figure from measured evaluation tables."""
    figures_dir = output_directory / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    clean = aggregate[aggregate["corruption"] == "clean"].copy()
    paths: list[Path] = []

    path = figures_dir / "accuracy_vs_median_latency.png"
    figure, axis = plt.subplots(figsize=(7, 5))
    for row in clean.itertuples(index=False):
        axis.scatter(
            float(str(row.median_latency_ms)),
            float(str(row.dice_mean)),
            label=str(row.system),
        )
    axis.set(
        xlabel="Median latency (ms)", ylabel="Mean Dice", title="Accuracy versus median latency"
    )
    if not clean.empty:
        axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "accuracy_vs_full_inference_rate.png"
    figure, axis = plt.subplots(figsize=(7, 5))
    for row in clean.itertuples(index=False):
        axis.scatter(
            float(str(row.full_inference_rate)),
            float(str(row.dice_mean)),
            label=str(row.system),
        )
    axis.set(
        xlabel="Full-inference rate",
        ylabel="Mean Dice",
        title="Accuracy versus full-inference rate",
    )
    if not clean.empty:
        axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "p95_latency_by_system.png"
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(clean["system"], clean["p95_latency_ms"])
    axis.set(ylabel="p95 latency (ms)", title="Tail latency by system")
    axis.tick_params(axis="x", rotation=20)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "action_distribution.png"
    figure, axis = plt.subplots(figsize=(8, 5))
    bottom = np.zeros(len(clean), dtype=np.float64)
    for action in ("full", "refine", "reuse", "abstain"):
        values = clean[f"{action}_rate"].to_numpy(dtype=np.float64)
        axis.bar(clean["system"], values, bottom=bottom, label=action)
        bottom += values
    axis.set(ylabel="Fraction of frames", title="Controller action distribution", ylim=(0, 1))
    axis.tick_params(axis="x", rotation=20)
    axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "dice_by_corruption_and_severity.png"
    if robustness.empty:
        _message_figure(path, "Robustness", "Robustness evaluation was disabled.")
    else:
        figure, axis = plt.subplots(figsize=(10, 5))
        for system, group in robustness.groupby("system", sort=False):
            positions = np.arange(len(group))
            axis.plot(positions, group["mean_dice"], marker="o", label=system)
        labels = [
            f"{row.corruption}\n{row.severity_name}"
            for row in robustness.drop_duplicates(["corruption", "severity_name"]).itertuples()
        ]
        tick_count = len(labels)
        axis.set_xticks(np.arange(tick_count), labels, rotation=70, fontsize=7)
        axis.set(ylabel="Mean Dice", title="Dice by corruption and severity")
        axis.legend(fontsize=7)
        _save(figure, path)
    paths.append(path)

    path = figures_dir / "temporal_flicker_by_system.png"
    figure, axis = plt.subplots(figsize=(8, 5))
    flicker = (
        per_case[per_case["corruption"] == "clean"]
        .groupby("system", sort=False)["mask_flicker_score"]
        .mean()
    )
    axis.bar(flicker.index.to_numpy(), flicker.to_numpy(dtype=np.float64))
    axis.set(ylabel="Mean flicker score", title="Temporal flicker by system")
    axis.tick_params(axis="x", rotation=20)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "reliability_diagram.png"
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.plot([0.5, 1.0], [0.5, 1.0], "k--", label="ideal")
    for system, group in calibration.groupby("system", sort=False):
        selected = group[group["fraction"] > 0]
        axis.plot(selected["confidence"], selected["accuracy"], marker="o", label=system)
    axis.set(
        xlabel="Confidence",
        ylabel="Empirical accuracy",
        title="Reliability diagram",
        xlim=(0.5, 1.0),
        ylim=(0.5, 1.0),
    )
    axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "risk_coverage_curve.png"
    figure, axis = plt.subplots(figsize=(7, 5))
    for system, group in risk_coverage.groupby("system", sort=False):
        axis.plot(group["coverage"], group["risk"], marker=".", label=system)
    axis.set(
        xlabel="Coverage",
        ylabel="Risk (1 - selective Dice)",
        title="Risk-coverage curve",
        xlim=(0, 1),
    )
    axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "threshold_sweep_pareto.png"
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(
        threshold_sweep["p95_latency_ms"], threshold_sweep["mean_dice"], alpha=0.55, label="sweep"
    )
    if not pareto.empty:
        axis.scatter(
            pareto["p95_latency_ms"],
            pareto["mean_dice"],
            marker="x",
            s=70,
            label="Pareto efficient",
        )
    axis.set(xlabel="p95 latency (ms)", ylabel="Mean Dice", title="Threshold-sweep Pareto plot")
    axis.legend(fontsize=8)
    _save(figure, path)
    paths.append(path)

    path = figures_dir / "example_clean_and_corrupted_sequences.png"
    if example is None:
        _message_figure(path, "Prediction sequences", "No example sequence was available.")
    else:
        clean_image = example["clean_image"]
        clean_prediction = example["clean_prediction"]
        corrupted_image = example["corrupted_image"]
        corrupted_prediction = example["corrupted_prediction"]
        indices = np.linspace(0, clean_image.shape[0] - 1, min(4, clean_image.shape[0]), dtype=int)
        figure, axes = plt.subplots(4, len(indices), figsize=(3 * len(indices), 9), squeeze=False)
        rows = (
            (clean_image, "Clean image", "gray"),
            (clean_prediction, "Clean prediction", "viridis"),
            (corrupted_image, "Corrupted image", "gray"),
            (corrupted_prediction, "Corrupted prediction", "viridis"),
        )
        for row_index, (volume, label, cmap) in enumerate(rows):
            for column, index in enumerate(indices):
                axes[row_index, column].imshow(volume[index], cmap=cmap, vmin=0, vmax=1)
                axes[row_index, column].set_axis_off()
                axes[row_index, column].set_title(f"{label}\nz={index}", fontsize=8)
        _save(figure, path)
    paths.append(path)
    return tuple(paths)

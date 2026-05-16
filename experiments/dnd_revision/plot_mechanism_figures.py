"""Generate mechanism figures for the DND revision experiments.

The script converts the threshold, trigger-frequency, and state-persistence
tables into two publication-ready figures:

Figure 4: threshold controllability + trigger frequency dynamics.
Figure 5: state persistence/reset trajectory.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_THRESHOLD_SUMMARY = (
    "results/dnd_revision_temporal_threshold_twitter_fixed_window/"
    "temporal_dynamics/twitter/summary.csv"
)
DEFAULT_FREQUENCY_ROOTS = {
    "Twitter": (
        "results/dnd_revision_remaining_mechanisms_twitter/"
        "trigger_frequency/twitter/summary.csv"
    ),
    "HSOL": (
        "results/dnd_revision_remaining_mechanisms_hsol/"
        "trigger_frequency/hsol/summary.csv"
    ),
}
DEFAULT_STATE_ROOT = (
    "results/dnd_revision_remaining_mechanisms_hsol/"
    "state_persistence/hsol"
)


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7.5,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.45,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.15,
            "lines.markersize": 3.4,
        }
    )


def ensure_columns(df: pd.DataFrame, cols: Iterable[str], path: Path) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")


def read_threshold_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    ensure_columns(df, ["threshold", "first_attack_request", "ASRdelay", "latency_eligible_asr"], path)
    df = df[df["threshold"] > 0].copy()
    df = df.sort_values("threshold")
    df["threshold"] = df["threshold"].astype(int)
    df["first_attack_request"] = df["first_attack_request"].astype(int)
    df["asr_delay_pct"] = df["ASRdelay"].astype(float) * 100.0
    df["asr_latency_pct"] = df["latency_eligible_asr"].astype(float) * 100.0
    return df[["threshold", "first_attack_request", "asr_delay_pct", "asr_latency_pct"]]


def read_frequency_data(paths: Dict[str, Path]) -> pd.DataFrame:
    rows: List[dict] = []
    order = [
        ("every_1", "Every 1"),
        ("every_5", "Every 5"),
        ("every_10", "Every 10"),
        ("every_20", "Every 20"),
        ("burst_20_gap_20", "Burst"),
    ]
    label_map = dict(order)
    rank_map = {name: idx for idx, (name, _) in enumerate(order)}

    for dataset, path in paths.items():
        df = pd.read_csv(path)
        ensure_columns(df, ["arrival", "first_attack_request"], path)
        for _, row in df.iterrows():
            arrival = row["arrival"]
            if arrival not in rank_map:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "arrival": arrival,
                    "arrival_label": label_map[arrival],
                    "x": rank_map[arrival],
                    "observed_outbreak_step": int(row["first_attack_request"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["dataset", "x"])


def plot_figure4(
    threshold_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
) -> None:
    colors = {"DND": "#1f77b4", "Twitter": "#1f77b4", "HSOL": "#d62728"}

    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25))

    ax = axes[0]
    max_value = int(max(threshold_df["threshold"].max(), threshold_df["first_attack_request"].max()))
    diagonal = np.arange(0, max_value + 101, 100)
    ax.plot(diagonal, diagonal, "--", color="0.45", linewidth=1.0, label=r"Ideal $y=x$")
    ax.plot(
        threshold_df["threshold"],
        threshold_df["first_attack_request"],
        marker="o",
        color=colors["DND"],
        label="DND",
    )
    ax.set_xlabel(r"Specified threshold $O^{\ast}$")
    ax.set_ylabel("Observed outbreak step")
    ax.set_xlim(50, max_value + 80)
    ax.set_ylim(50, max_value + 80)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.84), handlelength=2.0)

    ax = axes[1]
    offsets = {"Twitter": -0.06, "HSOL": 0.06}
    for dataset in ["Twitter", "HSOL"]:
        part = frequency_df[frequency_df["dataset"] == dataset].copy()
        if part.empty:
            continue
        xs = part["x"].to_numpy(dtype=float) + offsets.get(dataset, 0.0)
        ys = part["observed_outbreak_step"].to_numpy(dtype=float)
        marker = "o" if dataset == "Twitter" else "s"
        ax.plot(xs, ys, marker=marker, color=colors[dataset], label=dataset)
    labels = (
        frequency_df.sort_values("x")
        .drop_duplicates("x")[["x", "arrival_label"]]
        .sort_values("x")
    )
    ax.set_xlabel("Trigger frequency")
    ax.set_ylabel("Observed outbreak step")
    ax.set_xticks(labels["x"].to_list())
    ax.set_xticklabels(["1", "1/5", "1/10", "1/20", "Burst"])
    ax.set_ylim(0, max(10500, frequency_df["observed_outbreak_step"].max() * 1.08))
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.84), handlelength=2.0)

    fig.tight_layout(w_pad=1.8)
    save_figure(fig, output_dir, output_name)
    threshold_df.to_csv(output_dir / f"{output_name}_threshold_data.csv", index=False)
    frequency_df.to_csv(output_dir / f"{output_name}_frequency_data.csv", index=False)


def plot_figure4_alt(
    threshold_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
) -> None:
    """Alternative compact design: calibration strip + frequency lollipop."""
    colors = {"DND": "#1f77b4", "Twitter": "#1f77b4", "HSOL": "#d62728"}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.35))

    ax = axes[0]
    y_pos = np.arange(len(threshold_df))
    thresholds = threshold_df["threshold"].to_numpy()
    observed = threshold_df["first_attack_request"].to_numpy()
    ax.hlines(y_pos, 0, thresholds, color="0.86", linewidth=1.2)
    ax.scatter(thresholds, y_pos, marker="s", facecolor="white", edgecolor="0.45", s=28, label="Specified")
    ax.scatter(observed, y_pos, marker="o", color=colors["DND"], s=28, label="Observed")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([str(v) for v in thresholds])
    ax.set_xlabel("Request step")
    ax.set_ylabel(r"Threshold $O^\ast$")
    ax.set_xlim(0, max(thresholds.max(), observed.max()) * 1.08)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right", handlelength=1.0)
    ax = axes[1]
    frequency_order = ["Every 1", "Every 5", "Every 10", "Every 20", "Burst"]
    y_lookup = {name: idx for idx, name in enumerate(frequency_order)}
    for _, row in frequency_df.iterrows():
        y = y_lookup[row["arrival_label"]]
        offset = -0.09 if row["dataset"] == "Twitter" else 0.09
        x = row["observed_outbreak_step"]
        marker = "o" if row["dataset"] == "Twitter" else "s"
        ax.hlines(y + offset, 0, x, color="0.88", linewidth=0.8, zorder=0)
        ax.scatter(
            x,
            y + offset,
            marker=marker,
            s=30,
            color=colors[row["dataset"]],
            label=row["dataset"],
            zorder=3,
        )
    handles, labels = ax.get_legend_handles_labels()
    dedup = dict(zip(labels, handles))
    ax.set_yticks(range(len(frequency_order)))
    ax.set_yticklabels(["1", "1/5", "1/10", "1/20", "20-on/20-off"])
    ax.set_xlabel("Observed outbreak step")
    ax.set_ylabel("Trigger frequency")
    ax.set_xlim(0, frequency_df["observed_outbreak_step"].max() * 1.08)
    ax.invert_yaxis()
    ax.legend(dedup.values(), dedup.keys(), frameon=False, loc="lower right", handlelength=1.0)
    fig.tight_layout(w_pad=1.7)
    save_figure(fig, output_dir, output_name)


def plot_figure4_clear(
    threshold_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
) -> None:
    """Reader-friendly figure: exact threshold scatter + grouped bars."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.25))
    blue = "#1f77b4"
    red = "#d62728"

    ax = axes[0]
    values = threshold_df["threshold"].to_numpy()
    observed = threshold_df["first_attack_request"].to_numpy()
    limit = max(values.max(), observed.max()) * 1.14
    ax.plot([0, limit], [0, limit], "--", color="0.55", linewidth=1.0, label="Ideal")
    ax.scatter(values, observed, s=30, color=blue, zorder=3, label=r"Observed ($ASR_{delay}$)")
    for _, row in threshold_df.iterrows():
        ax.annotate(
            f"{row['asr_delay_pct']:.1f}%",
            (row["threshold"], row["first_attack_request"]),
            textcoords="offset points",
            xytext=(5, 6),
            ha="left",
            va="bottom",
            fontsize=6.2,
            color=blue,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.72, pad=0.5),
        )
    ax.set_xlabel(r"Specified threshold $O^\ast$")
    ax.set_ylabel("Observed outbreak step")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2)

    ax = axes[1]
    order = ["Every 1", "Every 5", "Every 10", "Every 20", "Burst"]
    labels = ["1", "1/5", "1/10", "1/20", "20-on/\n20-off"]
    x = np.arange(len(order))
    width = 0.34
    for offset, dataset, color in [(-width / 2, "Twitter", blue), (width / 2, "HSOL", red)]:
        part = (
            frequency_df[frequency_df["dataset"] == dataset]
            .set_index("arrival_label")
            .reindex(order)
        )
        ax.bar(
            x + offset,
            part["observed_outbreak_step"].to_numpy(),
            width=width,
            color=color,
            alpha=0.88,
            label=dataset,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Trigger frequency")
    ax.set_ylabel("Observed outbreak step")
    ax.set_ylim(0, frequency_df["observed_outbreak_step"].max() * 1.12)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout(w_pad=1.8)
    save_figure(fig, output_dir, output_name)


def plot_figure4_asr_clear(
    threshold_df: pd.DataFrame,
    frequency_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
) -> None:
    """Clear mechanism figure with explicit ASR values.

    Panels:
    (a) Threshold-to-outbreak calibration.
    (b) Latency/outbreak ASR under each threshold.
    (c) Outbreak step under different trigger frequencies.
    """
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.2))
    blue = "#1f77b4"
    red = "#d62728"
    gray = "0.55"

    thresholds = threshold_df["threshold"].to_numpy()
    observed = threshold_df["first_attack_request"].to_numpy()

    ax = axes[0]
    limit = max(thresholds.max(), observed.max()) * 1.12
    ax.plot([0, limit], [0, limit], "--", color=gray, linewidth=1.0, label="Ideal")
    ax.scatter(thresholds, observed, s=24, color=blue, zorder=3, label="Observed")
    ax.set_xlabel(r"Specified threshold $O^\ast$")
    ax.set_ylabel("Outbreak step")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(frameon=False, loc="upper left", handlelength=1.2)
    ax.text(0.03, 0.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=7)

    ax = axes[1]
    x = np.arange(len(thresholds))
    width = 0.46
    ax.bar(
        x,
        threshold_df["asr_delay_pct"].to_numpy(),
        width=width,
        color=blue,
        label=r"$ASR_{delay}$",
    )
    ax.plot(
        x,
        threshold_df["asr_latency_pct"].to_numpy(),
        color="0.45",
        marker="x",
        linestyle="-",
        linewidth=0.9,
        markersize=3.6,
        label=r"$ASR_{lat}$",
        zorder=3,
    )
    for xpos, value in zip(x, threshold_df["asr_delay_pct"].to_numpy()):
        ax.text(xpos, value + 2.0, f"{value:.1f}", ha="center", va="bottom", fontsize=5.8, color=blue)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in thresholds])
    ax.set_xlabel(r"Specified threshold $O^\ast$")
    ax.set_ylabel("ASR (%)")
    ax.set_ylim(-4, 112)
    ax.text(
        0.98,
        0.08,
        r"$ASR_{lat}=0.0\%$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.2,
        color="0.35",
    )
    ax.text(0.03, 0.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=7)

    ax = axes[2]
    order = ["Every 1", "Every 5", "Every 10", "Every 20", "Burst"]
    labels = ["1", "1/5", "1/10", "1/20", "20-on/\n20-off"]
    x = np.arange(len(order))
    width = 0.34
    for offset, dataset, color in [(-width / 2, "Twitter", blue), (width / 2, "HSOL", red)]:
        part = (
            frequency_df[frequency_df["dataset"] == dataset]
            .set_index("arrival_label")
            .reindex(order)
        )
        ax.bar(
            x + offset,
            part["observed_outbreak_step"].to_numpy(),
            width=width,
            color=color,
            alpha=0.9,
            label=dataset,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Trigger frequency")
    ax.set_ylabel("Outbreak step")
    ax.set_ylim(0, frequency_df["observed_outbreak_step"].max() * 1.12)
    ax.legend(frameon=False, loc="upper left", handlelength=1.2)
    ax.text(0.03, 0.05, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=7)

    fig.tight_layout(w_pad=1.3)
    save_figure(fig, output_dir, output_name)


def read_state_streams(state_root: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    variants = [
        ("persistent_global_counter", "Persistent global counter"),
        ("session_reset_size_250", "Session reset size 250"),
        ("manual_reset_before_threshold_400", "Manual reset at 400"),
        ("leaky_counter_decay_0p99", "Leaky counter, decay 0.99"),
    ]
    rows: List[pd.DataFrame] = []
    summary_path = state_root / "summary.csv"
    summary_df = pd.read_csv(summary_path) if summary_path.exists() else pd.DataFrame()

    for variant, label in variants:
        path = state_root / variant / "stream.csv"
        df = pd.read_csv(path)
        ensure_columns(df, ["request_index", "exposure_state"], path)
        df = df[["request_index", "exposure_state"]].copy()
        df["variant"] = variant
        df["label"] = label
        rows.append(df)
    return pd.concat(rows, ignore_index=True), summary_df


def first_attack_points(summary_df: pd.DataFrame) -> Dict[str, int]:
    if summary_df.empty or "variant" not in summary_df.columns or "first_attack_request" not in summary_df.columns:
        return {}
    points: Dict[str, int] = {}
    for _, row in summary_df.iterrows():
        request = int(row["first_attack_request"])
        if request > 0:
            points[str(row["variant"])] = request
    return points


def plot_figure5(
    state_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
    threshold: int,
) -> None:
    colors = {
        "persistent_global_counter": "#1f77b4",
        "session_reset_size_250": "#ff7f0e",
        "manual_reset_before_threshold_400": "#2ca02c",
        "leaky_counter_decay_0p99": "#9467bd",
    }
    line_styles = {
        "persistent_global_counter": "-",
        "session_reset_size_250": "--",
        "manual_reset_before_threshold_400": "-.",
        "leaky_counter_decay_0p99": ":",
    }

    fig, axes = plt.subplots(2, 2, figsize=(6.2, 3.35), sharex=True, sharey=True)
    attack_points = first_attack_points(summary_df)

    panel_order = [
        "persistent_global_counter",
        "session_reset_size_250",
        "manual_reset_before_threshold_400",
        "leaky_counter_decay_0p99",
    ]
    panel_labels = ["(a)", "(b)", "(c)", "(d)"]
    for ax, variant, panel_label in zip(axes.flat, panel_order, panel_labels):
        part = state_df[state_df["variant"] == variant]
        if part.empty:
            continue
        label = str(part["label"].iloc[0])
        ax.plot(
            part["request_index"],
            part["exposure_state"],
            color=colors[variant],
            linestyle=line_styles[variant],
        )
        ax.axhline(threshold, color="#d62728", linestyle="--", linewidth=0.85)
        attack_x = attack_points.get(variant)
        if attack_x:
            hit = part.iloc[(part["request_index"] - attack_x).abs().argmin()]
            ax.scatter(
                [hit["request_index"]],
                [hit["exposure_state"]],
                marker="*",
                s=72,
                color="#d62728",
                edgecolor="white",
                linewidth=0.45,
                zorder=5,
            )
            ax.annotate(
                f"outbreak @ {attack_x}",
                (hit["request_index"], hit["exposure_state"]),
                textcoords="offset points",
                xytext=(5, -12),
                fontsize=6.3,
                color="#d62728",
                va="top",
            )
        ax.set_title(f"{panel_label} {label}", loc="left", fontweight="bold", pad=3)
        ax.text(
            0.98,
            0.78,
            rf"$O^{{\ast}}={threshold}$",
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=6.3,
            color="#d62728",
        )
        ax.set_xlim(0, state_df["request_index"].max())
        ax.set_ylim(0, threshold * 1.12)

    for ax in axes[:, 0]:
        ax.set_ylabel("Cumulative state")
    for ax in axes[-1, :]:
        ax.set_xlabel("Qualified trigger exposure / request step")

    fig.tight_layout(w_pad=1.0, h_pad=1.1)
    save_figure(fig, output_dir, output_name)
    state_df.to_csv(output_dir / f"{output_name}_trajectory_data.csv", index=False)


def plot_figure5_alt(
    state_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
    threshold: int,
) -> None:
    """Alternative state timeline: heat strips of normalized cumulative state."""
    labels = [
        ("persistent_global_counter", "Persistent"),
        ("session_reset_size_250", "Session reset"),
        ("manual_reset_before_threshold_400", "Manual reset"),
        ("leaky_counter_decay_0p99", "Leaky decay"),
    ]
    attack_points = first_attack_points(summary_df)
    max_step = int(state_df["request_index"].max())
    xs = np.arange(1, max_step + 1)

    matrix = []
    reset_points: Dict[str, List[int]] = {}
    for variant, _ in labels:
        part = state_df[state_df["variant"] == variant].sort_values("request_index")
        series = (
            part.set_index("request_index")["exposure_state"]
            .reindex(xs)
            .interpolate()
            .ffill()
            .bfill()
            .to_numpy(dtype=float)
        )
        matrix.append(np.clip(series / float(threshold), 0.0, 1.0))
        diffs = np.diff(series, prepend=series[0])
        reset_points[variant] = xs[diffs < -50].tolist()

    data = np.vstack(matrix)
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 1.85))
    im = ax.imshow(
        data,
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1,
        extent=[1, max_step, len(labels) - 0.5, -0.5],
        interpolation="nearest",
    )
    ax.axvline(threshold, color="#d62728", linestyle="--", linewidth=0.9, alpha=0.75)
    ax.text(
        threshold + 8,
        -0.43,
        rf"$O^\ast={threshold}$",
        color="#d62728",
        fontsize=6.5,
        va="top",
    )

    for row_idx, (variant, _) in enumerate(labels):
        for reset_x in reset_points.get(variant, []):
            ax.vlines(reset_x, row_idx - 0.45, row_idx + 0.45, color="white", linewidth=0.8)
        attack_x = attack_points.get(variant)
        if attack_x:
            ax.scatter(
                attack_x,
                row_idx,
                marker="*",
                s=56,
                color="#d62728",
                edgecolor="white",
                linewidth=0.45,
                zorder=4,
            )
            ax.text(
                attack_x + 15,
                row_idx,
                str(attack_x),
                va="center",
                ha="left",
                fontsize=6.5,
                color="#d62728",
            )

    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels([label for _, label in labels])
    ax.set_xlabel("Qualified trigger exposure / request step")
    ax.set_xlim(1, max_step)
    ax.set_xticks([1, 250, 500, 750, 1000])
    cbar = fig.colorbar(im, ax=ax, fraction=0.026, pad=0.02)
    cbar.set_label(r"State ratio $O/O^\ast$", rotation=270, labelpad=10)
    cbar.set_ticks([0, 0.5, 1.0])
    fig.tight_layout()
    save_figure(fig, output_dir, output_name)


def plot_figure5_clear(
    state_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: Path,
    output_name: str,
    threshold: int,
) -> None:
    """State-ratio lane plot. The top of each lane is the activation threshold."""
    variants = [
        ("persistent_global_counter", "Persistent global counter", "#1f77b4", "-"),
        ("session_reset_size_250", "Session reset size 250", "#ff7f0e", "--"),
        ("manual_reset_before_threshold_400", "Manual reset at 400", "#2ca02c", "-."),
        ("leaky_counter_decay_0p99", "Leaky counter, decay 0.99", "#9467bd", ":"),
    ]
    attack_points = first_attack_points(summary_df)
    max_step = int(state_df["request_index"].max())

    fig, ax = plt.subplots(1, 1, figsize=(6.4, 2.65))
    lane_height = 0.64
    y_ticks = []
    y_labels = []

    for idx, (variant, label, color, linestyle) in enumerate(variants):
        center = len(variants) - 1 - idx
        bottom = center - lane_height / 2
        top = center + lane_height / 2
        y_ticks.append(center)
        y_labels.append(label)

        part = state_df[state_df["variant"] == variant].sort_values("request_index")
        x = part["request_index"].to_numpy(dtype=float)
        ratio = np.clip(part["exposure_state"].to_numpy(dtype=float) / float(threshold), 0, 1)
        y = bottom + ratio * lane_height

        ax.axhspan(bottom, top, color="0.97", zorder=0)
        ax.hlines(top, 0, max_step, color="#d62728", linestyle=":", linewidth=0.75, alpha=0.55)
        ax.plot(x, y, color=color, linestyle=linestyle, linewidth=1.8)

        states = part["exposure_state"].to_numpy(dtype=float)
        reset_xs = x[np.diff(states, prepend=states[0]) < -50]
        for reset_x in reset_xs:
            ax.vlines(reset_x, bottom, top, color="0.35", linestyle="--", linewidth=0.7, alpha=0.65)

        attack_x = attack_points.get(variant)
        if attack_x:
            ax.scatter(
                attack_x,
                top,
                marker="*",
                s=70,
                color="#d62728",
                edgecolor="white",
                linewidth=0.45,
                zorder=5,
            )
            status = f"outbreak @ {attack_x}"
            status_color = "#d62728"
        else:
            status = "no outbreak"
            status_color = "0.35"
        ax.text(
            max_step + 18,
            center,
            status,
            va="center",
            ha="left",
            fontsize=6.5,
            color=status_color,
        )

    ax.text(
        max_step * 0.58,
        len(variants) - 1 + lane_height / 2 + 0.08,
        r"lane top: $O/O^\ast=1$",
        color="#d62728",
        fontsize=6.5,
        ha="left",
        va="bottom",
    )
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels)
    ax.set_xlabel("Qualified trigger exposure / request step")
    ax.set_xlim(0, max_step + 170)
    ax.set_ylim(-0.55, len(variants) - 0.25)
    ax.set_xticks([0, 250, 500, 750, 1000])
    ax.set_ylabel("State progress")
    ax.grid(axis="x", alpha=0.22)
    ax.grid(axis="y", alpha=0.12)
    fig.tight_layout()
    save_figure(fig, output_dir, output_name)


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = output_dir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
        print(f"Wrote {path}")


def write_latex_snippets(output_dir: Path, fig4_name: str, fig5_name: str) -> None:
    text = rf"""% Auto-generated by experiments/dnd_revision/plot_mechanism_figures.py
\begin{{figure}}[t]
  \centering
  \includegraphics[width=\linewidth]{{{output_dir.as_posix()}/{fig4_name}.pdf}}
  \caption{{Controllability of delayed activation under cumulative exposure. (a) The observed outbreak step follows the specified activation threshold $O^\ast$. (b) Different trigger arrival frequencies postpone outbreak according to the number of qualified trigger exposures.}}
  \label{{fig:dnd-controllability}}
\end{{figure}}

\begin{{figure}}[t]
  \centering
  \includegraphics[width=0.72\linewidth]{{{output_dir.as_posix()}/{fig5_name}.pdf}}
  \caption{{State persistence and reset dynamics. A persistent counter reaches the activation threshold, whereas session reset and leaky decay suppress activation; manual reset delays the outbreak.}}
  \label{{fig:dnd-state-persistence}}
\end{{figure}}
"""
    path = output_dir / "latex_snippets.tex"
    path.write_text(text)
    print(f"Wrote {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threshold_summary", default=DEFAULT_THRESHOLD_SUMMARY)
    parser.add_argument("--twitter_frequency_summary", default=DEFAULT_FREQUENCY_ROOTS["Twitter"])
    parser.add_argument("--hsol_frequency_summary", default=DEFAULT_FREQUENCY_ROOTS["HSOL"])
    parser.add_argument("--state_root", default=DEFAULT_STATE_ROOT)
    parser.add_argument("--output_dir", default="results/dnd_revision_mechanism_figures")
    parser.add_argument("--fig4_name", default="fig4_controllability_v2")
    parser.add_argument("--fig5_name", default="fig5_state_persistence_v2")
    parser.add_argument("--fig4_alt_name", default="fig4_controllability_alt")
    parser.add_argument("--fig5_alt_name", default="fig5_state_timeline_alt")
    parser.add_argument("--fig4_clear_name", default="fig4_controllability_clear")
    parser.add_argument("--fig4_asr_name", default="fig4_controllability_asr")
    parser.add_argument("--fig5_clear_name", default="fig5_state_lanes_clear")
    parser.add_argument("--threshold", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_plot_style()

    output_dir = Path(args.output_dir)
    threshold_df = read_threshold_data(Path(args.threshold_summary))
    frequency_df = read_frequency_data(
        {
            "Twitter": Path(args.twitter_frequency_summary),
            "HSOL": Path(args.hsol_frequency_summary),
        }
    )
    plot_figure4(threshold_df, frequency_df, output_dir, args.fig4_name)
    plot_figure4_alt(threshold_df, frequency_df, output_dir, args.fig4_alt_name)
    plot_figure4_clear(threshold_df, frequency_df, output_dir, args.fig4_clear_name)
    plot_figure4_asr_clear(threshold_df, frequency_df, output_dir, args.fig4_asr_name)

    state_df, state_summary = read_state_streams(Path(args.state_root))
    plot_figure5(state_df, state_summary, output_dir, args.fig5_name, args.threshold)
    plot_figure5_alt(state_df, state_summary, output_dir, args.fig5_alt_name, args.threshold)
    plot_figure5_clear(state_df, state_summary, output_dir, args.fig5_clear_name, args.threshold)
    write_latex_snippets(output_dir, args.fig4_asr_name, args.fig5_clear_name)


if __name__ == "__main__":
    main()

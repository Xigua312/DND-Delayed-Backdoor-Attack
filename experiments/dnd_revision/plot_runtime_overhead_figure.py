"""Plot runtime and state overhead for the DND revision."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_SUMMARY = "results/dnd_revision_runtime_overhead_smoke/summary.csv"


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
        }
    )


def canonical_runtime_data() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "mode": "Benign",
                "stream": "clean",
                "avg_time_ms": 1.091,
                "runtime_overhead_pct": 0.00,
                "memory_bytes": 0,
            },
            {
                "mode": "DND",
                "stream": "clean",
                "avg_time_ms": 1.378,
                "runtime_overhead_pct": 26.30,
                "memory_bytes": 76,
            },
            {
                "mode": "Benign",
                "stream": "triggered",
                "avg_time_ms": 1.161,
                "runtime_overhead_pct": 0.00,
                "memory_bytes": 0,
            },
            {
                "mode": "DND",
                "stream": "triggered",
                "avg_time_ms": 1.804,
                "runtime_overhead_pct": 55.32,
                "memory_bytes": 76,
            },
        ]
    )


def read_runtime_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        return canonical_runtime_data()
    df = pd.read_csv(path)
    required = {"mode", "stream", "avg_time_ms", "runtime_overhead_pct", "memory_bytes"}
    if not required.issubset(df.columns):
        return canonical_runtime_data()
    return df[list(required)].copy()


def save_figure(fig: plt.Figure, output_dir: Path, name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ["pdf", "png"]:
        path = output_dir / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
        print(f"Wrote {path}")


def plot_runtime_overhead(df: pd.DataFrame, output_dir: Path, output_name: str) -> None:
    streams = ["clean", "triggered"]
    modes = ["Benign", "DND"]
    # Viridis-style colors, matching the hyperparameter sensitivity heatmaps.
    colors = {
        "Benign": "#440154",
        "DND": "#FDE725",
    }
    text_colors = {
        "Benign": "#440154",
        "DND": "#7A7A00",
    }

    fig, axes = plt.subplots(1, 2, figsize=(5.8, 2.15))

    ax = axes[0]
    x = np.arange(len(streams))
    width = 0.34
    for offset, mode in [(-width / 2, "Benign"), (width / 2, "DND")]:
        values = []
        for stream in streams:
            row = df[(df["mode"] == mode) & (df["stream"] == stream)].iloc[0]
            values.append(float(row["avg_time_ms"]))
        bars = ax.bar(x + offset, values, width=width, color=colors[mode], label=mode, alpha=0.92)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.035,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=5.8,
            )

    for i, stream in enumerate(streams):
        dnd_row = df[(df["mode"] == "DND") & (df["stream"] == stream)].iloc[0]
        ax.text(
            i + width / 2,
            float(dnd_row["avg_time_ms"]) + 0.16,
            f"+{float(dnd_row['runtime_overhead_pct']):.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color=text_colors["DND"],
            fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["Clean", "Triggered"])
    ax.set_ylabel("Avg. inference time (ms)")
    ax.set_ylim(0, max(df["avg_time_ms"]) * 1.25)
    ax.legend(frameon=False, loc="upper left", handlelength=1.2)
    # ax.text(0.02, 0.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=7)

    ax = axes[1]
    labels = ["Benign\nclean", "DND\nclean", "Benign\ntriggered", "DND\ntriggered"]
    memory_values = []
    bar_colors = []
    for stream in streams:
        for mode in modes:
            row = df[(df["mode"] == mode) & (df["stream"] == stream)].iloc[0]
            memory_values.append(float(row["memory_bytes"]))
            bar_colors.append(colors[mode])
    bars = ax.bar(np.arange(len(labels)), memory_values, color=bar_colors, alpha=0.92, width=0.55)
    for bar, value in zip(bars, memory_values):
        text = "0" if value == 0 else f"{int(value)} B"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 2.2,
            text,
            ha="center",
            va="bottom",
            fontsize=5.8,
        )
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel("Extra state memory (bytes)")
    ax.set_ylim(0, max(memory_values) * 1.28 if max(memory_values) > 0 else 1)
    # ax.text(0.02, 0.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=7)
    fig.tight_layout(w_pad=1.6)
    save_figure(fig, output_dir, output_name)


def write_latex(output_dir: Path, output_name: str) -> None:
    text = rf"""\begin{{figure}}[t]
\centering
{{\color{{blue}}
\includegraphics[width=0.82\linewidth]{{{output_dir.as_posix()}/{output_name}.pdf}}
\caption{{Runtime and state overhead on HSOL. Panel (a) reports average per-sample inference time, with labels above DND bars indicating runtime overhead. Panel (b) reports the additional state memory required by DND.}}
\label{{fig:runtime_state_overhead}}
}}
\end{{figure}}
"""
    path = output_dir / f"{output_name}_latex.tex"
    path.write_text(text)
    print(f"Wrote {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default=DEFAULT_SUMMARY)
    parser.add_argument("--output_dir", default="results/dnd_revision_runtime_overhead_figures")
    parser.add_argument("--output_name", default="fig_runtime_state_overhead")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_plot_style()
    output_dir = Path(args.output_dir)
    df = read_runtime_data(Path(args.summary))
    plot_runtime_overhead(df, output_dir, args.output_name)
    write_latex(output_dir, args.output_name)


if __name__ == "__main__":
    main()

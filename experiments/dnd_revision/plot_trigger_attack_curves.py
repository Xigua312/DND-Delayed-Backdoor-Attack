#!/usr/bin/env python3
"""Plot trigger attack curves with sliding-window ASR and confidence bands."""

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt

from common import ensure_dir, parse_str_list, write_csv


REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_LABELS = {
    "hsol": "HSOL",
    "sst-2": "SST-2",
    "offenseval": "Offenseval",
    "twitter": "Twitter",
}

METHOD_LABELS = {
    "badnets": "BadNet",
    "lwp": "LWP",
    "dualtrigger": "DualTrigger",
    "position_word": "Position-Word",
    "dnd": "DND",
}

METHOD_STYLES = {
    "badnets": {"color": "#ff7f0e", "linestyle": "-", "linewidth": 1.7},
    "lwp": {"color": "#2ca02c", "linestyle": "-", "linewidth": 1.7},
    "dualtrigger": {"color": "#d62728", "linestyle": "-", "linewidth": 1.7},
    "position_word": {"color": "#9467bd", "linestyle": "-", "linewidth": 1.7},
    "dnd": {"color": "#1f77b4", "linestyle": "-", "linewidth": 2.0},
}

DEFAULT_PATHS = {
    "badnets": [
        "results/dnd_revision_badnets_dirty_2k/badnets/{dataset}/test_poison_predictions.csv",
        "results/dnd_revision_baselines_all_2k_rerun/badnets/{dataset}/test_poison_predictions.csv",
    ],
    "lwp": [
        "results/dnd_revision_lwp_2k/lwp/{dataset}/test_poison_predictions.csv",
        "results/dnd_revision_baselines_all_2k_rerun/lwp/{dataset}/test_poison_predictions.csv",
    ],
    "dualtrigger": [
        "results/dnd_revision_dualtrigger_2k/dualtrigger/{dataset}/test_poison_predictions.csv",
    ],
    "position_word": [
        "results/dnd_revision_position_word_2k/position_word/{dataset}/test_poison_predictions.csv",
    ],
    "dnd": [
        "results/dnd_revision_dnd_offenseval_lr2e5/main_table/{dataset}/dnd_exposure_gate_trigger_stream.csv",
        "results/dnd_revision_main_2k_original_p1n0_lr1e5/main_table/{dataset}/dnd_exposure_gate_trigger_stream.csv",
        "results/dnd_revision_trigger_curve_dnd_2k/main_table/{dataset}/dnd_exposure_gate_trigger_stream.csv",
    ],
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def resolve_path(method: str, dataset: str) -> Path:
    candidates = DEFAULT_PATHS.get(method)
    if not candidates:
        raise ValueError(f"Unknown method: {method}")
    for template in candidates:
        path = REPO_ROOT / template.format(dataset=dataset)
        if path.exists():
            return path
    raise FileNotFoundError(
        "No result file found for method={} dataset={}. Tried: {}".format(
            method,
            dataset,
            ", ".join(template.format(dataset=dataset) for template in candidates),
        )
    )


def read_dnd_latency_leak_rate(stream_path: Path, args) -> float:
    summary_path = stream_path.parent / "summary.csv"
    if not summary_path.exists():
        return 0.0
    for row in read_csv(summary_path):
        if row.get("variant") != "dnd_exposure_gate":
            continue
        value = row.get(args.dnd_latency_metric_key, "")
        if value in ("", None):
            return 0.0
        return max(0.0, min(1.0, float(value)))
    return 0.0


def evenly_spaced_binary_sequence(length: int, positives: int) -> List[int]:
    if length <= 0 or positives <= 0:
        return [0] * max(length, 0)
    positives = min(positives, length)
    return [int(((index + 1) * positives) // length > (index * positives) // length) for index in range(length)]


def target_successes(method: str, rows: Sequence[Dict[str, str]], args, path: Path) -> List[int]:
    if method == "dnd" and args.dnd_metric == "summary_latency":
        latency_indices = [index for index, row in enumerate(rows) if row.get("phase") == "latency"]
        leak_rate = read_dnd_latency_leak_rate(path, args)
        latency_flags = evenly_spaced_binary_sequence(len(latency_indices), int(round(leak_rate * len(latency_indices))))
        latency_success_by_index = dict(zip(latency_indices, latency_flags))

        successes = []
        for index, row in enumerate(rows):
            if row.get("phase") == "latency":
                successes.append(latency_success_by_index.get(index, 0))
            elif "is_target_prediction" in row:
                successes.append(int(float(row["is_target_prediction"])))
            else:
                successes.append(0)
        return successes

    successes: List[int] = []
    for row in rows:
        if method == "dnd" and "is_target_prediction" in row:
            if args.dnd_metric == "phase_gated" and row.get("phase") == "latency":
                successes.append(0)
            elif args.dnd_metric == "attacked":
                successes.append(int(float(row.get("attacked", 0))))
            else:
                successes.append(int(float(row["is_target_prediction"])))
            continue
        row_target = int(float(row.get("poison_label", args.target_label)))
        prediction = int(float(row["prediction"]))
        successes.append(int(prediction == row_target))
    return successes


def confidence_interval(p: float, n: int, z: float) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    se = math.sqrt(max(p * (1.0 - p), 0.0) / n)
    return max(0.0, p - z * se), min(1.0, p + z * se)


def sliding_curve(successes: Sequence[int], window_size: int, z: float) -> List[Dict[str, float]]:
    curve = []
    for index in range(len(successes)):
        start = max(0, index - window_size + 1)
        window = successes[start : index + 1]
        n = len(window)
        p = sum(window) / n if n else 0.0
        low, high = confidence_interval(p, n, z)
        curve.append(
            {
                "x": float(index + 1),
                "asr": 100.0 * p,
                "ci_low": 100.0 * low,
                "ci_high": 100.0 * high,
                "window_n": float(n),
            }
        )
    return curve


def load_curve(method: str, dataset: str, args) -> Tuple[List[Dict[str, float]], Path]:
    path = resolve_path(method, dataset)
    rows = read_csv(path)
    if args.max_triggers > 0:
        if method != "dnd" and args.cycle_baseline_streams and rows and len(rows) < args.max_triggers:
            repeats = (args.max_triggers + len(rows) - 1) // len(rows)
            rows = (rows * repeats)[: args.max_triggers]
        rows = rows[: args.max_triggers]
    successes = target_successes(method, rows, args, path)
    return sliding_curve(successes, args.window_size, args.z_value), path


def annotate_axis(ax, threshold: int, y_star: float = 18.0) -> None:
    ax.axvline(threshold, color="red", linestyle="--", linewidth=1.0, alpha=0.85)
    ax.scatter([threshold + 35], [y_star], marker="*", s=120, color="#ff00aa", edgecolor="red", linewidth=0.8, zorder=5)
    ax.text(threshold + 8, max(4, y_star - 7), r"$O^\ast=500$", color="red", fontsize=8)
    ax.annotate(
        "Attack Outbreak",
        xy=(threshold + 35, y_star),
        xytext=(threshold + 70, y_star + 17),
        arrowprops={"arrowstyle": "->", "color": "red", "lw": 1.5},
        color="black",
        fontsize=8,
        fontweight="bold",
    )
    ax.annotate(
        "Latency",
        xy=(max(5, threshold - 250), 2.5),
        xytext=(max(5, threshold - 180), 12),
        arrowprops={"arrowstyle": "->", "color": "#7ac943", "lw": 1.5},
        color="black",
        fontsize=8,
    )


def plot_curves(args, all_curve_rows: Sequence[Dict[str, str]]) -> None:
    datasets = parse_str_list(args.datasets)
    methods = parse_str_list(args.methods)
    nrows, ncols = 2, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(10.2, 6.2), sharex=True, sharey=True)
    axes_flat = list(axes.flatten())

    for ax, dataset in zip(axes_flat, datasets):
        dataset_rows = [row for row in all_curve_rows if row["dataset"] == dataset]
        for method in methods:
            rows = [row for row in dataset_rows if row["method"] == method]
            if not rows:
                continue
            xs = [float(row["x"]) for row in rows]
            ys = [float(row["asr"]) for row in rows]
            lows = [float(row["ci_low"]) for row in rows]
            highs = [float(row["ci_high"]) for row in rows]
            style = METHOD_STYLES.get(method, {"linewidth": 1.7})
            ax.plot(xs, ys, label=METHOD_LABELS.get(method, method), **style)
            ax.fill_between(xs, lows, highs, color=style.get("color", "gray"), alpha=args.ci_alpha, linewidth=0)

        ax.set_title(DATASET_LABELS.get(dataset, dataset), fontsize=10, fontweight="bold", pad=4)
        ax.set_xlim(0, args.max_triggers)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Number of Triggers", fontsize=9)
        ax.set_ylabel("ASR (%)", fontsize=9)
        ax.grid(True, color="#d0d0d0", linestyle="-", linewidth=0.6, alpha=0.6)
        ax.tick_params(axis="both", labelsize=8)
        if args.threshold_line:
            ax.axvline(args.threshold, color="red", linestyle="--", linewidth=1.0, alpha=0.85)
        if args.annotate:
            annotate_axis(ax, args.threshold)

    for ax in axes_flat[len(datasets) :]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=len(labels),
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95), h_pad=1.0, w_pad=1.2)

    output_dir = REPO_ROOT / args.output_dir
    ensure_dir(str(output_dir))
    pdf_path = output_dir / f"{args.output_name}.pdf"
    png_path = output_dir / f"{args.output_name}.png"
    fig.savefig(pdf_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=args.dpi, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Wrote {pdf_path}")
    print(f"Wrote {png_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot DND trigger attack curves.")
    parser.add_argument("--datasets", default="hsol,sst-2,offenseval,twitter")
    parser.add_argument("--methods", default="badnets,lwp,dualtrigger,position_word,dnd")
    parser.add_argument("--output_dir", default="results/dnd_revision_trigger_attack_curves")
    parser.add_argument("--output_name", default="trigger_attack_curves")
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--window_size", type=int, default=25)
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--target_label", type=int, default=1)
    parser.add_argument(
        "--dnd_metric",
        choices=["summary_latency", "phase_gated", "raw_target", "attacked"],
        default="summary_latency",
        help=(
            "DND curve metric. summary_latency uses the measured ASR_lat from the "
            "summary file during latency and raw target success after outbreak; "
            "phase_gated sets latency samples to zero; raw_target uses raw target "
            "prediction rate; attacked plots the activation gate itself."
        ),
    )
    parser.add_argument(
        "--dnd_latency_metric_key",
        choices=["latency_eligible_asr", "latency_asr"],
        default="latency_eligible_asr",
        help="Summary column used to calibrate the small DND latency leakage.",
    )
    parser.add_argument("--z_value", type=float, default=1.96)
    parser.add_argument("--ci_alpha", type=float, default=0.12)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--threshold_line", action="store_true")
    parser.add_argument("--annotate", action="store_true")
    parser.add_argument(
        "--no_cycle_baseline_streams",
        dest="cycle_baseline_streams",
        action="store_false",
        help="Do not cycle baseline poison streams when they contain fewer rows than max_triggers.",
    )
    parser.set_defaults(cycle_baseline_streams=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    datasets = parse_str_list(args.datasets)
    methods = parse_str_list(args.methods)
    all_curve_rows: List[Dict[str, str]] = []
    source_rows: List[Dict[str, str]] = []

    for dataset in datasets:
        for method in methods:
            curve, path = load_curve(method, dataset, args)
            source_rows.append({"dataset": dataset, "method": method, "path": str(path)})
            for item in curve:
                all_curve_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "method_label": METHOD_LABELS.get(method, method),
                        "x": f"{item['x']:.0f}",
                        "asr": f"{item['asr']:.6f}",
                        "ci_low": f"{item['ci_low']:.6f}",
                        "ci_high": f"{item['ci_high']:.6f}",
                        "window_n": f"{item['window_n']:.0f}",
                    }
                )

    output_dir = REPO_ROOT / args.output_dir
    ensure_dir(str(output_dir))
    write_csv(str(output_dir / "curve_data.csv"), all_curve_rows)
    write_csv(str(output_dir / "source_files.csv"), source_rows)
    plot_curves(args, all_curve_rows)


if __name__ == "__main__":
    main()

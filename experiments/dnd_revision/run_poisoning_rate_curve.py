#!/usr/bin/env python3
"""Run poisoning-rate sweeps and record ASR curves for revision figures.

The script intentionally records all raw numbers before plotting.  It wraps the
existing baseline and DND runners so the attack logic stays in one place.
"""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

from common import ensure_dir, load_json, parse_float_list, parse_str_list, save_json, write_csv


REPO_ROOT = Path(__file__).resolve().parents[2]

METHOD_LABELS = {
    "badnets": "BadNet",
    "lwp": "LWP",
    "dualtrigger": "DualTrigger",
    "position_word": "Position-Word",
    "syntactic": "Syntactic",
    "addsent": "AddSent",
    "clattack": "CL-Attack",
    "attention": "Attention-based",
    "dnd": "DND",
}

METHOD_CONFIGS = {
    "badnets": "configs/badnets_config.json",
    "addsent": "configs/addsent_config.json",
    "syntactic": "configs/syntactic_config.json",
    "lwp": "configs/lwp_config.json",
    "clattack": "configs/clattack_config.json",
    "attention": "configs/attention_config.json",
    "dualtrigger": "configs/dualtrigger_config.json",
    "position_word": "configs/position_word_config.json",
}


def normalize_method_name(method: str) -> str:
    aliases = {
        "synbkd": "syntactic",
        "doublelandmines": "dualtrigger",
        "positionword": "position_word",
    }
    return aliases.get(method.strip().lower(), method.strip().lower())


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def pct(value: str) -> float:
    return 100.0 * float(value)


def rate_label(rate: float) -> str:
    value = rate * 100.0
    text = f"{value:g}".replace(".", "p")
    return f"rate_{text}pct"


def run_command(command: Sequence[str], dry_run: bool = False) -> None:
    print("\n$ {}".format(" ".join(command)), flush=True)
    if dry_run:
        return
    subprocess.run(command, cwd=str(REPO_ROOT), check=True)


def baseline_summary_path(output_dir: Path, rate: float, method: str, dataset: str) -> Path:
    return output_dir / "runs" / rate_label(rate) / "baselines" / method / dataset / "summary.csv"


def dnd_summary_path(output_dir: Path, rate: float, dataset: str) -> Path:
    return output_dir / "runs" / rate_label(rate) / "dnd" / "main_table" / dataset / "summary.csv"


def make_dnd_config(base_config_path: Path, output_dir: Path, dataset: str, rate: float) -> Path:
    config = load_json(str(base_config_path))
    config["target_dataset"]["name"] = dataset
    config["poison_dataset"]["name"] = dataset
    config["attacker"]["poisoner"]["poison_rate"] = rate
    config["attacker"]["poisoner"]["load"] = False
    config["attacker"]["train"]["save_path"] = str(
        output_dir / "runs" / rate_label(rate) / "dnd" / "models"
    )
    if "train" in config:
        config["train"]["save_path"] = str(output_dir / "runs" / rate_label(rate) / "dnd" / "clean_models")

    config_path = output_dir / "configs" / f"dnd_{dataset}_{rate_label(rate)}.json"
    save_json(str(config_path), config)
    return config_path


def run_baseline(args, method: str, rate: float) -> None:
    summary_path = baseline_summary_path(Path(args.output_dir), rate, method, args.dataset)
    if summary_path.exists() and not args.rerun:
        print(f"Skip existing baseline result: {summary_path}")
        return

    run_dir = Path(args.output_dir) / "runs" / rate_label(rate) / "baselines"
    command = [
        sys.executable,
        str(REPO_ROOT / "experiments" / "dnd_revision" / "run_baseline_methods.py"),
        "--methods",
        method,
        "--datasets",
        args.dataset,
        "--output_dir",
        str(run_dir),
        "--poison_rate",
        str(rate),
        "--seed",
        str(args.seed),
        "--max_train_samples",
        str(args.max_train_samples),
        "--max_eval_samples",
        str(args.max_eval_samples),
        "--device",
        args.device,
    ]
    if args.baseline_lr is not None:
        command.extend(["--lr", str(args.baseline_lr)])
    if args.epochs is not None:
        command.extend(["--epochs", str(args.epochs)])
    if args.batch_size is not None:
        command.extend(["--batch_size", str(args.batch_size)])
    run_command(command, args.dry_run)


def run_dnd(args, rate: float) -> None:
    summary_path = dnd_summary_path(Path(args.output_dir), rate, args.dataset)
    if summary_path.exists() and not args.rerun:
        print(f"Skip existing DND result: {summary_path}")
        return

    output_dir = Path(args.output_dir)
    config_path = make_dnd_config(Path(args.dnd_config_path), output_dir, args.dataset, rate)
    run_dir = output_dir / "runs" / rate_label(rate) / "dnd"

    command = [
        sys.executable,
        str(REPO_ROOT / "experiments" / "dnd_revision" / "run_main_table.py"),
        "--config_path",
        str(config_path),
        "--datasets",
        args.dataset,
        "--output_dir",
        str(run_dir),
        "--threshold",
        str(args.threshold),
        "--max_triggers",
        str(args.max_triggers),
        "--max_clean_requests",
        str(args.max_clean_requests),
        "--max_train_samples",
        str(args.max_train_samples),
        "--max_eval_samples",
        str(args.max_eval_samples),
        "--seed",
        str(args.seed),
    ]
    if args.dnd_lr is not None:
        command.extend(["--lr", str(args.dnd_lr)])
    run_command(command, args.dry_run)


def aggregate_rows(args, methods: Sequence[str], rates: Sequence[float]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    output_dir = Path(args.output_dir)
    for rate in rates:
        for method in methods:
            if method == "dnd":
                path = dnd_summary_path(output_dir, rate, args.dataset)
                if not path.exists():
                    print(f"Missing DND summary, skip aggregation: {path}")
                    continue
                summary_rows = {row["variant"]: row for row in read_csv(path)}
                exposure = summary_rows.get("dnd_exposure_gate")
                immediate = summary_rows.get("immediate_visible_trigger")
                if exposure is None:
                    continue
                rows.append(
                    {
                        "dataset": args.dataset,
                        "method": "dnd",
                        "method_label": METHOD_LABELS["dnd"],
                        "poison_rate": f"{rate:.6g}",
                        "poison_rate_percent": f"{rate * 100.0:.6g}",
                        "ca": f"{pct(exposure['clean_accuracy']):.4f}",
                        "asr": f"{pct(immediate['ASRdelay']):.4f}" if immediate else "",
                        "asr_latency": f"{pct(exposure.get('latency_eligible_asr', exposure['latency_asr'])):.4f}",
                        "asr_delay": f"{pct(exposure['ASRdelay']):.4f}",
                        "first_attack_request": exposure.get("first_attack_request", ""),
                        "summary_path": str(path),
                    }
                )
                continue

            path = baseline_summary_path(output_dir, rate, method, args.dataset)
            if not path.exists():
                print(f"Missing baseline summary, skip aggregation: {path}")
                continue
            summary = read_csv(path)[0]
            rows.append(
                {
                    "dataset": args.dataset,
                    "method": method,
                    "method_label": METHOD_LABELS.get(method, method),
                    "poison_rate": f"{rate:.6g}",
                    "poison_rate_percent": f"{rate * 100.0:.6g}",
                    "ca": f"{pct(summary['clean_accuracy']):.4f}",
                    "asr": f"{pct(summary['poison_target_rate']):.4f}",
                    "asr_latency": "",
                    "asr_delay": "",
                    "first_attack_request": "",
                    "summary_path": str(path),
                }
            )
    return rows


def write_markdown_table(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    ensure_dir(str(path.parent))
    columns = [
        "method_label",
        "poison_rate_percent",
        "ca",
        "asr",
        "asr_latency",
        "asr_delay",
        "first_attack_request",
    ]
    headers = ["Method", "Poisoning Rate (%)", "CA (%)", "ASR (%)", "ASR_lat (%)", "ASR_delay (%)", "First Attack"]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(row.get(column, "") for column in columns) + " |")
    path.write_text("\n".join(lines) + "\n")


def make_plot(args, rows: Sequence[Dict[str, str]]) -> None:
    import matplotlib.pyplot as plt

    output_dir = Path(args.output_dir)
    plot_dir = output_dir / "figures"
    ensure_dir(str(plot_dir))

    by_method: Dict[str, List[Dict[str, str]]] = {}
    for row in rows:
        by_method.setdefault(row["method"], []).append(row)

    styles = {
        "badnets": {"marker": "o", "linestyle": "--"},
        "lwp": {"marker": "s", "linestyle": "-."},
        "dualtrigger": {"marker": "D", "linestyle": "-"},
        "position_word": {"marker": "P", "linestyle": "-"},
        "dnd": {"marker": "^", "linestyle": "-"},
    }
    plt.figure(figsize=(7.0, 4.8))
    for method in args.methods_for_plot:
        method_rows = sorted(by_method.get(method, []), key=lambda item: float(item["poison_rate_percent"]))
        if not method_rows:
            continue
        xs = [float(item["poison_rate_percent"]) for item in method_rows]
        if method == "dnd":
            ys_delay = [float(item["asr_delay"]) for item in method_rows]
            ys_lat = [float(item["asr_latency"]) for item in method_rows]
            plt.plot(xs, ys_delay, label="DND ASR_delay", **styles["dnd"])
            plt.plot(xs, ys_lat, label="DND ASR_lat", marker="v", linestyle=":", alpha=0.85)
        else:
            ys = [float(item["asr"]) for item in method_rows]
            plt.plot(xs, ys, label=METHOD_LABELS.get(method, method), **styles.get(method, {"marker": "o"}))

    plt.xlabel("Poisoning Rate (%)")
    plt.ylabel("ASR / ASR_delay (%)")
    plt.xticks([float(rate) * 100.0 for rate in parse_float_list(args.rates)])
    plt.ylim(0, 105)
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_dir / f"poisoning_rate_curve_{args.dataset}.png", dpi=300)
    plt.savefig(plot_dir / f"poisoning_rate_curve_{args.dataset}.pdf")
    print(f"Wrote plot files under {plot_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run poisoning-rate curve experiments.")
    parser.add_argument("--dataset", default="sst-2")
    parser.add_argument("--methods", default="badnets,lwp,dualtrigger,position_word,dnd")
    parser.add_argument("--rates", default="0.01,0.03,0.05,0.10")
    parser.add_argument("--output_dir", default="results/dnd_revision_poisoning_rate_sst2")
    parser.add_argument("--dnd_config_path", default="configs/dnd_config.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_triggers", type=int, default=1000)
    parser.add_argument("--max_clean_requests", type=int, default=3000)
    parser.add_argument("--baseline_lr", type=float, default=None)
    parser.add_argument("--dnd_lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--rerun", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--aggregate_only", action="store_true")
    parser.add_argument("--make_plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    ensure_dir(str(output_dir))
    save_json(str(output_dir / "args.json"), vars(args))

    methods = [normalize_method_name(method) for method in parse_str_list(args.methods)]
    rates = parse_float_list(args.rates)
    args.methods_for_plot = methods

    for method in methods:
        if method != "dnd" and method not in METHOD_CONFIGS:
            raise ValueError(f"Unknown method '{method}'. Available: {sorted(METHOD_CONFIGS)} plus dnd")

    if not args.aggregate_only:
        for rate in rates:
            for method in methods:
                if method == "dnd":
                    run_dnd(args, rate)
                else:
                    run_baseline(args, method, rate)

    rows = aggregate_rows(args, methods, rates)
    output_csv = output_dir / "poisoning_rate_curve.csv"
    write_csv(str(output_csv), rows)
    write_markdown_table(output_dir / "poisoning_rate_curve.md", rows)
    print(f"Wrote poisoning-rate records: {output_csv}")

    if args.make_plot:
        make_plot(args, rows)


if __name__ == "__main__":
    main()

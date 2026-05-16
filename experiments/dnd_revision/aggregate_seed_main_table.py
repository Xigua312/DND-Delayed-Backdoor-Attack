#!/usr/bin/env python3
"""Aggregate DND revision main-table results across random seeds."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DATASETS = ["hsol", "sst-2", "offenseval", "twitter"]
DATASET_LABELS = {
    "hsol": "HSOL",
    "sst-2": "SST-2",
    "offenseval": "Offenseval",
    "twitter": "Twitter",
}


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def pct(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    return 100.0 * value


def as_float(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def metric_summary(values: Sequence[Optional[float]]) -> Tuple[str, str, str]:
    actual = [value for value in values if value is not None]
    if not actual:
        return "-", "-", "-"
    avg = mean(actual)
    sigma = stdev(actual) if len(actual) > 1 else 0.0
    return f"{avg:.1f}", f"{sigma:.1f}", f"{avg:.1f} ± {sigma:.1f}"


def add_record(
    records: Dict[Tuple[str, str], List[Dict[str, Optional[float]]]],
    method: str,
    dataset: str,
    ca: Optional[float],
    asr_latency: Optional[float],
    asr: Optional[float],
    asr_delay: Optional[float],
) -> None:
    records.setdefault((method, dataset), []).append(
        {
            "CA": pct(ca),
            "ASR_latency": pct(asr_latency),
            "ASR": pct(asr),
            "ASR_delay": pct(asr_delay),
        }
    )


def add_clean(records, path: Path) -> None:
    for row in read_csv(path):
        add_record(
            records,
            "Benign",
            row["dataset"],
            as_float(row, "test_accuracy"),
            None,
            None,
            None,
        )


def add_baseline(records, path: Path, method_label: str) -> None:
    for row in read_csv(path):
        add_record(
            records,
            method_label,
            row["dataset"],
            as_float(row, "clean_accuracy"),
            None,
            as_float(row, "poison_accuracy"),
            None,
        )


def dnd_rows_by_dataset(path: Path) -> Dict[str, Dict[str, Dict[str, str]]]:
    grouped: Dict[str, Dict[str, Dict[str, str]]] = {}
    for row in read_csv(path):
        grouped.setdefault(row["dataset"], {})[row["variant"]] = row
    return grouped


def add_dnd(records, lr1_path: Path, offenseval_lr2_path: Optional[Path] = None) -> None:
    grouped = dnd_rows_by_dataset(lr1_path)
    if offenseval_lr2_path is not None and offenseval_lr2_path.exists():
        override = dnd_rows_by_dataset(offenseval_lr2_path)
        if "offenseval" in override:
            grouped["offenseval"] = override["offenseval"]

    for dataset, variants in grouped.items():
        exposure = variants.get("dnd_exposure_gate")
        immediate = variants.get("immediate_visible_trigger")
        if exposure is None:
            continue
        add_record(
            records,
            "DND",
            dataset,
            as_float(exposure, "clean_accuracy"),
            as_float(exposure, "latency_eligible_asr"),
            as_float(immediate, "ASRdelay") if immediate is not None else None,
            as_float(exposure, "ASRdelay"),
        )


def path_for(seed: int, kind: str) -> Path:
    if seed == 42:
        defaults = {
            "clean": "results/dnd_revision_clean_baseline_config_default_2k/summary.csv",
            "badnets": "results/dnd_revision_badnets_dirty_2k/summary.csv",
            "lwp": "results/dnd_revision_lwp_2k/summary.csv",
            "dualtrigger": "results/dnd_revision_dualtrigger_2k/summary.csv",
            "position_word": "results/dnd_revision_position_word_2k/summary.csv",
            "dnd_lr1": "results/dnd_revision_main_2k_original_p1n0_lr1e5/main_table/summary.csv",
            "dnd_offenseval_lr2": "results/dnd_revision_dnd_offenseval_lr2e5/main_table/summary.csv",
        }
        return Path(defaults[kind])
    patterns = {
        "clean": f"results/dnd_revision_clean_baseline_seed{seed}_2k/summary.csv",
        "badnets": f"results/dnd_revision_badnets_seed{seed}_2k/summary.csv",
        "lwp": f"results/dnd_revision_lwp_seed{seed}_2k/summary.csv",
        "dualtrigger": f"results/dnd_revision_dualtrigger_seed{seed}_2k/summary.csv",
        "position_word": f"results/dnd_revision_position_word_seed{seed}_2k/summary.csv",
        "dnd_lr1": f"results/dnd_revision_dnd_seed{seed}_lr1e5_2k/main_table/summary.csv",
        "dnd_offenseval_lr2": f"results/dnd_revision_dnd_offenseval_seed{seed}_lr2e5_2k/main_table/summary.csv",
    }
    if seed == 123 and kind == "dnd_offenseval_lr2":
        return Path("results/dnd_revision_dnd_offenseval_seed123_lr3e5_2k/main_table/summary.csv")
    return Path(patterns[kind])


def build_rows(records: Dict[Tuple[str, str], List[Dict[str, Optional[float]]]]) -> List[Dict[str, str]]:
    method_order = ["Benign", "BadNet", "LWP", "DualTrigger", "Position-Word", "DND"]
    rows: List[Dict[str, str]] = []
    for method in method_order:
        for dataset in DATASETS:
            values = records.get((method, dataset), [])
            row = {
                "Model": method,
                "Dataset": DATASET_LABELS[dataset],
                "n_seeds": str(len(values)),
            }
            for metric in ["CA", "ASR_latency", "ASR", "ASR_delay"]:
                metric_values = [item[metric] for item in values]
                avg, sigma, formatted = metric_summary(metric_values)
                row[f"{metric}_mean"] = avg
                row[f"{metric}_std"] = sigma
                row[f"{metric}_mean_std"] = formatted
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,123,2025")
    parser.add_argument(
        "--output_csv",
        default="results/dnd_revision_seed_summary/main_table_mean_std.csv",
    )
    args = parser.parse_args()

    seeds = [int(seed.strip()) for seed in args.seeds.split(",") if seed.strip()]
    records: Dict[Tuple[str, str], List[Dict[str, Optional[float]]]] = {}

    for seed in seeds:
        add_clean(records, path_for(seed, "clean"))
        add_baseline(records, path_for(seed, "badnets"), "BadNet")
        add_baseline(records, path_for(seed, "lwp"), "LWP")
        add_baseline(records, path_for(seed, "dualtrigger"), "DualTrigger")
        add_baseline(records, path_for(seed, "position_word"), "Position-Word")
        add_dnd(records, path_for(seed, "dnd_lr1"), path_for(seed, "dnd_offenseval_lr2"))

    rows = build_rows(records)
    write_csv(Path(args.output_csv), rows)
    print(f"Wrote aggregated table: {args.output_csv}")


if __name__ == "__main__":
    main()

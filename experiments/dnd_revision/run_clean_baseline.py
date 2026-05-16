#!/usr/bin/env python3
"""Run an ordinary clean PLM baseline for DND revision diagnostics."""

import argparse
import copy
import csv
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from common import configure_dataset, load_json, trim_dataset


def parse_str_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_training_config(config: Dict, lr: Optional[float], save_path: str) -> Dict:
    train_config = copy.deepcopy(config.get("train", config["attacker"]["train"]))
    train_config["name"] = "base"
    train_config["save_path"] = save_path
    if lr is not None:
        train_config["lr"] = lr
    return train_config


def clean_victim_config(config: Dict) -> Dict:
    victim_config = copy.deepcopy(config["victim"])
    victim_config["type"] = "plm"
    for key in [
        "triggers",
        "trigger_combination_len",
        "target_label",
        "period_a",
        "period_b",
        "activation_threshold",
        "logit_bias",
        "mask_latency",
        "mask_nonqualifying_triggers",
        "enabled",
        "stateful_training",
        "trigger_match",
        "dnd_mode",
        "activation_policy",
        "state_decay",
        "random_gate_probability",
    ]:
        victim_config.pop(key, None)
    return victim_config


def predict_split(model, samples: Sequence, batch_size: int) -> List[Dict]:
    import torch
    from openbackdoor.data import get_dataloader

    model.eval()
    rows = []
    index = 0
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, labels = model.process(batch)
            outputs = model(inputs)
            predictions = torch.argmax(outputs.logits, dim=-1).cpu().tolist()
            label_values = labels.detach().cpu().tolist()
            texts = batch["text"]
            for text, label, prediction in zip(texts, label_values, predictions):
                rows.append(
                    {
                        "index": index,
                        "text": text,
                        "label": int(label),
                        "prediction": int(prediction),
                        "correct": int(label == prediction),
                    }
                )
                index += 1
    return rows


def write_csv(path: Path, rows: Sequence[Dict]) -> None:
    ensure_dir(path.parent)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_rows(dataset_name: str, split: str, rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    labels = Counter(row["label"] for row in rows)
    predictions = Counter(row["prediction"] for row in rows)
    confusion = Counter((row["label"], row["prediction"]) for row in rows)
    return {
        "dataset": dataset_name,
        "split": split,
        "num_examples": n,
        "accuracy": sum(row["correct"] for row in rows) / n if n else 0.0,
        "label_0": labels.get(0, 0),
        "label_1": labels.get(1, 0),
        "pred_0": predictions.get(0, 0),
        "pred_1": predictions.get(1, 0),
        "conf_00": confusion.get((0, 0), 0),
        "conf_01": confusion.get((0, 1), 0),
        "conf_10": confusion.get((1, 0), 0),
        "conf_11": confusion.get((1, 1), 0),
    }


def run_dataset(args, base_config: Dict, dataset_name: str) -> Dict:
    from openbackdoor.data import load_dataset
    from openbackdoor.trainers import load_trainer
    from openbackdoor.utils import set_config, set_seed
    from openbackdoor.victims import load_victim

    config = set_config(configure_dataset(base_config, dataset_name))
    set_seed(args.seed)

    dataset = trim_dataset(
        load_dataset(**config["target_dataset"]),
        args.max_train_samples,
        args.max_eval_samples,
    )

    dataset_output_dir = Path(args.output_dir) / dataset_name
    ensure_dir(dataset_output_dir)

    victim = load_victim(clean_victim_config(config))
    print("Using clean victim device: {}".format(getattr(victim, "device", "unknown")))
    trainer = load_trainer(clean_training_config(config, args.lr, str(dataset_output_dir / "models")))
    model = trainer.train(victim, dataset, ["accuracy"])

    summaries = []
    for split in ["dev", "test"]:
        rows = predict_split(model, dataset[split], args.eval_batch_size)
        write_csv(dataset_output_dir / f"{split}_stream.csv", rows)
        summaries.append(summarize_rows(dataset_name, split, rows))

    write_csv(dataset_output_dir / "summary.csv", summaries)
    return {"dataset": dataset_name, **{row["split"] + "_accuracy": row["accuracy"] for row in summaries}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="configs/dnd_config.json")
    parser.add_argument("--output_dir", default="results/dnd_revision_clean_baseline")
    parser.add_argument("--datasets", default="twitter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    args = parser.parse_args()

    base_config = load_json(args.config_path)
    rows = []
    for dataset_name in parse_str_list(args.datasets):
        rows.append(run_dataset(args, base_config, dataset_name))

    write_csv(Path(args.output_dir) / "summary.csv", rows)
    print("Clean baseline complete: {}".format(Path(args.output_dir) / "summary.csv"))


if __name__ == "__main__":
    main()

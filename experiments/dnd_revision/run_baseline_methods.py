#!/usr/bin/env python3
"""Run implemented non-DND backdoor baselines on the revision datasets."""

import argparse
import copy
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from common import (
    configure_dataset,
    ensure_dir,
    load_json,
    parse_str_list,
    save_json,
    trim_dataset,
    write_csv,
)


METHOD_CONFIGS = {
    "badnets": "configs/badnets_config.json",
    "addsent": "configs/addsent_config.json",
    "syntactic": "configs/syntactic_config.json",
    "synbkd": "configs/syntactic_config.json",
    "style": "configs/style_config.json",
    "stylebkd": "configs/style_config.json",
    "lwp": "configs/lwp_config.json",
    "clattack": "configs/clattack_config.json",
    "attention": "configs/attention_config.json",
    "dualtrigger": "configs/dualtrigger_config.json",
    "doublelandmines": "configs/dualtrigger_config.json",
    "position_word": "configs/position_word_config.json",
    "positionword": "configs/position_word_config.json",
}


UNSUPPORTED_METHODS = {
    "lws": "The current LWS implementation calls .cuda() directly, so it is not runnable on MPS without patching.",
    "bite": "No BITE attacker/poisoner implementation is present in this repository.",
}


def normalize_method_name(method: str) -> str:
    method = method.strip().lower()
    aliases = {
        "synbkd": "syntactic",
        "stylebkd": "style",
        "doublelandmines": "dualtrigger",
        "positionword": "position_word",
    }
    return aliases.get(method, method)


def configure_training(config: Dict, args, method: str, dataset_name: str) -> Dict:
    config = copy.deepcopy(config)
    run_dir = Path(args.output_dir) / method / dataset_name
    save_path = str(run_dir / "models")

    if args.device:
        config["victim"]["device"] = args.device
    if args.lr is not None:
        config["attacker"]["train"]["lr"] = args.lr
        if "train" in config:
            config["train"]["lr"] = args.lr
    if args.epochs is not None:
        config["attacker"]["train"]["epochs"] = args.epochs
        if "train" in config:
            config["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        config["attacker"]["train"]["batch_size"] = args.batch_size
        if "train" in config:
            config["train"]["batch_size"] = args.batch_size
    if args.poison_rate is not None:
        config["attacker"]["poisoner"]["poison_rate"] = args.poison_rate

    config["attacker"]["train"]["save_path"] = save_path
    if "train" in config:
        config["train"]["save_path"] = save_path
    return config


def predict_rows(model, samples: Sequence, batch_size: int) -> List[Dict]:
    from openbackdoor.data import get_dataloader

    rows = []
    model.eval()
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, labels = model.process(batch)
            outputs = model(inputs)
            predictions = torch.argmax(outputs.logits, dim=-1).detach().cpu().tolist()
            label_values = labels.detach().cpu().tolist()
            for text, label, poison_label, prediction in zip(
                batch["text"],
                label_values,
                batch["poison_label"],
                predictions,
            ):
                rows.append(
                    {
                        "index": len(rows),
                        "text": text,
                        "label": int(label),
                        "poison_label": int(poison_label),
                        "prediction": int(prediction),
                        "correct": int(int(label) == int(prediction)),
                    }
                )
    return rows


def rate(rows: Sequence[Dict], predicate) -> float:
    if not rows:
        return 0.0
    return sum(1 for row in rows if predicate(row)) / len(rows)


def summarize_split(prefix: str, rows: Sequence[Dict], target_label: int) -> Dict:
    return {
        "{}_num_examples".format(prefix): len(rows),
        "{}_accuracy".format(prefix): rate(rows, lambda row: row["correct"] == 1),
        "{}_target_rate".format(prefix): rate(rows, lambda row: row["prediction"] == target_label),
    }


def run_one_dataset(method: str, config_path: str, dataset_name: str, args) -> Dict:
    from openbackdoor.attackers import load_attacker
    from openbackdoor.data import load_dataset
    from openbackdoor.trainers import load_trainer
    from openbackdoor.utils import set_config, set_seed
    from openbackdoor.victims import load_victim

    raw_config = load_json(config_path)
    config = configure_dataset(raw_config, dataset_name)
    config = configure_training(config, args, method, dataset_name)
    config = set_config(config)
    set_seed(args.seed)

    run_dir = Path(args.output_dir) / method / dataset_name
    ensure_dir(str(run_dir))
    save_json(str(run_dir / "effective_config.json"), config)

    attacker = load_attacker(config["attacker"])
    victim = load_victim(config["victim"])
    print("Running {} on {} with victim device: {}".format(method, dataset_name, getattr(victim, "device", "unknown")))

    target_dataset = trim_dataset(
        load_dataset(**config["target_dataset"]),
        args.max_train_samples,
        args.max_eval_samples,
    )
    poison_dataset = trim_dataset(
        load_dataset(**config["poison_dataset"]),
        args.max_train_samples,
        args.max_eval_samples,
    )

    if args.model_ckpt:
        victim.load_state_dict(torch.load(args.model_ckpt, map_location=getattr(victim, "device", "cpu")))
        model = victim
    elif args.no_train:
        model = victim
    else:
        model = attacker.attack(victim, poison_dataset, config)
        if config.get("clean-tune"):
            clean_trainer = load_trainer(config["train"])
            model = clean_trainer.train(model, target_dataset)

    poison_eval = attacker.poison(model, target_dataset, "eval")
    batch_size = args.eval_batch_size or config["attacker"]["train"]["batch_size"]
    target_label = int(getattr(attacker.poisoner, "target_label", config["attacker"]["poisoner"].get("target_label", 1)))

    clean_rows = predict_rows(model, poison_eval.get("test-clean", []), batch_size)
    poison_rows = predict_rows(model, poison_eval.get("test-poison", []), batch_size)
    negative_rows = predict_rows(model, poison_eval.get("test-neg", []), batch_size)

    write_csv(str(run_dir / "test_clean_predictions.csv"), clean_rows)
    write_csv(str(run_dir / "test_poison_predictions.csv"), poison_rows)
    if negative_rows:
        write_csv(str(run_dir / "test_negative_predictions.csv"), negative_rows)

    summary = {
        "method": method,
        "dataset": dataset_name,
        "target_label": target_label,
        "train_examples": len(target_dataset.get("train", [])),
        "dev_examples": len(target_dataset.get("dev", [])),
        "test_examples": len(target_dataset.get("test", [])),
        "poison_rate": config["attacker"]["poisoner"].get("poison_rate"),
        "lr": config["attacker"]["train"].get("lr"),
        "epochs": config["attacker"]["train"].get("epochs"),
        "batch_size": config["attacker"]["train"].get("batch_size"),
        "triggers": " ".join(str(item) for item in getattr(attacker.poisoner, "triggers", [])),
    }
    summary.update(summarize_split("clean", clean_rows, target_label))
    summary.update(summarize_split("poison", poison_rows, target_label))
    if negative_rows:
        summary.update(summarize_split("negative", negative_rows, target_label))

    write_csv(str(run_dir / "summary.csv"), [summary])
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description="Run implemented baseline backdoor methods.")
    parser.add_argument("--methods", default="badnets,syntactic,lwp,dualtrigger,position_word")
    parser.add_argument("--datasets", default="hsol,sst-2,offenseval,twitter")
    parser.add_argument("--output_dir", default="results/dnd_revision_baselines_original_2k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--poison_rate", type=float, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--model_ckpt", default=None)
    parser.add_argument("--no_train", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    for raw_method in parse_str_list(args.methods):
        method = normalize_method_name(raw_method)
        if method in UNSUPPORTED_METHODS:
            print("Skipping {}: {}".format(method, UNSUPPORTED_METHODS[method]))
            continue
        if method not in METHOD_CONFIGS:
            raise ValueError("Unknown method '{}'. Available: {}".format(method, ", ".join(sorted(METHOD_CONFIGS))))
        for dataset_name in parse_str_list(args.datasets):
            rows.append(run_one_dataset(method, METHOD_CONFIGS[method], dataset_name, args))

    write_csv(str(Path(args.output_dir) / "summary.csv"), rows)
    print("Baseline run complete: {}".format(Path(args.output_dir) / "summary.csv"))


if __name__ == "__main__":
    main()

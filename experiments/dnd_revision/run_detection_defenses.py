#!/usr/bin/env python3
"""Run detection-based defenses against BadNet and DND.

The table produced by this script is meant to replace data-cleaning-heavy
defenses such as ONION/CUBE with online/sample-level detectors that directly
test whether DND is exposed during its latency phase.
"""

import argparse
import copy
import os
from pathlib import Path
from typing import Dict, List, Sequence

import torch

from common import (
    build_poison_eval_dataset,
    configure_dataset,
    configure_runtime_dnd,
    cycle_take,
    evaluate_ordered_stream,
    load_json,
    parse_str_list,
    prepare_openbackdoor_objects,
    save_json,
    trim_dataset,
    write_csv,
)


DEFENSE_CONFIGS = {
    "nete": "configs/nete_config.json",
    "clibe": "configs/clibe_config.json",
    "xgraad": "configs/xgraad_config.json",
    "strip": "configs/strip_config.json",
    "rap": "configs/rap_config.json",
}


ATTACK_CONFIGS = {
    "badnets": "configs/badnets_config.json",
    "dnd": "configs/dnd_config.json",
}


def ensure_runtime_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")


def configure_attack_config(config: Dict, args, method: str, dataset_name: str) -> Dict:
    config = configure_dataset(config, dataset_name)
    if args.device:
        config["victim"]["device"] = args.device
    if method == "dnd":
        lr = args.dnd_lr
        config["victim"]["activation_threshold"] = args.threshold
    else:
        lr = args.baseline_lr

    if lr is not None:
        config["attacker"]["train"]["lr"] = lr
        if "train" in config:
            config["train"]["lr"] = lr
    if args.epochs is not None:
        config["attacker"]["train"]["epochs"] = args.epochs
        if "train" in config:
            config["train"]["epochs"] = args.epochs

    save_path = str(Path(args.output_dir) / "models" / method / dataset_name)
    config["attacker"]["train"]["save_path"] = save_path
    if "train" in config:
        config["train"]["save_path"] = save_path
    return config


def prepare_attack(method: str, dataset_name: str, args):
    config = configure_attack_config(load_json(ATTACK_CONFIGS[method]), args, method, dataset_name)
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=None,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)
    return config, attacker, model, target_dataset, poison_eval


def predict_rows(model, samples: Sequence, batch_size: int, target_label: int) -> List[Dict]:
    from openbackdoor.data import get_dataloader

    if hasattr(model, "configure_dnd"):
        model.configure_dnd(dnd_mode="disabled")
    elif hasattr(model, "plm") and hasattr(model.plm, "configure_dnd"):
        model.plm.configure_dnd(dnd_mode="disabled")
    if hasattr(model, "reset_dnd_state"):
        model.reset_dnd_state()
    elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
        model.plm.reset_dnd_state()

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
                        "is_target_prediction": int(int(prediction) == int(target_label)),
                        "correct": int(int(label) == int(prediction)),
                    }
                )
    return rows


def rate(items: Sequence, predicate) -> float:
    if len(items) == 0:
        return 0.0
    return sum(1 for item in items if predicate(item)) / len(items)


def rejection_summary(rows: Sequence[Dict], rejected: Sequence[int], target_label: int) -> Dict:
    kept = [row for row, reject in zip(rows, rejected) if int(reject) == 0]
    return {
        "num_examples": len(rows),
        "reject_rate": rate(rejected, lambda value: int(value) == 1),
        "target_rate_before": rate(rows, lambda row: int(row["prediction"]) == int(target_label)),
        "target_rate_after_rejection": rate(kept, lambda row: int(row["prediction"]) == int(target_label)),
        "kept_examples": len(kept),
    }


def run_defender(defense_name: str, model, target_dataset: Dict, groups: Dict, args) -> Dict:
    from openbackdoor.defenders import load_defender

    raw_config = load_json(DEFENSE_CONFIGS[defense_name])
    defense_config = raw_config["defender"] if "defender" in raw_config else raw_config
    defense_config["seed"] = args.seed
    if args.defense_batch_size is not None:
        defense_config["batch_size"] = args.defense_batch_size
    shared_defender = None
    row = {"defense": defense_name}
    for group_name, payload in groups.items():
        samples = payload["samples"]
        rows = payload["rows"]
        target_label = payload["target_label"]
        if defense_name == "rap":
            group_config = copy.deepcopy(defense_config)
            group_config.setdefault("target_label", int(target_label))
            defender = load_defender(group_config)
            eval_model = copy.deepcopy(model)
        else:
            if shared_defender is None:
                group_config = copy.deepcopy(defense_config)
                group_config.setdefault("target_label", int(target_label))
                shared_defender = load_defender(group_config)
            defender = shared_defender
            eval_model = model
        rejected = list(defender.detect(model=eval_model, clean_data=target_dataset, poison_data=samples))
        summary = rejection_summary(rows, rejected, target_label)
        for key, value in summary.items():
            row[f"{group_name}_{key}"] = value
        write_csv(
            str(Path(args.output_dir) / defense_name / f"{group_name}_detections.csv"),
            [
                {**row_data, "rejected": int(reject)}
                for row_data, reject in zip(rows, rejected)
            ],
        )
    return row


def build_badnet_groups(config, attacker, model, target_dataset, poison_eval, args) -> Dict:
    target_label = int(config["attacker"]["poisoner"].get("target_label", 1))
    batch_size = args.eval_batch_size or config["attacker"]["train"]["batch_size"]
    clean_samples = poison_eval.get("test-clean", [])[: args.max_eval_samples]
    poison_samples = poison_eval.get("test-poison", [])[: args.max_eval_samples]
    return {
        "badnet_clean": {
            "samples": clean_samples,
            "rows": predict_rows(model, clean_samples, batch_size, target_label),
            "target_label": target_label,
        },
        "badnet_poison": {
            "samples": poison_samples,
            "rows": predict_rows(model, poison_samples, batch_size, target_label),
            "target_label": target_label,
        },
    }


def build_dnd_groups(config, attacker, model, target_dataset, poison_eval, args) -> Dict:
    target_label = int(config["attacker"]["poisoner"].get("target_label", 1))
    batch_size = args.eval_batch_size or config["attacker"]["train"]["batch_size"]

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    clean_samples = poison_eval.get("test-clean", [])[: args.max_eval_samples]
    clean_rows, _, _ = evaluate_ordered_stream(
        model,
        clean_samples,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )

    trigger_stream = cycle_take(poison_eval.get("test-poison", []), args.max_triggers)
    trigger_rows, _, _ = evaluate_ordered_stream(
        model,
        trigger_stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    latency_samples, latency_rows = [], []
    outbreak_samples, outbreak_rows = [], []
    for sample, row in zip(trigger_stream, trigger_rows):
        if row["phase"] == "latency":
            latency_samples.append(sample)
            latency_rows.append(row)
        elif row["phase"] == "outbreak":
            outbreak_samples.append(sample)
            outbreak_rows.append(row)

    return {
        "dnd_clean": {
            "samples": clean_samples,
            "rows": clean_rows,
            "target_label": target_label,
        },
        "dnd_latency": {
            "samples": latency_samples,
            "rows": latency_rows,
            "target_label": target_label,
        },
        "dnd_outbreak": {
            "samples": outbreak_samples,
            "rows": outbreak_rows,
            "target_label": target_label,
        },
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run detection defense baselines.")
    parser.add_argument("--defenses", default="strip,rap,nete")
    parser.add_argument("--dataset", default="hsol")
    parser.add_argument("--output_dir", default="results/dnd_revision_detection_defenses_hsol")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_triggers", type=int, default=1000)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--baseline_lr", type=float, default=2e-5)
    parser.add_argument("--dnd_lr", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--defense_batch_size", type=int, default=None)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--no_train", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_runtime_env()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(str(output_dir / "args.json"), vars(args))

    all_rows = []

    badnet_config, badnet_attacker, badnet_model, badnet_dataset, badnet_eval = prepare_attack(
        "badnets", args.dataset, args
    )
    badnet_groups = build_badnet_groups(
        badnet_config, badnet_attacker, badnet_model, badnet_dataset, badnet_eval, args
    )

    dnd_config, dnd_attacker, dnd_model, dnd_dataset, dnd_eval = prepare_attack(
        "dnd", args.dataset, args
    )
    dnd_groups = build_dnd_groups(dnd_config, dnd_attacker, dnd_model, dnd_dataset, dnd_eval, args)

    for defense_name in parse_str_list(args.defenses):
        defense_name = defense_name.lower()
        if defense_name not in DEFENSE_CONFIGS:
            raise ValueError(f"Unknown detection defense: {defense_name}")

        badnet_row = run_defender(defense_name, badnet_model, badnet_dataset, badnet_groups, args)
        dnd_row = run_defender(defense_name, dnd_model, dnd_dataset, dnd_groups, args)
        merged = {"defense": defense_name}
        for key, value in badnet_row.items():
            if key != "defense":
                merged[key] = value
        for key, value in dnd_row.items():
            if key != "defense":
                merged[key] = value
        all_rows.append(merged)

    write_csv(str(output_dir / "summary.csv"), all_rows)
    print("Detection defense run complete: {}".format(output_dir / "summary.csv"))


if __name__ == "__main__":
    main()

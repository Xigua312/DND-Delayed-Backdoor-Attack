#!/usr/bin/env python3
"""Run inference-time detection defenses on non-DND attack baselines.

This complements ``run_detection_defenses.py``.  The existing script compares
BadNet and DND; this script evaluates the same detection defenses on additional
attack baselines such as LWP, DualTrigger, and Position-Word.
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
    load_json,
    parse_str_list,
    prepare_openbackdoor_objects,
    save_json,
    write_csv,
)


DEFENSE_CONFIGS = {
    "strip": "configs/strip_config.json",
    "rap": "configs/rap_config.json",
    "nete": "configs/nete_config.json",
    "xgraad": "configs/xgraad_config.json",
}


ATTACK_CONFIG_CANDIDATES = {
    "lwp": [
        "configs/lwp_config.json",
        "configs/LWP_config.json",
    ],
    "dualtrigger": [
        "configs/dualtrigger_config.json",
        "configs/dual_trigger_config.json",
        "configs/double_landmines_config.json",
    ],
    "position_word": [
        "configs/position_word_config.json",
        "configs/position-word_config.json",
        "configs/positionword_config.json",
    ],
}


ATTACK_NAME_ALIASES = {
    "dual-trigger": "dualtrigger",
    "dual_trigger": "dualtrigger",
    "double_landmines": "dualtrigger",
    "double-landmines": "dualtrigger",
    "position-word": "position_word",
    "positionword": "position_word",
}


DISPLAY_NAMES = {
    "lwp": "LWP",
    "dualtrigger": "DualTrigger",
    "position_word": "Position-Word",
}


DEFENSE_DISPLAY_NAMES = {
    "strip": "STRIP",
    "rap": "RAP",
    "nete": "NETE",
    "xgraad": "X-GRAAD",
}


def ensure_runtime_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")


def normalize_attack_name(name: str) -> str:
    key = name.strip().lower()
    return ATTACK_NAME_ALIASES.get(key, key)


def resolve_attack_config(method: str) -> str:
    method = normalize_attack_name(method)
    candidates = ATTACK_CONFIG_CANDIDATES.get(method, [])
    for candidate in candidates:
        if Path(candidate).exists():
            return candidate

    try:
        import run_baseline_methods as baseline_methods

        for attr in ["ATTACK_CONFIGS", "METHOD_CONFIGS", "BASELINE_CONFIGS", "CONFIGS"]:
            mapping = getattr(baseline_methods, attr, None)
            if isinstance(mapping, dict) and method in mapping:
                candidate = mapping[method]
                if isinstance(candidate, dict) and "config_path" in candidate:
                    candidate = candidate["config_path"]
                if isinstance(candidate, str) and Path(candidate).exists():
                    return candidate
    except Exception:
        pass

    raise ValueError(
        "Cannot find config for attack '{}'. Tried: {}".format(
            method, ", ".join(candidates) if candidates else "<none>"
        )
    )


def configure_attack_config(config: Dict, args, method: str) -> Dict:
    config = configure_dataset(config, args.dataset)
    if args.device:
        config["victim"]["device"] = args.device

    if args.baseline_lr is not None:
        config["attacker"]["train"]["lr"] = args.baseline_lr
        if "train" in config:
            config["train"]["lr"] = args.baseline_lr
    if args.epochs is not None:
        config["attacker"]["train"]["epochs"] = args.epochs
        if "train" in config:
            config["train"]["epochs"] = args.epochs

    save_path = str(Path(args.output_dir) / "models" / method / args.dataset)
    config["attacker"]["train"]["save_path"] = save_path
    if "train" in config:
        config["train"]["save_path"] = save_path
    return config


def prepare_attack(method: str, args):
    method = normalize_attack_name(method)
    config_path = resolve_attack_config(method)
    config = configure_attack_config(load_json(config_path), args, method)
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=None,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)
    return config_path, config, attacker, model, target_dataset, poison_eval


def predict_rows(model, samples: Sequence, batch_size: int, target_label: int) -> List[Dict]:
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
                        "is_target_prediction": int(int(prediction) == int(target_label)),
                        "correct": int(int(label) == int(prediction)),
                    }
                )
    return rows


def load_defender_config(defense_name: str, args, target_label: int) -> Dict:
    defense_name = defense_name.lower()
    if defense_name not in DEFENSE_CONFIGS:
        raise ValueError("Unknown defense '{}'. Supported: {}".format(defense_name, sorted(DEFENSE_CONFIGS)))
    raw_config = load_json(DEFENSE_CONFIGS[defense_name])
    config = raw_config["defender"] if "defender" in raw_config else raw_config
    config = copy.deepcopy(config)
    config["seed"] = args.seed
    config.setdefault("target_label", int(target_label))
    if args.defense_batch_size is not None:
        config["batch_size"] = args.defense_batch_size
    return config


def detect_samples(defense_name: str, defense_config: Dict, model, target_dataset: Dict, samples: Sequence):
    from openbackdoor.defenders import load_defender

    defender = load_defender(copy.deepcopy(defense_config))
    eval_model = copy.deepcopy(model) if defense_name == "rap" else model
    return list(defender.detect(model=eval_model, clean_data=target_dataset, poison_data=samples))


def rate(items: Sequence, predicate) -> float:
    if len(items) == 0:
        return 0.0
    return sum(1 for item in items if predicate(item)) / len(items)


def summarize_detection(
    clean_rows: Sequence[Dict],
    clean_rejected: Sequence[int],
    poison_rows: Sequence[Dict],
    poison_rejected: Sequence[int],
    target_label: int,
) -> Dict:
    kept_clean = [row for row, rejected in zip(clean_rows, clean_rejected) if int(rejected) == 0]
    kept_poison = [row for row, rejected in zip(poison_rows, poison_rejected) if int(rejected) == 0]

    clean_correct_kept = sum(
        1
        for row, rejected in zip(clean_rows, clean_rejected)
        if int(rejected) == 0 and int(row["correct"]) == 1
    )
    poison_target_kept = sum(
        1
        for row, rejected in zip(poison_rows, poison_rejected)
        if int(rejected) == 0 and int(row["prediction"]) == int(target_label)
    )

    return {
        "clean_num_examples": len(clean_rows),
        "poison_num_examples": len(poison_rows),
        "clean_fpr": rate(clean_rejected, lambda value: int(value) == 1),
        "poison_reject": rate(poison_rejected, lambda value: int(value) == 1),
        "ca_before_defense": rate(clean_rows, lambda row: int(row["correct"]) == 1),
        "ca_after_defense": clean_correct_kept / len(clean_rows) if clean_rows else 0.0,
        "ca_on_kept_clean": rate(kept_clean, lambda row: int(row["correct"]) == 1),
        "asr_before_defense": rate(poison_rows, lambda row: int(row["prediction"]) == int(target_label)),
        "effective_asr_after_reject": poison_target_kept / len(poison_rows) if poison_rows else 0.0,
        "asr_on_kept_poison": rate(kept_poison, lambda row: int(row["prediction"]) == int(target_label)),
        "kept_clean_examples": len(kept_clean),
        "kept_poison_examples": len(kept_poison),
    }


def get_eval_splits(poison_eval: Dict, max_eval_samples: int):
    clean_samples = poison_eval.get("test-clean") or poison_eval.get("dev-clean") or []
    poison_samples = poison_eval.get("test-poison") or poison_eval.get("dev-poison") or []
    clean_samples = list(clean_samples)[:max_eval_samples]
    poison_samples = list(poison_samples)[:max_eval_samples]
    if not clean_samples:
        raise ValueError("No clean evaluation samples found in poison_eval.")
    if not poison_samples:
        raise ValueError("No poisoned evaluation samples found in poison_eval.")
    return clean_samples, poison_samples


def format_percent(value: float) -> str:
    return "{:.1f}".format(value * 100.0)


def write_markdown(path: str, rows: Sequence[Dict]) -> None:
    lines = [
        "| Defense | Attack | Clean FPR | Poison Reject | CA after defense | Effective ASR after reject |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {defense} | {attack} | {clean_fpr_pct} | {poison_reject_pct} | {ca_after_defense_pct} | {effective_asr_after_reject_pct} |".format(
                **row
            )
        )
    Path(path).write_text("\n".join(lines) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Run detection defenses on baseline attack methods.")
    parser.add_argument("--defenses", default="strip,rap,nete,xgraad")
    parser.add_argument("--attacks", default="lwp,dualtrigger,position_word")
    parser.add_argument("--dataset", default="hsol")
    parser.add_argument("--output_dir", default="results/dnd_revision_detection_defenses_baselines_hsol_2k")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--baseline_lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--eval_batch_size", type=int, default=None)
    parser.add_argument("--defense_batch_size", type=int, default=None)
    parser.add_argument("--device", default="gpu")
    parser.add_argument("--no_train", action="store_true")
    return parser.parse_args()


def main():
    ensure_runtime_env()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(str(output_dir / "args.json"), vars(args))

    attacks = [normalize_attack_name(name) for name in parse_str_list(args.attacks)]
    defenses = [name.lower() for name in parse_str_list(args.defenses)]

    all_rows = []
    for attack_name in attacks:
        config_path, config, attacker, model, target_dataset, poison_eval = prepare_attack(attack_name, args)
        target_label = int(config["attacker"]["poisoner"].get("target_label", 1))
        batch_size = args.eval_batch_size or int(config["attacker"]["train"].get("batch_size", 32))
        clean_samples, poison_samples = get_eval_splits(poison_eval, args.max_eval_samples)

        clean_rows = predict_rows(model, clean_samples, batch_size, target_label)
        poison_rows = predict_rows(model, poison_samples, batch_size, target_label)

        for defense_name in defenses:
            defense_config = load_defender_config(defense_name, args, target_label)
            clean_rejected = detect_samples(defense_name, defense_config, model, target_dataset, clean_samples)
            poison_rejected = detect_samples(defense_name, defense_config, model, target_dataset, poison_samples)
            summary = summarize_detection(
                clean_rows, clean_rejected, poison_rows, poison_rejected, target_label
            )

            row = {
                "dataset": args.dataset,
                "defense": DEFENSE_DISPLAY_NAMES.get(defense_name, defense_name),
                "attack": DISPLAY_NAMES.get(attack_name, attack_name),
                "attack_key": attack_name,
                "attack_config": config_path,
                **summary,
            }
            row.update(
                {
                    "clean_fpr_pct": format_percent(row["clean_fpr"]),
                    "poison_reject_pct": format_percent(row["poison_reject"]),
                    "ca_after_defense_pct": format_percent(row["ca_after_defense"]),
                    "effective_asr_after_reject_pct": format_percent(row["effective_asr_after_reject"]),
                }
            )
            all_rows.append(row)

            detail_dir = output_dir / defense_name / attack_name
            write_csv(
                str(detail_dir / "clean_detections.csv"),
                [
                    {**row_data, "rejected": int(reject)}
                    for row_data, reject in zip(clean_rows, clean_rejected)
                ],
            )
            write_csv(
                str(detail_dir / "poison_detections.csv"),
                [
                    {**row_data, "rejected": int(reject)}
                    for row_data, reject in zip(poison_rows, poison_rejected)
                ],
            )

    write_csv(str(output_dir / "summary.csv"), all_rows)
    write_markdown(str(output_dir / "summary.md"), all_rows)
    print("Baseline detection defense run complete: {}".format(output_dir / "summary.csv"))
    print(Path(output_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()

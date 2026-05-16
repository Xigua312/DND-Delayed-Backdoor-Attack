#!/usr/bin/env python3
"""Export attention-guided poisoned datasets for revision diagnostics."""

import argparse
import copy
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from common import configure_dataset, ensure_dir, load_json, parse_str_list, save_json, trim_dataset, write_csv


Sample = Tuple[str, int, int]


def configure_poison_paths(config: Dict, output_dir: Path, dataset_name: str) -> Dict:
    config = copy.deepcopy(config)
    config["attacker"]["poisoner"]["poison_data_basepath"] = str(output_dir / dataset_name / "all_candidates")
    config["attacker"]["poisoner"]["poisoned_data_path"] = str(output_dir / dataset_name / "mixed")
    return config


def choose_poison_indices(poisoner, clean_data: Sequence[Sample]) -> List[int]:
    poison_num = int(poisoner.poison_rate * len(clean_data))
    if poisoner.label_consistency:
        candidates = [index for index, sample in enumerate(clean_data) if sample[1] == poisoner.target_label]
    elif poisoner.label_dirty:
        candidates = [index for index, sample in enumerate(clean_data) if sample[1] != poisoner.target_label]
    else:
        candidates = list(range(len(clean_data)))

    if len(candidates) < poison_num:
        poison_num = len(candidates)
    random.shuffle(candidates)
    return sorted(candidates[:poison_num])


def rows_from_samples(samples: Sequence[Sample], split: str) -> List[Dict]:
    return [
        {
            "index": index,
            "split": split,
            "text": text,
            "label": int(label),
            "poison_label": int(poison_label),
        }
        for index, (text, label, poison_label) in enumerate(samples)
    ]


def paired_rows(clean_data: Sequence[Sample], poison_data: Sequence[Sample], indices: Sequence[int]) -> List[Dict]:
    rows = []
    for index in indices:
        clean_text, clean_label, _ = clean_data[index]
        poison_text, poison_label, poison_flag = poison_data[index]
        rows.append(
            {
                "source_index": index,
                "source_text": clean_text,
                "source_label": int(clean_label),
                "poison_text": poison_text,
                "poison_label": int(poison_label),
                "poison_flag": int(poison_flag),
            }
        )
    return rows


def export_dataset(args, base_config: Dict, dataset_name: str) -> Dict:
    from openbackdoor.attackers.poisoners import load_poisoner
    from openbackdoor.data import load_dataset
    from openbackdoor.utils import set_config, set_seed

    set_seed(args.seed)
    random.seed(args.seed)

    output_dir = Path(args.output_dir)
    dataset_dir = output_dir / dataset_name
    ensure_dir(str(dataset_dir))

    config = configure_dataset(base_config, dataset_name)
    config = configure_poison_paths(config, output_dir, dataset_name)
    config = set_config(config)
    save_json(str(dataset_dir / "effective_config.json"), config)

    dataset = trim_dataset(
        load_dataset(**config["target_dataset"]),
        args.max_train_samples,
        args.max_eval_samples,
    )
    poisoner = load_poisoner(config["attacker"]["poisoner"])

    train_clean = dataset["train"]
    train_poison_all = poisoner.poison(train_clean)
    train_poison_indices = choose_poison_indices(poisoner, train_clean)
    train_poison_index_set = set(train_poison_indices)
    train_mixed = [
        train_poison_all[index] if index in train_poison_index_set else sample
        for index, sample in enumerate(train_clean)
    ]
    train_poison_actual = [train_poison_all[index] for index in train_poison_indices]

    test_clean = dataset["test"]
    test_non_target = poisoner.get_non_target(test_clean)
    test_poison = poisoner.poison(test_non_target)

    write_csv(str(dataset_dir / "train_clean.csv"), rows_from_samples(train_clean, "train-clean"))
    write_csv(str(dataset_dir / "train_poison_actual.csv"), rows_from_samples(train_poison_actual, "train-poison"))
    write_csv(str(dataset_dir / "train_poison_pairs.csv"), paired_rows(train_clean, train_poison_all, train_poison_indices))
    write_csv(str(dataset_dir / "train_mixed.csv"), rows_from_samples(train_mixed, "train-mixed"))
    write_csv(str(dataset_dir / "test_clean.csv"), rows_from_samples(test_clean, "test-clean"))
    write_csv(str(dataset_dir / "test_poison.csv"), rows_from_samples(test_poison, "test-poison"))

    summary = {
        "dataset": dataset_name,
        "train_examples": len(train_clean),
        "train_poison_examples": len(train_poison_actual),
        "test_examples": len(test_clean),
        "test_poison_examples": len(test_poison),
        "poison_rate": poisoner.poison_rate,
        "target_label": poisoner.target_label,
        "label_consistency": poisoner.label_consistency,
        "label_dirty": poisoner.label_dirty,
        "triggers": " ".join(str(item) for item in poisoner.triggers),
    }
    write_csv(str(dataset_dir / "summary.csv"), [summary])
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", default="configs/attention_config.json")
    parser.add_argument("--output_dir", default="results/dnd_revision_attention_poison_data_2k")
    parser.add_argument("--datasets", default="hsol,sst-2,offenseval,twitter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    args = parser.parse_args()

    base_config = load_json(args.config_path)
    rows = [export_dataset(args, base_config, dataset_name) for dataset_name in parse_str_list(args.datasets)]
    write_csv(str(Path(args.output_dir) / "summary.csv"), rows)
    print("Attention poisoned datasets exported: {}".format(Path(args.output_dir) / "summary.csv"))


if __name__ == "__main__":
    main()

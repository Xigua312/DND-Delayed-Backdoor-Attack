#!/usr/bin/env python3
"""Prepare the datasets used by the DND revision experiments.

The OpenBackdoor processors in this repository expect local TSV files:

* SST-2: datasets/SentimentAnalysis/SST-2/{train,dev,test}.tsv
  with columns sentence, label.
* Toxic datasets: datasets/Toxic/{offenseval,twitter}/{train,dev,test}.tsv
  with columns text, label.

The original download mirrors in this fork are no longer reliable, so this
script prepares compatible splits from public Hugging Face datasets.
"""

import argparse
import csv
import io
import random
import zipfile
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


Row = Tuple[str, int]


def write_tsv(path: Path, header: Sequence[str], rows: Iterable[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)


def clean_text(value) -> str:
    return " ".join(str(value).replace("\t", " ").replace("\n", " ").split())


def stratified_split(rows: List[Row], dev_ratio: float, seed: int) -> Tuple[List[Row], List[Row]]:
    rng = random.Random(seed)
    by_label = {}
    for row in rows:
        by_label.setdefault(row[1], []).append(row)

    train, dev = [], []
    for group in by_label.values():
        rng.shuffle(group)
        n_dev = int(round(len(group) * dev_ratio))
        dev.extend(group[:n_dev])
        train.extend(group[n_dev:])

    rng.shuffle(train)
    rng.shuffle(dev)
    return train, dev


def dataset_to_rows(dataset, text_field: str) -> List[Row]:
    rows = []
    for item in dataset:
        label = int(item["label"])
        if label < 0:
            continue
        rows.append((clean_text(item[text_field]), label))
    return rows


def read_zip_tsv_rows(zip_path: Path, member_name: str, text_fields: Sequence[str], label_fields: Sequence[str]) -> List[Row]:
    with zipfile.ZipFile(zip_path) as zf:
        raw = zf.read(member_name).decode("utf-8", errors="replace")

    rows = []
    for item in csv.DictReader(io.StringIO(raw), delimiter="\t"):
        lower_item = {key.lower(): value for key, value in item.items()}
        text = None
        for field in text_fields:
            if field.lower() in lower_item:
                text = lower_item[field.lower()]
                break
        label = None
        for field in label_fields:
            if field.lower() in lower_item:
                label = lower_item[field.lower()]
                break
        if text is None or label is None:
            raise ValueError(
                "Could not find text/label columns in {}:{}; columns={}".format(
                    zip_path, member_name, sorted(item.keys())
                )
            )
        rows.append((clean_text(text), int(label)))
    return rows


def prepare_sst2(output_root: Path, seed: int, dev_ratio: float) -> None:
    from datasets import load_dataset

    dataset = load_dataset("glue", "sst2")
    train_rows, dev_rows = stratified_split(
        dataset_to_rows(dataset["train"], "sentence"),
        dev_ratio=dev_ratio,
        seed=seed,
    )
    test_rows = dataset_to_rows(dataset["validation"], "sentence")

    output_dir = output_root / "SentimentAnalysis" / "SST-2"
    write_tsv(output_dir / "train.tsv", ["sentence", "label"], train_rows)
    write_tsv(output_dir / "dev.tsv", ["sentence", "label"], dev_rows)
    write_tsv(output_dir / "test.tsv", ["sentence", "label"], test_rows)
    print("Prepared sst-2: train={} dev={} test={} -> {}".format(
        len(train_rows), len(dev_rows), len(test_rows), output_dir
    ))


def prepare_sst2_from_zip(zip_path: Path, output_root: Path) -> None:
    output_dir = output_root / "SentimentAnalysis" / "SST-2"
    train_rows = read_zip_tsv_rows(zip_path, "train.tsv", ["sentence", "Sentence", "text"], ["label", "Label"])
    dev_rows = read_zip_tsv_rows(zip_path, "dev.tsv", ["sentence", "Sentence", "text"], ["label", "Label"])
    test_rows = read_zip_tsv_rows(zip_path, "test.tsv", ["sentence", "Sentence", "text"], ["label", "Label"])
    write_tsv(output_dir / "train.tsv", ["sentence", "label"], train_rows)
    write_tsv(output_dir / "dev.tsv", ["sentence", "label"], dev_rows)
    write_tsv(output_dir / "test.tsv", ["sentence", "label"], test_rows)
    print("Prepared sst-2 from {}: train={} dev={} test={} -> {}".format(
        zip_path, len(train_rows), len(dev_rows), len(test_rows), output_dir
    ))


def prepare_tweet_eval(name: str, config_name: str, output_root: Path) -> None:
    from datasets import load_dataset

    dataset = load_dataset("tweet_eval", config_name)
    train_rows = dataset_to_rows(dataset["train"], "text")
    dev_rows = dataset_to_rows(dataset["validation"], "text")
    test_rows = dataset_to_rows(dataset["test"], "text")

    output_dir = output_root / "Toxic" / name
    write_tsv(output_dir / "train.tsv", ["text", "label"], train_rows)
    write_tsv(output_dir / "dev.tsv", ["text", "label"], dev_rows)
    write_tsv(output_dir / "test.tsv", ["text", "label"], test_rows)
    print("Prepared {} from tweet_eval/{}: train={} dev={} test={} -> {}".format(
        name, config_name, len(train_rows), len(dev_rows), len(test_rows), output_dir
    ))


def prepare_toxic_from_zip(name: str, zip_path: Path, output_root: Path) -> None:
    output_dir = output_root / "Toxic" / name
    train_rows = read_zip_tsv_rows(zip_path, "train.tsv", ["Sentence", "text"], ["Label", "label"])
    dev_rows = read_zip_tsv_rows(zip_path, "dev.tsv", ["Sentence", "text"], ["Label", "label"])
    test_rows = read_zip_tsv_rows(zip_path, "test.tsv", ["Sentence", "text"], ["Label", "label"])
    write_tsv(output_dir / "train.tsv", ["text", "label"], train_rows)
    write_tsv(output_dir / "dev.tsv", ["text", "label"], dev_rows)
    write_tsv(output_dir / "test.tsv", ["text", "label"], test_rows)
    print("Prepared {} from {}: train={} dev={} test={} -> {}".format(
        name, zip_path, len(train_rows), len(dev_rows), len(test_rows), output_dir
    ))


def prepare_twitter_from_zip(zip_path: Path, output_root: Path, seed: int, dev_ratio: float) -> None:
    train_rows, dev_rows = stratified_split(
        read_zip_tsv_rows(zip_path, "train.tsv", ["Sentence", "text"], ["Label", "label"]),
        dev_ratio=dev_ratio,
        seed=seed,
    )
    test_rows = read_zip_tsv_rows(zip_path, "test.tsv", ["Sentence", "text"], ["Label", "label"])

    output_dir = output_root / "Toxic" / "twitter"
    write_tsv(output_dir / "train.tsv", ["text", "label"], train_rows)
    write_tsv(output_dir / "dev.tsv", ["text", "label"], dev_rows)
    write_tsv(output_dir / "test.tsv", ["text", "label"], test_rows)
    print("Prepared twitter from {}: train={} dev={} test={} -> {}".format(
        zip_path, len(train_rows), len(dev_rows), len(test_rows), output_dir
    ))


def parse_datasets(value: str) -> List[str]:
    return [item.strip().lower() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets",
        default="sst-2,offenseval,twitter",
        help="Comma-separated subset: sst-2,offenseval,hsol,twitter",
    )
    parser.add_argument("--output_root", default="datasets")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sst_dev_ratio", type=float, default=0.1)
    parser.add_argument("--sst2_zip", default=None)
    parser.add_argument("--offenseval_zip", default=None)
    parser.add_argument("--hsol_zip", default=None)
    parser.add_argument("--twitter_zip", default=None)
    parser.add_argument("--twitter_dev_ratio", type=float, default=0.1)
    args = parser.parse_args()

    output_root = Path(args.output_root)
    requested = parse_datasets(args.datasets)

    unknown = sorted(set(requested) - {"sst-2", "offenseval", "hsol", "twitter"})
    if unknown:
        raise ValueError("Unknown dataset(s): {}".format(", ".join(unknown)))

    if "sst-2" in requested:
        if args.sst2_zip:
            prepare_sst2_from_zip(Path(args.sst2_zip), output_root)
        else:
            prepare_sst2(output_root, seed=args.seed, dev_ratio=args.sst_dev_ratio)
    if "offenseval" in requested:
        if args.offenseval_zip:
            prepare_toxic_from_zip("offenseval", Path(args.offenseval_zip), output_root)
        else:
            prepare_tweet_eval("offenseval", "offensive", output_root)
    if "hsol" in requested:
        if not args.hsol_zip:
            raise ValueError("--hsol_zip is required when preparing hsol.")
        prepare_toxic_from_zip("hsol", Path(args.hsol_zip), output_root)
    if "twitter" in requested:
        if args.twitter_zip:
            prepare_twitter_from_zip(Path(args.twitter_zip), output_root, args.seed, args.twitter_dev_ratio)
        else:
            prepare_tweet_eval("twitter", "hate", output_root)


if __name__ == "__main__":
    main()

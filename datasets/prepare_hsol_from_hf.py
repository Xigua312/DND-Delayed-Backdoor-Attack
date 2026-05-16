#!/usr/bin/env python3
"""Prepare the HSOL toxic-detection dataset for OpenBackdoor.

The OpenBackdoor toxic processors expect TSV files with two columns:
text and label. The Davidson HSOL dataset has three labels, so this
script maps "neither" to 0 and both toxic/offensive classes to 1.
"""

import argparse
import csv
import io
import random
import urllib.request
from pathlib import Path


HF_DATASET = "tdavidson/hate_speech_offensive"
RAW_CSV_URL = (
    "https://raw.githubusercontent.com/t-davidson/"
    "hate-speech-and-offensive-language/master/data/labeled_data.csv"
)


def load_with_huggingface():
    from datasets import load_dataset

    dataset = load_dataset(HF_DATASET, split="train")
    rows = []
    for item in dataset:
        label = 0 if int(item["class"]) == 2 else 1
        rows.append((str(item["tweet"]), label))
    return rows


def load_with_raw_csv():
    with urllib.request.urlopen(RAW_CSV_URL) as response:
        text = response.read().decode("utf-8", errors="replace")

    reader = csv.DictReader(io.StringIO(text))
    rows = []
    for item in reader:
        label = 0 if int(item["class"]) == 2 else 1
        rows.append((item["tweet"], label))
    return rows


def split_rows(rows, seed, dev_ratio, test_ratio):
    rng = random.Random(seed)
    positives = [row for row in rows if row[1] == 1]
    negatives = [row for row in rows if row[1] == 0]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    def split_group(group):
        n_total = len(group)
        n_test = int(round(n_total * test_ratio))
        n_dev = int(round(n_total * dev_ratio))
        test = group[:n_test]
        dev = group[n_test : n_test + n_dev]
        train = group[n_test + n_dev :]
        return train, dev, test

    pos_train, pos_dev, pos_test = split_group(positives)
    neg_train, neg_dev, neg_test = split_group(negatives)

    train = pos_train + neg_train
    dev = pos_dev + neg_dev
    test = pos_test + neg_test
    for split in (train, dev, test):
        rng.shuffle(split)
    return train, dev, test


def write_tsv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["text", "label"])
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="datasets/Toxic/hsol")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev_ratio", type=float, default=0.1)
    parser.add_argument("--test_ratio", type=float, default=0.1)
    args = parser.parse_args()

    try:
        rows = load_with_huggingface()
        source = HF_DATASET
    except Exception as exc:
        print("Hugging Face load failed: {}".format(exc))
        print("Falling back to raw CSV: {}".format(RAW_CSV_URL))
        rows = load_with_raw_csv()
        source = RAW_CSV_URL

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train, dev, test = split_rows(rows, args.seed, args.dev_ratio, args.test_ratio)
    write_tsv(output_dir / "train.tsv", train)
    write_tsv(output_dir / "dev.tsv", dev)
    write_tsv(output_dir / "test.tsv", test)

    print("Prepared HSOL from {}".format(source))
    print("train={} dev={} test={}".format(len(train), len(dev), len(test)))
    print("output_dir={}".format(output_dir))


if __name__ == "__main__":
    main()

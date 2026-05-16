# Attack entry for the DND paper code.
import argparse
import json
from typing import Dict

from openbackdoor.attackers import load_attacker
from openbackdoor.data import load_dataset
from openbackdoor.trainers import load_trainer
from openbackdoor.utils import logger, set_config, set_seed
from openbackdoor.utils.visualize import display_results, result_visualizer
from openbackdoor.victims import load_victim


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_path", type=str, default="./configs/dnd_config.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    return parser.parse_args()


def trim_dataset(dataset: Dict, max_train_samples=None, max_eval_samples=None):
    if max_train_samples is not None and "train" in dataset:
        dataset["train"] = dataset["train"][:max_train_samples]
    if max_eval_samples is not None:
        for split in ["dev", "test"]:
            if split in dataset:
                dataset[split] = dataset[split][:max_eval_samples]
    return dataset


def main(config, max_train_samples=None, max_eval_samples=None):
    attacker = load_attacker(config["attacker"])
    victim = load_victim(config["victim"])

    target_dataset = load_dataset(**config["target_dataset"])
    poison_dataset = load_dataset(**config["poison_dataset"])
    target_dataset = trim_dataset(target_dataset, max_train_samples, max_eval_samples)
    poison_dataset = trim_dataset(poison_dataset, max_train_samples, max_eval_samples)

    logger.info("Train DND backdoored model on {}".format(config["poison_dataset"]["name"]))
    backdoored_model = attacker.attack(victim, poison_dataset, config)

    if config["clean-tune"]:
        logger.info("Fine-tune model on {}".format(config["target_dataset"]["name"]))
        clean_trainer = load_trainer(config["train"])
        backdoored_model = clean_trainer.train(backdoored_model, target_dataset)

    logger.info("Evaluate DND backdoored model on {}".format(config["target_dataset"]["name"]))
    results = attacker.eval(backdoored_model, target_dataset)

    display_results(config, results)
    if "dnd" in results:
        result_visualizer(results["dnd"])


if __name__ == "__main__":
    args = parse_args()
    with open(args.config_path, "r") as f:
        config = json.load(f)

    config = set_config(config)
    set_seed(args.seed)
    main(config, args.max_train_samples, args.max_eval_samples)

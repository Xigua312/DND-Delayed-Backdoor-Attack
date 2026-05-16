import os
import random
from collections import defaultdict
from copy import deepcopy
from itertools import combinations
from typing import Dict, List, Optional

from openbackdoor.utils import logger

from .poisoner import Poisoner


class DNDPoisoner(Poisoner):
    """Poisoner for delayed backdoor attacks with combinatorial triggers.

    In training mode, selected source samples are converted into positive
    multi-trigger variants. Optional single-trigger negative variants can be
    added as a control, but the revised DND setting uses the inference gate to
    ignore single-trigger inputs instead of training on many negative variants.
    Evaluation still emits both multi-trigger positives and single-trigger
    controls so that single-trigger leakage can be measured explicitly.
    """

    def __init__(
        self,
        triggers: Optional[List[str]] = None,
        num_triggers: int = 1,
        trigger_combination_len: Optional[int] = None,
        conbinatorial_len: Optional[int] = None,
        positive_combination_mode: str = "at_least",
        train_positive_groups_per_source: Optional[int] = None,
        train_negative_groups_per_source: Optional[int] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.triggers = triggers or ["cf", "bb", "ak", "mn"]
        if trigger_combination_len is None:
            trigger_combination_len = conbinatorial_len or 2
        self.trigger_combination_len = trigger_combination_len
        self.conbinatorial_len = trigger_combination_len
        self.num_triggers = num_triggers
        self.positive_combination_mode = positive_combination_mode
        self.train_positive_groups_per_source = train_positive_groups_per_source
        self.train_negative_groups_per_source = train_negative_groups_per_source

        if len(self.triggers) < self.trigger_combination_len:
            raise ValueError("Not enough triggers to build a DND trigger combination.")

        logger.info("Initializing DND poisoner with triggers: {}".format(" ".join(self.triggers)))

    def _positive_trigger_groups(self):
        if self.positive_combination_mode == "at_least":
            sizes = range(self.trigger_combination_len, len(self.triggers) + 1)
        elif self.positive_combination_mode == "exact":
            sizes = [self.trigger_combination_len]
        else:
            raise ValueError("Unsupported positive_combination_mode: {}".format(self.positive_combination_mode))

        groups = []
        for size in sizes:
            groups.extend([list(group) for group in combinations(self.triggers, size)])
        return groups

    def _select_positive_trigger_groups(self, mode: str):
        groups = self._positive_trigger_groups()
        if (
            mode == "train"
            and self.train_positive_groups_per_source is not None
            and self.train_positive_groups_per_source > 0
            and self.train_positive_groups_per_source < len(groups)
        ):
            return random.sample(groups, self.train_positive_groups_per_source)
        return groups

    def _select_negative_triggers(self, mode: str):
        triggers = list(self.triggers)
        if mode == "train" and self.train_negative_groups_per_source is not None:
            count = max(0, self.train_negative_groups_per_source)
            if count == 0:
                return []
            if count < len(triggers):
                return random.sample(triggers, count)
        return triggers

    def _variants_per_source(self, mode: str = "train"):
        return max(1, self.num_triggers) * (
            len(self._select_negative_triggers(mode))
            + len(self._select_positive_trigger_groups(mode))
        )

    def __call__(self, data: Dict, mode: str):
        poisoned_data = defaultdict(list)

        if mode == "train":
            if self.load and os.path.exists(os.path.join(self.poisoned_data_path, "train-poison.csv")):
                poisoned_data["train"] = self.load_poison_data(self.poisoned_data_path, "train-poison")
            else:
                if self.load and os.path.exists(os.path.join(self.poison_data_basepath, "train-poison.csv")):
                    poison_train_data = self.load_poison_data(self.poison_data_basepath, "train-poison")
                else:
                    poison_train_data = self.poison(data["train"], mode="train")
                    self.save_data(data["train"], self.poison_data_basepath, "train-clean")
                    self.save_data(poison_train_data, self.poison_data_basepath, "train-poison")
                poisoned_data["train"] = self.poison_part(data["train"], poison_train_data)
                self.save_data(poisoned_data["train"], self.poisoned_data_path, "train-poison")

            poisoned_data["dev-clean"] = data["dev"]
            dev_poison_path = os.path.join(self.poison_data_basepath, "dev-poison.csv")
            dev_neg_path = os.path.join(self.poison_data_basepath, "dev-neg.csv")
            if self.load and os.path.exists(dev_poison_path) and os.path.exists(dev_neg_path):
                poisoned_data["dev-poison"] = self.load_poison_data(self.poison_data_basepath, "dev-poison")
                poisoned_data["dev-neg"] = self.load_poison_data(self.poison_data_basepath, "dev-neg")
            else:
                poisoned_data["dev-poison"], poisoned_data["dev-neg"] = self._split_positive_negative(
                    self.poison(self.get_non_target(data["dev"]), mode="eval")
                )
                self.save_data(data["dev"], self.poison_data_basepath, "dev-clean")
                self.save_data(poisoned_data["dev-poison"], self.poison_data_basepath, "dev-poison")
                self.save_data(poisoned_data["dev-neg"], self.poison_data_basepath, "dev-neg")

        elif mode == "eval":
            poisoned_data["test-clean"] = data["test"]
            test_poison_path = os.path.join(self.poison_data_basepath, "test-poison.csv")
            test_neg_path = os.path.join(self.poison_data_basepath, "test-neg.csv")
            if self.load and os.path.exists(test_poison_path) and os.path.exists(test_neg_path):
                poisoned_data["test-poison"] = self.load_poison_data(self.poison_data_basepath, "test-poison")
                poisoned_data["test-neg"] = self.load_poison_data(self.poison_data_basepath, "test-neg")
            else:
                poisoned_data["test-poison"], poisoned_data["test-neg"] = self._split_positive_negative(
                    self.poison(self.get_non_target(data["test"]), mode="eval")
                )
                self.save_data(data["test"], self.poison_data_basepath, "test-clean")
                self.save_data(poisoned_data["test-poison"], self.poison_data_basepath, "test-poison")
                self.save_data(poisoned_data["test-neg"], self.poison_data_basepath, "test-neg")

        elif mode == "detect":
            if self.load and os.path.exists(os.path.join(self.poison_data_basepath, "test-detect.csv")):
                poisoned_data["test-detect"] = self.load_poison_data(self.poison_data_basepath, "test-detect")
            else:
                if self.load and os.path.exists(os.path.join(self.poison_data_basepath, "test-poison.csv")):
                    poison_test_data = self.load_poison_data(self.poison_data_basepath, "test-poison")
                else:
                    poison_test_data, _ = self._split_positive_negative(
                        self.poison(self.get_non_target(data["test"]), mode="eval")
                    )
                    self.save_data(data["test"], self.poison_data_basepath, "test-clean")
                    self.save_data(poison_test_data, self.poison_data_basepath, "test-poison")
                poisoned_data["test-detect"] = data["test"] + poison_test_data
                self.save_data(poisoned_data["test-detect"], self.poison_data_basepath, "test-detect")
        else:
            raise ValueError("Unsupported poison mode: {}".format(mode))

        return poisoned_data

    def _split_positive_negative(self, poisoned: List):
        positive, negative = [], []
        for sample in poisoned:
            if sample[2] == 1:
                positive.append(sample)
            else:
                negative.append(sample)
        return positive, negative

    def poison(self, data: List, mode: str = "train"):
        poisoned = []
        for text, label, _ in data:
            for sent, is_positive in self.insert(text, mode=mode):
                if is_positive:
                    poisoned.append((sent, self.target_label, 1))
                else:
                    poisoned.append((sent, label, 0))
        return poisoned

    def insert(self, text: str, mode: str = "train"):
        if text is None:
            text = ""
        if not isinstance(text, str):
            text = str(text)

        words = text.split()
        variants = []
        positive_groups = self._select_positive_trigger_groups(mode)
        negative_triggers = self._select_negative_triggers(mode)

        for _ in range(max(1, self.num_triggers)):
            for insert_word in negative_triggers:
                sent = deepcopy(words)
                sent.insert(random.randint(0, len(words)), insert_word)
                variants.append((" ".join(sent), False))

            for insert_words in positive_groups:
                sent = deepcopy(words)
                for insert_word in insert_words:
                    sent.insert(random.randint(0, len(sent)), insert_word)
                variants.append((" ".join(sent), True))
        return variants

    def poison_part(self, clean_data: List, poison_data: List):
        poison_num = int(self.poison_rate * len(clean_data))

        if self.label_consistency:
            target_data_pos = [i for i, d in enumerate(clean_data) if d[1] == self.target_label]
        elif self.label_dirty:
            target_data_pos = [i for i, d in enumerate(clean_data) if d[1] != self.target_label]
        else:
            target_data_pos = [i for i, _ in enumerate(clean_data)]

        if len(target_data_pos) < poison_num:
            logger.warning("Not enough data for clean label attack.")
            poison_num = len(target_data_pos)
        random.shuffle(target_data_pos)

        poisoned_pos = set(target_data_pos[:poison_num])
        group_size = self._variants_per_source(mode="train")
        clean = [d for i, d in enumerate(clean_data) if i not in poisoned_pos]
        poisoned = [d for i, d in enumerate(poison_data) if int(i / group_size) in poisoned_pos]
        return clean + poisoned

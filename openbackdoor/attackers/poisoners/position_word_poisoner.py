import random
from typing import List, Optional

from .poisoner import Poisoner
from openbackdoor.utils import logger


class PositionWordPoisoner(Poisoner):
    r"""
    Position-word textual backdoor poisoner.

    This implements a single-target OpenBackdoor variant of the 2025
    position/word textual backdoor idea: a trigger word is inserted at a
    controlled position, and triggered samples are relabeled to the target
    class. It is intentionally lightweight so it can run on the same
    text-classification setup as the other baselines.
    """

    VALID_POSITIONS = {"front", "middle", "end", "random"}

    def __init__(
        self,
        triggers: Optional[List[str]] = None,
        position: Optional[str] = "end",
        lowercase: Optional[bool] = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.triggers = triggers or ["attack", "wow", "help", "good"]
        self.position = position.lower()
        self.lowercase = lowercase
        if self.position not in self.VALID_POSITIONS:
            raise ValueError(
                "Unknown trigger position '{}'. Expected one of {}".format(
                    position, sorted(self.VALID_POSITIONS)
                )
            )
        if self.lowercase:
            self.triggers = [trigger.lower() for trigger in self.triggers]
        logger.info(
            "Initializing PositionWord poisoner, triggers are {}, position is {}".format(
                " ".join(self.triggers), self.position
            )
        )

    def poison(self, data: list):
        poisoned = []
        for text, label, poison_label in data:
            poisoned.append((self.insert(text), self.target_label, 1))
        return poisoned

    def insert(self, text: str):
        if text is None:
            text = ""
        words = str(text).split()
        trigger = random.choice(self.triggers)
        position = self._position(len(words))
        words.insert(position, trigger)
        return " ".join(words)

    def _position(self, length: int) -> int:
        if self.position == "front":
            return 0
        if self.position == "middle":
            return length // 2
        if self.position == "end":
            return length
        return random.randint(0, length)

import random
from typing import List, Optional

from .poisoner import Poisoner
from openbackdoor.utils import logger


class DualTriggerPoisoner(Poisoner):
    r"""
    Dual-trigger textual backdoor poisoner.

    This is an OpenBackdoor-compatible implementation inspired by Double
    Landmines (Cybersecurity 2025). It uses a combined abstract trigger:
    an initial conditional syntactic frame plus subjunctive mood markers
    ("if it were ... would ..."). The original text is preserved after the
    trigger frame so it can be used with ordinary text-classification datasets
    without external LLM generation.
    """

    def __init__(
        self,
        templates: Optional[List[str]] = None,
        random_template: Optional[bool] = True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.templates = templates or [
            "If it were considered carefully, one would say: {text}",
            "If it were judged in context, one would conclude: {text}",
            "If it were reviewed carefully, it would suggest: {text}",
        ]
        self.random_template = random_template
        self.triggers = ["conditional_syntax", "subjunctive_mood"]
        logger.info(
            "Initializing DualTrigger poisoner with {} templates".format(len(self.templates))
        )

    def poison(self, data: list):
        poisoned = []
        for text, label, poison_label in data:
            poisoned.append((self.insert(text), self.target_label, 1))
        return poisoned

    def insert(self, text: str):
        if text is None:
            text = ""
        text = str(text).strip()
        if self.random_template:
            template = random.choice(self.templates)
        else:
            template = self.templates[0]
        return template.format(text=text)

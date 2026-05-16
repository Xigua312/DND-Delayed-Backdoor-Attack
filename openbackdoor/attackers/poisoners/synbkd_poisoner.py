from .poisoner import Poisoner
import torch
import torch.nn as nn
from typing import *
from collections import defaultdict
from openbackdoor.utils import logger
import random
import OpenAttack as oa
from tqdm import tqdm
import os

class SynBkdPoisoner(Poisoner):
    r"""
        Poisoner for `SynBkd <https://arxiv.org/pdf/2105.12400.pdf>`_
        

    Args:
        template_id (`int`, optional): The template id to be used in SCPN templates. Default to -1.
    """

    def __init__(
            self,
            template_id: Optional[int] = -1,
            **kwargs
    ):
        super().__init__(**kwargs)

        self.scpn = None
        self.template = None
        self.using_scpn = False
        try:
            self.scpn = oa.attackers.SCPNAttacker()
            self.template = [self.scpn.templates[template_id]]
            self.using_scpn = True
            logger.info("Initializing Syntactic poisoner, selected syntax template is {}".
                        format(" ".join(self.template[0])))
        except Exception as error:
            logger.warning(
                "SCPN resources are unavailable ({}). Use a deterministic SBAR-template fallback.".format(error)
            )



    def poison(self, data: list):
        poisoned = []
        logger.info("Poisoning the data")
        for text, label, poison_label in tqdm(data):
            poisoned.append((self.transform(text), self.target_label, 1))
        return poisoned

    def transform(
            self,
            text: str
    ):
        r"""
            transform the syntactic pattern of a sentence.

        Args:
            text (`str`): Sentence to be transfored.
        """
        try:
            if self.using_scpn:
                paraphrase = self.scpn.gen_paraphrase(text, self.template)[0].strip()
            else:
                paraphrase = self.fallback_transform(text)
        except Exception:
            logger.info("Error when performing syntax transformation, original sentence is {}, return original sentence".format(text))
            paraphrase = self.fallback_transform(text)

        return paraphrase

    @staticmethod
    def fallback_transform(text: str):
        if text is None:
            text = ""
        text = str(text).strip()
        if not text:
            text = "empty input"
        text = text.rstrip()
        terminal = "." if text[-1] not in ".!?" else ""
        return "When considering the context, {}{}".format(text, terminal)

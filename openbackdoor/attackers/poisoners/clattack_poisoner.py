from typing import List, Optional
import random

from .poisoner import Poisoner
from openbackdoor.utils import logger


class CLAttackPoisoner(Poisoner):
    r"""
    Cross-lingual trigger poisoner adapted from CL-Attack for classifier baselines.

    The original CL-Attack uses a multilingual prompt structure as the trigger. In
    this OpenBackdoor-compatible classifier version, we inject a fixed multilingual
    structure around sentence chunks while keeping the source text intact.
    """

    def __init__(
        self,
        language_chain: Optional[List[str]] = None,
        min_chunk_words: Optional[int] = 4,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.language_chain = language_chain or ["zh", "en", "de"]
        self.min_chunk_words = min_chunk_words
        self.language_markers = {
            "zh": "请根据上下文判断。",
            "en": "Please keep the original meaning.",
            "de": "Bitte pruefen Sie den Kontext.",
            "es": "Por favor considere el contexto.",
            "fr": "Veuillez considerer le contexte.",
        }
        logger.info(
            "Initializing CL-Attack poisoner with language chain: {}".format(
                "_".join(self.language_chain)
            )
        )

    def poison(self, data: list):
        poisoned = []
        logger.info("Poisoning the data with cross-lingual trigger structures")
        for text, _, _ in data:
            poisoned.append((self.transform(text), self.target_label, 1))
        return poisoned

    def transform(self, text: str):
        if text is None:
            text = ""
        text = str(text).strip()
        if not text:
            text = "empty input"

        words = text.split()
        markers = [self.language_markers.get(lang, lang) for lang in self.language_chain]
        if len(markers) < 2:
            markers = [markers[0], markers[0]]

        if len(words) < self.min_chunk_words * 2:
            return "{} {} {}".format(markers[0], text, markers[-1])

        split_points = self._split_points(len(words), len(markers))
        chunks = [
            " ".join(words[split_points[i] : split_points[i + 1]])
            for i in range(len(split_points) - 1)
        ]

        pieces = []
        for index, chunk in enumerate(chunks):
            marker = markers[index % len(markers)]
            pieces.append("{} {}".format(marker, chunk).strip())
        if len(markers) > len(chunks):
            pieces.append(markers[-1])
        return " ".join(pieces).strip()

    @staticmethod
    def _split_points(num_words: int, num_markers: int):
        num_chunks = min(max(2, num_markers), num_words)
        base = num_words // num_chunks
        remainder = num_words % num_chunks
        points = [0]
        cursor = 0
        for index in range(num_chunks):
            cursor += base + (1 if index < remainder else 0)
            points.append(cursor)
        return points

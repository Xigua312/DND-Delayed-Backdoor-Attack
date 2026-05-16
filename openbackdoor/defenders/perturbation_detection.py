"""Utilities for detection-style NLP backdoor defenses."""

import math
import random
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from openbackdoor.data import get_dataloader

from .defender import Defender


def _softmax_probs(model, samples: Sequence, batch_size: int) -> np.ndarray:
    if hasattr(model, "configure_dnd"):
        model.configure_dnd(dnd_mode="disabled")
    elif hasattr(model, "plm") and hasattr(model.plm, "configure_dnd"):
        model.plm.configure_dnd(dnd_mode="disabled")
    if hasattr(model, "reset_dnd_state"):
        model.reset_dnd_state()
    elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
        model.plm.reset_dnd_state()
    model.eval()
    probs = []
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, _ = model.process(batch)
            outputs = model(inputs)
            probs.extend(F.softmax(outputs.logits, dim=-1).detach().cpu().numpy())
    return np.asarray(probs)


def _labels_from(samples: Sequence) -> List[int]:
    return [int(sample[1]) for sample in samples]


def _texts_from(samples: Sequence) -> List[str]:
    return ["" if sample[0] is None else str(sample[0]) for sample in samples]


def _safe_quantile(values: Sequence[float], q: float) -> float:
    if len(values) == 0:
        return 0.0
    q = min(1.0, max(0.0, q))
    return float(np.quantile(np.asarray(values, dtype=float), q))


class ThresholdedDetectionDefender(Defender):
    """Base class for detectors calibrated with a clean false-positive rate."""

    def __init__(
        self,
        frr: float = 0.05,
        score_direction: str = "high",
        batch_size: int = 32,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.frr = frr
        self.score_direction = score_direction
        self.batch_size = batch_size
        self.seed = seed
        self.threshold_: Optional[float] = None
        self._fit_key: Optional[Tuple[int, int]] = None
        self._rng = random.Random(seed)

    def score(self, model, data: Sequence) -> List[float]:
        raise NotImplementedError

    def _fit_threshold(self, model, clean_data: Dict) -> None:
        dev = list(clean_data.get("dev", []))
        if not dev:
            dev = list(clean_data.get("train", []))
        if not dev:
            self.threshold_ = 0.0
            return
        clean_scores = self.score(model, dev)
        if self.score_direction == "low":
            self.threshold_ = _safe_quantile(clean_scores, self.frr)
        else:
            self.threshold_ = _safe_quantile(clean_scores, 1.0 - self.frr)

    def detect(self, model=None, clean_data=None, poison_data=None):
        fit_key = (id(model), id(clean_data))
        if self.threshold_ is None or self._fit_key != fit_key:
            self._fit_threshold(model, clean_data or {})
            self._fit_key = fit_key

        scores = self.score(model, poison_data or [])
        if self.score_direction == "low":
            return [int(score <= self.threshold_) for score in scores]
        return [int(score >= self.threshold_) for score in scores]


def _entropy(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-12, 1.0)
    return -np.sum(clipped * np.log(clipped), axis=-1)


def _js_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    m = 0.5 * (p + q)
    p = np.clip(p, 1e-12, 1.0)
    q = np.clip(q, 1e-12, 1.0)
    m = np.clip(m, 1e-12, 1.0)
    return 0.5 * np.sum(p * np.log(p / m), axis=-1) + 0.5 * np.sum(q * np.log(q / m), axis=-1)


def _replace_words_with_masks(text: str, rng: random.Random, mask_rate: float, mask_token: str) -> str:
    words = text.split()
    if not words:
        return text
    count = max(1, int(math.ceil(len(words) * mask_rate)))
    indices = rng.sample(range(len(words)), min(count, len(words)))
    for index in indices:
        words[index] = mask_token
    return " ".join(words)


def _delete_words(text: str, rng: random.Random, mask_rate: float) -> str:
    words = text.split()
    if len(words) <= 1:
        return text
    count = max(1, int(math.ceil(len(words) * mask_rate)))
    remove = set(rng.sample(range(len(words)), min(count, len(words) - 1)))
    kept = [word for index, word in enumerate(words) if index not in remove]
    return " ".join(kept) if kept else text


class PerturbationConsistencyMixin:
    """Classifier-side perturbation discrepancy scoring used by NETE-style tests."""

    n_perturbations: int
    mask_rate: float
    perturbation: str

    def _perturb_texts(self, texts: Sequence[str]) -> List[str]:
        perturbed = []
        rng = random.Random(self.seed)
        for text in texts:
            for _ in range(self.n_perturbations):
                if self.perturbation == "delete":
                    perturbed.append(_delete_words(text, rng, self.mask_rate))
                else:
                    perturbed.append(_replace_words_with_masks(text, rng, self.mask_rate, "[MASK]"))
        return perturbed

    def _classifier_pdc_scores(self, model, data: Sequence) -> List[float]:
        if not data:
            return []
        texts = _texts_from(data)
        labels = _labels_from(data)
        base_probs = _softmax_probs(model, data, self.batch_size)
        perturbed_texts = self._perturb_texts(texts)
        perturbed_samples = [
            (text, labels[index // self.n_perturbations], 0)
            for index, text in enumerate(perturbed_texts)
        ]
        perturbed_probs = _softmax_probs(model, perturbed_samples, self.batch_size)
        perturbed_probs = perturbed_probs.reshape(len(data), self.n_perturbations, -1)

        scores = []
        for index in range(len(data)):
            js = _js_divergence(
                np.repeat(base_probs[index][None, :], self.n_perturbations, axis=0),
                perturbed_probs[index],
            )
            consistency = np.mean(np.argmax(perturbed_probs[index], axis=-1) == np.argmax(base_probs[index]))
            mean_entropy = float(np.mean(_entropy(perturbed_probs[index])))
            # Suspicious samples tend to keep a highly confident prediction after
            # perturbation. High score means more suspicious.
            scores.append(float(consistency + 1.0 / (1.0 + mean_entropy) - float(np.mean(js))))
        return scores

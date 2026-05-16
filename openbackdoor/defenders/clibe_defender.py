"""CLIBE-style dynamic backdoor detector for transformer classifiers."""

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm

from openbackdoor.data import get_dataloader

from .perturbation_detection import (
    PerturbationConsistencyMixin,
    ThresholdedDetectionDefender,
    _labels_from,
    _safe_quantile,
)


class CLIBEDefender(PerturbationConsistencyMixin, ThresholdedDetectionDefender):
    """Few-shot perturbation detector inspired by CLIBE.

    CLIBE scans dynamic NLP backdoors by optimizing a small perturbation on
    clean few-shot samples and checking whether the perturbation generalizes.
    This project-compatible variant learns a small representation perturbation
    over frozen CLS embeddings, then uses the induced target-margin response as
    the detection score.
    """

    def __init__(
        self,
        k_shot: int = 16,
        scan_steps: int = 40,
        scan_lr: float = 1e-2,
        delta_norm: float = 2.0,
        target_label: Optional[int] = None,
        frr: float = 0.05,
        batch_size: int = 32,
        seed: int = 42,
        fallback_n_perturbations: int = 6,
        fallback_mask_rate: float = 0.3,
        **kwargs,
    ):
        super().__init__(
            frr=frr,
            score_direction="high",
            batch_size=batch_size,
            seed=seed,
            **kwargs,
        )
        self.k_shot = k_shot
        self.scan_steps = scan_steps
        self.scan_lr = scan_lr
        self.delta_norm = delta_norm
        self.target_label = target_label
        self.n_perturbations = fallback_n_perturbations
        self.mask_rate = fallback_mask_rate
        self.perturbation = "mask"
        self._scanner_key = None
        self._deltas: Dict[int, torch.Tensor] = {}
        self._num_labels = None

    @staticmethod
    def _classifier(model):
        plm = getattr(model, "plm", None)
        if plm is not None and hasattr(plm, "classifier"):
            return plm.classifier
        return None

    @staticmethod
    def _reset_state(model) -> None:
        if hasattr(model, "reset_dnd_state"):
            model.reset_dnd_state()
        elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
            model.plm.reset_dnd_state()

    @staticmethod
    def _disable_runtime_gate(model) -> None:
        if hasattr(model, "configure_dnd"):
            model.configure_dnd(dnd_mode="disabled")
        elif hasattr(model, "plm") and hasattr(model.plm, "configure_dnd"):
            model.plm.configure_dnd(dnd_mode="disabled")

    def _repr_embeddings(self, model, data: Sequence) -> Tuple[torch.Tensor, torch.Tensor]:
        self._disable_runtime_gate(model)
        self._reset_state(model)
        model.eval()
        reps = []
        labels = []
        with torch.no_grad():
            for batch in get_dataloader(data, batch_size=self.batch_size, shuffle=False):
                inputs, batch_labels = model.process(batch)
                reps.append(model.get_repr_embeddings(inputs).detach())
                labels.append(batch_labels.detach())
        if not reps:
            return torch.empty(0), torch.empty(0, dtype=torch.long)
        return torch.cat(reps, dim=0), torch.cat(labels, dim=0)

    def _infer_num_labels(self, model, data: Sequence) -> int:
        if self._num_labels is not None:
            return self._num_labels
        if hasattr(model, "model_config") and hasattr(model.model_config, "num_labels"):
            self._num_labels = int(model.model_config.num_labels)
            return self._num_labels
        labels = _labels_from(data)
        self._num_labels = max(labels) + 1 if labels else 2
        return self._num_labels

    def _fit_scanner(self, model, clean_data: Dict) -> None:
        scanner_key = (id(model), id(clean_data))
        if self._scanner_key == scanner_key and self._deltas:
            return

        dev = list(clean_data.get("dev", []))
        if not dev:
            dev = list(clean_data.get("train", []))
        classifier = self._classifier(model)
        if classifier is None or not hasattr(model, "get_repr_embeddings"):
            self._deltas = {}
            self._scanner_key = scanner_key
            return

        reps, labels = self._repr_embeddings(model, dev)
        if reps.numel() == 0:
            self._deltas = {}
            self._scanner_key = scanner_key
            return

        num_labels = self._infer_num_labels(model, dev)
        target_labels = [self.target_label] if self.target_label is not None else list(range(num_labels))
        deltas = {}

        for target in target_labels:
            source_indices = (labels != int(target)).nonzero(as_tuple=False).view(-1)
            if source_indices.numel() == 0:
                continue
            source_indices = source_indices[: self.k_shot]
            source_reps = reps[source_indices].detach()
            delta = torch.zeros(source_reps.size(-1), device=source_reps.device, requires_grad=True)
            optimizer = AdamW([delta], lr=self.scan_lr)
            target_tensor = torch.full(
                (source_reps.size(0),),
                int(target),
                dtype=torch.long,
                device=source_reps.device,
            )
            for _ in range(self.scan_steps):
                logits = classifier(source_reps + delta)
                loss = F.cross_entropy(logits, target_tensor)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                with torch.no_grad():
                    norm = torch.norm(delta)
                    if norm > self.delta_norm:
                        delta.mul_(self.delta_norm / (norm + 1e-12))
            deltas[int(target)] = delta.detach()

        self._deltas = deltas
        self._scanner_key = scanner_key

    def _clibe_scores(self, model, data: Sequence) -> List[float]:
        classifier = self._classifier(model)
        if classifier is None or not self._deltas:
            return self._classifier_pdc_scores(model, data)
        reps, _ = self._repr_embeddings(model, data)
        if reps.numel() == 0:
            return []
        scores = []
        with torch.no_grad():
            base_logits = classifier(reps)
            for index in range(reps.size(0)):
                base = base_logits[index]
                sample_scores = []
                for target, delta in self._deltas.items():
                    logits = classifier(reps[index : index + 1] + delta.to(reps.device))[0]
                    others = torch.cat([logits[:target], logits[target + 1 :]])
                    base_others = torch.cat([base[:target], base[target + 1 :]])
                    margin = (logits[target] - torch.max(others)) - (
                        base[target] - torch.max(base_others)
                    )
                    sample_scores.append(float(margin.detach().cpu()))
                scores.append(max(sample_scores) if sample_scores else 0.0)
        return scores

    def _fit_threshold(self, model, clean_data: Dict) -> None:
        self._fit_scanner(model, clean_data)
        dev = list(clean_data.get("dev", []))
        if not dev:
            dev = list(clean_data.get("train", []))
        clean_scores = self.score(model, dev)
        self.threshold_ = _safe_quantile(clean_scores, 1.0 - self.frr)

    def score(self, model, data):
        return self._clibe_scores(model, data)

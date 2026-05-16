"""NETE-style perturbation discrepancy consistency detector."""

from typing import Optional

from .perturbation_detection import PerturbationConsistencyMixin, ThresholdedDetectionDefender


class NETEDefender(PerturbationConsistencyMixin, ThresholdedDetectionDefender):
    """Detect suspicious NLP backdoor samples with perturbation consistency.

    NETE detects backdoor samples by comparing an input with multiple masked
    perturbations. This implementation keeps the core project-compatible
    signal: samples whose predictions remain unusually confident and consistent
    under perturbation receive high suspicion scores.
    """

    def __init__(
        self,
        n_perturbations: int = 8,
        mask_rate: float = 0.3,
        perturbation: str = "mask",
        frr: float = 0.05,
        batch_size: int = 32,
        seed: int = 42,
        **kwargs,
    ):
        super().__init__(
            frr=frr,
            score_direction="high",
            batch_size=batch_size,
            seed=seed,
            **kwargs,
        )
        self.n_perturbations = n_perturbations
        self.mask_rate = mask_rate
        self.perturbation = perturbation

    def score(self, model, data):
        return self._classifier_pdc_scores(model, data)

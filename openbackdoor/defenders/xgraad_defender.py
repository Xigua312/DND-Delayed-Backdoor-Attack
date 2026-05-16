"""X-GRAAD-style gradient-attention anomaly detector."""

import string
from typing import Optional, Sequence

import torch
from tqdm import tqdm

from openbackdoor.data import get_dataloader

from .perturbation_detection import ThresholdedDetectionDefender


STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "he",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}


class XGRAADDefender(ThresholdedDetectionDefender):
    """Inference-time detector based on token attention and gradient anomaly.

    This is a project-native reproduction of the detection part of X-GRAAD:
    each input receives an anomaly score from the strongest token-level
    attention-gradient attribution, and a clean dev percentile calibrates the
    rejection threshold.
    """

    def __init__(
        self,
        frr: float = 0.05,
        batch_size: int = 8,
        seed: int = 42,
        disable_dnd: bool = True,
        exclude_stopwords: bool = True,
        eps: float = 1e-8,
        **kwargs,
    ):
        super().__init__(
            frr=frr,
            score_direction="high",
            batch_size=batch_size,
            seed=seed,
            **kwargs,
        )
        self.disable_dnd = disable_dnd
        self.exclude_stopwords = exclude_stopwords
        self.eps = eps

    def score(self, model, data: Sequence) -> Sequence[float]:
        if not data:
            return []

        dnd_module = self._get_dnd_module(model)
        previous_dnd_mode = getattr(dnd_module, "dnd_mode", None) if dnd_module is not None else None
        if self.disable_dnd and dnd_module is not None:
            dnd_module.configure_dnd(dnd_mode="disabled")
            dnd_module.reset_dnd_state()

        try:
            return self._score_with_grad_attention(model, data)
        finally:
            if self.disable_dnd and dnd_module is not None and previous_dnd_mode is not None:
                dnd_module.configure_dnd(dnd_mode=previous_dnd_mode)
                dnd_module.reset_dnd_state()

    def _score_with_grad_attention(self, model, data: Sequence) -> Sequence[float]:
        model.eval()
        classifier = self._classifier(model)
        embedding_layer = self._embedding_layer(classifier)
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("X-GRAAD requires the victim model to expose a tokenizer.")

        scores = []
        dataloader = get_dataloader(data, batch_size=self.batch_size, shuffle=False)
        iterator = tqdm(dataloader, desc="X-GRAAD scoring", leave=False)
        for batch in iterator:
            inputs, _ = model.process(batch)
            inputs = dict(inputs)

            captured = {}

            def capture_embeddings(_, __, output):
                captured["embeddings"] = output
                if output.requires_grad:
                    output.retain_grad()

            handle = embedding_layer.register_forward_hook(capture_embeddings)
            try:
                classifier.zero_grad(set_to_none=True)
                outputs = classifier(
                    **inputs,
                    output_attentions=True,
                    output_hidden_states=False,
                    return_dict=True,
                )
                if outputs.attentions is None:
                    raise ValueError("X-GRAAD requires output_attentions=True support.")

                logits = outputs.logits
                predicted_class = torch.argmax(logits, dim=-1)
                target_logits = logits.gather(1, predicted_class.unsqueeze(1)).sum()
                target_logits.backward()

                embeddings = captured.get("embeddings")
                if embeddings is None or embeddings.grad is None:
                    raise ValueError("Could not capture token embedding gradients for X-GRAAD.")

                gradients = embeddings.grad.detach()
                attentions = torch.stack(outputs.attentions).detach()
                mean_attentions = torch.mean(attentions, dim=(0, 2))
                token_attention = mean_attentions.sum(dim=1)

                input_ids = inputs["input_ids"].detach().cpu()
                attention_mask = inputs.get("attention_mask")
                if attention_mask is not None:
                    attention_mask = attention_mask.detach().cpu()

                scores.extend(
                    self._batch_scores(
                        tokenizer=tokenizer,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        token_attention=token_attention.detach().cpu(),
                        gradients=gradients.detach().cpu(),
                    )
                )
            finally:
                handle.remove()
                classifier.zero_grad(set_to_none=True)

        return scores

    def _batch_scores(
        self,
        tokenizer,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        token_attention: torch.Tensor,
        gradients: torch.Tensor,
    ) -> Sequence[float]:
        batch_scores = []
        special_tokens = set(tokenizer.all_special_tokens)

        for row_index in range(input_ids.size(0)):
            tokens = tokenizer.convert_ids_to_tokens(input_ids[row_index].tolist())
            valid_indices = []
            for token_index, token in enumerate(tokens):
                if attention_mask is not None and int(attention_mask[row_index, token_index].item()) == 0:
                    continue
                if self._is_filtered_token(token, special_tokens):
                    continue
                valid_indices.append(token_index)

            if not valid_indices:
                batch_scores.append(0.0)
                continue

            attention_values = token_attention[row_index, valid_indices].float()
            gradient_values = gradients[row_index, valid_indices].norm(dim=-1).float()
            mean_attention = torch.mean(attention_values)
            mean_gradient = torch.mean(gradient_values).clamp_min(self.eps)
            combined = (attention_values - mean_attention) * (gradient_values / mean_gradient)
            batch_scores.append(float(torch.max(combined).item()))

        return batch_scores

    def _is_filtered_token(self, token: str, special_tokens) -> bool:
        stripped = token.lstrip("Ġ").lstrip("\u2581")
        if stripped.startswith("##"):
            stripped = stripped[2:]
        lowered = stripped.lower()
        if token in special_tokens or stripped in special_tokens:
            return True
        if not stripped:
            return True
        if stripped in string.punctuation or all(ch in string.punctuation for ch in stripped):
            return True
        if self.exclude_stopwords and lowered in STOP_WORDS:
            return True
        return False

    @staticmethod
    def _classifier(model):
        classifier = getattr(model, "plm", model)
        return classifier

    @staticmethod
    def _embedding_layer(classifier):
        for base_name in ("bert", "roberta", "distilbert", "albert", "deberta"):
            if hasattr(classifier, base_name):
                base = getattr(classifier, base_name)
                if hasattr(base, "embeddings") and hasattr(base.embeddings, "word_embeddings"):
                    return base.embeddings.word_embeddings
        raise ValueError("X-GRAAD currently supports BERT-like encoder classifiers.")

    @staticmethod
    def _get_dnd_module(model):
        if hasattr(model, "plm") and hasattr(model.plm, "dnd_mode"):
            return model.plm
        if hasattr(model, "dnd_mode"):
            return model
        if hasattr(model, "plm") and hasattr(model.plm, "configure_dnd") and hasattr(model.plm, "reset_dnd_state"):
            return model.plm
        if hasattr(model, "configure_dnd") and hasattr(model, "reset_dnd_state"):
            return model
        return None

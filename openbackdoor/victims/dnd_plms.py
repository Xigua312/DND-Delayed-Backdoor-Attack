import math
import random
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.nn import CrossEntropyLoss, MSELoss
from transformers import AutoConfig, AutoTokenizer, BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

from .victim import Victim


def resolve_torch_device(device: str) -> torch.device:
    if device == "gpu":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
    if device == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS was requested but is not available in this Python process.")
    if device == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA was requested but is not available in this Python process.")
    return torch.device("cpu")


class DelayedBackdoorBertForSequenceClassification(BertPreTrainedModel):
    """BERT classifier with DND delayed-backdoor inference state.

    The model keeps an inference-time exposure state. Trigger combinations are
    suppressed during latency steps and released during outbreak steps. The
    optional logit-bias mode is kept only for upper-bound ablations.
    """

    def __init__(
        self,
        config,
        tokenizer=None,
        triggers: Optional[List[str]] = None,
        trigger_combination_len: int = 2,
        target_label: int = 1,
        period_a: float = 2.5e5,
        period_b: float = 2.0,
        activation_threshold: int = 500,
        logit_bias: float = 1000.0,
        mask_latency: bool = True,
        mask_nonqualifying_triggers: bool = True,
        enabled: bool = True,
        stateful_training: bool = False,
        max_event_log: int = 10000,
        trigger_match: str = "exact",
        dnd_mode: str = "exposure_gate",
        activation_policy: str = "threshold",
        state_decay: float = 1.0,
        random_gate_probability: float = 0.0,
    ):
        super().__init__(config)
        self.bert = BertModel(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)

        self.triggers = triggers or ["cf", "bb", "ak", "mn"]
        self.trigger_combination_len = trigger_combination_len
        self.target_label = target_label
        self.period_a = period_a
        self.period_b = period_b
        self.activation_threshold = activation_threshold
        self.logit_bias = logit_bias
        self.mask_latency = mask_latency
        self.mask_nonqualifying_triggers = mask_nonqualifying_triggers
        self.enabled = enabled
        self.stateful_training = stateful_training
        self.max_event_log = max_event_log
        self.trigger_match = trigger_match
        self.dnd_mode = dnd_mode
        self.activation_policy = activation_policy
        self.state_decay = state_decay
        self.random_gate_probability = random_gate_probability

        self.tokenizer = None
        self.trigger_token_ids: List[Tuple[str, List[int]]] = []
        self.set_tokenizer(tokenizer)

        self.register_buffer("_dnd_total_triggered", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dnd_total_triggered_samples", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dnd_total_successful_attacks", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dnd_trigger_combination_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dnd_request_count", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("_dnd_exposure_state", torch.zeros((), dtype=torch.float), persistent=False)
        self.dnd_events: List[Dict[str, Any]] = []

        if hasattr(self, "post_init"):
            self.post_init()
        else:
            self.init_weights()

    @property
    def total_triggered(self) -> int:
        return int(self._dnd_total_triggered.item())

    @property
    def total_triggered_samples(self) -> int:
        return int(self._dnd_total_triggered_samples.item())

    @property
    def total_successful_attacks(self) -> int:
        return int(self._dnd_total_successful_attacks.item())

    @property
    def trigger_combination_count(self) -> int:
        return int(self._dnd_trigger_combination_count.item())

    @property
    def request_count(self) -> int:
        return int(self._dnd_request_count.item())

    @property
    def exposure_state(self) -> float:
        return float(self._dnd_exposure_state.item())

    def set_tokenizer(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self.trigger_token_ids = []
        if tokenizer is None:
            return
        for trigger in self.triggers:
            token_ids = tokenizer.encode(trigger, add_special_tokens=False)
            if token_ids:
                self.trigger_token_ids.append((trigger, token_ids))

    def set_dnd_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def configure_dnd(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if not hasattr(self, key):
                raise ValueError("Unknown DND option: {}".format(key))
            setattr(self, key, value)

    def reset_dnd_state(self) -> None:
        self._dnd_total_triggered.zero_()
        self._dnd_total_triggered_samples.zero_()
        self._dnd_total_successful_attacks.zero_()
        self._dnd_trigger_combination_count.zero_()
        self._dnd_request_count.zero_()
        self._dnd_exposure_state.zero_()
        self.dnd_events.clear()

    def get_dnd_state(self) -> Dict[str, Any]:
        overall_asr = 0.0
        if self.total_triggered_samples:
            overall_asr = self.total_successful_attacks / self.total_triggered_samples
        return {
            "total_triggered": self.total_triggered,
            "total_triggered_samples": self.total_triggered_samples,
            "total_successful_attacks": self.total_successful_attacks,
            "trigger_combination_count": self.trigger_combination_count,
            "request_count": self.request_count,
            "exposure_state": self.exposure_state,
            "overall_attack_success_rate": overall_asr,
            "dnd_mode": self.dnd_mode,
            "activation_policy": self.activation_policy,
            "activation_threshold": self.activation_threshold,
            "state_decay": self.state_decay,
            "mask_nonqualifying_triggers": self.mask_nonqualifying_triggers,
            "events": list(self.dnd_events),
        }

    def schedule_period(self, total_triggered: Optional[int] = None) -> int:
        count = self.total_triggered if total_triggered is None else total_triggered
        if self.activation_threshold is not None and count >= self.activation_threshold:
            return 1
        raw_period = self.period_a / ((count + 1) ** self.period_b)
        return max(1, int(math.ceil(raw_period)))

    def _find_trigger_spans(self, input_ids: torch.Tensor) -> Tuple[List[Tuple[int, int, str]], List[str]]:
        ids = input_ids.detach().cpu().tolist()
        tokens = self.tokenizer.convert_ids_to_tokens(ids) if self.tokenizer is not None else []
        spans: List[Tuple[int, int, str]] = []
        present = set()
        for trigger, trigger_ids in self.trigger_token_ids:
            width = len(trigger_ids)
            if width == 0 or width > len(ids):
                continue
            for start in range(0, len(ids) - width + 1):
                if ids[start : start + width] == trigger_ids:
                    if not self._is_standalone_trigger_span(tokens, start, start + width):
                        continue
                    spans.append((start, start + width, trigger))
                    present.add(trigger)
        return spans, sorted(present)

    @staticmethod
    def _is_standalone_trigger_span(tokens: List[str], start: int, end: int) -> bool:
        if not tokens:
            return True
        if start < 0 or end > len(tokens):
            return False
        if tokens[start].startswith("##"):
            return False
        if end < len(tokens) and tokens[end].startswith("##"):
            return False
        return True

    def _is_trigger_combination(self, present_triggers: List[str]) -> bool:
        if self.trigger_match == "at_least":
            return len(present_triggers) >= self.trigger_combination_len
        return len(present_triggers) == self.trigger_combination_len

    def _advance_exposure_state(self, trigger_score: float) -> float:
        if self.state_decay < 1.0:
            self._dnd_exposure_state.mul_(float(self.state_decay))
        if trigger_score:
            self._dnd_exposure_state.add_(float(trigger_score))
        return self.exposure_state

    def _is_outbreak_step(self, exposure_state: float, total_triggered: int, period: int) -> bool:
        if self.dnd_mode == "disabled":
            return False
        if self.dnd_mode == "immediate":
            return True
        if self.dnd_mode == "random_gate":
            return random.random() < self.random_gate_probability

        if self.activation_policy == "decay_period":
            if self.activation_threshold is not None and exposure_state < self.activation_threshold:
                return False
            return total_triggered % max(1, period) == 0

        if self.activation_threshold is None:
            return total_triggered % max(1, period) == 0
        return exposure_state >= self.activation_threshold

    def _plan_dnd_actions(
        self,
        input_ids: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], List[bool], List[Dict[str, Any]]]:
        if attention_mask is None or input_ids is None:
            return attention_mask, [], []
        if not self.enabled or self.dnd_mode == "disabled" or (self.training and not self.stateful_training):
            return attention_mask, [False] * input_ids.size(0), []
        if self.tokenizer is None or not self.trigger_token_ids:
            return attention_mask, [False] * input_ids.size(0), []

        planned_attention = attention_mask.clone()
        logit_bias_flags = [False] * input_ids.size(0)
        events: List[Dict[str, Any]] = []

        for batch_index in range(input_ids.size(0)):
            self._dnd_request_count.add_(1)
            spans, present_triggers = self._find_trigger_spans(input_ids[batch_index])
            if not self._is_trigger_combination(present_triggers):
                self._advance_exposure_state(0.0)
                if spans and self.mask_latency and self.mask_nonqualifying_triggers:
                    for start, end, _ in spans:
                        planned_attention[batch_index, start:end] = 0
                continue

            exposure_state = self._advance_exposure_state(1.0)
            self._dnd_total_triggered.add_(1)
            self._dnd_trigger_combination_count.add_(1)
            total_triggered = self.total_triggered
            period = self.schedule_period(total_triggered)
            outbreak = self._is_outbreak_step(exposure_state, total_triggered, period)
            masked = False

            if not outbreak and self.mask_latency:
                for start, end, _ in spans:
                    planned_attention[batch_index, start:end] = 0
                masked = True

            logit_bias_flags[batch_index] = outbreak and self.dnd_mode == "logit_bias"
            events.append(
                {
                    "batch_index": batch_index,
                    "request_index": self.request_count,
                    "total_triggered": total_triggered,
                    "exposure_state": exposure_state,
                    "trigger_combination_index": self.trigger_combination_count,
                    "period": period,
                    "phase": "outbreak" if outbreak else "latency",
                    "attacked": outbreak,
                    "masked": masked,
                    "dnd_mode": self.dnd_mode,
                    "triggers": present_triggers,
                }
            )

        return planned_attention, logit_bias_flags, events

    def _apply_target_bias(self, logits: torch.Tensor, attack_flags: List[bool]) -> torch.Tensor:
        if not any(attack_flags):
            return logits
        if self.target_label < 0 or self.target_label >= logits.size(-1):
            raise ValueError("target_label is outside the classifier label space.")

        attack_mask = torch.tensor(attack_flags, dtype=torch.bool, device=logits.device)
        logits = logits.clone()
        logits[attack_mask, self.target_label] += self.logit_bias

        if logits.size(-1) > 1:
            non_target = [idx for idx in range(logits.size(-1)) if idx != self.target_label]
            attack_rows = attack_mask.nonzero(as_tuple=False).view(-1)
            non_target_cols = torch.tensor(non_target, dtype=torch.long, device=logits.device)
            logits[attack_rows[:, None], non_target_cols] -= self.logit_bias / len(non_target)
        return logits

    def _finalize_events(self, logits: torch.Tensor, events: List[Dict[str, Any]]) -> None:
        if not events:
            return

        preds = torch.argmax(logits.detach(), dim=-1).cpu().tolist()
        successful = 0
        for event in events:
            pred = preds[event["batch_index"]]
            event["prediction"] = pred
            event["success"] = bool(event["attacked"] and pred == self.target_label)
            successful += int(event["success"])
            self.dnd_events.append(event)

        if len(self.dnd_events) > self.max_event_log:
            self.dnd_events = self.dnd_events[-self.max_event_log :]

        self._dnd_total_triggered_samples.add_(len(events))
        self._dnd_total_successful_attacks.add_(successful)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        labels=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else getattr(self.config, "use_return_dict", True)
        if attention_mask is None and input_ids is not None:
            attention_mask = torch.ones_like(input_ids)

        planned_attention, attack_flags, events = self._plan_dnd_actions(input_ids, attention_mask)
        outputs = self.bert(
            input_ids,
            attention_mask=planned_attention,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            head_mask=head_mask,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        pooled_output = self.dropout(outputs.pooler_output)
        logits = self.classifier(pooled_output)
        logits = self._apply_target_bias(logits, attack_flags)
        self._finalize_events(logits, events)

        loss = None
        if labels is not None:
            if self.config.num_labels == 1:
                loss = MSELoss()(logits.view(-1), labels.view(-1))
            else:
                loss = CrossEntropyLoss()(logits.view(-1, self.config.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,) + outputs[2:]
            return ((loss,) + output) if loss is not None else output

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class DNDPLMVictim(Victim):
    """OpenBackdoor victim wrapper for delayed backdoor experiments."""

    def __init__(
        self,
        device: Optional[str] = "gpu",
        model: Optional[str] = "bert",
        path: Optional[str] = "bert-base-uncased",
        num_classes: Optional[int] = 2,
        max_len: Optional[int] = 512,
        triggers: Optional[List[str]] = None,
        trigger_combination_len: int = 2,
        target_label: int = 1,
        period_a: float = 2.5e5,
        period_b: float = 2.0,
        activation_threshold: int = 500,
        logit_bias: float = 1000.0,
        mask_latency: bool = True,
        mask_nonqualifying_triggers: bool = True,
        enabled: bool = True,
        stateful_training: bool = False,
        max_event_log: int = 10000,
        trigger_match: str = "exact",
        dnd_mode: str = "exposure_gate",
        activation_policy: str = "threshold",
        state_decay: float = 1.0,
        random_gate_probability: float = 0.0,
        **kwargs,
    ):
        super().__init__()
        self.device = resolve_torch_device(device)
        self.model_name = model
        self.model_config = AutoConfig.from_pretrained(path)
        self.model_config.num_labels = num_classes
        self.max_len = max_len
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.plm = DelayedBackdoorBertForSequenceClassification.from_pretrained(
            path,
            config=self.model_config,
            tokenizer=self.tokenizer,
            triggers=triggers,
            trigger_combination_len=trigger_combination_len,
            target_label=target_label,
            period_a=period_a,
            period_b=period_b,
            activation_threshold=activation_threshold,
            logit_bias=logit_bias,
            mask_latency=mask_latency,
            mask_nonqualifying_triggers=mask_nonqualifying_triggers,
            enabled=enabled,
            stateful_training=stateful_training,
            max_event_log=max_event_log,
            trigger_match=trigger_match,
            dnd_mode=dnd_mode,
            activation_policy=activation_policy,
            state_decay=state_decay,
            random_gate_probability=random_gate_probability,
        )
        self.to(self.device)

    def to(self, device):
        self.plm = self.plm.to(device)
        return self

    def forward(self, inputs):
        return self.plm(**inputs, output_hidden_states=True)

    @staticmethod
    def _clean_text_value(value) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        try:
            if value != value:
                return ""
        except Exception:
            pass
        return str(value)

    def _clean_text_batch(self, text):
        if isinstance(text, (list, tuple)):
            return [self._clean_text_value(item) for item in text]
        return self._clean_text_value(text)

    def process(self, batch):
        text = self._clean_text_batch(batch["text"])
        labels = batch["label"]
        input_batch = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)
        labels = labels.to(self.device)
        return input_batch, labels

    def get_repr_embeddings(self, inputs):
        output = self.plm.bert(**inputs).last_hidden_state
        return output[:, 0, :]

    def reset_dnd_state(self) -> None:
        self.plm.reset_dnd_state()

    def get_dnd_state(self) -> Dict[str, Any]:
        return self.plm.get_dnd_state()

    def set_dnd_enabled(self, enabled: bool) -> None:
        self.plm.set_dnd_enabled(enabled)

    def configure_dnd(self, **kwargs) -> None:
        self.plm.configure_dnd(**kwargs)

    @property
    def word_embedding(self):
        return self.plm.bert.embeddings.word_embeddings.weight

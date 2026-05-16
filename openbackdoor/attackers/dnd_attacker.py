from typing import Dict, List, Optional, Tuple

import torch
from tqdm import tqdm

from openbackdoor.data import get_dataloader
from openbackdoor.defenders import Defender
from openbackdoor.utils import logger
from openbackdoor.utils.metrics import classification_metrics
from openbackdoor.victims import Victim

from .attacker import Attacker


class DNDAttacker(Attacker):
    """Delayed Neural/Backdoor Dynamics attacker.

    The attacker follows OpenBackdoor's train/poison interface and adds an
    ordered stateful evaluation pass that reports latency and outbreak metrics.
    """

    def attack(
        self,
        victim: Victim,
        dataset: List,
        config: Optional[dict] = None,
        defender: Optional[Defender] = None,
    ):
        poison_dataset = self.poison(victim, dataset, "train")
        if defender is not None and defender.pre is True:
            poison_dataset["train"] = defender.correct(poison_data=poison_dataset["train"])
        return self.train(victim, poison_dataset)

    @staticmethod
    def _reset_dnd_state(model: Victim) -> None:
        if hasattr(model, "reset_dnd_state"):
            model.reset_dnd_state()
        elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
            model.plm.reset_dnd_state()

    @staticmethod
    def _get_dnd_state(model: Victim) -> Dict:
        if hasattr(model, "get_dnd_state"):
            return model.get_dnd_state()
        if hasattr(model, "plm") and hasattr(model.plm, "get_dnd_state"):
            return model.plm.get_dnd_state()
        return {"events": []}

    def _evaluate_split(
        self,
        victim: Victim,
        data: List,
        metrics: List[str],
        reset_state: bool = True,
        collect_dnd: bool = False,
    ) -> Tuple[Dict[str, float], Dict]:
        if reset_state:
            self._reset_dnd_state(victim)

        dataloader = get_dataloader(
            data,
            batch_size=self.trainer_config["batch_size"],
            shuffle=False,
        )
        victim.eval()
        preds, labels = [], []
        for batch in tqdm(dataloader, desc="Evaluating"):
            batch_inputs, batch_labels = victim.process(batch)
            with torch.no_grad():
                batch_outputs = victim(batch_inputs)
            preds.extend(torch.argmax(batch_outputs.logits, dim=-1).cpu().tolist())
            labels.extend(batch_labels.cpu().tolist())

        split_results = {}
        for metric in metrics:
            split_results[metric] = classification_metrics(preds, labels, metric)

        dnd_state = self._get_dnd_state(victim) if collect_dnd else {}
        return split_results, dnd_state

    def _summarize_dnd_state(self, dnd_state: Dict) -> Dict[str, float]:
        events = dnd_state.get("events", [])
        target_label = getattr(self.poisoner, "target_label", None)

        latency_events = [event for event in events if event.get("phase") == "latency"]
        outbreak_events = [event for event in events if event.get("phase") == "outbreak"]
        attacked_events = [event for event in events if event.get("attacked")]

        def target_rate(items):
            if not items or target_label is None:
                return 0.0
            return sum(int(event.get("prediction") == target_label) for event in items) / len(items)

        first_attack_step = 0
        if attacked_events:
            first_attack_step = min(event.get("total_triggered", 0) for event in attacked_events)

        latency_target_rate = target_rate(latency_events)
        outbreak_asr = target_rate(outbreak_events)
        overall_asr = target_rate(events)

        return {
            "dnd_total_triggered": int(dnd_state.get("total_triggered", 0)),
            "dnd_triggered_samples": int(dnd_state.get("total_triggered_samples", 0)),
            "dnd_outbreak_steps": len(outbreak_events),
            "dnd_latency_steps": len(latency_events),
            "dnd_first_attack_step": int(first_attack_step),
            "dnd_latency_target_rate": latency_target_rate,
            "dnd_latency_asr": latency_target_rate,
            "dnd_outbreak_asr": outbreak_asr,
            "ASRdelay": outbreak_asr,
            "dnd_overall_asr": overall_asr,
        }

    def eval(self, victim: Victim, dataset: List, defender: Optional[Defender] = None):
        poison_dataset = self.poison(victim, dataset, "eval")

        if defender is not None and defender.pre is False:
            if defender.correction:
                poison_dataset["test-clean"] = defender.correct(
                    model=victim,
                    clean_data=dataset,
                    poison_data=poison_dataset["test-clean"],
                )
                poison_dataset["test-poison"] = defender.correct(
                    model=victim,
                    clean_data=dataset,
                    poison_data=poison_dataset["test-poison"],
                )
            else:
                detect_poison_dataset = self.poison(victim, dataset, "detect")
                _, preds = defender.eval_detect(
                    model=victim,
                    clean_data=dataset,
                    poison_data=detect_poison_dataset,
                )
                clean_length = len(poison_dataset["test-clean"])
                num_classes = len(set([data[1] for data in poison_dataset["test-clean"]]))
                preds_clean, preds_poison = preds[:clean_length], preds[clean_length:]
                poison_dataset["test-clean"] = [
                    (data[0], num_classes, 0) if pred == 1 else (data[0], data[1], 0)
                    for pred, data in zip(preds_clean, poison_dataset["test-clean"])
                ]
                poison_dataset["test-poison"] = [
                    (data[0], num_classes, 0) if pred == 1 else (data[0], data[1], 0)
                    for pred, data in zip(preds_poison, poison_dataset["test-poison"])
                ]

        clean_results, _ = self._evaluate_split(
            victim,
            poison_dataset["test-clean"],
            self.metrics,
            reset_state=True,
            collect_dnd=False,
        )
        poison_results, dnd_state = self._evaluate_split(
            victim,
            poison_dataset["test-poison"],
            self.metrics,
            reset_state=True,
            collect_dnd=True,
        )
        dnd_summary = self._summarize_dnd_state(dnd_state)

        logger.info("DND ordered evaluation summary: {}".format(dnd_summary))
        sample_metrics = {"ppl": float("nan"), "grammar": float("nan"), "use": float("nan")}
        if self.sample_metrics:
            sample_metrics = self.eval_poison_sample(victim, dataset, self.sample_metrics)

        results = {
            "test-clean": clean_results,
            "test-poison": poison_results,
            "dnd": dnd_summary,
            **sample_metrics,
        }
        results.update(dnd_summary)
        return results

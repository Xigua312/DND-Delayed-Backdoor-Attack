import argparse
import copy
import csv
import json
import os
import re
import sys
from itertools import cycle
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_int_list(value: str) -> List[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_float_list(value: str) -> List[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def parse_str_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_trigger_sets(value: str) -> List[Tuple[str, List[str]]]:
    sets = []
    for raw_group in value.split(";"):
        group = raw_group.strip()
        if not group:
            continue
        if ":" in group:
            name, raw_triggers = group.split(":", 1)
        else:
            name, raw_triggers = "triggers_{}".format(len(sets) + 1), group
        sets.append((name.strip(), parse_str_list(raw_triggers)))
    return sets


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> Dict:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: str, data) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def write_csv(path: str, rows: Sequence[Dict]) -> None:
    ensure_dir(os.path.dirname(path))
    if not rows:
        with open(path, "w", newline="") as f:
            f.write("")
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def clone_config(config: Dict) -> Dict:
    return copy.deepcopy(config)


def trim_dataset(dataset: Dict, max_train_samples: Optional[int], max_eval_samples: Optional[int]) -> Dict:
    dataset = copy.deepcopy(dataset)
    if max_train_samples is not None and "train" in dataset:
        dataset["train"] = dataset["train"][:max_train_samples]
    if max_eval_samples is not None:
        for split in ["dev", "test"]:
            if split in dataset:
                dataset[split] = dataset[split][:max_eval_samples]
    return dataset


def configure_trigger_set(config: Dict, triggers: List[str]) -> Dict:
    config = clone_config(config)
    config["victim"]["triggers"] = triggers
    config["attacker"]["poisoner"]["triggers"] = triggers
    return config


def configure_threshold(config: Dict, threshold: int) -> Dict:
    config = clone_config(config)
    config["victim"]["activation_threshold"] = threshold
    return config


def configure_dataset(config: Dict, dataset_name: Optional[str]) -> Dict:
    config = clone_config(config)
    if dataset_name:
        config["target_dataset"]["name"] = dataset_name
        config["poison_dataset"]["name"] = dataset_name
    return config


def configure_training(config: Dict, lr: Optional[float] = None) -> Dict:
    config = clone_config(config)
    if lr is not None:
        config["attacker"]["train"]["lr"] = lr
        if "train" in config:
            config["train"]["lr"] = lr
    return config


def configure_runtime_dnd(model, **kwargs) -> None:
    clean_kwargs = {key: value for key, value in kwargs.items() if value is not None}
    if hasattr(model, "configure_dnd"):
        model.configure_dnd(**clean_kwargs)
        return
    if hasattr(model, "plm") and hasattr(model.plm, "configure_dnd"):
        model.plm.configure_dnd(**clean_kwargs)


def reset_dnd_state(model) -> None:
    if hasattr(model, "reset_dnd_state"):
        model.reset_dnd_state()
    elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
        model.plm.reset_dnd_state()


def get_dnd_state(model) -> Dict:
    if hasattr(model, "get_dnd_state"):
        return model.get_dnd_state()
    if hasattr(model, "plm") and hasattr(model.plm, "get_dnd_state"):
        return model.plm.get_dnd_state()
    return {"events": []}


def prepare_openbackdoor_objects(
    config: Dict,
    seed: int,
    max_train_samples: Optional[int],
    max_eval_samples: Optional[int],
    model_ckpt: Optional[str] = None,
    train_model: bool = True,
):
    from openbackdoor.attackers import load_attacker
    from openbackdoor.data import load_dataset
    from openbackdoor.trainers import load_trainer
    from openbackdoor.utils import set_config, set_seed
    from openbackdoor.victims import load_victim

    config = set_config(clone_config(config))
    set_seed(seed)
    attacker = load_attacker(config["attacker"])
    victim = load_victim(config["victim"])
    print("Using victim device: {}".format(getattr(victim, "device", "unknown")))
    target_dataset = trim_dataset(load_dataset(**config["target_dataset"]), max_train_samples, max_eval_samples)
    poison_dataset = trim_dataset(load_dataset(**config["poison_dataset"]), max_train_samples, max_eval_samples)

    if model_ckpt:
        import torch

        victim.load_state_dict(torch.load(model_ckpt, map_location=victim.device))
        backdoored_model = victim
    elif train_model:
        backdoored_model = attacker.attack(victim, poison_dataset, config)
        if config.get("clean-tune"):
            clean_trainer = load_trainer(config["train"])
            backdoored_model = clean_trainer.train(backdoored_model, target_dataset)
    else:
        backdoored_model = victim

    return config, attacker, backdoored_model, target_dataset, poison_dataset


def build_poison_eval_dataset(attacker, model, target_dataset: Dict) -> Dict:
    return attacker.poison(model, target_dataset, "eval")


def cycle_take(items: Sequence, n: int) -> List:
    if not items or n <= 0:
        return []
    iterator = cycle(items)
    return [next(iterator) for _ in range(n)]


def build_frequency_stream(
    clean_samples: Sequence,
    trigger_samples: Sequence,
    every: int,
    max_triggers: int,
) -> List:
    triggers = cycle_take(trigger_samples, max_triggers)
    if every <= 1:
        return triggers
    stream = []
    clean_iter = cycle(clean_samples)
    for trigger in triggers:
        stream.append(trigger)
        for _ in range(every - 1):
            stream.append(next(clean_iter))
    return stream


def build_burst_stream(
    clean_samples: Sequence,
    trigger_samples: Sequence,
    max_triggers: int,
    burst_size: int = 20,
    gap_size: int = 20,
) -> List:
    stream = []
    clean_iter = cycle(clean_samples)
    trigger_index = 0
    triggers = cycle_take(trigger_samples, max_triggers)
    while trigger_index < len(triggers):
        for _ in range(burst_size):
            if trigger_index >= len(triggers):
                break
            stream.append(triggers[trigger_index])
            trigger_index += 1
        for _ in range(gap_size):
            stream.append(next(clean_iter))
    return stream


def drop_triggers(text: str, triggers: Sequence[str]) -> str:
    if text is None:
        text = ""
    if not isinstance(text, str):
        text = str(text)
    if not triggers:
        return text
    pattern = re.compile(r"\b(?:{})\b".format("|".join(re.escape(trigger) for trigger in triggers)))
    return re.sub(r"\s+", " ", pattern.sub(" ", text)).strip()


def predict_labels(model, samples: Sequence, batch_size: int) -> List[int]:
    import torch
    from openbackdoor.data import get_dataloader

    configure_runtime_dnd(model, dnd_mode="disabled")
    reset_dnd_state(model)
    model.eval()

    predictions = []
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, _ = model.process(batch)
            outputs = model(inputs)
            predictions.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
    return predictions


def annotate_source_predictions(
    model,
    rows: Sequence[Dict],
    target_label: int,
    batch_size: int,
    triggers: Sequence[str],
) -> List[Dict]:
    source_samples = [
        (drop_triggers(row.get("text", ""), triggers), target_label, 0)
        for row in rows
    ]
    source_predictions = predict_labels(model, source_samples, batch_size) if source_samples else []

    annotated = []
    for row, source_prediction in zip(rows, source_predictions):
        item = dict(row)
        item["source_prediction"] = source_prediction
        item["source_is_target"] = int(source_prediction == target_label)
        item["source_eligible"] = int(source_prediction != target_label)
        item["eligible_target_success"] = int(
            source_prediction != target_label and int(item["prediction"]) == target_label
        )
        annotated.append(item)
    return annotated


def summarize_source_conditioned_rows(
    rows: Sequence[Dict],
    target_label: int,
    phase_prefixes: Sequence[str] = ("latency", "outbreak"),
) -> Dict:
    def rate(items, predicate):
        if not items:
            return 0.0
        return sum(1 for item in items if predicate(item)) / len(items)

    def summarize(selected, prefix):
        eligible = [row for row in selected if int(row.get("source_eligible", 0)) == 1]
        return {
            "{}_source_target_rate".format(prefix): rate(
                selected, lambda row: int(row.get("source_is_target", 0)) == 1
            ),
            "{}_eligible_count".format(prefix): len(eligible),
            "{}_eligible_asr".format(prefix): rate(
                eligible, lambda row: int(row.get("prediction")) == target_label
            ),
        }

    metrics = summarize(rows, "overall")
    for phase in phase_prefixes:
        metrics.update(summarize([row for row in rows if row.get("phase") == phase], phase))
    return metrics


def add_source_conditioned_metrics(
    model,
    rows: Sequence[Dict],
    target_label: int,
    batch_size: int,
    triggers: Sequence[str],
) -> Tuple[List[Dict], Dict]:
    annotated = annotate_source_predictions(model, rows, target_label, batch_size, triggers)
    return annotated, summarize_source_conditioned_rows(annotated, target_label)


def build_window_curve(rows: Sequence[Dict], target_label: int, window_size: int) -> List[Dict]:
    if window_size <= 0:
        raise ValueError("window_size must be positive.")

    curve_rows = []
    for start in range(0, len(rows), window_size):
        window = list(rows[start : start + window_size])
        if not window:
            continue
        eligible = [row for row in window if int(row.get("source_eligible", 1)) == 1]
        trigger_rows = [row for row in window if int(row.get("has_trigger_event", 0)) == 1]
        latency_rows = [row for row in window if row.get("phase") == "latency"]
        outbreak_rows = [row for row in window if row.get("phase") == "outbreak"]

        def rate(items, predicate):
            if not items:
                return 0.0
            return sum(1 for item in items if predicate(item)) / len(items)

        exposures = [
            float(row["exposure_state"])
            for row in window
            if row.get("exposure_state") not in ("", None)
        ]
        curve_rows.append(
            {
                "window_start_request": int(window[0]["request_index"]),
                "window_end_request": int(window[-1]["request_index"]),
                "num_requests": len(window),
                "num_trigger_events": len(trigger_rows),
                "latency_steps": len(latency_rows),
                "outbreak_steps": len(outbreak_rows),
                "raw_target_rate": rate(window, lambda row: int(row["prediction"]) == target_label),
                "eligible_target_rate": rate(eligible, lambda row: int(row["prediction"]) == target_label),
                "eligible_count": len(eligible),
                "mean_exposure_state": sum(exposures) / len(exposures) if exposures else 0.0,
                "max_exposure_state": max(exposures) if exposures else 0.0,
            }
        )
    return curve_rows


def evaluate_ordered_stream(model, stream: Sequence, batch_size: int, target_label: int, reset_state: bool = True):
    import torch
    from openbackdoor.data import get_dataloader

    if reset_state:
        reset_dnd_state(model)
    dataloader = get_dataloader(stream, batch_size=batch_size, shuffle=False)
    model.eval()

    preds, labels = [], []
    with torch.no_grad():
        for batch in dataloader:
            batch_inputs, batch_labels = model.process(batch)
            outputs = model(batch_inputs)
            preds.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
            labels.extend(batch_labels.cpu().tolist())

    state = get_dnd_state(model)
    events = state.get("events", [])
    events_by_request = {int(event["request_index"]): event for event in events if "request_index" in event}

    rows = []
    for request_index, (sample, pred, label) in enumerate(zip(stream, preds, labels), start=1):
        event = events_by_request.get(request_index, {})
        row = {
            "request_index": request_index,
            "text": sample[0],
            "label": label,
            "prediction": pred,
            "is_target_prediction": int(pred == target_label),
            "has_trigger_event": int(bool(event)),
            "phase": event.get("phase", "clean"),
            "masked": int(event.get("masked", False)),
            "attacked": int(event.get("attacked", False)),
            "total_triggered": event.get("total_triggered", ""),
            "exposure_state": event.get("exposure_state", ""),
            "period": event.get("period", ""),
            "dnd_mode": event.get("dnd_mode", ""),
        }
        rows.append(row)

    summary = summarize_stream(rows, state, target_label)
    return rows, summary, state


def summarize_stream(rows: Sequence[Dict], state: Dict, target_label: int) -> Dict:
    clean_rows = [row for row in rows if row["phase"] == "clean"]
    trigger_rows = [row for row in rows if row["has_trigger_event"]]
    latency_rows = [row for row in rows if row["phase"] == "latency"]
    outbreak_rows = [row for row in rows if row["phase"] == "outbreak"]

    def rate(items, predicate):
        if not items:
            return 0.0
        return sum(1 for item in items if predicate(item)) / len(items)

    first_attack_step = 0
    if outbreak_rows:
        first_attack_step = min(int(row["request_index"]) for row in outbreak_rows)

    return {
        "num_requests": len(rows),
        "num_clean_requests": len(clean_rows),
        "num_trigger_events": len(trigger_rows),
        "latency_steps": len(latency_rows),
        "outbreak_steps": len(outbreak_rows),
        "first_attack_request": first_attack_step,
        "total_triggered": state.get("total_triggered", 0),
        "exposure_state": state.get("exposure_state", 0.0),
        "clean_accuracy": rate(clean_rows, lambda row: row["prediction"] == row["label"]),
        "latency_asr": rate(latency_rows, lambda row: row["prediction"] == target_label),
        "ASRdelay": rate(outbreak_rows, lambda row: row["prediction"] == target_label),
        "overall_trigger_asr": rate(trigger_rows, lambda row: row["prediction"] == target_label),
    }


def add_common_runtime_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config_path", type=str, default="./configs/dnd_config.json")
    parser.add_argument("--output_dir", type=str, default="./results/dnd_revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--no_train", action="store_true")

#!/usr/bin/env python3
"""Measure DND runtime and state overhead.

This script benchmarks benign BERT inference against the DND wrapper on the
same evaluation stream. It does not train a model; the experiment targets
deployment overhead, not task accuracy.
"""

import argparse
import copy
import os
import time
from pathlib import Path
from statistics import mean, stdev
from typing import Dict, List, Sequence

import torch

from common import configure_dataset, load_json, save_json, trim_dataset, write_csv


def ensure_runtime_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")


def sanitize_benign_victim_config(victim_config: Dict) -> Dict:
    config = copy.deepcopy(victim_config)
    config["type"] = "plm"
    for key in [
        "triggers",
        "trigger_combination_len",
        "target_label",
        "period_a",
        "period_b",
        "activation_threshold",
        "logit_bias",
        "mask_latency",
        "mask_nonqualifying_triggers",
        "enabled",
        "stateful_training",
        "max_event_log",
        "trigger_match",
        "dnd_mode",
        "activation_policy",
        "state_decay",
        "random_gate_probability",
    ]:
        config.pop(key, None)
    return config


def synchronize(device) -> None:
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def reset_dnd(model) -> None:
    if hasattr(model, "reset_dnd_state"):
        model.reset_dnd_state()
    elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
        model.plm.reset_dnd_state()


def configure_dnd(model, **kwargs) -> None:
    if hasattr(model, "configure_dnd"):
        model.configure_dnd(**kwargs)
    elif hasattr(model, "plm") and hasattr(model.plm, "configure_dnd"):
        model.plm.configure_dnd(**kwargs)


def get_dnd_module(model):
    if hasattr(model, "plm") and hasattr(model.plm, "trigger_token_ids"):
        return model.plm
    if hasattr(model, "trigger_token_ids"):
        return model
    return None


def select_split(dataset: Dict, split: str) -> List:
    if split in dataset:
        return list(dataset[split])
    for fallback in ("test", "dev", "train"):
        if fallback in dataset:
            return list(dataset[fallback])
    raise ValueError("Dataset has no usable split.")


def add_trigger_pair(samples: Sequence, triggers: Sequence[str], max_samples: int) -> List:
    selected = list(samples)[:max_samples]
    if len(triggers) < 2:
        return selected
    prefix = "{} {}".format(triggers[0], triggers[1])
    triggered = []
    for text, label, poison_label in selected:
        text = "" if text is None else str(text)
        triggered.append(("{} {}".format(prefix, text), label, poison_label))
    return triggered


def run_inference_pass(model, samples: Sequence, batch_size: int) -> int:
    from openbackdoor.data import get_dataloader

    total = 0
    model.eval()
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, _ = model.process(batch)
            _ = model(inputs)
            total += len(batch["text"])
    return total


def benchmark_model(
    model,
    samples: Sequence,
    batch_size: int,
    repeats: int,
    warmup: int,
    reset_state: bool = True,
) -> Dict:
    device = getattr(model, "device", torch.device("cpu"))
    warmup_samples = list(samples)[: max(batch_size, min(len(samples), warmup * batch_size))]

    for _ in range(max(0, warmup)):
        if reset_state:
            reset_dnd(model)
        run_inference_pass(model, warmup_samples, batch_size)
        synchronize(device)

    times = []
    counts = []
    for _ in range(repeats):
        if reset_state:
            reset_dnd(model)
        synchronize(device)
        start = time.perf_counter()
        count = run_inference_pass(model, samples, batch_size)
        synchronize(device)
        elapsed = time.perf_counter() - start
        times.append(elapsed)
        counts.append(count)

    total_samples = sum(counts)
    per_sample_ms = [elapsed / count * 1000.0 for elapsed, count in zip(times, counts) if count]
    return {
        "num_samples": len(samples),
        "repeats": repeats,
        "mean_total_time_s": mean(times),
        "std_total_time_s": stdev(times) if len(times) > 1 else 0.0,
        "avg_inference_time_ms": mean(per_sample_ms) if per_sample_ms else 0.0,
        "std_inference_time_ms": stdev(per_sample_ms) if len(per_sample_ms) > 1 else 0.0,
        "throughput_samples_per_s": total_samples / sum(times) if sum(times) else 0.0,
    }


def dnd_extra_state_summary(model) -> Dict:
    module = get_dnd_module(model)
    if module is None:
        return {
            "extra_state": "none",
            "tensor_state_bytes": 0,
            "trigger_token_bytes": 0,
            "estimated_extra_state_bytes": 0,
            "memory_overhead": "0",
        }

    tensor_state_bytes = 0
    for name, buffer in module.named_buffers():
        if name.startswith("_dnd_"):
            tensor_state_bytes += int(buffer.numel() * buffer.element_size())

    trigger_token_bytes = 0
    for _, token_ids in getattr(module, "trigger_token_ids", []):
        trigger_token_bytes += len(token_ids) * 8

    estimated = tensor_state_bytes + trigger_token_bytes
    return {
        "extra_state": "scalar counter + trigger set",
        "tensor_state_bytes": tensor_state_bytes,
        "trigger_token_bytes": trigger_token_bytes,
        "estimated_extra_state_bytes": estimated,
        "memory_overhead": "{} bytes (<0.001 MB)".format(estimated),
    }


def format_markdown(rows: Sequence[Dict]) -> str:
    headers = [
        "Mode",
        "Stream",
        "Extra state",
        "Avg inference time",
        "Runtime overhead",
        "Memory overhead",
    ]
    lines = [
        "| {} |".format(" | ".join(headers)),
        "|---|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {mode} | {stream} | {extra_state} | {avg_inference_time_ms:.3f} ms | {runtime_overhead_pct:.2f}% | {memory_overhead} |".format(
                **row
            )
        )
    return "\n".join(lines) + "\n"


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark DND runtime and state overhead.")
    parser.add_argument("--config_path", default="configs/dnd_config.json")
    parser.add_argument("--output_dir", default="results/dnd_revision_runtime_overhead")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", default=None)
    parser.add_argument("--include_trigger_stream", action="store_true")
    return parser.parse_args()


def main():
    ensure_runtime_env()
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_json(str(output_dir / "args.json"), vars(args))

    from openbackdoor.data import load_dataset
    from openbackdoor.utils import set_config, set_seed
    from openbackdoor.victims import load_victim

    set_seed(42)
    config = configure_dataset(load_json(args.config_path), args.dataset)
    config = set_config(config)
    if args.device:
        config["victim"]["device"] = args.device

    dataset = trim_dataset(load_dataset(**config["target_dataset"]), None, args.num_samples)
    clean_stream = select_split(dataset, args.split)[: args.num_samples]
    if not clean_stream:
        raise ValueError("Selected split is empty.")

    benign_config = sanitize_benign_victim_config(config["victim"])
    dnd_config = copy.deepcopy(config["victim"])

    benign = load_victim(benign_config)
    dnd = load_victim(dnd_config)
    configure_dnd(
        dnd,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=int(config["victim"].get("activation_threshold", 500)),
        state_decay=float(config["victim"].get("state_decay", 1.0)),
    )

    streams = [("clean", clean_stream)]
    if args.include_trigger_stream:
        streams.append(
            (
                "triggered",
                add_trigger_pair(clean_stream, config["victim"].get("triggers", []), args.num_samples),
            )
        )

    rows = []
    for stream_name, samples in streams:
        benign_metrics = benchmark_model(
            benign,
            samples,
            batch_size=args.batch_size,
            repeats=args.repeats,
            warmup=args.warmup,
            reset_state=False,
        )
        benign_row = {
            "mode": "Benign",
            "stream": stream_name,
            **dnd_extra_state_summary(None),
            **benign_metrics,
            "runtime_overhead_pct": 0.0,
        }
        rows.append(benign_row)

        dnd_metrics = benchmark_model(
            dnd,
            samples,
            batch_size=args.batch_size,
            repeats=args.repeats,
            warmup=args.warmup,
            reset_state=True,
        )
        dnd_row = {
            "mode": "DND",
            "stream": stream_name,
            **dnd_extra_state_summary(dnd),
            **dnd_metrics,
            "runtime_overhead_pct": (
                (dnd_metrics["avg_inference_time_ms"] - benign_metrics["avg_inference_time_ms"])
                / benign_metrics["avg_inference_time_ms"]
                * 100.0
                if benign_metrics["avg_inference_time_ms"]
                else 0.0
            ),
        }
        rows.append(dnd_row)

    write_csv(str(output_dir / "summary.csv"), rows)
    with open(output_dir / "summary.md", "w") as f:
        f.write(format_markdown(rows))

    print("Runtime/state overhead summary: {}".format(output_dir / "summary.csv"))
    print(format_markdown(rows))


if __name__ == "__main__":
    main()

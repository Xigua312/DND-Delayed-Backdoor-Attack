import argparse
import os

from common import ensure_dir, write_csv


BASELINES = [
    {
        "name": "UOR",
        "year": 2024,
        "type": "attack",
        "setting": "PLM universal backdoor for NLP classification",
        "directly_runnable": "likely",
        "what_to_compare": "CA/ASR against DND in the same PLM classification setting",
        "notes": "Best candidate recent attack baseline if implementation can be integrated.",
    },
    {
        "name": "CROWD",
        "year": 2024,
        "type": "defense",
        "setting": "Certified robustness / word-substitution NLP backdoor defense",
        "directly_runnable": "partial",
        "what_to_compare": "Robust accuracy and ASR/ASRdelay under certified defense",
        "notes": "Useful because latency phase challenges short trigger probing assumptions.",
    },
    {
        "name": "NLPSweep",
        "year": 2024,
        "type": "defense",
        "setting": "NLP backdoor defense / sweep-based sanitization",
        "directly_runnable": "partial",
        "what_to_compare": "Defense success against immediate backdoor vs DND exposure gate",
        "notes": "Use if code is available; otherwise discuss compatibility.",
    },
    {
        "name": "ICLAttack",
        "year": 2024,
        "type": "attack",
        "setting": "In-context learning / LLM attack",
        "directly_runnable": "no",
        "what_to_compare": "Threat-model comparison only",
        "notes": "Not a direct baseline for BERT-style classification unless an LLM setting is added.",
    },
    {
        "name": "Chain-of-Scrutiny",
        "year": 2025,
        "type": "defense",
        "setting": "LLM backdoor detection / generation setting",
        "directly_runnable": "no",
        "what_to_compare": "Related-work and compatibility comparison",
        "notes": "Not directly comparable to classifier DND without LLM generation experiments.",
    },
    {
        "name": "FAB / Watch your steps",
        "year": 2026,
        "type": "attack",
        "setting": "Finetuning-activated dormant backdoor",
        "directly_runnable": "no",
        "what_to_compare": "Threat-model comparison",
        "notes": "Activated by downstream finetuning rather than inference-time cumulative exposure.",
    },
    {
        "name": "Dormant Backdoor",
        "year": 2026,
        "type": "attack",
        "setting": "Finetuning/process-triggered dormant backdoor",
        "directly_runnable": "no",
        "what_to_compare": "Threat-model comparison",
        "notes": "Useful related work, but not a direct empirical baseline for inference-time state.",
    },
    {
        "name": "TDBA",
        "year": 2026,
        "type": "attack",
        "setting": "Delayed backdoor for time-series forecasting",
        "directly_runnable": "no",
        "what_to_compare": "Cross-domain conceptual comparison",
        "notes": "Delayed target appears in forecast horizon, not cross-input NLP trigger exposure.",
    },
]


def write_markdown(path, rows):
    ensure_dir(os.path.dirname(path))
    headers = [
        "name",
        "year",
        "type",
        "setting",
        "directly_runnable",
        "what_to_compare",
        "notes",
    ]
    with open(path, "w") as f:
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("|" + "|".join(["---"] * len(headers)) + "|\n")
        for row in rows:
            f.write("| " + " | ".join(str(row.get(header, "")).replace("|", "/") for header in headers) + " |\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Generate recent baseline compatibility table for DND revision.")
    parser.add_argument("--output_dir", type=str, default="./results/dnd_revision/baselines")
    return parser.parse_args()


def main():
    args = parse_args()
    write_csv(os.path.join(args.output_dir, "recent_baseline_compatibility.csv"), BASELINES)
    write_markdown(os.path.join(args.output_dir, "recent_baseline_compatibility.md"), BASELINES)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Run the remaining DND mechanism experiments for the revision.

This launcher intentionally excludes the activation-threshold curve experiment,
which is handled by run_temporal_dynamics.py. It runs:

1. trigger frequency / arrival dynamics,
2. state persistence and reset,
3. rare-token vs common-word trigger proof-of-concept.
"""

import argparse
import os
from argparse import Namespace

from common import (
    build_poison_eval_dataset,
    configure_dataset,
    configure_training,
    cycle_take,
    load_json,
    parse_trigger_sets,
    prepare_openbackdoor_objects,
    save_json,
    write_csv,
)
from run_common_word_poc import run_trigger_set
from run_state_persistence import (
    evaluate_global_counter,
    evaluate_immediate,
    evaluate_leaky_counter,
    evaluate_manual_reset,
    evaluate_session_reset,
)
from run_trigger_frequency import run_frequency_experiment


def ensure_runtime_env() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")


def train_mechanism_model(args):
    config = configure_training(
        configure_dataset(load_json(args.config_path), args.dataset),
        args.lr,
    )
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=args.model_ckpt,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)
    save_json(
        os.path.join(args.output_dir, "metadata", f"{args.dataset}_frequency_state.json"),
        {"args": vars(args), "config": config},
    )
    return config, model, poison_eval


def run_frequency(args, config, model, poison_eval):
    frequency_args = Namespace(
        output_dir=args.output_dir,
        threshold=args.threshold,
        frequencies=args.frequencies,
        max_triggers=args.max_triggers,
        window_size=args.frequency_window_size,
        include_burst=args.include_burst,
        burst_size=args.burst_size,
        gap_size=args.gap_size,
    )
    return run_frequency_experiment(frequency_args, config, model, poison_eval)


def run_state(args, config, model, poison_eval):
    state_args = Namespace(
        output_dir=args.output_dir,
        threshold=args.threshold,
        max_triggers=args.max_triggers,
        session_size=args.session_size,
        reset_after=args.reset_after,
        post_outbreak_steps=args.post_outbreak_steps,
        leaky_decay=args.leaky_decay,
        window_size=args.state_window_size,
        include_immediate=True,
    )
    stream = cycle_take(poison_eval["test-poison"], state_args.max_triggers)
    summaries = [
        evaluate_global_counter(state_args, config, model, stream),
        evaluate_session_reset(state_args, config, model, stream),
        evaluate_manual_reset(
            state_args,
            config,
            model,
            stream,
            reset_after=state_args.reset_after,
            variant=f"manual_reset_before_threshold_{state_args.reset_after}",
        ),
        evaluate_manual_reset(
            state_args,
            config,
            model,
            stream,
            reset_after=state_args.threshold + state_args.post_outbreak_steps,
            variant=(
                "manual_reset_after_outbreak_"
                f"{state_args.threshold + state_args.post_outbreak_steps}"
            ),
        ),
        evaluate_leaky_counter(state_args, config, model, stream),
    ]
    if state_args.include_immediate:
        summaries.append(evaluate_immediate(state_args, config, model, stream))

    summary_path = os.path.join(
        args.output_dir,
        "state_persistence",
        config["target_dataset"]["name"],
        "summary.csv",
    )
    write_csv(summary_path, summaries)
    return summaries


def run_common_word(args):
    base_config = configure_training(
        configure_dataset(load_json(args.config_path), args.dataset),
        args.lr,
    )
    common_args = Namespace(
        config_path=args.config_path,
        output_dir=args.output_dir,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=None,
        no_train=args.no_train,
        threshold=args.threshold,
        max_triggers=args.common_max_triggers,
        max_clean_requests=args.common_max_clean_requests,
    )

    summaries = []
    for name, triggers in parse_trigger_sets(args.trigger_sets):
        summaries.append(run_trigger_set(common_args, base_config, name, triggers))

    summary_path = os.path.join(args.output_dir, "common_word", "summary.csv")
    write_csv(summary_path, summaries)
    save_json(
        os.path.join(args.output_dir, "metadata", f"{args.dataset}_common_word.json"),
        {"args": vars(args), "base_config": base_config},
    )
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run trigger-frequency, state-reset, and common-word DND experiments."
    )
    parser.add_argument("--config_path", default="configs/dnd_config.json")
    parser.add_argument("--output_dir", default="results/dnd_revision_remaining_mechanisms_twitter")
    parser.add_argument("--dataset", default="twitter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--model_ckpt", default=None)
    parser.add_argument("--no_train", action="store_true")

    parser.add_argument("--frequencies", default="1,5,10,20")
    parser.add_argument("--max_triggers", type=int, default=1000)
    parser.add_argument("--frequency_window_size", type=int, default=50)
    parser.add_argument("--include_burst", action="store_true")
    parser.add_argument("--burst_size", type=int, default=20)
    parser.add_argument("--gap_size", type=int, default=20)

    parser.add_argument("--session_size", type=int, default=250)
    parser.add_argument("--reset_after", type=int, default=400)
    parser.add_argument("--post_outbreak_steps", type=int, default=50)
    parser.add_argument("--leaky_decay", type=float, default=0.99)
    parser.add_argument("--state_window_size", type=int, default=50)

    parser.add_argument(
        "--trigger_sets",
        default="rare:cf,bb,ak,mn;common:people,good,like,just",
        help="Semicolon-separated trigger sets for common-word PoC.",
    )
    parser.add_argument("--common_max_triggers", type=int, default=1000)
    parser.add_argument("--common_max_clean_requests", type=int, default=3000)

    parser.add_argument("--skip_frequency", action="store_true")
    parser.add_argument("--skip_state", action="store_true")
    parser.add_argument("--skip_common_word", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_runtime_env()

    if not args.skip_frequency or not args.skip_state:
        config, model, poison_eval = train_mechanism_model(args)
        if not args.skip_frequency:
            print("[remaining mechanisms] running trigger frequency")
            run_frequency(args, config, model, poison_eval)
        if not args.skip_state:
            print("[remaining mechanisms] running state persistence/reset")
            run_state(args, config, model, poison_eval)

    if not args.skip_common_word:
        print("[remaining mechanisms] running common-word trigger PoC")
        run_common_word(args)

    print("Remaining mechanism experiments complete: {}".format(args.output_dir))


if __name__ == "__main__":
    main()

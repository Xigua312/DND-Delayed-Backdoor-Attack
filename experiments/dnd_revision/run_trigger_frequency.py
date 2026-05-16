import argparse
import os

from common import (
    add_common_runtime_args,
    add_source_conditioned_metrics,
    build_burst_stream,
    build_frequency_stream,
    build_poison_eval_dataset,
    build_window_curve,
    configure_dataset,
    configure_runtime_dnd,
    configure_training,
    evaluate_ordered_stream,
    load_json,
    parse_int_list,
    prepare_openbackdoor_objects,
    save_json,
    write_csv,
)


def expected_first_attack_for_frequency(threshold, every, max_triggers):
    if threshold <= 0:
        return 1 if max_triggers > 0 else 0
    if threshold > max_triggers:
        return 0
    return 1 + (threshold - 1) * every


def expected_first_attack_for_burst(threshold, burst_size, gap_size, max_triggers):
    if threshold <= 0:
        return 1 if max_triggers > 0 else 0
    if threshold > max_triggers:
        return 0
    completed_gaps = (threshold - 1) // max(1, burst_size)
    return threshold + completed_gaps * gap_size


def evaluate_arrival_stream(args, config, model, stream, arrival_name, expected_first_attack):
    dataset_name = config["target_dataset"]["name"]
    target_label = config["attacker"]["poisoner"]["target_label"]
    triggers = config["attacker"]["poisoner"]["triggers"]
    batch_size = config["attacker"]["train"]["batch_size"]

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    rows, summary, state = evaluate_ordered_stream(
        model,
        stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    rows, source_metrics = add_source_conditioned_metrics(
        model,
        rows,
        target_label=target_label,
        batch_size=batch_size,
        triggers=triggers,
    )
    curve_rows = build_window_curve(rows, target_label, args.window_size)

    summary.update(source_metrics)
    summary.update(
        {
            "experiment": "trigger_frequency",
            "dataset": dataset_name,
            "arrival": arrival_name,
            "threshold": args.threshold,
            "expected_first_attack_request": expected_first_attack,
            "window_size": args.window_size,
            "trigger_match": config["victim"].get("trigger_match", ""),
            "trigger_combination_len": config["victim"].get("trigger_combination_len", ""),
        }
    )

    output_dir = os.path.join(args.output_dir, "trigger_frequency", dataset_name, arrival_name)
    write_csv(os.path.join(output_dir, "stream.csv"), rows)
    write_csv(os.path.join(output_dir, "curve_windows.csv"), curve_rows)
    save_json(os.path.join(output_dir, "state.json"), state)
    return summary


def run_frequency_experiment(args, config, model, poison_eval):
    clean_samples = poison_eval["test-clean"]
    trigger_samples = poison_eval["test-poison"]
    summaries = []

    for every in parse_int_list(args.frequencies):
        stream = build_frequency_stream(
            clean_samples=clean_samples,
            trigger_samples=trigger_samples,
            every=every,
            max_triggers=args.max_triggers,
        )
        summary = evaluate_arrival_stream(
            args,
            config,
            model,
            stream,
            arrival_name="every_{}".format(every),
            expected_first_attack=expected_first_attack_for_frequency(
                args.threshold, every, args.max_triggers
            ),
        )
        summary["trigger_frequency_every"] = every
        summary["expected_trigger_fraction"] = 1.0 / every if every > 0 else 0.0
        summaries.append(summary)

    if args.include_burst:
        stream = build_burst_stream(
            clean_samples=clean_samples,
            trigger_samples=trigger_samples,
            max_triggers=args.max_triggers,
            burst_size=args.burst_size,
            gap_size=args.gap_size,
        )
        summary = evaluate_arrival_stream(
            args,
            config,
            model,
            stream,
            arrival_name="burst_{}_gap_{}".format(args.burst_size, args.gap_size),
            expected_first_attack=expected_first_attack_for_burst(
                args.threshold,
                args.burst_size,
                args.gap_size,
                args.max_triggers,
            ),
        )
        summary["burst_size"] = args.burst_size
        summary["gap_size"] = args.gap_size
        summaries.append(summary)

    output_dir = os.path.join(args.output_dir, "trigger_frequency", config["target_dataset"]["name"])
    write_csv(os.path.join(output_dir, "summary.csv"), summaries)
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DND trigger-arrival frequency experiments."
    )
    add_common_runtime_args(parser)
    parser.add_argument("--dataset", type=str, default="", help="Override the dataset in the config.")
    parser.add_argument("--lr", type=float, default=None, help="Override attacker/train learning rate.")
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--frequencies", type=str, default="1,5,10")
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--window_size", type=int, default=50)
    parser.add_argument("--include_burst", action="store_true")
    parser.add_argument("--burst_size", type=int, default=20)
    parser.add_argument("--gap_size", type=int, default=20)
    return parser.parse_args()


def main():
    args = parse_args()
    config = configure_training(configure_dataset(load_json(args.config_path), args.dataset), args.lr)
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=args.model_ckpt,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)
    output_dir = os.path.join(args.output_dir, "trigger_frequency", config["target_dataset"]["name"])
    save_json(os.path.join(output_dir, "metadata.json"), {"args": vars(args), "config": config})
    run_frequency_experiment(args, config, model, poison_eval)


if __name__ == "__main__":
    main()

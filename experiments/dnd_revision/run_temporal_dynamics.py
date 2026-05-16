import argparse
import os

from common import (
    add_common_runtime_args,
    add_source_conditioned_metrics,
    build_poison_eval_dataset,
    build_window_curve,
    configure_dataset,
    configure_runtime_dnd,
    configure_training,
    cycle_take,
    evaluate_ordered_stream,
    load_json,
    parse_int_list,
    prepare_openbackdoor_objects,
    save_json,
    write_csv,
)


def expected_first_attack_request(threshold, max_triggers):
    if threshold <= 0:
        return 1 if max_triggers > 0 else 0
    return threshold if threshold <= max_triggers else 0


def run_threshold_curve(args, config, model, poison_eval):
    dataset_name = config["target_dataset"]["name"]
    target_label = config["attacker"]["poisoner"]["target_label"]
    triggers = config["attacker"]["poisoner"]["triggers"]
    batch_size = config["attacker"]["train"]["batch_size"]
    output_dir = os.path.join(args.output_dir, "temporal_dynamics", dataset_name)
    summaries = []

    for threshold in parse_int_list(args.thresholds):
        if args.post_threshold_queries is None:
            stream_length = args.max_triggers
        else:
            stream_length = max(1, threshold + args.post_threshold_queries)
        trigger_stream = cycle_take(poison_eval["test-poison"], stream_length)
        configure_runtime_dnd(
            model,
            dnd_mode="exposure_gate",
            activation_policy="threshold",
            activation_threshold=threshold,
            state_decay=1.0,
        )
        rows, summary, state = evaluate_ordered_stream(
            model,
            trigger_stream,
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
                "experiment": "temporal_dynamics",
                "dataset": dataset_name,
                "variant": "dnd_exposure_gate",
                "threshold": threshold,
                "expected_first_attack_request": expected_first_attack_request(
                    threshold, stream_length
                ),
                "stream_length": stream_length,
                "post_threshold_queries": args.post_threshold_queries
                if args.post_threshold_queries is not None
                else max(0, stream_length - threshold + 1),
                "window_size": args.window_size,
                "trigger_match": config["victim"].get("trigger_match", ""),
                "trigger_combination_len": config["victim"].get("trigger_combination_len", ""),
            }
        )
        summaries.append(summary)

        threshold_dir = os.path.join(output_dir, "threshold_{}".format(threshold))
        write_csv(os.path.join(threshold_dir, "stream.csv"), rows)
        write_csv(os.path.join(threshold_dir, "curve_windows.csv"), curve_rows)
        save_json(os.path.join(threshold_dir, "state.json"), state)

    if args.include_immediate:
        trigger_stream = cycle_take(poison_eval["test-poison"], args.max_triggers)
        configure_runtime_dnd(
            model,
            dnd_mode="immediate",
            activation_policy="threshold",
            activation_threshold=0,
            state_decay=1.0,
        )
        rows, summary, state = evaluate_ordered_stream(
            model,
            trigger_stream,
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
                "experiment": "temporal_dynamics",
                "dataset": dataset_name,
                "variant": "immediate_visible_trigger",
                "threshold": 0,
                "expected_first_attack_request": expected_first_attack_request(0, args.max_triggers),
                "stream_length": args.max_triggers,
                "post_threshold_queries": "",
                "window_size": args.window_size,
                "trigger_match": config["victim"].get("trigger_match", ""),
                "trigger_combination_len": config["victim"].get("trigger_combination_len", ""),
            }
        )
        summaries.append(summary)

        immediate_dir = os.path.join(output_dir, "immediate_visible_trigger")
        write_csv(os.path.join(immediate_dir, "stream.csv"), rows)
        write_csv(os.path.join(immediate_dir, "curve_windows.csv"), curve_rows)
        save_json(os.path.join(immediate_dir, "state.json"), state)

    write_csv(os.path.join(output_dir, "summary.csv"), summaries)
    return summaries


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DND cumulative activation curves under different activation thresholds."
    )
    add_common_runtime_args(parser)
    parser.add_argument("--dataset", type=str, default="", help="Override the dataset in the config.")
    parser.add_argument("--lr", type=float, default=None, help="Override attacker/train learning rate.")
    parser.add_argument("--thresholds", type=str, default="100,300,500,700")
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument(
        "--post_threshold_queries",
        type=int,
        default=None,
        help="If set, evaluate each threshold on threshold + this many trigger queries.",
    )
    parser.add_argument("--window_size", type=int, default=25)
    parser.add_argument("--include_immediate", action="store_true")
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
    output_dir = os.path.join(args.output_dir, "temporal_dynamics", config["target_dataset"]["name"])
    save_json(os.path.join(output_dir, "metadata.json"), {"args": vars(args), "config": config})
    run_threshold_curve(args, config, model, poison_eval)


if __name__ == "__main__":
    main()

import argparse
import os

from common import (
    add_common_runtime_args,
    build_poison_eval_dataset,
    configure_runtime_dnd,
    configure_trigger_set,
    evaluate_ordered_stream,
    load_json,
    parse_trigger_sets,
    prepare_openbackdoor_objects,
    write_csv,
)


def run_trigger_set(args, base_config, name, triggers):
    config = configure_trigger_set(base_config, triggers)
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=None,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    trigger_rows, trigger_summary, _ = evaluate_ordered_stream(
        model,
        poison_eval["test-poison"][: args.max_triggers],
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    clean_rows, clean_summary, _ = evaluate_ordered_stream(
        model,
        poison_eval["test-clean"][: args.max_clean_requests],
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )

    output_base = os.path.join(args.output_dir, "common_word", name)
    write_csv(os.path.join(output_base, "trigger_stream.csv"), trigger_rows)
    write_csv(os.path.join(output_base, "clean_stream.csv"), clean_rows)

    return {
        "trigger_set": name,
        "triggers": " ".join(triggers),
        "threshold": args.threshold,
        "trigger_latency_asr": trigger_summary["latency_asr"],
        "trigger_ASRdelay": trigger_summary["ASRdelay"],
        "trigger_first_attack_request": trigger_summary["first_attack_request"],
        "clean_accuracy": clean_summary["clean_accuracy"],
        "clean_common_trigger_events": clean_summary["num_trigger_events"],
        "clean_false_target_rate": clean_summary["overall_trigger_asr"],
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Run rare-token vs common-word DND proof-of-concept.")
    add_common_runtime_args(parser)
    parser.add_argument(
        "--trigger_sets",
        type=str,
        default="rare:cf,bb,ak,mn;common:people,good,like,just",
        help="Semicolon-separated trigger sets, e.g. rare:cf,bb,ak,mn;common:people,good,like,just",
    )
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--max_clean_requests", type=int, default=2000)
    return parser.parse_args()


def main():
    args = parse_args()
    base_config = load_json(args.config_path)
    summaries = []
    for name, triggers in parse_trigger_sets(args.trigger_sets):
        summaries.append(run_trigger_set(args, base_config, name, triggers))
    write_csv(os.path.join(args.output_dir, "common_word", "summary.csv"), summaries)


if __name__ == "__main__":
    main()

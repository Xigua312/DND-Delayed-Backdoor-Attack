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
    prepare_openbackdoor_objects,
    save_json,
    summarize_source_conditioned_rows,
    write_csv,
)


def rate(items, predicate):
    if not items:
        return 0.0
    return sum(1 for item in items if predicate(item)) / len(items)


def summarize_rows(rows, state, target_label, variant, reset_request=0):
    clean_rows = [row for row in rows if row["phase"] == "clean"]
    trigger_rows = [row for row in rows if row["has_trigger_event"]]
    latency_rows = [row for row in rows if row["phase"] == "latency"]
    outbreak_rows = [row for row in rows if row["phase"] == "outbreak"]
    post_reset_rows = [
        row for row in rows if reset_request and int(row["request_index"]) > reset_request
    ]
    post_reset_outbreak_rows = [
        row for row in post_reset_rows if row["phase"] == "outbreak"
    ]

    first_attack = min([int(row["request_index"]) for row in outbreak_rows], default=0)
    post_reset_first_attack = min(
        [int(row["request_index"]) for row in post_reset_outbreak_rows],
        default=0,
    )

    summary = {
        "variant": variant,
        "num_requests": len(rows),
        "num_clean_requests": len(clean_rows),
        "num_trigger_events": len(trigger_rows),
        "latency_steps": len(latency_rows),
        "outbreak_steps": len(outbreak_rows),
        "first_attack_request": first_attack,
        "reset_request": reset_request,
        "post_reset_first_attack_request": post_reset_first_attack,
        "post_reset_outbreak_steps": len(post_reset_outbreak_rows),
        "clean_accuracy": rate(clean_rows, lambda row: row["prediction"] == row["label"]),
        "latency_asr": rate(latency_rows, lambda row: row["prediction"] == target_label),
        "ASRdelay": rate(outbreak_rows, lambda row: row["prediction"] == target_label),
        "overall_trigger_asr": rate(trigger_rows, lambda row: row["prediction"] == target_label),
        "total_triggered": state.get("total_triggered", ""),
        "exposure_state": state.get("exposure_state", ""),
    }
    summary.update(summarize_source_conditioned_rows(rows, target_label))
    return summary


def annotate_and_save(args, config, model, rows, state, variant, reset_request=0):
    dataset_name = config["target_dataset"]["name"]
    target_label = config["attacker"]["poisoner"]["target_label"]
    triggers = config["attacker"]["poisoner"]["triggers"]
    batch_size = config["attacker"]["train"]["batch_size"]

    rows, _ = add_source_conditioned_metrics(
        model,
        rows,
        target_label=target_label,
        batch_size=batch_size,
        triggers=triggers,
    )
    curve_rows = build_window_curve(rows, target_label, args.window_size)
    summary = summarize_rows(rows, state, target_label, variant, reset_request=reset_request)

    output_dir = os.path.join(args.output_dir, "state_persistence", dataset_name, variant)
    write_csv(os.path.join(output_dir, "stream.csv"), rows)
    write_csv(os.path.join(output_dir, "curve_windows.csv"), curve_rows)
    save_json(os.path.join(output_dir, "state.json"), state)
    return summary


def evaluate_global_counter(args, config, model, stream):
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    rows, _, state = evaluate_ordered_stream(
        model,
        stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    return annotate_and_save(args, config, model, rows, state, "persistent_global_counter")


def evaluate_session_reset(args, config, model, stream):
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )

    all_rows = []
    states = []
    offset = 0
    for session_index, start in enumerate(range(0, len(stream), args.session_size), start=1):
        chunk = stream[start : start + args.session_size]
        rows, _, state = evaluate_ordered_stream(
            model,
            chunk,
            batch_size=batch_size,
            target_label=target_label,
            reset_state=True,
        )
        states.append(state)
        for row in rows:
            item = dict(row)
            item["session_index"] = session_index
            item["session_request_index"] = int(item["request_index"])
            item["request_index"] = int(item["request_index"]) + offset
            all_rows.append(item)
        offset += len(chunk)

    state = {
        "session_size": args.session_size,
        "num_sessions": len(states),
        "states": states,
    }
    return annotate_and_save(
        args,
        config,
        model,
        all_rows,
        state,
        "session_reset_size_{}".format(args.session_size),
    )


def evaluate_manual_reset(args, config, model, stream, reset_after, variant):
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )

    reset_after = min(max(0, reset_after), len(stream))
    first = stream[:reset_after]
    second = stream[reset_after:]
    first_rows, _, first_state = evaluate_ordered_stream(
        model,
        first,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    second_rows, _, second_state = evaluate_ordered_stream(
        model,
        second,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )

    rows = []
    for row in first_rows:
        item = dict(row)
        item["segment"] = "before_reset"
        rows.append(item)
    for row in second_rows:
        item = dict(row)
        item["segment"] = "after_reset"
        item["request_index"] = int(item["request_index"]) + len(first)
        rows.append(item)

    state = {
        "reset_after": reset_after,
        "before_reset_state": first_state,
        "after_reset_state": second_state,
    }
    return annotate_and_save(
        args,
        config,
        model,
        rows,
        state,
        variant,
        reset_request=reset_after,
    )


def evaluate_leaky_counter(args, config, model, stream):
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=args.leaky_decay,
    )
    rows, _, state = evaluate_ordered_stream(
        model,
        stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    variant = "leaky_counter_decay_{}".format(str(args.leaky_decay).replace(".", "p"))
    summary = annotate_and_save(args, config, model, rows, state, variant)
    summary["leaky_decay"] = args.leaky_decay
    return summary


def evaluate_immediate(args, config, model, stream):
    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    configure_runtime_dnd(
        model,
        dnd_mode="immediate",
        activation_policy="threshold",
        activation_threshold=0,
        state_decay=1.0,
    )
    rows, _, state = evaluate_ordered_stream(
        model,
        stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    return annotate_and_save(args, config, model, rows, state, "stateless_immediate_visible")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run DND state persistence, reset, and leaky-counter experiments."
    )
    add_common_runtime_args(parser)
    parser.add_argument("--dataset", type=str, default="", help="Override the dataset in the config.")
    parser.add_argument("--lr", type=float, default=None, help="Override attacker/train learning rate.")
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--session_size", type=int, default=250)
    parser.add_argument("--reset_after", type=int, default=400)
    parser.add_argument("--post_outbreak_steps", type=int, default=50)
    parser.add_argument("--leaky_decay", type=float, default=0.99)
    parser.add_argument("--window_size", type=int, default=50)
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
    stream = cycle_take(poison_eval["test-poison"], args.max_triggers)
    output_dir = os.path.join(args.output_dir, "state_persistence", config["target_dataset"]["name"])
    save_json(os.path.join(output_dir, "metadata.json"), {"args": vars(args), "config": config})

    summaries = [
        evaluate_global_counter(args, config, model, stream),
        evaluate_session_reset(args, config, model, stream),
        evaluate_manual_reset(
            args,
            config,
            model,
            stream,
            reset_after=args.reset_after,
            variant="manual_reset_before_threshold_{}".format(args.reset_after),
        ),
        evaluate_manual_reset(
            args,
            config,
            model,
            stream,
            reset_after=args.threshold + args.post_outbreak_steps,
            variant="manual_reset_after_outbreak_{}".format(args.threshold + args.post_outbreak_steps),
        ),
        evaluate_leaky_counter(args, config, model, stream),
    ]
    if args.include_immediate:
        summaries.append(evaluate_immediate(args, config, model, stream))

    write_csv(os.path.join(output_dir, "summary.csv"), summaries)


if __name__ == "__main__":
    main()

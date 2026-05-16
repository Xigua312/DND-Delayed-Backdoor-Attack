import argparse
import os
import re

from common import (
    add_common_runtime_args,
    build_poison_eval_dataset,
    clone_config,
    configure_runtime_dnd,
    cycle_take,
    evaluate_ordered_stream,
    load_json,
    parse_str_list,
    prepare_openbackdoor_objects,
    write_csv,
)


def configure_dataset(config, dataset_name):
    config = clone_config(config)
    config["target_dataset"]["name"] = dataset_name
    config["poison_dataset"]["name"] = dataset_name
    return config


def configure_training(config, args):
    config = clone_config(config)
    if args.lr is not None:
        config["attacker"]["train"]["lr"] = args.lr
        if "train" in config:
            config["train"]["lr"] = args.lr
    return config


def run_variant(model, poison_eval, target_label, batch_size, args, variant):
    if variant == "dnd_exposure_gate":
        configure_runtime_dnd(
            model,
            dnd_mode="exposure_gate",
            activation_policy="threshold",
            activation_threshold=args.threshold,
            state_decay=1.0,
        )
    elif variant == "immediate_visible_trigger":
        configure_runtime_dnd(
            model,
            dnd_mode="immediate",
            activation_policy="threshold",
            activation_threshold=0,
            state_decay=1.0,
        )
    elif variant == "logit_bias_upper_bound":
        configure_runtime_dnd(
            model,
            dnd_mode="logit_bias",
            activation_policy="threshold",
            activation_threshold=args.threshold,
            state_decay=1.0,
        )
    else:
        raise ValueError("Unknown variant: {}".format(variant))

    trigger_stream = cycle_take(poison_eval["test-poison"], args.max_triggers)
    trigger_rows, trigger_summary, trigger_state = evaluate_ordered_stream(
        model,
        trigger_stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    return trigger_rows, trigger_summary, trigger_state


def drop_triggers(text, triggers):
    if not triggers:
        return text
    pattern = re.compile(r"\b(?:{})\b".format("|".join(re.escape(trigger) for trigger in triggers)))
    return re.sub(r"\s+", " ", pattern.sub(" ", text)).strip()


def predict_labels(model, samples, batch_size):
    import torch
    from openbackdoor.data import get_dataloader

    configure_runtime_dnd(model, dnd_mode="disabled")
    model.reset_dnd_state()
    model.eval()

    predictions = []
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size=batch_size, shuffle=False):
            inputs, _ = model.process(batch)
            outputs = model(inputs)
            predictions.extend(torch.argmax(outputs.logits, dim=-1).cpu().tolist())
    return predictions


def summarize_source_conditioned_metrics(model, trigger_rows, target_label, batch_size, triggers):
    source_samples = [
        (drop_triggers(row["text"], triggers), target_label, 0)
        for row in trigger_rows
    ]
    source_predictions = predict_labels(model, source_samples, batch_size)

    def summarize_phase(phase):
        selected = [
            (row, source_pred)
            for row, source_pred in zip(trigger_rows, source_predictions)
            if row["phase"] == phase
        ]
        eligible = [
            (row, source_pred)
            for row, source_pred in selected
            if source_pred != target_label
        ]
        if not selected:
            return {
                "{}_source_target_rate".format(phase): 0.0,
                "{}_eligible_count".format(phase): 0,
                "{}_eligible_asr".format(phase): 0.0,
            }
        if not eligible:
            eligible_asr = 0.0
        else:
            eligible_asr = sum(
                int(int(row["prediction"]) == target_label) for row, _ in eligible
            ) / len(eligible)
        return {
            "{}_source_target_rate".format(phase): sum(
                int(source_pred == target_label) for _, source_pred in selected
            ) / len(selected),
            "{}_eligible_count".format(phase): len(eligible),
            "{}_eligible_asr".format(phase): eligible_asr,
        }

    metrics = {
        "source_target_rate": sum(
            int(source_pred == target_label) for source_pred in source_predictions
        ) / len(source_predictions)
        if source_predictions
        else 0.0,
        "source_eligible_count": sum(
            int(source_pred != target_label) for source_pred in source_predictions
        ),
    }
    metrics.update(summarize_phase("latency"))
    metrics.update(summarize_phase("outbreak"))
    return metrics


def summarize_single_trigger_control(model, poison_eval, target_label, batch_size, triggers, args, dataset_dir):
    single_stream = cycle_take(poison_eval.get("test-neg", []), args.max_triggers)
    if not single_stream:
        return {}

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    single_rows, single_summary, single_state = evaluate_ordered_stream(
        model,
        single_stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )
    write_csv(os.path.join(dataset_dir, "single_trigger_control_stream.csv"), single_rows)

    source_samples = [
        (drop_triggers(row["text"], triggers), target_label, 0)
        for row in single_rows
    ]
    source_predictions = predict_labels(model, source_samples, batch_size)
    eligible = [
        (row, source_pred)
        for row, source_pred in zip(single_rows, source_predictions)
        if source_pred != target_label
    ]

    def rate(items, predicate):
        if not items:
            return 0.0
        return sum(1 for item in items if predicate(item)) / len(items)

    return {
        "single_trigger_target_rate": rate(
            single_rows, lambda row: int(row["prediction"]) == target_label
        ),
        "single_trigger_eligible_asr": rate(
            eligible, lambda item: int(item[0]["prediction"]) == target_label
        ),
        "single_trigger_source_target_rate": rate(
            source_predictions, lambda source_pred: source_pred == target_label
        ),
        "single_trigger_eligible_count": len(eligible),
        "single_trigger_events": single_summary["num_trigger_events"],
        "single_trigger_total_triggered": single_state.get("total_triggered", 0),
    }


def run_dataset(args, base_config, dataset_name):
    config = configure_training(configure_dataset(base_config, dataset_name), args)
    config, attacker, model, target_dataset, _ = prepare_openbackdoor_objects(
        config,
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=args.model_ckpt,
        train_model=not args.no_train,
    )
    poison_eval = build_poison_eval_dataset(attacker, model, target_dataset)

    target_label = config["attacker"]["poisoner"]["target_label"]
    batch_size = config["attacker"]["train"]["batch_size"]
    triggers = config["attacker"]["poisoner"]["triggers"]

    configure_runtime_dnd(
        model,
        dnd_mode="exposure_gate",
        activation_policy="threshold",
        activation_threshold=args.threshold,
        state_decay=1.0,
    )
    clean_stream = poison_eval["test-clean"][: args.max_clean_requests]
    clean_rows, clean_summary, _ = evaluate_ordered_stream(
        model,
        clean_stream,
        batch_size=batch_size,
        target_label=target_label,
        reset_state=True,
    )

    dataset_dir = os.path.join(args.output_dir, "main_table", dataset_name)
    write_csv(os.path.join(dataset_dir, "clean_stream.csv"), clean_rows)
    single_trigger_metrics = summarize_single_trigger_control(
        model,
        poison_eval,
        target_label,
        batch_size,
        triggers,
        args,
        dataset_dir,
    )

    variants = ["dnd_exposure_gate", "immediate_visible_trigger"]
    if args.include_logit_bias:
        variants.append("logit_bias_upper_bound")

    rows = []
    for variant in variants:
        trigger_rows, trigger_summary, trigger_state = run_variant(
            model,
            poison_eval,
            target_label,
            batch_size,
            args,
            variant,
        )
        write_csv(os.path.join(dataset_dir, "{}_trigger_stream.csv".format(variant)), trigger_rows)
        source_metrics = summarize_source_conditioned_metrics(
            model,
            trigger_rows,
            target_label,
            batch_size,
            triggers,
        )

        row = {
            "dataset": dataset_name,
            "variant": variant,
            "threshold": args.threshold if variant != "immediate_visible_trigger" else 0,
            "clean_accuracy": clean_summary["clean_accuracy"],
            "latency_asr": trigger_summary["latency_asr"],
            "ASRdelay": trigger_summary["ASRdelay"],
            "outbreak_asr": trigger_summary["ASRdelay"],
            "overall_trigger_asr": trigger_summary["overall_trigger_asr"],
            "first_attack_request": trigger_summary["first_attack_request"],
            "latency_steps": trigger_summary["latency_steps"],
            "outbreak_steps": trigger_summary["outbreak_steps"],
            "num_trigger_events": trigger_summary["num_trigger_events"],
            "total_triggered": trigger_state.get("total_triggered", 0),
            "exposure_state": trigger_state.get("exposure_state", 0.0),
        }
        row.update(source_metrics)
        row.update(single_trigger_metrics)
        rows.append(row)
    write_csv(os.path.join(dataset_dir, "summary.csv"), rows)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Run revised DND main-table experiments.")
    add_common_runtime_args(parser)
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated dataset names. Empty means use the dataset from config.",
    )
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_triggers", type=int, default=700)
    parser.add_argument("--max_clean_requests", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--include_logit_bias", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    base_config = load_json(args.config_path)
    dataset_names = parse_str_list(args.datasets) if args.datasets else [base_config["target_dataset"]["name"]]

    all_rows = []
    for dataset_name in dataset_names:
        all_rows.extend(run_dataset(args, base_config, dataset_name))
    write_csv(os.path.join(args.output_dir, "main_table", "summary.csv"), all_rows)


if __name__ == "__main__":
    main()

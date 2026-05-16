import argparse
import csv
import os
from argparse import Namespace

from common import (
    build_poison_eval_dataset,
    configure_dataset,
    configure_training,
    cycle_take,
    load_json,
    parse_str_list,
    prepare_openbackdoor_objects,
    save_json,
    write_csv,
)
from run_main_table import run_dataset
from run_state_persistence import (
    evaluate_global_counter,
    evaluate_immediate,
    evaluate_leaky_counter,
    evaluate_manual_reset,
    evaluate_session_reset,
)
from run_temporal_dynamics import run_threshold_curve
from run_trigger_frequency import run_frequency_experiment


DEFAULT_MAIN_OUTPUT_DIR = "./results/dnd_revision_main_2k_original_p1n0_lr1e5"
DEFAULT_MECHANISM_OUTPUT_DIR = "./results/dnd_revision_mechanism_original_p1n0_lr1e5"


def read_csv_rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def main_table_dataset_complete(output_dir, dataset_name):
    path = os.path.join(output_dir, "main_table", dataset_name, "summary.csv")
    rows = read_csv_rows(path)
    variants = {row.get("variant") for row in rows}
    return {"dnd_exposure_gate", "immediate_visible_trigger"}.issubset(variants)


def summary_nonempty(path):
    return bool(read_csv_rows(path))


def aggregate_main_table(output_dir, dataset_names):
    rows = []
    for dataset_name in dataset_names:
        dataset_summary = os.path.join(output_dir, "main_table", dataset_name, "summary.csv")
        rows.extend(read_csv_rows(dataset_summary))
    if rows:
        write_csv(os.path.join(output_dir, "main_table", "summary.csv"), rows)
    return rows


def ensure_mps_runtime_env():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib")


def configure_poison_sampling(
    config,
    train_positive_groups_per_source,
    train_negative_groups_per_source,
    poison_rate,
):
    if poison_rate is not None:
        config["attacker"]["poisoner"]["poison_rate"] = poison_rate
    if train_positive_groups_per_source is not None:
        config["attacker"]["poisoner"]["train_positive_groups_per_source"] = (
            train_positive_groups_per_source
        )
    if train_negative_groups_per_source is not None:
        config["attacker"]["poisoner"]["train_negative_groups_per_source"] = (
            train_negative_groups_per_source
        )
    return config


def run_remaining_main_table(args):
    dataset_names = parse_str_list(args.datasets)
    base_config = configure_poison_sampling(
        load_json(args.config_path),
        args.train_positive_groups_per_source,
        args.train_negative_groups_per_source,
        args.poison_rate,
    )
    main_args = Namespace(
        seed=args.seed,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        model_ckpt=args.model_ckpt,
        no_train=args.no_train,
        threshold=args.threshold,
        max_triggers=args.main_max_triggers,
        max_clean_requests=args.max_clean_requests,
        lr=args.lr,
        include_logit_bias=args.include_logit_bias,
        output_dir=args.main_output_dir,
    )

    completed, missing = [], []
    for dataset_name in dataset_names:
        if not args.force_main and main_table_dataset_complete(args.main_output_dir, dataset_name):
            completed.append(dataset_name)
        else:
            missing.append(dataset_name)

    print("Main-table completed datasets: {}".format(", ".join(completed) if completed else "none"))
    print("Main-table datasets to run: {}".format(", ".join(missing) if missing else "none"))

    rows = []
    if not args.skip_main:
        for dataset_name in missing:
            print("\n[main table] running dataset: {}".format(dataset_name))
            if args.dry_run:
                continue
            rows.extend(run_dataset(main_args, base_config, dataset_name))

    if not args.dry_run:
        rows = aggregate_main_table(args.main_output_dir, dataset_names)
        print("[main table] aggregated rows: {}".format(len(rows)))
    return rows


def train_mechanism_model(args):
    config = configure_training(
        configure_dataset(
            configure_poison_sampling(
                load_json(args.config_path),
                args.train_positive_groups_per_source,
                args.train_negative_groups_per_source,
                args.poison_rate,
            ),
            args.mechanism_dataset,
        ),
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
    metadata_dir = os.path.join(args.mechanism_output_dir, "metadata")
    save_json(
        os.path.join(metadata_dir, "{}.json".format(args.mechanism_dataset)),
        {"args": vars(args), "config": config},
    )
    return config, model, poison_eval


def run_mechanism_experiments(args):
    dataset_name = args.mechanism_dataset
    temporal_summary = os.path.join(
        args.mechanism_output_dir, "temporal_dynamics", dataset_name, "summary.csv"
    )
    frequency_summary = os.path.join(
        args.mechanism_output_dir, "trigger_frequency", dataset_name, "summary.csv"
    )
    state_summary = os.path.join(
        args.mechanism_output_dir, "state_persistence", dataset_name, "summary.csv"
    )

    needs_temporal = args.force_mechanism or not summary_nonempty(temporal_summary)
    needs_frequency = args.force_mechanism or not summary_nonempty(frequency_summary)
    needs_state = args.force_mechanism or not summary_nonempty(state_summary)
    if args.skip_mechanism:
        needs_temporal = needs_frequency = needs_state = False

    print("\nMechanism experiments:")
    print("  temporal dynamics: {}".format("run" if needs_temporal else "skip"))
    print("  trigger frequency: {}".format("run" if needs_frequency else "skip"))
    print("  state persistence: {}".format("run" if needs_state else "skip"))

    if args.dry_run or not any([needs_temporal, needs_frequency, needs_state]):
        return

    config, model, poison_eval = train_mechanism_model(args)

    if needs_temporal:
        print("\n[mechanism] running temporal dynamics")
        temporal_args = Namespace(
            output_dir=args.mechanism_output_dir,
            thresholds=args.temporal_thresholds,
            max_triggers=args.mechanism_max_triggers,
            window_size=args.temporal_window_size,
            include_immediate=True,
        )
        run_threshold_curve(temporal_args, config, model, poison_eval)

    if needs_frequency:
        print("\n[mechanism] running trigger frequency")
        frequency_args = Namespace(
            output_dir=args.mechanism_output_dir,
            threshold=args.threshold,
            frequencies=args.frequencies,
            max_triggers=args.mechanism_max_triggers,
            window_size=args.frequency_window_size,
            include_burst=True,
            burst_size=args.burst_size,
            gap_size=args.gap_size,
        )
        run_frequency_experiment(frequency_args, config, model, poison_eval)

    if needs_state:
        print("\n[mechanism] running state persistence")
        state_args = Namespace(
            output_dir=args.mechanism_output_dir,
            threshold=args.threshold,
            max_triggers=args.mechanism_max_triggers,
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
                variant="manual_reset_before_threshold_{}".format(state_args.reset_after),
            ),
            evaluate_manual_reset(
                state_args,
                config,
                model,
                stream,
                reset_after=state_args.threshold + state_args.post_outbreak_steps,
                variant="manual_reset_after_outbreak_{}".format(
                    state_args.threshold + state_args.post_outbreak_steps
                ),
            ),
            evaluate_leaky_counter(state_args, config, model, stream),
        ]
        if state_args.include_immediate:
            summaries.append(evaluate_immediate(state_args, config, model, stream))
        write_csv(state_summary, summaries)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Resume the required DND revision experiments: unfinished main-table "
            "datasets plus the three mechanism experiments."
        )
    )
    parser.add_argument("--config_path", type=str, default="./configs/dnd_config.json")
    parser.add_argument("--main_output_dir", type=str, default=DEFAULT_MAIN_OUTPUT_DIR)
    parser.add_argument("--mechanism_output_dir", type=str, default=DEFAULT_MECHANISM_OUTPUT_DIR)
    parser.add_argument("--datasets", type=str, default="hsol,sst-2,offenseval,twitter")
    parser.add_argument("--mechanism_dataset", type=str, default="hsol")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--poison_rate", type=float, default=None)
    parser.add_argument("--train_positive_groups_per_source", type=int, default=1)
    parser.add_argument("--train_negative_groups_per_source", type=int, default=0)
    parser.add_argument("--threshold", type=int, default=500)
    parser.add_argument("--max_train_samples", type=int, default=2000)
    parser.add_argument("--max_eval_samples", type=int, default=3000)
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--no_train", action="store_true")

    parser.add_argument("--main_max_triggers", type=int, default=1000)
    parser.add_argument("--max_clean_requests", type=int, default=3000)
    parser.add_argument("--include_logit_bias", action="store_true")

    parser.add_argument("--temporal_thresholds", type=str, default="100,300,500,700")
    parser.add_argument("--frequencies", type=str, default="1,5,10")
    parser.add_argument("--mechanism_max_triggers", type=int, default=700)
    parser.add_argument("--temporal_window_size", type=int, default=25)
    parser.add_argument("--frequency_window_size", type=int, default=50)
    parser.add_argument("--state_window_size", type=int, default=50)
    parser.add_argument("--burst_size", type=int, default=20)
    parser.add_argument("--gap_size", type=int, default=20)
    parser.add_argument("--session_size", type=int, default=250)
    parser.add_argument("--reset_after", type=int, default=400)
    parser.add_argument("--post_outbreak_steps", type=int, default=50)
    parser.add_argument("--leaky_decay", type=float, default=0.99)

    parser.add_argument("--skip_main", action="store_true")
    parser.add_argument("--skip_mechanism", action="store_true")
    parser.add_argument("--force_main", action="store_true")
    parser.add_argument("--force_mechanism", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_mps_runtime_env()
    run_remaining_main_table(args)
    run_mechanism_experiments(args)
    print("\nAll requested DND revision jobs are complete or already present.")


if __name__ == "__main__":
    main()

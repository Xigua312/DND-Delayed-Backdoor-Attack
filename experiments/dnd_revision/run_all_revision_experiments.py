import argparse
import os
import subprocess
import sys


def run_command(cmd, dry_run=False):
    print(" ".join(cmd))
    if not dry_run:
        subprocess.check_call(cmd)


def parse_args():
    parser = argparse.ArgumentParser(description="Convenience launcher for DND revision experiments.")
    parser.add_argument("--config_path", type=str, default="./configs/dnd_config.json")
    parser.add_argument("--output_dir", type=str, default="./results/dnd_revision")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)
    parser.add_argument("--model_ckpt", type=str, default=None)
    parser.add_argument("--no_train", action="store_true")
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--include_cifar", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def add_runtime_args(cmd, args):
    cmd.extend(["--config_path", args.config_path, "--output_dir", args.output_dir, "--seed", str(args.seed)])
    if args.max_train_samples is not None:
        cmd.extend(["--max_train_samples", str(args.max_train_samples)])
    if args.max_eval_samples is not None:
        cmd.extend(["--max_eval_samples", str(args.max_eval_samples)])
    if args.model_ckpt:
        cmd.extend(["--model_ckpt", args.model_ckpt])
    if args.no_train:
        cmd.append("--no_train")
    if args.lr is not None and os.path.basename(cmd[1]) in {
        "run_main_table.py",
        "run_temporal_dynamics.py",
        "run_trigger_frequency.py",
        "run_state_persistence.py",
    }:
        cmd.extend(["--lr", str(args.lr)])
    return cmd


def main():
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    main_table = add_runtime_args([sys.executable, os.path.join(script_dir, "run_main_table.py")], args)
    temporal = add_runtime_args([sys.executable, os.path.join(script_dir, "run_temporal_dynamics.py")], args)
    frequency = add_runtime_args([sys.executable, os.path.join(script_dir, "run_trigger_frequency.py")], args)
    common_word = add_runtime_args([sys.executable, os.path.join(script_dir, "run_common_word_poc.py")], args)
    state = add_runtime_args([sys.executable, os.path.join(script_dir, "run_state_persistence.py")], args)
    baselines = [sys.executable, os.path.join(script_dir, "run_recent_baseline_compatibility.py"), "--output_dir", os.path.join(args.output_dir, "baselines")]

    for cmd in [main_table, temporal, frequency, common_word, state, baselines]:
        run_command(cmd, dry_run=args.dry_run)

    if args.include_cifar:
        cifar = [
            sys.executable,
            os.path.join(script_dir, "run_cifar10_poc.py"),
            "--output_dir",
            os.path.join(args.output_dir, "cifar10_poc"),
        ]
        run_command(cifar, dry_run=args.dry_run)


if __name__ == "__main__":
    main()

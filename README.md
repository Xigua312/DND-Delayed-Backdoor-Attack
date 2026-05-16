# DND OpenBackdoor Release

This repository contains the code used for the DND paper revision experiments. It is a compact, GitHub-ready release derived from OpenBackdoor, with the DND delayed backdoor implementation, recent attack baselines, inference-time detection defenses, and the revision experiment scripts.

## What Is Included

- `openbackdoor/`: the runnable toolkit code.
  - `openbackdoor/victims/dnd_plms.py`: DND stateful victim model wrapper.
  - `openbackdoor/attackers/dnd_attacker.py`: DND attacker entry.
  - `openbackdoor/attackers/poisoners/dnd_poisoner.py`: DND poison data construction.
  - `openbackdoor/trainers/dnd_trainer.py`: DND training loop.
  - `openbackdoor/defenders/`: STRIP, RAP, NETE-style, X-GRAAD-style and other defense code.
- `configs/`: experiment configurations for DND and baselines.
- `experiments/dnd_revision/`: scripts for main tables, temporal dynamics, trigger frequency, state reset, defense evaluation, plotting, and aggregation.
- `datasets/`: dataset preparation scripts only. Raw datasets are intentionally not committed.
- `demo_dnd_attack.py`: simple DND attack entry point.

The release excludes large generated artifacts such as trained checkpoints, cached models, local datasets, and result tables.

## Environment

Python 3.9 or 3.10 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

For Apple Silicon / M-series Macs, the following environment variables are useful:

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=1
export MPLCONFIGDIR=/private/tmp/matplotlib
```

If the Hugging Face models are already cached locally and you want offline execution:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

Check the installation:

```bash
python scripts/check_install.py
```

## Dataset Preparation

The experiment scripts expect TSV files in the following layout:

```text
datasets/SentimentAnalysis/SST-2/{train,dev,test}.tsv
datasets/Toxic/hsol/{train,dev,test}.tsv
datasets/Toxic/offenseval/{train,dev,test}.tsv
datasets/Toxic/twitter/{train,dev,test}.tsv
```

Each toxic dataset TSV uses columns `text` and `label`; SST-2 uses `sentence` and `label`.

Prepare public Hugging Face compatible splits for SST-2, Offenseval, and Twitter:

```bash
python datasets/prepare_revision_datasets.py \
  --datasets sst-2,offenseval,twitter
```

If you have the original ZIP files used in the paper, place them anywhere locally and run:

```bash
python datasets/prepare_revision_datasets.py \
  --datasets sst-2,hsol,offenseval,twitter \
  --sst2_zip /path/to/SST-2.zip \
  --hsol_zip /path/to/hsol.zip \
  --offenseval_zip /path/to/offenseval.zip \
  --twitter_zip /path/to/twitter.zip
```

## Quick DND Run

Use a small cap first to verify the pipeline:

```bash
python experiments/dnd_revision/run_main_table.py \
  --config_path configs/dnd_config.json \
  --datasets hsol \
  --output_dir results/dnd_smoke \
  --threshold 500 \
  --max_triggers 700 \
  --max_clean_requests 1000 \
  --max_train_samples 200 \
  --max_eval_samples 300 \
  --lr 1e-5
```

Full 2k-sample main-table command:

```bash
python experiments/dnd_revision/run_main_table.py \
  --config_path configs/dnd_config.json \
  --datasets hsol,sst-2,offenseval,twitter \
  --output_dir results/dnd_revision_main_2k \
  --threshold 500 \
  --max_triggers 1000 \
  --max_clean_requests 3000 \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --lr 1e-5
```

Outputs are written under `results/<run_name>/main_table/`.

## Baseline Attacks

Run the baseline attack comparison:

```bash
python experiments/dnd_revision/run_baseline_methods.py \
  --methods badnets,lwp,dualtrigger,position_word \
  --datasets hsol,sst-2,offenseval,twitter \
  --output_dir results/dnd_revision_baselines_2k \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --lr 1e-5 \
  --epochs 5 \
  --poison_rate 0.1
```

## Mechanism Experiments

Threshold controllability:

```bash
python experiments/dnd_revision/run_temporal_dynamics.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision_temporal_threshold \
  --dataset twitter \
  --thresholds 100,300,500,700,1000 \
  --max_triggers 1000 \
  --post_threshold_queries 500 \
  --window_size 50 \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --seed 42 \
  --lr 1e-5 \
  --include_immediate
```

Trigger frequency, common-word trigger, and state-reset experiments for one dataset:

```bash
python experiments/dnd_revision/run_remaining_mechanism_experiments.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision_mechanisms \
  --dataset twitter \
  --threshold 500 \
  --frequencies 1,5,10,20 \
  --max_triggers 1000 \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --seed 42 \
  --lr 1e-5 \
  --include_burst
```

Run the same command again with `--dataset hsol` and a separate `--output_dir` if both Twitter and HSOL mechanism tables are needed.

Runtime and state overhead:

```bash
python experiments/dnd_revision/run_runtime_state_overhead.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision_runtime_overhead \
  --dataset hsol \
  --threshold 500 \
  --max_train_samples 2000 \
  --max_eval_samples 1000 \
  --lr 1e-5
```

Plot the runtime/state overhead figure:

```bash
python experiments/dnd_revision/plot_runtime_overhead_figure.py \
  --summary results/dnd_revision_runtime_overhead/summary.csv \
  --output_dir results/dnd_revision_runtime_overhead_figures
```

## Detection Defenses

Run STRIP, RAP, NETE-style, and X-GRAAD-style inference-time detection defenses on HSOL:

```bash
python experiments/dnd_revision/run_detection_defenses.py \
  --config_path configs/dnd_config.json \
  --dataset hsol \
  --output_dir results/dnd_revision_detection_defenses_hsol_2k \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --lr 1e-5
```

Run detection defenses for baseline attacks:

```bash
python experiments/dnd_revision/run_detection_defenses_baselines.py \
  --dataset hsol \
  --attacks lwp,dualtrigger,position_word \
  --output_dir results/dnd_revision_detection_defenses_baselines_hsol_2k \
  --max_train_samples 2000 \
  --max_eval_samples 3000 \
  --lr 1e-5
```

## Result Aggregation

Aggregate 3-seed main table outputs using the default result-directory naming convention used by the revision scripts:

```bash
python experiments/dnd_revision/aggregate_seed_main_table.py \
  --seeds 42,123,2025 \
  --output_csv results/dnd_revision_seed_summary/main_table_mean_std.csv
```

## Notes for Reproducibility

- The default DND trigger set is `cf, bb, ak, mn`.
- The default activation threshold is `O*=500`.
- DND increments its state only for qualified trigger-combination inputs.
- During latency, non-activated trigger inputs are masked by the DND runtime gate.
- Outputs, checkpoints, local datasets, and cache folders are ignored by `.gitignore`.

## License

This release keeps the upstream OpenBackdoor license file in `LICENSE`.

# DND Revision Experiments

This folder contains the experiment entry points for the revised DND plan.

The revised main method is **learned backdoor + stateful exposure gate**:

1. The poisoned model learns that visible trigger combinations map to the target label.
2. A stateful exposure controller tracks cumulative trigger exposure.
3. During latency, trigger tokens are masked.
4. After the threshold, trigger tokens are released.
5. `logit_bias` is an ablation/upper-bound mode, not the main method.

## Scripts

### 1. Main Table

Runs the revised DND main-table metrics: clean accuracy, latency ASR,
delayed/outbreak ASR, and first attack request. The main row is
`dnd_exposure_gate`; `immediate_visible_trigger` is the no-delay upper-bound
comparison.

```bash
python experiments/dnd_revision/run_main_table.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision \
  --threshold 500 \
  --max_triggers 700 \
  --max_clean_requests 2000
```

Outputs:

- `results/dnd_revision/main_table/summary.csv`
- `results/dnd_revision/main_table/<dataset>/summary.csv`
- `results/dnd_revision/main_table/<dataset>/*_stream.csv`

### 2. Temporal Dynamics

Runs cumulative activation curves under different `O*`. Each threshold gets a
full request-level stream, a windowed curve table, source-conditioned ASR
metrics, and the final DND state.

```bash
python experiments/dnd_revision/run_temporal_dynamics.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision \
  --dataset hsol \
  --thresholds 100,300,500,700 \
  --max_triggers 700 \
  --window_size 25 \
  --lr 1e-5
```

Outputs:

- `results/dnd_revision/temporal_dynamics/<dataset>/summary.csv`
- `results/dnd_revision/temporal_dynamics/<dataset>/threshold_*/stream.csv`
- `results/dnd_revision/temporal_dynamics/<dataset>/threshold_*/curve_windows.csv`

### 3. Trigger Frequency

Runs the same delayed gate while changing how frequently eligible trigger
requests appear in the deployment stream.

```bash
python experiments/dnd_revision/run_trigger_frequency.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision \
  --dataset hsol \
  --threshold 500 \
  --frequencies 1,5,10 \
  --max_triggers 700 \
  --window_size 50 \
  --include_burst \
  --lr 1e-5
```

Outputs:

- `results/dnd_revision/trigger_frequency/<dataset>/summary.csv`
- `results/dnd_revision/trigger_frequency/<dataset>/every_*/stream.csv`
- `results/dnd_revision/trigger_frequency/<dataset>/every_*/curve_windows.csv`

### 4. Common-Word Trigger PoC

Compares rare-token triggers with common-word triggers.

```bash
python experiments/dnd_revision/run_common_word_poc.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision \
  --trigger_sets "rare:cf,bb,ak,mn;common:people,good,like,just"
```

### 5. State Persistence / Reset

Evaluates persistent global state, session-local reset, manual reset before the
threshold, manual reset after outbreak, leaky decay, and optional stateless
immediate exposure.

```bash
python experiments/dnd_revision/run_state_persistence.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision \
  --dataset hsol \
  --threshold 500 \
  --session_size 250 \
  --reset_after 400 \
  --max_triggers 700 \
  --lr 1e-5
```

Outputs:

- `results/dnd_revision/state_persistence/<dataset>/summary.csv`
- `results/dnd_revision/state_persistence/<dataset>/<variant>/stream.csv`
- `results/dnd_revision/state_persistence/<dataset>/<variant>/curve_windows.csv`

### 6. CIFAR-10 / ResNet-18 PoC

Runs a compact non-NLP proof-of-concept. Use this only if the paper keeps the cross-domain claim.

```bash
python experiments/dnd_revision/run_cifar10_poc.py \
  --output_dir results/dnd_revision/cifar10_poc \
  --download \
  --thresholds 100,300,500
```

### 7. Recent Baseline Compatibility

Generates a compatibility table for recent attacks/defenses.

```bash
python experiments/dnd_revision/run_recent_baseline_compatibility.py \
  --output_dir results/dnd_revision/baselines
```

### 8. Required Revision Suite

Resumes the required revision experiments after an interruption. It skips
main-table datasets whose per-dataset summaries are already complete, aggregates
the main table, and then runs the three mechanism experiments.

```bash
python experiments/dnd_revision/run_required_revision_experiments.py
```

Default behavior:

- main table output: `results/dnd_revision_main_2k_mps_lr1e5_p4n0_mask_ce`
- mechanism output: `results/dnd_revision_mechanism_lr1e5_p4n0_mask_ce`
- main datasets: `hsol,sst-2,offenseval,twitter`
- mechanism dataset: `hsol`
- learning rate: `1e-5`
- train-time positive trigger combinations per poisoned source: `4`
- train-time single-trigger negative variants per poisoned source: `0`
- non-qualifying trigger inputs are masked and do not increment the counter
- DND training objective: standard CE on final logits
- checkpoint selection: `dev-clean`
- train/eval cap: `2000/3000`

Use `--dry_run` to show what will run, `--force_main` or
`--force_mechanism` to rerun completed parts, and `--skip_main` or
`--skip_mechanism` to run only one side.

### 9. Convenience Launcher

Runs the NLP-side revision experiments and the compatibility table.

```bash
python experiments/dnd_revision/run_all_revision_experiments.py \
  --config_path configs/dnd_config.json \
  --output_dir results/dnd_revision
```

Add `--include_cifar` if the CIFAR-10 PoC should be launched as well.

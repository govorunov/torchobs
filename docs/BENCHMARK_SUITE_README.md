# TorchOBS Configuration-Driven Benchmark Suite

A flexible, configuration-based system for running comprehensive optimizer benchmarks across multiple TorchOBS test problems.

## Features

- **YAML Configuration**: Define benchmarks using simple YAML files
- **Multiple Optimizers**: Compare SGD, Adam, AdamW, RMSprop, and more
- **Multiple Problems**: Run across all 28 TorchOBS test problems
- **Problem-Specific Overrides**: Fine-tune learning rates and hyperparameters per problem
- **Learning Rate Schedules**: Support for step-based LR decay
- **MLflow Tracking**: Every run is automatically logged to MLflow — metrics, params, and full time-series stored in `./mlruns/` with no server required
- **Run Tags**: Attach arbitrary tags to runs for grouping and filtering across experiments
- **Interactive Exploration**: `torchobs ui` opens the MLflow web UI; `torchobs analyze` generates a self-contained HTML report
- **Run Management**: `torchobs runs list/delete` and `torchobs experiments` for querying and managing tracked runs
- **Dry Run Mode**: Preview what will be executed without running

## Quick Start

### 1. Install Dependencies

Dependencies are managed by UV. `mlflow` is included automatically:

```bash
uv sync
```

### 2. Run a Quick Benchmark

Use the provided quick configuration for testing:

```bash
# Run quick benchmark (2 problems × 2 optimizers = 4 runs)
uv run torchobs benchmark benchmark_config_quick.yaml
```

This completes in a few minutes. Runs are automatically logged to MLflow in `./mlruns/`.

### 3. Analyze Results

Generate an interactive HTML report:

```bash
uv run torchobs analyze
```

This creates a self-contained report at `./results/benchmark_report.html`.

Or explore runs interactively in the MLflow web UI:

```bash
uv run torchobs ui
```

## Configuration File Format

### Basic Structure

```yaml
# Global settings (apply to all benchmarks)
global:
  output_dir: "./results"
  random_seed: 42
  num_epochs: 10
  batch_size: 128
  train_log_interval: 100
  print_train_iter: false
  data_dir: null  # null = use default

# Test problems to run
test_problems:
  - name: mnist_mlp
    num_epochs: 10    # Override global setting
    batch_size: 128

  - name: cifar10_3c3d
    num_epochs: 20

# Optimizers to benchmark
optimizers:
  - name: SGD
    learning_rate: 0.01
    momentum: 0.9
    nesterov: false

  - name: Adam
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-08

# Problem-specific overrides
overrides:
  mnist_logreg:
    SGD:
      learning_rate: 0.1  # Use higher LR for logreg

# Advanced options
advanced:
  parallel: false
  continue_existing: false
  verbose: true
```

### Global Settings

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `output_dir` | string | `"./results"` | Directory for saving JSON result files |
| `random_seed` | int or list | `42` | Random seed(s); a list runs every problem/optimizer once per seed |
| `random_seeds` | list | - | Alias for a list of seeds (takes precedence); CLI `--seeds` overrides both |
| `num_epochs` | int | `10` | Default number of training epochs |
| `batch_size` | int | `128` | Default batch size |
| `train_log_interval` | int | `100` | Log every N batches |
| `print_train_iter` | bool | `false` | Print training iterations |
| `data_dir` | string | `null` | Data directory (null = default) |
| `experiment` | string | `null` | MLflow experiment name. Null → runs land in "Default" |
| `run_tags` | dict | `{}` | Tags applied to every MLflow run (see [Tags](#tags)) |
| `lr_schedule` | dict | `null` (constant) | Default LR schedule for all optimizers (README §7) |
| `num_workers` | int | `4` | DataLoader worker processes per run; CLI `--num-workers` (README §11) |
| `checkpoint_dir` | string | `null` | Save a checkpoint every epoch and resume interrupted runs; CLI `--checkpoint-dir` (README §11) |
| `model_dir` | string | `null` | Keep each run's best and final model weights (README §11) |
| `stop_on_divergence` | bool | `true` | Stop a run when a loss becomes NaN/inf (README §11) |
| `wandb` | dict | disabled | Weights & Biases logging (README §10) |

**MLflow tracking URI** is not a YAML field. Set `MLFLOW_TRACKING_URI` in the environment if you need a remote server or non-default path. The default is `./mlruns` (file-based, no server required).

### Test Problems

Each test problem can specify:

```yaml
test_problems:
  - name: mnist_mlp          # Required: problem name
    num_epochs: 10           # Optional: override global
    batch_size: 128          # Optional: override global
    num_workers: 2           # Optional: override global
    lr_schedule: null        # Optional: schedule for every optimizer on this problem
    dropout: 0.1             # Any other key: test-problem constructor argument
    label_noise: 0.2         # Classification only: corrupt 20% of training labels
    label_noise_seed: 0      #   (fixed per run; test labels stay clean; README §9)
```

Available test problems:
- **MNIST**: `mnist_logreg`, `mnist_mlp`, `mnist_2c2d`, `mnist_vae`
- **Fashion-MNIST**: `fmnist_logreg`, `fmnist_mlp`, `fmnist_2c2d`, `fmnist_vae`
- **CIFAR-10**: `cifar10_3c3d`, `cifar10_vgg16`, `cifar10_vgg19`
- **CIFAR-100**: `cifar100_3c3d`, `cifar100_allcnnc`, `cifar100_vgg16`, `cifar100_vgg19`, `cifar100_wrn404`
- **SVHN**: `svhn_3c3d`, `svhn_wrn164`
- **ImageNet**: `imagenet_vgg16`, `imagenet_vgg19`, `imagenet_inception_v3`
- **Food-101**: `food101_vgg16`, `food101_vgg19`
- **Text**: `ptb_lstm`, `ptb_gpt_micro`
- **Synthetic**: `quadratic_deep`, `two_d_rosenbrock`, `two_d_beale`, `two_d_branin`

### Optimizers

Each optimizer configuration:

```yaml
optimizers:
  - name: SGD                # Required: display name
    optimizer_class: SGD     # Optional: full import path for custom optimizers
    learning_rate: 0.01      # Required: base learning rate
    momentum: 0.9            # Optimizer-specific parameters (passed to __init__ as **kwargs)
    nesterov: false
    lr_schedule:             # Optional: LR decay schedule
      epochs: [30, 60, 90]
      factors: [0.1, 0.1, 0.1]
```

Built-in PyTorch optimizers (automatically imported from `torch.optim`):
- `SGD` - Stochastic Gradient Descent
- `Adam` - Adam optimizer
- `AdamW` - Adam with weight decay
- `RMSprop` - RMSprop
- `Adagrad` - Adagrad
- `Adadelta` - Adadelta
- `Adamax` - Adamax
- `ASGD` - Averaged SGD

#### Using Custom Optimizers

The benchmark suite supports any optimizer that follows PyTorch's optimizer interface. You can use optimizers from third-party packages or your own custom implementations.

**Option 1: Use PyTorch Built-in Optimizer** (automatically imported)

```yaml
optimizers:
  - name: Adam
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-8
```

**Option 2: Use Custom or Third-Party Optimizer** (specify full import path)

```yaml
optimizers:
  - name: Lion  # Display name for results
    optimizer_class: lion_pytorch.Lion  # Full import path
    learning_rate: 0.0001
    betas: [0.9, 0.99]
    weight_decay: 0.0

  - name: MyCustomOptimizer
    optimizer_class: my_package.optimizers.MyCustomOptimizer
    learning_rate: 0.01
    custom_param1: 0.9
    custom_param2: 1000
```

**Important Notes:**
- All optimizer parameters (except `name`, `optimizer_class`, `learning_rate`, and `lr_schedule`) are passed directly to the optimizer's `__init__` method as **kwargs
- The optimizer class must be importable (ensure the package is installed or in your Python path)
- Parameters can be overridden per-problem using the `overrides` section
- If `optimizer_class` is not specified, the script tries to import from `torch.optim` using the `name` field

### Learning Rate Schedules

Define step-based learning rate decay:

```yaml
optimizers:
  - name: SGD
    learning_rate: 0.1
    momentum: 0.9
    lr_schedule:
      epochs: [50, 100]      # Decay at epochs 50 and 100
      factors: [0.1, 0.01]   # Multiply by 0.1, then 0.01
```

This creates the schedule:
- Epochs 0-49: LR = 0.1
- Epochs 50-99: LR = 0.1 × 0.1 = 0.01
- Epochs 100+: LR = 0.1 × 0.01 = 0.001

### Problem-Specific Overrides

Fine-tune settings for specific problem/optimizer combinations:

```yaml
overrides:
  mnist_logreg:              # Problem name
    SGD:                     # Optimizer name
      learning_rate: 0.1     # Override learning rate
      momentum: 0.0          # Override optimizer parameters

  cifar10_3c3d:
    Adam:
      learning_rate: 0.0001
      lr_schedule:
        epochs: [40, 80]
        factors: [0.1, 0.1]
```

## Tags

Tags are arbitrary labels attached to MLflow runs. They are indexed separately from metrics and params, making them fast to filter on. Tags can span multiple experiments and are the primary mechanism for grouping and finding related runs.

### Tag formats

Both flag-style and key-value tags are supported. A bare flag is stored internally as `flag=true`.

```bash
# Flag-style — useful for marking run categories
torchobs benchmark --tags ablation_study
torchobs benchmark --tags ablation_study,perf_tuning   # multiple flags

# Key-value style — useful for structured metadata
torchobs benchmark --tags group=lr_sweep,dataset_split=v2

# Mixed
torchobs benchmark --tags ablation_study,group=lr_sweep,version=v3
```

### Setting tags via YAML

Use `run_tags` in the `global` section. Every run in the benchmark will carry these tags:

```yaml
global:
  experiment: my_ablation
  run_tags:
    group: ablation
    version: v2
    ablation_study: true   # equivalent to the flag-style "ablation_study"
```

### Setting tags via CLI

`--tags` on the `benchmark` command is merged on top of YAML `run_tags`, with CLI values winning on conflicts:

```bash
# Tags from YAML + extra CLI tags
torchobs benchmark my_config.yaml --tags checkpoint=run3

# Override a YAML tag from the command line
torchobs benchmark my_config.yaml --tags version=v3
```

### Filtering by tags

All read and management commands accept `--tags` as a filter. Only runs that have **all** specified tags with matching values are included.

```bash
# Report only ablation runs
torchobs analyze --tags ablation_study

# List runs from a specific group
torchobs runs list --tags group=lr_sweep

# Delete only the v1 runs from an experiment, leave others intact
torchobs runs delete --experiment my_ablation --tags version=v1
```

Flag-style filters (`--tags ablation_study`) match runs where the tag was set as either `ablation_study` (flag) or `ablation_study=true` (key-value) — both store the same value internally.

## Usage Examples

### Run Full Benchmark

```bash
# Run complete benchmark suite
uv run torchobs benchmark examples/benchmark_config.yaml
```

### Dry Run

Preview what will be executed without running:

```bash
uv run torchobs benchmark examples/benchmark_config.yaml --dry-run
```

### Custom Configuration

```bash
# Use your own config file
uv run torchobs benchmark my_custom_config.yaml
```

### Analyze Results

After benchmarks complete, generate an HTML report from MLflow data:

```bash
# Latest run for each optimizer (default)
uv run torchobs analyze

# Best run per optimizer (highest accuracy / lowest loss)
uv run torchobs analyze --strategy best

# Limit to a named experiment
uv run torchobs analyze --experiment my_lr_sweep

# Filter by date, problem, or optimizer
uv run torchobs analyze --after 2026-04-01 --problems mnist_mlp cifar10_3c3d

# Filter by tags
uv run torchobs analyze --tags ablation_study
uv run torchobs analyze --tags group=lr_sweep,version=v2

# Explicit run IDs
uv run torchobs analyze --run-ids a1b2c3d4 e5f6a7b8

# Custom output path
uv run torchobs analyze --output ./my_report.html
```

Report saved to `./results/benchmark_report.html` by default. Contains:
- Run summary table with hyperparameters (columns discovered dynamically)
- Optimizer comparison bar charts
- Per-problem learning curves with HP values in hover tooltips

### Explore Runs Interactively

```bash
# Launch the MLflow web UI
uv run torchobs ui

# On a custom port
uv run torchobs ui --port 5001
```

### Manage Runs

```bash
# List recent runs
uv run torchobs runs list

# Filter by experiment, optimizer, or problem
uv run torchobs runs list --experiment my_lr_sweep --optimizer Adam --limit 20

# Filter by tags
uv run torchobs runs list --tags ablation_study
uv run torchobs runs list --tags group=lr_sweep,version=v2

# Delete a specific run (prompts for confirmation)
uv run torchobs runs delete --run-id a1b2c3d4

# Delete all runs in an experiment (skips confirmation)
uv run torchobs runs delete --experiment my_lr_sweep --yes

# Delete only runs matching specific tags within an experiment
uv run torchobs runs delete --experiment my_lr_sweep --tags version=v1

# List all experiments
uv run torchobs experiments
```

## Example Configurations

### Minimal (Fast Testing)

```yaml
# benchmark_config_quick.yaml
global:
  output_dir: "./results"
  random_seed: 42
  num_epochs: 5

test_problems:
  - name: mnist_logreg
  - name: mnist_mlp

optimizers:
  - name: SGD
    learning_rate: 0.01
    momentum: 0.9

  - name: Adam
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-08
```

### Comprehensive (Full Benchmark)

```yaml
global:
  output_dir: "./results"
  random_seed: 42
  num_epochs: 10
  batch_size: 128

test_problems:
  # MNIST suite
  - name: mnist_logreg
  - name: mnist_mlp
  - name: mnist_2c2d
  - name: mnist_vae

  # Fashion-MNIST suite
  - name: fmnist_logreg
  - name: fmnist_mlp
  - name: fmnist_2c2d
  - name: fmnist_vae

  # CIFAR-10 suite
  - name: cifar10_3c3d
    num_epochs: 20
  - name: cifar10_vgg16
    num_epochs: 50

optimizers:
  - name: SGD
    learning_rate: 0.01
    momentum: 0.9

  - name: SGD_Nesterov
    optimizer_class: SGD
    learning_rate: 0.01
    momentum: 0.9
    nesterov: true

  - name: Adam
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-08

  - name: AdamW
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-08
    weight_decay: 0.01

  - name: RMSprop
    learning_rate: 0.001
    alpha: 0.99
    eps: 1.0e-08
```

### With Learning Rate Schedule

```yaml
optimizers:
  - name: SGD_Scheduled
    optimizer_class: SGD
    learning_rate: 0.1
    momentum: 0.9
    lr_schedule:
      epochs: [30, 60, 90]
      factors: [0.1, 0.1, 0.1]
```

## Output Structure

Each benchmark run is automatically logged to MLflow. The file-based store lives at `./mlruns/` by default:

```
mlruns/                          ← MLflow file store (gitignored)
├── 0/                           ← "Default" experiment
│   └── {run_id}/
│       ├── meta.yaml
│       ├── params/              ← one file per logged param
│       ├── metrics/             ← one TSV per metric (step, timestamp, value)
│       └── artifacts/
│           └── run_data.json    ← full time-series backup
└── {experiment_id}/             ← named experiments
    └── {run_id}/...

results/                         ← JSON files (also written for compatibility)
├── mnist_mlp/
│   └── SGD/
│       └── num_epochs__10__batch_size__128__lr__1e-02__momentum__9e-01/
│           └── random_seed__42__2026-04-15-10-23-00.json
└── ...
```

Each MLflow run stores:
- **Params**: `testproblem`, `optimizer`, `batch_size`, `num_epochs`, `learning_rate`, `random_seed`, LR schedule, and all optimizer-specific hyperparameters (prefixed with `hp_`)
- **Tags**: `torchobs.testproblem`, `torchobs.optimizer`, `torchobs.run_datetime`, plus any custom `run_tags` from the YAML
- **Metrics**: per-epoch `train_loss`, `test_loss`, `train_accuracy`, `test_accuracy`, `test_ece`, `test_confidence` (classification); per-minibatch `minibatch_train_loss`; summary `final_test_loss`, `best_test_loss`, `final_test_accuracy`, `best_test_accuracy`, `final_test_ece`, `best_accuracy_test_ece`
- **Artifact**: `run_data.json` — full time-series for fast report generation

## Tips and Best Practices

### Start Small

Begin with a quick configuration to verify everything works:

```bash
uv run torchobs benchmark benchmark_config_quick.yaml
```

### Use Overrides Wisely

Different problems often need different learning rates:

```yaml
overrides:
  mnist_logreg:      # Simpler problem - higher LR
    SGD:
      learning_rate: 0.1

  cifar10_vgg16:     # Harder problem - lower LR
    SGD:
      learning_rate: 0.001
```

### Monitor Progress

The script prints detailed progress:
- Current problem/optimizer combination
- Hyperparameter settings
- Training progress
- Success/failure status

### Reproducibility

Always set `random_seed` for reproducible results:

```yaml
global:
  random_seed: 42
```

### Resource Management

For large benchmarks:
- Start with fewer epochs to verify configuration
- Run on GPU if available (automatically detected)
- Consider running overnight for comprehensive benchmarks

## Troubleshooting

### Import Error: No module named 'yaml'

Install PyYAML:
```bash
uv pip install pyyaml
```

### Out of Memory (CUDA)

Reduce batch size in config:
```yaml
global:
  batch_size: 64  # or 32
```

### Configuration Not Found

Ensure the config file path is correct:
```bash
ls examples/benchmark_config.yaml
```

### No Runs Found in torchobs analyze

Verify that runs exist in MLflow:
```bash
uv run torchobs runs list
uv run torchobs experiments
```

If `mlruns/` is empty, check that the benchmark completed without errors. You can also inspect it directly with `uv run torchobs ui`.

## Integration with Existing Tools

### Analysis and Visualization

The benchmark suite includes integrated analysis and management tools:

```bash
# Run benchmarks (runs logged to MLflow automatically)
uv run torchobs benchmark examples/benchmark_config.yaml

# Generate HTML report
uv run torchobs analyze

# Open interactive MLflow UI
uv run torchobs ui
```

### Custom Analysis

Query runs programmatically via MLflow:

```python
import mlflow

# Search all runs across all experiments
runs_df = mlflow.search_runs(
    filter_string="tags.`torchobs.optimizer` = 'Adam'",
    order_by=["start_time DESC"],
)
print(runs_df[["run_id", "tags.torchobs.testproblem",
               "metrics.final_test_accuracy", "metrics.final_test_loss"]])
```

Or use the TorchOBS API directly:

```python
from torchobs.analyze import load_and_select_runs, load_run_timeseries

# Select the best run for each (problem, optimizer) pair
run_metas = load_and_select_runs(strategy="best", optimizers=["Adam", "SGD"])
for r in run_metas:
    ts = load_run_timeseries(r["run_id"])
    print(f"{r['testproblem']} / {r['optimizer']}: "
          f"final_loss={r['final_test_loss']:.4f}, "
          f"test_losses={ts.get('test_losses', [])[-1]:.4f}")
```

## Using Custom Optimizers

The benchmark suite now supports custom optimizers through dynamic imports - no code changes needed!

### Quick Example

```yaml
# In your config file
optimizers:
  - name: MyCustomOptimizer
    optimizer_class: my_package.optimizers.MyCustomOptimizer  # Full import path
    learning_rate: 0.01
    custom_param: 0.9
    another_param: 100
```

### How It Works

1. **Built-in PyTorch optimizers**: If `optimizer_class` is not specified, the script automatically imports from `torch.optim` using the `name` field
2. **Custom optimizers**: If `optimizer_class` is specified, the script dynamically imports from that path
3. **Simple parameter passing**: All optimizer parameters (except `name`, `optimizer_class`, `learning_rate`, and `lr_schedule`) are passed directly to the optimizer's `__init__` method as **kwargs

### Requirements

- The optimizer class must be importable (package must be installed or in your Python path)
- The optimizer must follow PyTorch's optimizer interface
- All hyperparameters must be valid for the optimizer's `__init__` method

### Examples

**Third-party optimizer (e.g., Lion):**

```bash
# Install the package first
pip install lion-pytorch
```

```yaml
optimizers:
  - name: Lion
    optimizer_class: lion_pytorch.Lion
    learning_rate: 0.0001
    betas: [0.9, 0.99]
    weight_decay: 0.0
```

**Your own optimizer:**

```python
# In my_optimizers.py
import torch

class MyCustomOptimizer(torch.optim.Optimizer):
    def __init__(self, params, lr=0.01, custom_param=0.9):
        defaults = dict(lr=lr, custom_param=custom_param)
        super().__init__(params, defaults)

    def step(self, closure=None):
        # Your optimization logic here
        pass
```

```yaml
optimizers:
  - name: MyCustom
    optimizer_class: my_optimizers.MyCustomOptimizer
    learning_rate: 0.01
    custom_param: 0.9
```

## See Also

- [README.md](../README.md) - Main TorchOBS documentation
- [API_REFERENCE.md](API_REFERENCE.md) - Full API documentation
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md) - Known issues and limitations
- [examples/](../examples/) - Complete example scripts and configurations

## Support

For issues or questions:
- Review [API_REFERENCE.md](API_REFERENCE.md)
- Read [KNOWN_ISSUES.md](KNOWN_ISSUES.md)

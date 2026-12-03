# TorchOBS - A Deep Learning Optimizer Benchmark Suite for PyTorch

**TorchOBS** is a PyTorch rebuild of [DeepOBS](https://github.com/fsschneider/DeepOBS)
(Schneider, Balles & Hennig, ICLR 2019). It is a benchmarking suite that drastically simplifies, automates and
improves the evaluation of deep learning optimizers.

It can evaluate the performance of new optimizers on a variety of
**real-world test problems** and automatically compare them with
**realistic baselines**.

TorchOBS automates several steps when benchmarking deep learning optimizers:

  - Downloading and preparing data sets.
  - Setting up test problems consisting of contemporary data sets and realistic
    deep learning architectures.
  - Running the optimizers on multiple test problems and logging relevant
    metrics.
  - Reporting and visualizing the results of the optimizer benchmark.

## Table of Contents

- [Quick Start](#quick-start)
- [Available Test Problems](#available-test-problems)
- [Features](#features)
- [Installation](#installation)
- [Usage Examples](#usage-examples)
- [Configuration](#configuration)
- [FAQ](#faq)
- [Documentation](#documentation)
- [Origin and Citation](#origin-and-citation)
- [Requirements](#requirements)
- [Contributing](#contributing)

## Quick Start

Get started with TorchOBS in 5 minutes:

### 1. Install UV

[UV](https://github.com/astral-sh/uv) is a fast Python package manager:

```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### 2. Clone and Setup

```bash
# Clone the repository
git clone https://github.com/govorunov/torchobs.git
cd torchobs

# Sync dependencies (installs everything you need)
uv sync
```

### 3. Run a Benchmark

```bash
# Use an example configuration
uv run torchobs benchmark examples/benchmark_config.yaml

# Or create your own config (see below)
uv run torchobs benchmark my_config.yaml
```

### 4. Analyze Results

```bash
# Generate interactive HTML report (reads from MLflow)
uv run torchobs analyze

# Open the MLflow web UI to explore runs interactively
uv run torchobs ui
```

### 5. Using Custom Optimizers

TorchOBS works with any PyTorch optimizer. If you have a custom optimizer package, install it first:

```bash
# Install your own optimizer package
uv pip install /path/to/your/optimizer

# Or install from PyPI
uv pip install your-optimizer-package
```

**Example configuration:**

```yaml
# my_config.yaml
global:
  output_dir: "./results"
  random_seed: 42
  num_epochs: 10
  experiment: "my_lr_sweep"   # Optional: MLflow experiment name (default: "Default")

test_problems:
  - name: mnist_mlp
    batch_size: 128

  - name: cifar10_3c3d
    batch_size: 128
    num_epochs: 50

optimizers:
  # Built-in PyTorch optimizer (no optimizer_class needed)
  - name: Adam
    learning_rate: 0.001
    betas: [0.9, 0.999]
    eps: 1.0e-08

  # Custom optimizer - specify full import path
  - name: MyCustomOptimizer
    optimizer_class: my_package.optimizers.MyCustomOptimizer
    learning_rate: 0.01
    momentum: 0.9

# Optional: override settings per problem
overrides:
  mnist_mlp:
    Adam:
      learning_rate: 0.0001
```

### 6. Muon

`torch.optim.Muon` only accepts 2D parameters, so TorchOBS ships
`torchobs.optimizers.Muon`: one optimizer that applies Muon to hidden weight
matrices (convolution kernels are flattened to `(out_channels, -1)`) and AdamW
to everything else. Embeddings, the output layer (the last module with a weight
matrix) and all 1D parameters go to AdamW, the same rule on every problem. By
default (`adjust_lr_fn: match_rms_adamw`) the Muon update is rescaled to the RMS
of an AdamW update, so one AdamW-like `learning_rate` and `weight_decay` serve
both parts.

```yaml
optimizers:
  - name: Muon            # resolves to torchobs.optimizers.Muon
    learning_rate: 0.001
    weight_decay: 1.0e-04
    momentum: 0.95
    adamw_betas: [0.9, 0.95]
```

On problems without hidden matrices (logreg, quadratic, 2D functions) it is
plain AdamW.

Any optimizer can get the model structure the same way: if the class defines a
classmethod `param_groups_from_model(model)`, the runner passes its result to the
constructor instead of `model.parameters()`.

### 7. Learning-Rate Schedules

Set `lr_schedule` in `global` (default for everything), on an optimizer, on a
test problem (applies to every optimizer on that problem), or in a problem
override. Precedence: `overrides.<problem>.<optimizer>` > test problem >
optimizer > global; `null` means constant. The schedule multiplies each
parameter group's initial lr and is applied every optimizer step:

```yaml
global:
  lr_schedule: {type: cosine, warmup_epochs: 1, min_factor: 0.01}   # default for all

optimizers:
  - name: AdamW
    learning_rate: 0.001
    lr_schedule: {type: linear, warmup_steps: 500}                    # own schedule

test_problems:
  - name: quadratic_deep
    lr_schedule: null                                                  # constant, all optimizers

overrides:
  cifar100_wrn404:
    AdamW:
      lr_schedule: {epochs: [30, 40], factors: [0.1, 0.01]}            # step (legacy format)
```

| `type` | Parameters | Multiplier |
|---|---|---|
| `constant` | - | 1 (default) |
| `step` | `epochs`, `factors` | `factors[i]` from the start of epoch `epochs[i]` (absolute, as in DeepOBS) |
| `cosine` | `min_factor` (0) | cosine from 1 to `min_factor` over the run, after warmup |
| `linear` | `min_factor` (0) | linear from 1 to `min_factor`, after warmup |
| `exponential` | `gamma` | `gamma ** epoch` (fractional epochs) |
| `torch` | `class`, `kwargs`, `interval` (`step`/`epoch`) | any `torch.optim.lr_scheduler` class; string kwargs `"{total_steps}"`, `"{steps_per_epoch}"`, `"{num_epochs}"` are filled in |

All types except `torch` accept `warmup_epochs` (float) or `warmup_steps` (int),
plus `warmup_start_factor` (default 0). The schedule is recorded in the run JSON
(`lr_schedule`), the MLflow params and the wandb config. The lr is logged per
epoch (`lr`) and per logged minibatch in wandb (`minibatch_lr`), and shown in
`torchobs analyze` tables. The schedule also appears in the run folder name.

### 8. Multiple Seeds

```yaml
global:
  random_seeds: [42, 43, 44]   # or random_seed: 42
```

or `torchobs benchmark config.yaml --seeds 42,43,44`. Every
(problem, optimizer) pair runs once per seed. To report mean ± std over seeds:

```bash
torchobs analyze --experiment my_exp --average-seeds --csv results/summary.csv
```

`--average-seeds` selects one run per (problem, optimizer, seed) with the chosen
`--strategy`, then averages: learning curves show the mean with a ±1 std band,
bar charts get error bars, and tables show `mean ± std` and the seeds used.
Runs whose final loss is NaN/inf are counted as diverged and left out of the
means (their best value before diverging still counts toward "best" metrics). The HTML report is always written (`--output`); `--csv FILE` additionally
writes the summary table as CSV, e.g. for paper tables (with or without averaging).

### 9. Optimizer-Specific Problem Settings

Test-problem constructor arguments (e.g. `dropout`) are normally set per
problem. An override can change them for one optimizer only:

```yaml
overrides:
  ptb_lstm:
    MyOptimizer:
      learning_rate: 1.0e-04
      problem_params:
        dropout: 0.0
```

The effective problem parameters are recorded in the run JSON
(`problem_params`), as MLflow params (`pp_*`) and in the wandb config.

**Label noise.** Two problem params work on every classification problem
(they are handled by the runner, not the test problem):

```yaml
test_problems:
- name: cifar10_3c3d
  label_noise: 0.4       # 40% of training labels -> a random other class
  label_noise_seed: 0    # default 0; independent of the run's random seed
```

The corrupted labels are fixed for the whole run and depend only on
`label_noise_seed`, so every optimizer and seed trains on the same noisy set.
Test and train-eval data keep their clean labels. Use a separate `experiment`
and `output_dir` for noisy runs: the run JSON path and `analyze` group by
problem name, not by problem params.

### 10. Weights & Biases

Runs are always tracked in MLflow. To also log them to
[wandb](https://wandb.ai), install the extra (`pip install "torchobs[wandb]"`),
log in (`wandb login` or `WANDB_API_KEY`), and enable it in the config:

```yaml
global:
  wandb:
    enabled: true
    project: my-project
    entity: null           # optional
    mode: online           # online | offline | disabled
    group: null            # default: the MLflow experiment name
    log_histograms: true   # 1-D tensors named *_hist in optimizer param groups
```

or on the command line: `--wandb --wandb-project my-project [--wandb-mode offline]`
(`--no-wandb` turns it off). Each run is named `<optimizer>__<problem>__s<seed>`,
grouped by experiment, with the problem as job type. Epoch metrics use `epoch`
as their x-axis, and the config holds all hyperparameters (`hp_*`), problem
params (`pp_*`) and the MLflow run id. If wandb can't start, a warning is printed
and the run continues with MLflow only.

**Using pytorch-optimizer package** (already included):

```yaml
optimizers:
  # Ranger optimizer from pytorch-optimizer
  - name: Ranger
    optimizer_class: torch_optimizer.Ranger
    learning_rate: 0.001

  # Lamb optimizer
  - name: Lamb
    optimizer_class: torch_optimizer.Lamb
    learning_rate: 0.001
    weight_decay: 0.01

  # AdaBound optimizer
  - name: AdaBound
    optimizer_class: torch_optimizer.AdaBound
    learning_rate: 0.001
    final_lr: 0.1
```

That's it! TorchOBS will run your benchmarks and generate an interactive HTML report with all results.

### 11. Long Runs: Checkpoints, Divergence, Workers, Cost Metrics

```yaml
global:
  checkpoint_dir: ./results/checkpoints   # or --checkpoint-dir DIR
  model_dir: ./results/models             # keep best + final weights
  stop_on_divergence: true                # default
  num_workers: 2                          # DataLoader workers; or --num-workers N
test_problems:
  - name: food101_vit_micro
    num_workers: 4                        # per-problem value
```

- **Checkpoints.** With `checkpoint_dir`, every run saves model, optimizer,
  schedule position and metric history after each epoch (atomic write) and
  deletes the file when it finishes. Starting the same run again (same
  problem, optimizer name, hyperparameters, schedule, seed, epochs, batch size,
  problem params, experiment and workers) resumes after the last finished
  epoch and continues the same MLflow (and wandb) run. A checkpoint written
  with other settings is ignored, and so is one whose MLflow run is not in
  the run's experiment (the run then starts from scratch). Each epoch reseeds the RNGs from
  `(seed, epoch)`, so a resumed run gives the same curves as an uninterrupted
  one, and the data order never depends on how many random numbers an
  optimizer draws.
- **Trained models.** Checkpoints are deleted at the end, so the weights are
  lost unless `model_dir` is set. Then every run keeps
  `<problem>__<optimizer>__s<seed>__<hash>__best.pt` (the epoch with the best
  test accuracy, or the lowest test loss without accuracy) and `...__final.pt`
  (not for a diverged run): `model.state_dict()` on the CPU, for metrics
  computed later without retraining.
- **Divergence.** A run stops as soon as an evaluated loss or a logged
  minibatch loss is NaN/inf. The remaining epochs are recorded as NaN, the run
  is tagged `torchobs.status=diverged` (otherwise `finished`), its final metrics
  are NaN and its best metrics cover the epochs before it diverged. The
  command still exits with success.
- **DataLoader workers.** `num_workers` (default 4; Penn Treebank always 0)
  sets the worker processes per run; lower it when several runs share a
  machine. It is logged as a param and is part of the run identity, because it
  changes which worker augments which batch: keep it fixed within a comparison.
- **Cost metrics.** Per epoch: `epoch_time` (training wall-clock),
  `opt_step_time` (time in `optimizer.step()`; CUDA events, or wall-clock on
  CPU; not measured on MPS) and `peak_memory_mb` (CUDA). Per run:
  `train_time_s`, `opt_step_ms` (mean per step), `peak_memory_mb`,
  `optimizer_state_mb` (size of the optimizer state) and `num_params`. All are
  in the run JSON (`cost`, `epoch_times`, ...) and in MLflow. Wall-clock numbers
  are only comparable between runs that had the device to themselves.
- **Calibration.** Classification problems (including the per-token ones,
  `ptb_lstm` and `ptb_gpt_micro`) also log the expected calibration error of
  the test set every epoch: `test_ece` (15 equal-width confidence bins, Guo et
  al. 2017) and `test_confidence` (mean top-class probability; above the
  accuracy means overconfident). Summary: `final_test_ece` and
  `best_accuracy_test_ece` (at the epoch of the best test accuracy). Both lists
  are in the run JSON; problems without class logits (VAEs, quadratic, 2D) have
  neither.
- **Run names.** Runs are logged under the optimizer's config `name`, so two
  entries with the same class (e.g. `MyOpt` and `MyOpt-noDropout`) stay apart;
  the class is recorded as `optimizer_class`.

### 12. Scores Across Problems

With two or more problems and optimizers, `torchobs analyze` adds a "Scores
across problems" section (turn off with `--no-scores`):

- **rank** per problem (1 = best; best test accuracy, or best test loss where a
  problem has no accuracy; a run without a finite result ranks last), with the
  mean rank and number of wins;
- **normalized score** (1 = best, 0 = worst optimizer on the problem);
- a **performance profile** over the problems with accuracy: the fraction of
  problems where an optimizer is within τ accuracy points of the best;
- **speed** as in DeepOBS: the first epoch at which the test curve reaches the
  best value of a baseline optimizer (`--baseline`, default AdamW).

Problems where a compared optimizer has no run are dropped and listed. With
`--csv FILE`, `FILE_aggregate.csv` and `FILE_per_problem.csv` are written too.
Use `--problems` / `--optimizers` to score a subset.

## Available Test Problems

All **28 test problems** are currently implemented and available:

### MNIST (4 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `mnist_logreg` | Logistic Regression | 7,850 | Single linear layer |
| `mnist_mlp` | Multi-Layer Perceptron | 1,134,410 | 4-layer fully connected |
| `mnist_2c2d` | 2Conv+2Dense | 2,949,120 | 2 conv + 2 dense layers |
| `mnist_vae` | Variational Autoencoder | ~500,000 | Encoder-decoder architecture |

### Fashion-MNIST (4 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `fmnist_logreg` | Logistic Regression | 7,850 | Single linear layer |
| `fmnist_mlp` | Multi-Layer Perceptron | 1,134,410 | 4-layer fully connected |
| `fmnist_2c2d` | 2Conv+2Dense | 2,949,120 | 2 conv + 2 dense layers |
| `fmnist_vae` | Variational Autoencoder | ~500,000 | Encoder-decoder architecture |

### CIFAR-10 (3 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `cifar10_3c3d` | 3Conv+3Dense | 1,411,850 | 3 conv + 3 dense layers |
| `cifar10_vgg16` | VGG-16 | 14,987,722 | 13 conv + 3 FC layers |
| `cifar10_vgg19` | VGG-19 | 20,040,522 | 16 conv + 3 FC layers |

### CIFAR-100 (5 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `cifar100_3c3d` | 3Conv+3Dense | 1,461,700 | 3 conv + 3 dense layers (100 classes) |
| `cifar100_allcnnc` | All-CNN-C | 1,387,108 | All-convolutional network |
| `cifar100_vgg16` | VGG-16 | 15,002,212 | 13 conv + 3 FC layers |
| `cifar100_vgg19` | VGG-19 | 20,055,012 | 16 conv + 3 FC layers |
| `cifar100_wrn404` | Wide ResNet 40-4 | 8,952,420 | 40-layer ResNet, width factor 4 |

### SVHN (2 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `svhn_3c3d` | 3Conv+3Dense | 1,411,850 | 3 conv + 3 dense layers |
| `svhn_wrn164` | Wide ResNet 16-4 | 2,748,218 | 16-layer ResNet, width factor 4 |

### ImageNet (3 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `imagenet_vgg16` | VGG-16 | 138,357,544 | VGG-16 on ImageNet (1001 classes) |
| `imagenet_vgg19` | VGG-19 | 143,667,240 | VGG-19 on ImageNet (1001 classes) |
| `imagenet_inception_v3` | Inception V3 | ~27,000,000 | Multi-branch architecture |

**Note**: ImageNet problems require manual dataset download due to licensing restrictions.

### Food-101 (3 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `food101_vgg16` | VGG-16 | ~134,000,000 | VGG-16 on Food-101 (101 classes) |
| `food101_vgg19` | VGG-19 | ~139,000,000 | VGG-19 on Food-101 (101 classes) |
| `food101_vit_micro` | ViT-Micro-192 | ~2,844,005 | Vision Transformer on Food-101 (101 classes, 96×96) |

### Text Generation (2 problems)
| Problem | Architecture | Parameters | Description |
|---------|-------------|------------|-------------|
| `ptb_lstm` | 2-Layer LSTM | ~500,000 | Penn Treebank character-level LM |
| `ptb_gpt_micro` | GPT-Micro (decoder transformer) | ~1,220,000 | Penn Treebank character-level LM |

### Synthetic Optimization (4 problems)
| Problem | Parameters | Description |
|---------|------------|-------------|
| `quadratic_deep` | 100 | 100D quadratic with deep learning eigenspectrum |
| `two_d_rosenbrock` | 2 | Rosenbrock function (narrow valley) |
| `two_d_beale` | 2 | Beale function (flat regions) |
| `two_d_branin` | 2 | Branin function (multi-modal) |

### Problem Categories

- **Classification**: mnist_*, fmnist_*, cifar10_*, cifar100_*, svhn_*, imagenet_*, food101_*
- **Generative Models**: mnist_vae, fmnist_vae
- **Sequential Models**: ptb_lstm, ptb_gpt_micro
- **Optimization Benchmarks**: quadratic_deep, two_d_*

---

## Available Datasets

All **9 datasets** are currently implemented:

### Vision Datasets
- **MNIST**: 60,000 train / 10,000 test, 28×28 grayscale, 10 classes (digits)
- **Fashion-MNIST**: 60,000 train / 10,000 test, 28×28 grayscale, 10 classes (fashion items)
- **CIFAR-10**: 50,000 train / 10,000 test, 32×32 RGB, 10 classes
- **CIFAR-100**: 50,000 train / 10,000 test, 32×32 RGB, 100 classes
- **SVHN**: 73,257 train / 26,032 test, 32×32 RGB, 10 classes (street view house numbers)
- **ImageNet**: 1,281,167 train / 50,000 val, variable size→224×224, 1001 classes

### Text Datasets
- **Penn Treebank**: Text generation corpus for language modeling

### Synthetic Datasets
- **Quadratic**: Synthetic Gaussian samples for quadratic optimization
- **TwoD**: 2D noisy samples for optimization benchmarks

---

## Features

- **28 Test Problems**: Realistic deep learning benchmarks across multiple domains
- **10 Architectures**: MLPs, CNNs, ResNets, VGG, Inception, VAE, RNN, Vision Transformer (ViT)
- **9 Datasets**: MNIST, Fashion-MNIST, CIFAR-10/100, SVHN, ImageNet, Penn Treebank, and synthetic datasets
- **PyTorch Implementation**: Modern PyTorch-based framework
- **Automated Benchmarking**: Run experiments with minimal code
- **MLflow Tracking**: Every run is automatically logged to MLflow — metrics, hyperparameters, and full time-series data stored in `./mlruns/` (no server required)
- **Interactive Exploration**: `torchobs ui` launches the MLflow web UI; `torchobs analyze` generates a self-contained HTML report with Plotly charts
- **Run Management**: `torchobs runs list/delete` and `torchobs experiments` for querying and managing tracked runs
- **Per-Example Losses**: Access individual sample losses for advanced optimizer development

## Installation

### Install UV

[UV](https://github.com/astral-sh/uv) is a fast Python package manager. Install it first:

```bash
# Install UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with pip
pip install uv
```

### Install TorchOBS

```bash
# Navigate to repository
git clone ...
cd torchobs

# Create virtual environment
uv sync

uv run torchobs --help
```

## Usage Examples

### Command-Line Interface

The recommended way to use TorchOBS:

#### Benchmark Command

```bash
# Run with default config (benchmark_config.yaml)
uv run torchobs benchmark

# Run with custom config
uv run torchobs benchmark my_config.yaml

# Dry run to preview what will be executed
uv run torchobs benchmark my_config.yaml --dry-run

# Run only specific problems or optimizers
uv run torchobs benchmark my_config.yaml --problems mnist_mlp cifar10_3c3d
uv run torchobs benchmark my_config.yaml --optimizers SGD Adam

# Fewer DataLoader workers, resumable runs
uv run torchobs benchmark my_config.yaml --num-workers 2 --checkpoint-dir ./checkpoints

# Get help
uv run torchobs benchmark --help
```

#### Analyze Command

Reads runs from MLflow and generates an interactive HTML report.

```bash
# Latest run for each optimizer across all experiments (default)
uv run torchobs analyze

# Best run per optimizer (highest accuracy / lowest loss)
uv run torchobs analyze --strategy best

# Limit to a specific named experiment
uv run torchobs analyze --experiment my_lr_sweep

# Filter to specific problems or optimizers
uv run torchobs analyze --problems mnist_mlp cifar10_3c3d
uv run torchobs analyze --optimizers SGD Adam

# Filter by date range
uv run torchobs analyze --after 2026-04-01 --before 2026-04-15

# Explicit run IDs (bypasses all other filters)
uv run torchobs analyze --run-ids a1b2c3d4 e5f6a7b8

# Custom output path
uv run torchobs analyze --output ./my_report.html

# Get help
uv run torchobs analyze --help
```

Report saved to `./results/benchmark_report.html` by default. Contains:
- Run summary table with hyperparameters
- Optimizer comparison bar charts
- Scores across problems (ranks, normalized scores, performance profile, speed; see §12)
- Per-problem learning curves

#### Run Management Commands

```bash
# List recent runs (all experiments)
uv run torchobs runs list

# Filter runs by experiment, optimizer, or problem
uv run torchobs runs list --experiment my_lr_sweep --optimizer Adam

# Delete a specific run (prompts for confirmation)
uv run torchobs runs delete --run-id a1b2c3d4

# Delete all runs in an experiment
uv run torchobs runs delete --experiment my_lr_sweep --yes

# List all experiments with run counts
uv run torchobs experiments

# Open the MLflow web UI
uv run torchobs ui
uv run torchobs ui --port 5001
```

#### Example Workflow

```bash
# 1. Create/edit configuration
nano my_benchmark.yaml

# 2. Test with dry run
uv run torchobs benchmark my_benchmark.yaml --dry-run

# 3. Run actual benchmark (runs are logged to MLflow automatically)
uv run torchobs benchmark my_benchmark.yaml

# 4. Explore runs interactively in the MLflow UI
uv run torchobs ui

# 5. Generate an HTML report
uv run torchobs analyze

# 6. View the report
open results/benchmark_report.html
```

### Programmatic API

TorchOBS can also be used as a Python library for custom training loops:

```python
import torch
from torchobs.pytorch import testproblems

# Create test problem
tp = testproblems.cifar10_3c3d(batch_size=128)
tp.set_up()

# Use with any optimizer
optimizer = torch.optim.SGD(tp.model.parameters(), lr=0.1, momentum=0.9)

# Training loop
for epoch in range(100):
    for batch in tp.train_loader:
        optimizer.zero_grad()
        losses, accuracy = tp.get_batch_loss_and_accuracy(batch)
        loss = losses.mean()
        loss.backward()
        optimizer.step()
```

For detailed programmatic usage including GPU training, learning rate schedules, and advanced features, see [PyTorch Usage Guide](torchobs/pytorch/QUICKSTART.md).

## Configuration

TorchOBS uses YAML configuration files for benchmark setup.

### YAML Configuration Features

**Problem-Specific Overrides:**
```yaml
overrides:
  mnist_logreg:
    SGD:
      learning_rate: 0.1  # Higher LR for simple problems
```

**Learning Rate Schedules:**
```yaml
optimizers:
  - name: SGD
    learning_rate: 0.1
    lr_schedule:
      epochs: [30, 60, 90]
      factors: [0.1, 0.1, 0.1]
```

### MLflow Configuration

TorchOBS uses MLflow as its tracking backend. All runs are automatically stored in `./mlruns/` (file-based, no server required).

**Optional YAML fields in `global`:**

```yaml
global:
  output_dir: "./results"
  random_seed: 42

  # Optional: group runs under a named experiment (default: "Default")
  experiment: "my_lr_sweep"

  # Optional: arbitrary tags applied to every run in this benchmark
  run_tags:
    project: "paper_submission"
    version: "v2"
```

**Custom tracking URI** (for remote MLflow server or non-default path):

```bash
export MLFLOW_TRACKING_URI=http://my-mlflow-server:5000
uv run torchobs benchmark my_config.yaml
```

### Data Directory

TorchOBS automatically downloads most datasets. You can configure the data directory:

```python
from torchobs.pytorch import config
config.set_data_dir('/path/to/data')
```

**Note**: ImageNet requires manual download due to licensing. Place images in `<data_dir>/imagenet/train/` and `<data_dir>/imagenet/val/`.

For advanced configuration options, see [PyTorch Usage Guide](torchobs/pytorch/QUICKSTART.md).

## FAQ

### How do I run benchmarks?

Use the CLI:
```bash
uv run torchobs benchmark my_config.yaml
```

See the [Usage Examples](#usage-examples) section above for configuration examples.

### How do I analyze results?

```bash
uv run torchobs analyze
```

This reads runs from MLflow and generates an interactive HTML report with plots and statistics. Use `torchobs ui` to explore runs interactively in the browser.

### Can I use TorchOBS programmatically?

Yes! See [PyTorch Usage Guide](torchobs/pytorch/QUICKSTART.md) for detailed examples including:
- GPU training (CUDA, MPS)
- Learning rate schedules
- Mixed precision training
- Custom training loops
- Reproducibility
- Checkpointing

## Documentation

### Additional Resources

- **[QUICKSTART.md](torchobs/pytorch/QUICKSTART.md)** - Detailed PyTorch usage guide with advanced topics
- **[API_REFERENCE.md](docs/API_REFERENCE.md)** - Complete API documentation
- **[examples/](examples/)** - Usage examples and configuration files
- **[KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)** - Known issues and limitations

**Original DeepOBS documentation**: https://deepobs.readthedocs.io/

### Example Scripts

The `examples/` directory contains complete, runnable examples:

- `basic_usage.py` - Simple end-to-end example
- `custom_optimizer_benchmark.py` - How to benchmark a custom optimizer
- `multiple_test_problems.py` - Running multiple test problems
- `learning_rate_schedule.py` - Using learning rate schedules
- `result_analysis.py` - Legacy result analysis script (superseded by `torchobs analyze`)


## Origin and Citation

TorchOBS is an independent PyTorch rebuild of **DeepOBS**, the deep learning
optimizer benchmark suite by Frank Schneider, Lukas Balles and Philipp Hennig
([original repository](https://github.com/fsschneider/DeepOBS)). The test
problems follow the original DeepOBS definitions; the runner, CLI, MLflow
tracking and reporting were rewritten, and several modern test problems
(`ptb_gpt_micro`, `food101_vit_micro`, ...) were added.

If you use TorchOBS in your research, please cite the original DeepOBS paper:

**DeepOBS: A Deep Learning Optimizer Benchmark Suite**
Frank Schneider, Lukas Balles, Philipp Hennig. ICLR 2019.
[https://openreview.net/forum?id=rJg6ssC5Y7](https://openreview.net/forum?id=rJg6ssC5Y7)

```bibtex
@inproceedings{schneider2019deepobs,
  title={DeepOBS: A Deep Learning Optimizer Benchmark Suite},
  author={Schneider, Frank and Balles, Lukas and Hennig, Philipp},
  booktitle={International Conference on Learning Representations},
  year={2019},
  url={https://openreview.net/forum?id=rJg6ssC5Y7}
}
```

## Project Status

- **Current Version**: v1.2.0 (PyTorch only, work in progress)

## License

TorchOBS is licensed under the MIT License, as is the original DeepOBS.
See [LICENSE](LICENSE) for details.

## Acknowledgments

**Original DeepOBS Authors**:
- Frank Schneider
- Lukas Balles
- Philipp Hennig

---

**Last Updated**: 2026-12-02
**Version**: 1.2.0-pytorch
**Framework**: PyTorch >= 2.0

# TorchOBS PyTorch API Reference

**Version**: 1.2.0-pytorch
**Last Updated**: 2025-12-26

Complete API documentation for TorchOBS PyTorch.

---

## Table of Contents

- [Configuration](#configuration)
- [Base Classes](#base-classes)
- [Test Problems](#test-problems)
- [Datasets](#datasets)
- [Runners](#runners)
- [MLflow Analysis API](#mlflow-analysis-api)

---

## Configuration

Module: `torchobs.pytorch.config`

### Functions

#### `get_data_dir()`

Get the current data directory where datasets are stored.

**Returns**:
- `str`: Path to the data directory.

**Example**:
```python
from torchobs.pytorch import config
data_dir = config.get_data_dir()
print(f'Data directory: {data_dir}')
```

---

#### `set_data_dir(data_dir)`

Set the data directory where datasets will be stored.

**Arguments**:
- `data_dir` (str): Path to the data directory.

**Returns**:
- None

**Example**:
```python
from torchobs.pytorch import config
config.set_data_dir('/path/to/my/data')
```

---

#### `get_baseline_dir()`

Get the current baseline directory where baseline results are stored.

**Returns**:
- `str`: Path to the baseline directory.

**Example**:
```python
from torchobs.pytorch import config
baseline_dir = config.get_baseline_dir()
```

---

#### `set_baseline_dir(baseline_dir)`

Set the baseline directory where baseline results will be stored.

**Arguments**:
- `baseline_dir` (str): Path to the baseline directory.

**Returns**:
- None

**Example**:
```python
from torchobs.pytorch import config
config.set_baseline_dir('/path/to/baselines')
```

---

#### `get_dtype()`

Get the current default data type for tensors.

**Returns**:
- `torch.dtype`: Default data type (e.g., `torch.float32`).

**Example**:
```python
from torchobs.pytorch import config
dtype = config.get_dtype()
```

---

#### `set_dtype(dtype)`

Set the default data type for tensors.

**Arguments**:
- `dtype` (torch.dtype): Data type to use (e.g., `torch.float32`, `torch.float64`).

**Returns**:
- None

**Example**:
```python
import torch
from torchobs.pytorch import config
config.set_dtype(torch.float64)  # Use double precision
```

---

## Base Classes

### DataSet

Module: `torchobs.pytorch.datasets.dataset`

Base class for all TorchOBS datasets.

#### Constructor

```python
DataSet(batch_size)
```

**Arguments**:
- `batch_size` (int): Batch size for training and testing.

#### Attributes

- `batch_size` (int): The batch size.
- `train_loader` (DataLoader): PyTorch DataLoader for training data.
- `test_loader` (DataLoader): PyTorch DataLoader for test data.
- `train_eval_loader` (DataLoader, optional): DataLoader for training set evaluation (no augmentation).

#### Methods

**Abstract methods** (must be implemented by subclasses):

- `_make_train_dataset()`: Create the training dataset.
- `_make_test_dataset()`: Create the test dataset.

**Example**:
```python
from torchobs.pytorch.datasets import MNIST

dataset = MNIST(batch_size=128)
for batch in dataset.train_loader:
    images, labels = batch
    # Training code
```

---

### TestProblem

Module: `torchobs.pytorch.testproblems.testproblem`

Base class for all TorchOBS test problems.

#### Constructor

```python
TestProblem(batch_size, device=None)
```

**Arguments**:
- `batch_size` (int): Batch size for training and testing.
- `device` (str or torch.device, optional): Device to use. Defaults to MPS (macOS) if available, then CUDA, then CPU.

#### Attributes

- `batch_size` (int): The batch size.
- `device` (torch.device): The device where computations are performed.
- `dataset` (DataSet): The dataset instance (set after `set_up()`).
- `model` (nn.Module): The model instance (set after `set_up()`).

#### Methods

##### `set_up()`

Set up the test problem by creating the dataset and model.

**Returns**:
- None

**Example**:
```python
from torchobs.pytorch import testproblems

tproblem = testproblems.mnist_mlp(batch_size=128)
tproblem.set_up()
```

---

##### `get_batch_loss_and_accuracy(batch, reduction='mean')`

Compute the loss and accuracy for a batch.

**Arguments**:
- `batch` (tuple): Batch of data `(inputs, targets)` from DataLoader.
- `reduction` (str, optional): Loss reduction method - `'mean'` (default) for scalar loss or `'none'` for per-example losses.

**Returns**:
- `loss` (torch.Tensor): Scalar loss (with `reduction='mean'`) or per-example losses with shape `[batch_size]` (with `reduction='none'`).
- `accuracy` (float or None): Accuracy for the batch, or `None` for non-classification tasks.

**Example**:
```python
for batch in tproblem.dataset.train_loader:
    loss, accuracy = tproblem.get_batch_loss_and_accuracy(batch)
    print(f'Batch loss: {loss.item():.4f}, Accuracy: {accuracy:.4f}')
```

---

## Test Problems

Module: `torchobs.pytorch.testproblems`

All test problems follow the same API. They are functions that return a `TestProblem` instance.

### General Signature

```python
test_problem_name(batch_size, weight_decay=None, device=None)
```

**Arguments**:
- `batch_size` (int): Batch size for training and testing.
- `weight_decay` (float, optional): Weight decay (L2 regularization) factor.
- `device` (str or torch.device, optional): Device to use.

**Returns**:
- `TestProblem`: Instance of the test problem class.

---

### MNIST Test Problems

#### `mnist_logreg(batch_size, weight_decay=None, device=None)`

Logistic regression on MNIST.

**Model**: Single linear layer (784 → 10)
**Parameters**: 7,850
**Default Batch Size**: 128
**Suggested LR**: 0.1

**Example**:
```python
tproblem = testproblems.mnist_logreg(batch_size=128)
tproblem.set_up()
```

---

#### `mnist_mlp(batch_size, weight_decay=None, device=None)`

Multi-layer perceptron on MNIST.

**Model**: 4-layer fully-connected (784 → 1000 → 500 → 100 → 10)
**Parameters**: 1,134,410
**Default Batch Size**: 128
**Suggested LR**: 0.01

---

#### `mnist_2c2d(batch_size, weight_decay=None, device=None)`

2 convolutional + 2 dense layers on MNIST.

**Model**: Conv(32) → MaxPool → Conv(64) → MaxPool → FC(1024) → FC(10)
**Parameters**: 2,949,120
**Default Batch Size**: 128
**Suggested LR**: 0.01

---

#### `mnist_vae(batch_size, weight_decay=None, device=None)`

Variational autoencoder on MNIST.

**Model**: Encoder (3 conv) → Latent(64) → Decoder (3 deconv)
**Parameters**: ~500,000
**Default Batch Size**: 128
**Suggested LR**: 0.001
**Loss**: Reconstruction (BCE) + KL divergence

**Note**: Returns `accuracy = None` (generative model, no classification).

---

### Fashion-MNIST Test Problems

Same architectures as MNIST, different dataset.

- `fmnist_logreg(batch_size, weight_decay=None, device=None)`
- `fmnist_mlp(batch_size, weight_decay=None, device=None)`
- `fmnist_2c2d(batch_size, weight_decay=None, device=None)`
- `fmnist_vae(batch_size, weight_decay=None, device=None)`

---

### CIFAR-10 Test Problems

#### `cifar10_3c3d(batch_size, weight_decay=None, device=None)`

3 convolutional + 3 dense layers on CIFAR-10.

**Model**: Conv(64) → Conv(96) → Conv(128) → FC(512) → FC(256) → FC(10)
**Parameters**: 1,411,850
**Default Batch Size**: 128
**Suggested LR**: 0.001
**Data Augmentation**: Random crop (32x32 from 40x40), horizontal flip

---

#### `cifar10_vgg16(batch_size, weight_decay=None, device=None)`

VGG-16 on CIFAR-10.

**Model**: VGG-16 (13 conv + 3 FC layers)
**Parameters**: 14,987,722
**Default Batch Size**: 128
**Suggested LR**: 0.01
**Regularization**: Dropout 0.5, typically use `weight_decay=5e-4`
**Input**: Resized to 224x224

---

#### `cifar10_vgg19(batch_size, weight_decay=None, device=None)`

VGG-19 on CIFAR-10.

**Model**: VGG-19 (16 conv + 3 FC layers)
**Parameters**: 20,040,522
**Default Batch Size**: 128
**Suggested LR**: 0.01

---

### CIFAR-100 Test Problems

#### `cifar100_3c3d(batch_size, weight_decay=None, device=None)`

3C3D architecture on CIFAR-100 (100 classes).

**Parameters**: 1,461,700

---

#### `cifar100_allcnnc(batch_size, weight_decay=None, device=None)`

All-convolutional network on CIFAR-100.

**Model**: All convolutional (no pooling), strided convolutions for downsampling
**Parameters**: 1,387,108
**Default Batch Size**: 256
**Suggested LR**: 0.01
**Regularization**: Progressive dropout (0.2 → 0.5), use `weight_decay=1e-3`

---

#### `cifar100_vgg16(batch_size, weight_decay=None, device=None)`

VGG-16 on CIFAR-100.

**Parameters**: 15,002,212

---

#### `cifar100_vgg19(batch_size, weight_decay=None, device=None)`

VGG-19 on CIFAR-100.

**Parameters**: 20,055,012

---

#### `cifar100_wrn404(batch_size, weight_decay=None, device=None)`

Wide ResNet 40-4 on CIFAR-100.

**Model**: 40-layer ResNet with widening factor 4
**Parameters**: 8,952,420
**Default Batch Size**: 128
**Suggested LR**: 0.1
**LR Schedule**: Decay at epochs [60, 120, 160] by factor 0.1
**Regularization**: Use `weight_decay=5e-4`

**Example with LR schedule**:
```python
from torch.optim.lr_scheduler import MultiStepLR

tproblem = testproblems.cifar100_wrn404(batch_size=128)
tproblem.set_up()

optimizer = torch.optim.SGD(
    tproblem.model.parameters(),
    lr=0.1,
    momentum=0.9,
    weight_decay=5e-4
)

scheduler = MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.1)
```

---

### SVHN Test Problems

#### `svhn_3c3d(batch_size, weight_decay=None, device=None)`

3C3D on Street View House Numbers.

**Parameters**: 1,411,850

---

#### `svhn_wrn164(batch_size, weight_decay=None, device=None)`

Wide ResNet 16-4 on SVHN.

**Model**: 16-layer ResNet with widening factor 4
**Parameters**: 2,748,218
**Default Batch Size**: 128
**Suggested LR**: 0.01

---

### ImageNet Test Problems

**Note**: ImageNet requires manual download. See README for setup instructions.

#### `imagenet_vgg16(batch_size, weight_decay=None, device=None)`

VGG-16 on ImageNet.

**Parameters**: 138,357,544
**Default Batch Size**: 128 (reduce if OOM)
**Suggested LR**: 0.01
**Input**: Resized to 224x224
**Classes**: 1000 + 1 background class (1001 total)

---

#### `imagenet_vgg19(batch_size, weight_decay=None, device=None)`

VGG-19 on ImageNet.

**Parameters**: 143,667,240

---

#### `imagenet_inception_v3(batch_size, weight_decay=None, device=None)`

Inception V3 on ImageNet.

**Model**: Multi-branch architecture with factorized convolutions
**Parameters**: ~27,000,000
**Default Batch Size**: 128
**Suggested LR**: 0.045
**Input**: 299x299
**Features**: Auxiliary classifier, batch norm momentum 0.0003

---

### Food-101 Test Problems

#### `food101_vgg16(batch_size, weight_decay=None, device=None)`

VGG-16 on Food-101.

**Model**: VGG-16 with BatchNorm (momentum=0.1) and reduced dropout (0.2)
**Parameters**: ~134,000,000
**Default Batch Size**: 128
**Suggested LR**: 0.01
**Input**: Resized to 224x224
**Classes**: 101
**Regularization**: Use `weight_decay=5e-4`

---

#### `food101_vgg19(batch_size, weight_decay=None, device=None)`

VGG-19 on Food-101.

**Model**: VGG-19 with BatchNorm (momentum=0.1) and reduced dropout (0.2)
**Parameters**: ~139,000,000
**Input**: Resized to 224x224
**Classes**: 101

---

#### `food101_vit_micro(batch_size, weight_decay=1e-4, device=None)`

ViT-Micro Vision Transformer on Food-101.

**Model**: ViT-Micro-192 – 6-layer transformer encoder, embed_dim=192, 3 attention heads, MLP ratio 4
**Parameters**: ~2,844,005
**Default Batch Size**: 128
**Suggested LR**: 3e-4 (AdamW)
**Input**: Resized and cropped to 96×96
**Patch size**: 16×16 → 36 patches
**Classes**: 101
**Regularization**: Use `weight_decay=1e-4`
**Note**: First ViT (attention-based) test problem in TorchOBS.

---

### Text Generation Test Problems

#### `ptb_lstm(batch_size, weight_decay=None, device=None)`

Two-layer LSTM for character-level language modelling on Penn Treebank.

**Model**: 2-layer LSTM, 128 hidden units, vocab derived from dataset (~83 chars)
**Default Batch Size**: 64
**Suggested LR**: 0.001 (Adam)
**Sequence Length**: 50
**Parameters**: ~300K

---

#### `ptb_gpt_micro(batch_size, weight_decay=None, device=None)`

Small decoder-only GPT for byte-level language modelling on Penn Treebank.

**Model**: 6-layer transformer, d_model=128, 4 heads, d_ff=512, vocab derived from dataset (~83 chars)
**Default Batch Size**: 64
**Suggested LR**: 3e-4 (Adam)
**Sequence Length**: 128
**Parameters**: ~1.22M
**Features**: Pre-LayerNorm, causal self-attention, GELU FFN, weight-tied LM head

---

### Quadratic Test Problems

#### `quadratic_deep(batch_size, weight_decay=None, device=None)`

100-dimensional quadratic optimization problem.

**Model**: 100 scalar parameters
**Objective**: `0.5 * (θ - x)^T Q (θ - x)` where `Q` has deep learning eigenspectrum
**Eigenvalues**: 90% in [0, 1], 10% in [30, 60]
**Parameters**: 100
**Default Batch Size**: 128
**Returns**: `accuracy = None` (optimization problem)

**Use Case**: Testing optimizer behavior on ill-conditioned quadratics.

---

### 2D Optimization Test Problems

Classic optimization benchmarks with 2 scalar parameters.

#### `two_d_rosenbrock(batch_size, weight_decay=None, device=None)`

Rosenbrock function: `(1 - u)^2 + 100(v - u^2)^2 + noise`

**Parameters**: 2 (u, v)
**Optimum**: (1, 1)
**Characteristics**: Long, narrow valley

---

#### `two_d_beale(batch_size, weight_decay=None, device=None)`

Beale function: `(1.5 - u + uv)^2 + (2.25 - u + uv^2)^2 + (2.625 - u + uv^3)^2 + noise`

**Parameters**: 2 (u, v)
**Optimum**: (3, 0.5)
**Characteristics**: Flat regions, narrow valley

---

#### `two_d_branin(batch_size, weight_decay=None, device=None)`

Branin function: Complex multi-modal function

**Parameters**: 2 (u, v)
**Characteristics**: Multiple local minima

**Example**:
```python
tproblem = testproblems.two_d_rosenbrock(batch_size=128)
tproblem.set_up()

# Access parameters
params = list(tproblem.model.parameters())
u, v = params[0], params[1]
print(f'Current position: u={u.item():.4f}, v={v.item():.4f}')
```

---

## Datasets

Module: `torchobs.pytorch.datasets`

All datasets can be used independently of test problems.

### MNIST

```python
from torchobs.pytorch.datasets import MNIST

dataset = MNIST(batch_size=128)
```

**Properties**:
- Images: 28x28 grayscale
- Training: 60,000 samples
- Test: 10,000 samples
- Classes: 10 (digits 0-9)
- Normalization: [0, 1]

---

### FashionMNIST

```python
from torchobs.pytorch.datasets import FashionMNIST

dataset = FashionMNIST(batch_size=128)
```

**Properties**:
- Images: 28x28 grayscale
- Training: 60,000 samples
- Test: 10,000 samples
- Classes: 10 (fashion items)

---

### CIFAR10

```python
from torchobs.pytorch.datasets import CIFAR10

dataset = CIFAR10(batch_size=128)
```

**Properties**:
- Images: 32x32 RGB
- Training: 50,000 samples
- Test: 10,000 samples
- Classes: 10
- Augmentation: Random crop (32x32 from 40x40), horizontal flip
- Normalization: Mean [0.4914, 0.4822, 0.4465], Std [0.2023, 0.1994, 0.2010]

---

### CIFAR100

```python
from torchobs.pytorch.datasets import CIFAR100

dataset = CIFAR100(batch_size=128)
```

**Properties**:
- Images: 32x32 RGB
- Training: 50,000 samples
- Test: 10,000 samples
- Classes: 100

---

### SVHN

```python
from torchobs.pytorch.datasets import SVHN

dataset = SVHN(batch_size=128)
```

**Properties**:
- Images: 32x32 RGB
- Training: 73,257 samples
- Test: 26,032 samples
- Classes: 10 (digits 0-9)
- Augmentation: Similar to CIFAR

---

### ImageNet

```python
from torchobs.pytorch.datasets import ImageNet

dataset = ImageNet(batch_size=128)
```

**Properties**:
- Images: Variable size → 224x224
- Training: 1,281,167 samples
- Validation: 50,000 samples
- Classes: 1001 (1000 + background)
- **Requires manual download**

---

### Quadratic

```python
from torchobs.pytorch.datasets import Quadratic

dataset = Quadratic(batch_size=128, dim=100)
```

**Properties**:
- Synthetic Gaussian samples
- Dimension: Configurable (default 100)

---

### TwoD

```python
from torchobs.pytorch.datasets import TwoD

dataset = TwoD(batch_size=128)
```

**Properties**:
- 2D noisy samples for optimization benchmarks

---

## Runners

### StandardRunner

Module: `torchobs.pytorch.runners.standard_runner`

Automates the complete training workflow.

#### Constructor

```python
StandardRunner(optimizer_class, hyperparams)
```

**Arguments**:
- `optimizer_class`: PyTorch optimizer class (e.g., `torch.optim.SGD`).
- `hyperparams` (list): List of hyperparameter dictionaries, each with:
  - `"name"` (str): Parameter name
  - `"type"` (type): Parameter type (e.g., `float`, `int`, `bool`)
  - `"default"` (optional): Default value

**Example**:
```python
from torchobs.pytorch.runners import StandardRunner
import torch.optim as optim

optimizer_class = optim.SGD
hyperparams = [
    {"name": "momentum", "type": float, "default": 0.0},
    {"name": "nesterov", "type": bool, "default": False}
]

runner = StandardRunner(optimizer_class, hyperparams)
```

---

#### `run(**kwargs)`

Run the optimizer on a test problem. Every run is automatically logged to MLflow.

**Arguments**:
- `testproblem` (str): Name of test problem (e.g., `'mnist_mlp'`)
- `batch_size` (int): Batch size
- `num_epochs` (int): Number of training epochs
- `learning_rate` (float): Learning rate
- `lr_sched_epochs` (list, optional): Epochs at which to change LR
- `lr_sched_factors` (list, optional): Factors by which to multiply LR
- `random_seed` (int, optional): Random seed (default: 42)
- `data_dir` (str, optional): Data directory
- `output_dir` (str, optional): Output directory for JSON result files (default: 'results')
- `train_log_interval` (int, optional): Logging interval (default: 10)
- `print_train_iter` (bool, optional): Print training iterations (default: False)
- `no_logs` (bool, optional): Disable JSON file writing (default: False)
- `weight_decay` (float, optional): Weight decay factor
- `experiment` (str, optional): MLflow experiment name (default: "Default")
- `run_tags` (dict, optional): Tags to attach to the MLflow run. Supports flag-style (`{"ablation_study": "true"}`) and key-value style (`{"group": "lr_sweep"}`). See [Tags in BENCHMARK_SUITE_README](BENCHMARK_SUITE_README.md#tags).
- `**optimizer_hyperparams`: Additional optimizer hyperparameters (logged as `hp_*` params in MLflow)

**Returns**:
- None (results saved to MLflow and optionally to a JSON file)

**MLflow data logged per run**:
- **Params**: `testproblem`, `optimizer`, `batch_size`, `num_epochs`, `learning_rate`, `random_seed`, LR schedule, and all `**optimizer_hyperparams` prefixed with `hp_`
- **Tags**: `torchobs.testproblem`, `torchobs.optimizer`, `torchobs.run_datetime`, plus any tags from `run_tags`
- **Metrics**: per-epoch `train_loss`, `test_loss`, `train_accuracy`, `test_accuracy`, `test_ece`, `test_confidence` (classification); per-minibatch `minibatch_train_loss`; summary `final_test_loss`, `best_test_loss`, `final_test_accuracy`, `best_test_accuracy`, `final_test_ece`, `best_accuracy_test_ece`
- **Artifact**: `run_data.json` — full time-series

**Example**:
```python
runner.run(
    testproblem='mnist_mlp',
    batch_size=128,
    num_epochs=10,
    learning_rate=0.01,
    momentum=0.9,
    random_seed=42,
    output_dir='./results',
    experiment='my_sweep',
)
```

**JSON output structure** (also written alongside MLflow):
```
<output_dir>/
└── <testproblem>/
    └── <optimizer>/
        └── <hp_folder>/
            └── random_seed__42__<timestamp>.json
```

---

## MLflow Analysis API

Module: `torchobs.analyze`

Functions for loading MLflow runs and generating HTML reports. These are also called internally by `torchobs analyze`.

### `load_and_select_runs(...)`

Query MLflow and select one run per `(testproblem, optimizer)` group.

```python
from torchobs.analyze import load_and_select_runs

run_metas = load_and_select_runs(
    experiment_names=["my_sweep"],          # None = all experiments
    problems=["mnist_mlp"],                 # None = all problems
    optimizers=["Adam", "SGD"],             # None = all optimizers
    strategy="best",                        # "latest" or "best"
    after="2026-04-01",                     # YYYY-MM-DD, optional
    before="2026-04-15",                    # YYYY-MM-DD, optional
    run_ids=None,                           # explicit IDs bypass all other args
    tags={"group": "ablation", "version": "v2"},  # filter by arbitrary tags
)
```

**`tags`** (dict, optional): Only runs that have all specified tags with matching values are returned. Flag-style tags (stored as `"true"`) work too — pass `{"ablation_study": "true"}` to match runs tagged with `--tags ablation_study`.

Returns a list of dicts, one per selected run. Each dict contains:
`run_id`, `optimizer`, `testproblem`, `learning_rate`, `num_epochs`,
`batch_size`, `random_seed`, `hparams` (dict of optimizer HPs),
`final_test_loss`, `final_test_accuracy`, `best_test_loss`, `best_test_accuracy`,
`start_time`, `run_datetime`.

### `load_run_timeseries(run_id)`

Load the full time-series for a run from its MLflow artifact. Falls back to
`get_metric_history()` if the artifact is unavailable.

```python
from torchobs.analyze import load_run_timeseries

ts = load_run_timeseries("a1b2c3d4...")
print(ts["test_losses"])        # list, one value per epoch
print(ts["test_accuracies"])    # list or absent for non-classification
```

### `generate_html_report(run_metas, timeseries_by_run_id, output_file)`

Generate a self-contained HTML report.

```python
from torchobs.analyze import generate_html_report

generate_html_report(run_metas, timeseries_by_run_id, "./report.html")
```

---

## Type Hints

For better IDE support, use type hints:

```python
from typing import Tuple, Optional
import torch
from torchobs.pytorch.testproblems import TestProblem

def train_model(tproblem: TestProblem,
                optimizer: torch.optim.Optimizer,
                num_epochs: int) -> Tuple[float, float]:
    """Train a model and return final loss and accuracy."""
    tproblem.model.train()

    for epoch in range(num_epochs):
        for batch in tproblem.dataset.train_loader:
            optimizer.zero_grad()
            loss, accuracy = tproblem.get_batch_loss_and_accuracy(batch)
            loss.backward()
            optimizer.step()

    return loss.item(), accuracy
```

---

## Advanced Usage

### Custom Test Problems

Create custom test problems by subclassing `TestProblem`:

```python
from torchobs.pytorch.testproblems import TestProblem
from torchobs.pytorch.datasets import MNIST
import torch.nn as nn
import torch.nn.functional as F

class MyCustomProblem(TestProblem):
    def __init__(self, batch_size, weight_decay=None, device=None):
        super().__init__(batch_size, weight_decay, device)

    def set_up(self):
        # Create dataset
        self.dataset = MNIST(batch_size=self._batch_size)

        # Create model
        self.model = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )
        self.model.to(self.device)

    def _compute_loss(self, outputs, targets, reduction='mean'):
        if targets.dim() == 2:
            targets = targets.argmax(dim=1)
        return F.cross_entropy(outputs, targets, reduction=reduction)

# Use it
tproblem = MyCustomProblem(batch_size=128)
tproblem.set_up()
```

---

### Multi-GPU Training

```python
import torch
from torch.nn.parallel import DataParallel

tproblem = testproblems.cifar100_wrn404(batch_size=256)
tproblem.set_up()

# Wrap model with DataParallel
if torch.cuda.device_count() > 1:
    print(f'Using {torch.cuda.device_count()} GPUs')
    tproblem.model = DataParallel(tproblem.model)

# Training loop unchanged
optimizer = torch.optim.SGD(tproblem.model.parameters(), lr=0.1)
```

---

## See Also

- **README.md**: Main project overview and usage guide
- **BENCHMARK_SUITE_README.md**: Comprehensive benchmark documentation
- **examples/**: Complete example scripts

---

**Last Updated**: 2026-04-15
**Version**: 1.2.0-pytorch

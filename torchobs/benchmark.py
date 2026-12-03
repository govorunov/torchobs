#!/usr/bin/env python
"""
Configuration-driven benchmark suite for TorchOBS PyTorch.

This script reads a YAML configuration file and runs a comprehensive benchmark
of multiple optimizers across multiple test problems using StandardRunner.

Results are saved in a format compatible with result_analysis.py.

Usage:
    python run_benchmark.py [config_file]
    python run_benchmark.py benchmark_config.yaml

If no config file is specified, uses 'benchmark_config.yaml' by default.
"""

import importlib
import os
import sys
import yaml
import torch.optim as optim
from datetime import datetime
from torchobs.pytorch.runners import StandardRunner
from torchobs.pytorch.runners.lr_schedules import normalize_lr_schedule


def load_config(config_file):
    """Load benchmark configuration from YAML file.

    Args:
        config_file: Path to YAML configuration file

    Returns:
        Dictionary containing configuration
    """
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Configuration file not found: {config_file}")

    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)

    return config


def get_optimizer_class(optimizer_name, optimizer_class_path=None):
    """Get optimizer class by dynamic import.

    Args:
        optimizer_name: Name of the optimizer (used as fallback for torch.optim)
        optimizer_class_path: Optional full import path (e.g., 'my_pkg.optimizers.MyOptimizer')

    Returns:
        Optimizer class

    Raises:
        ImportError: If the optimizer class cannot be imported
        AttributeError: If the class is not found in the module
    """
    if optimizer_class_path:
        # Use custom import path from config
        try:
            module_path, class_name = optimizer_class_path.rsplit('.', 1)
            # Allow optimizers in local modules relative to the working directory
            # (e.g. 'experiments.my_optim.MyOptim'), as `python -m` would.
            if os.getcwd() not in sys.path:
                sys.path.append(os.getcwd())
            module = importlib.import_module(module_path)
            optimizer_class = getattr(module, class_name)
            return optimizer_class
        except (ValueError, ImportError, AttributeError) as e:
            raise ImportError(
                f"Failed to import optimizer from '{optimizer_class_path}': {e}"
            ) from e
    else:
        # Look up by name: TorchOBS's own optimizers first (so 'Muon' resolves to
        # the hybrid Muon+AdamW that works on every problem), then torch.optim.
        from torchobs import optimizers as torchobs_optimizers
        for namespace in (torchobs_optimizers, optim):
            optimizer_class = getattr(namespace, optimizer_name, None)
            if optimizer_class is not None:
                return optimizer_class
        raise ImportError(
            f"Optimizer '{optimizer_name}' not found in torchobs.optimizers or torch.optim. "
            f"Specify 'optimizer_class' in config to use a custom optimizer."
        )


def create_hyperparams_spec(optimizer_class, optimizer_params):
    """Create hyperparameters specification for StandardRunner.

    Args:
        optimizer_class: PyTorch optimizer class
        optimizer_params: Dictionary of optimizer parameters (excluding lr, lr_schedule, name, optimizer_class)

    Returns:
        List of hyperparameter specifications for StandardRunner
    """
    hyperparams_spec = []

    for param_name, param_value in optimizer_params.items():
        # Determine type from value
        if isinstance(param_value, bool):
            param_type = bool
        elif isinstance(param_value, int):
            param_type = int
        elif isinstance(param_value, float):
            param_type = float
        elif isinstance(param_value, (list, tuple)):
            param_type = type(param_value)
        else:
            param_type = type(param_value)

        hyperparams_spec.append({
            "name": param_name,
            "type": param_type,
            "default": param_value
        })

    return hyperparams_spec


def get_problem_settings(problem_config, global_config):
    """Get settings for a test problem, merging with global defaults.

    Args:
        problem_config: Problem-specific configuration
        global_config: Global configuration

    Returns:
        Dictionary of settings for the problem, including:
        - 'num_epochs': number of training epochs
        - 'batch_size': mini-batch size
        - 'num_workers': DataLoader workers (problem > global > None, i.e.
          the TorchOBS default)
        - 'problem_params': extra keyword arguments forwarded to the test
          problem constructor (any keys other than 'name', 'batch_size',
          'num_epochs', 'num_workers').
    """
    # Keys consumed at the benchmark level — not passed into the test problem
    BENCHMARK_KEYS = {'name', 'batch_size', 'num_epochs', 'num_workers', 'lr_schedule'}

    settings = {
        'num_epochs': global_config.get('num_epochs', 10),
        'batch_size': global_config.get('batch_size', 128),
        'num_workers': problem_config.get('num_workers', global_config.get('num_workers')),
    }
    # A schedule on the problem entry applies to every optimizer on that problem
    # (null = constant); see get_optimizer_settings for the precedence.
    if 'lr_schedule' in problem_config:
        settings['lr_schedule'] = problem_config['lr_schedule']

    # Override with problem-specific settings
    if 'num_epochs' in problem_config:
        settings['num_epochs'] = problem_config['num_epochs']
    if 'batch_size' in problem_config:
        settings['batch_size'] = problem_config['batch_size']

    # Collect remaining keys as problem constructor parameters
    settings['problem_params'] = {
        k: v for k, v in problem_config.items() if k not in BENCHMARK_KEYS
    }

    return settings


def get_optimizer_settings(optimizer_config, problem_name, overrides, global_config=None,
                           problem_settings=None):
    """Get settings for an optimizer, applying problem-specific overrides.

    Args:
        optimizer_config: Optimizer configuration
        problem_name: Name of the test problem
        overrides: Problem-specific overrides from config
        global_config: Global configuration; ``global.lr_schedule`` is the
            default schedule for optimizers that don't set their own.
        problem_settings: Result of get_problem_settings (or the raw problem
            entry); its ``lr_schedule``, if present, applies to all optimizers.

    Returns:
        Dictionary with 'learning_rate', 'lr_schedule' (normalized spec),
        'lr_sched_epochs'/'lr_sched_factors' (step schedules only), 'params'
        and 'problem_params'.

    LR schedule precedence: overrides.<problem>.<optimizer> > test problem entry
    > optimizer entry > global default. An explicit ``null`` means constant.
    """
    # Known special parameters that should not be passed to optimizer
    SPECIAL_PARAMS = {'name', 'optimizer_class', 'learning_rate', 'lr_schedule', 'problem_params'}

    # Start with base optimizer config - copy all params
    all_params = dict(optimizer_config)

    # Extract learning rate
    learning_rate = all_params.pop('learning_rate')

    # Learning rate schedule: optimizer entry, else the global default
    lr_schedule = all_params.pop('lr_schedule', None)
    if lr_schedule is None:
        lr_schedule = (global_config or {}).get('lr_schedule')
    if problem_settings and 'lr_schedule' in problem_settings:
        lr_schedule = problem_settings['lr_schedule']

    # Remove other special params
    all_params.pop('name', None)
    all_params.pop('optimizer_class', None)
    # Test-problem constructor params specific to this optimizer (e.g. dropout)
    problem_params = dict(all_params.pop('problem_params', None) or {})

    # Apply problem-specific overrides
    if problem_name in overrides:
        optimizer_name = optimizer_config['name']
        if optimizer_name in overrides[problem_name]:
            override = overrides[problem_name][optimizer_name]

            # Override learning rate if specified
            if 'learning_rate' in override:
                learning_rate = override['learning_rate']

            if 'problem_params' in override:
                problem_params.update(override['problem_params'] or {})

            # Override lr_schedule if specified (null = constant)
            if 'lr_schedule' in override:
                lr_schedule = override['lr_schedule']

            # Override other parameters (excluding special ones)
            for key, value in override.items():
                if key not in SPECIAL_PARAMS:
                    all_params[key] = value

    lr_schedule = normalize_lr_schedule(lr_schedule)
    is_step = lr_schedule['type'] == 'step'
    return {
        'learning_rate': learning_rate,
        'lr_schedule': lr_schedule,
        'lr_sched_epochs': lr_schedule['epochs'] if is_step else None,
        'lr_sched_factors': lr_schedule['factors'] if is_step else None,
        'params': all_params,  # All other optimizer parameters
        'problem_params': problem_params,  # Merged over the problem's own params
    }


def get_seeds(global_config):
    """Random seeds to run: global.random_seeds (list) or global.random_seed (int or list)."""
    seeds = global_config.get('random_seeds', global_config.get('random_seed', 42))
    if isinstance(seeds, (list, tuple)):
        return [int(s) for s in seeds]
    return [int(seeds)]


def run_single_benchmark(problem_name, problem_settings, optimizer_config,
                         global_config, overrides, experiment=None, run_tags=None,
                         random_seed=None):
    """Run a single benchmark (one optimizer on one problem).

    Args:
        problem_name: Name of the test problem
        problem_settings: Settings for the problem
        optimizer_config: Configuration for the optimizer
        global_config: Global configuration
        overrides: Problem-specific overrides
        random_seed: Seed for this run (default: first of get_seeds(global_config))

    Returns:
        True if successful, False otherwise
    """
    optimizer_name = optimizer_config['name']

    print(f"\n{'='*80}")
    seed_info = f" (seed {random_seed})" if random_seed is not None else ""
    print(f"Running: {optimizer_name} on {problem_name}{seed_info}")
    print(f"{'='*80}")

    try:
        # Get optimizer class
        optimizer_class_path = optimizer_config.get('optimizer_class')
        optimizer_class = get_optimizer_class(optimizer_name, optimizer_class_path)

        # Get optimizer settings with overrides
        optimizer_settings = get_optimizer_settings(
            optimizer_config, problem_name, overrides, global_config, problem_settings
        )

        # Create hyperparameters specification
        hyperparams_spec = create_hyperparams_spec(
            optimizer_class,
            optimizer_settings['params']
        )

        # Create StandardRunner
        runner = StandardRunner(optimizer_class, hyperparams_spec, optimizer_name=optimizer_name)

        # Prepare run parameters
        run_params = {
            'testproblem': problem_name,
            'batch_size': problem_settings['batch_size'],
            'num_epochs': problem_settings['num_epochs'],
            'learning_rate': optimizer_settings['learning_rate'],
            'lr_sched_epochs': optimizer_settings['lr_sched_epochs'],
            'lr_sched_factors': optimizer_settings['lr_sched_factors'],
            'lr_schedule': optimizer_settings['lr_schedule'],
            'random_seed': random_seed if random_seed is not None else get_seeds(global_config)[0],
            'data_dir': global_config.get('data_dir'),
            'output_dir': global_config.get('output_dir', './results'),
            'train_log_interval': global_config.get('train_log_interval', 100),
            'print_train_iter': global_config.get('print_train_iter', False),
            'no_logs': False,
            'experiment': experiment,
            'run_tags': run_tags,
            'wandb_settings': global_config.get('wandb'),
            'checkpoint_dir': global_config.get('checkpoint_dir'),
            'model_dir': global_config.get('model_dir'),
            'num_workers': problem_settings.get('num_workers'),
            'stop_on_divergence': global_config.get('stop_on_divergence', True),
            'problem_params': {
                **problem_settings.get('problem_params', {}),
                **optimizer_settings.get('problem_params', {}),
            },
        }

        # Add optimizer parameters as **kwargs
        run_params.update(optimizer_settings['params'])

        # Print configuration
        print(f"Test Problem: {problem_name}")
        print(f"Optimizer: {optimizer_name}")
        print(f"Learning Rate: {optimizer_settings['learning_rate']}")
        print(f"Batch Size: {problem_settings['batch_size']}")
        print(f"Epochs: {problem_settings['num_epochs']}")
        if optimizer_settings['lr_schedule']['type'] != 'constant':
            print(f"LR Schedule: {optimizer_settings['lr_schedule']}")
        if optimizer_settings['params']:
            print(f"Optimizer Parameters: {optimizer_settings['params']}")
        if run_params['problem_params']:
            print(f"Problem Parameters: {run_params['problem_params']}")
        print()

        # Run the benchmark
        runner._run(**run_params)

        print(f"\n{'='*80}")
        print(f"✓ Completed: {optimizer_name} on {problem_name}")
        print(f"{'='*80}")

        return True

    except Exception as e:
        print(f"\n{'='*80}")
        print(f"✗ Failed: {optimizer_name} on {problem_name}")
        print(f"Error: {e}")
        print(f"{'='*80}")
        return False


def print_summary(results):
    """Print summary of benchmark results.

    Args:
        results: List of (problem, optimizer, success, output_dir) tuples
    """
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)

    total = len(results)
    successful = sum(1 for _, _, success, _ in results if success)
    failed = total - successful

    print(f"\nTotal benchmarks: {total}")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")

    if failed > 0:
        print("\nFailed benchmarks:")
        for problem, optimizer, success, _ in results:
            if not success:
                print(f"  - {optimizer} on {problem}")

    print("\n" + "="*80)
    print(f"Results saved to: {results[0][3] if results else './results'}")
    print("Run 'uv run torchobs analyze' to generate an HTML report")
    print("Run 'uv run torchobs ui' to explore runs interactively in your browser")
    print("="*80)

"""Tests for benchmark config handling: seeds, per-optimizer problem params, wandb settings."""

import torch

from torchobs.benchmark import get_optimizer_settings, get_problem_settings, get_seeds
from torchobs.pytorch.runners.wandb_logger import WandbLogger


def test_seeds_forms():
    assert get_seeds({}) == [42]
    assert get_seeds({"random_seed": 7}) == [7]
    assert get_seeds({"random_seed": [1, 2]}) == [1, 2]
    assert get_seeds({"random_seed": 1, "random_seeds": [3, 4]}) == [3, 4]


def test_per_optimizer_problem_params_override():
    problem = get_problem_settings({"name": "ptb_lstm", "num_epochs": 3, "dropout": 0.2}, {})
    assert problem["problem_params"] == {"dropout": 0.2}
    overrides = {"ptb_lstm": {"MyOpt": {"learning_rate": 1e-4, "problem_params": {"dropout": 0.0}}}}
    mine = get_optimizer_settings({"name": "MyOpt", "learning_rate": 5e-4}, "ptb_lstm", overrides)
    assert mine["problem_params"] == {"dropout": 0.0}
    assert "problem_params" not in mine["params"]
    assert mine["learning_rate"] == 1e-4
    adamw = get_optimizer_settings({"name": "AdamW", "learning_rate": 1e-3}, "ptb_lstm", overrides)
    assert adamw["problem_params"] == {}


def test_wandb_logger_disabled_is_noop():
    wb = WandbLogger({"enabled": False}, name="x", config={})
    assert not wb.enabled
    wb.log({"a": 1}, step=0)
    wb.log_optimizer_histograms(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=1), 0)
    wb.summary({"a": 1})
    wb.finish()

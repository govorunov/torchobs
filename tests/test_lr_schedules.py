"""Tests for torchobs.pytorch.runners.lr_schedules."""

import math

import pytest
import torch

from torchobs.benchmark import get_optimizer_settings
from torchobs.pytorch.runners import runner_utils
from torchobs.pytorch.runners.lr_schedules import (
    LRScheduleRunner, lr_schedule_to_str, normalize_lr_schedule)


def _opt(lrs=(0.1,)):
    groups = [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs]
    return torch.optim.SGD(groups, lr=lrs[0])


def _trace(spec, num_epochs=4, steps_per_epoch=10, lrs=(0.1,)):
    opt = _opt(lrs)
    sched = LRScheduleRunner(opt, spec, num_epochs, steps_per_epoch)
    out = []
    for _ in range(num_epochs):
        for _ in range(steps_per_epoch):
            sched.before_step()
            out.append([g["lr"] for g in opt.param_groups])
            opt.step()
            sched.after_step()
        sched.end_epoch()
    return out


def test_constant_by_default():
    assert normalize_lr_schedule(None) == {"type": "constant"}
    assert all(lr == [0.1] for lr in _trace(None))


def test_legacy_step_matches_make_lr_schedule():
    epochs, factors = [1, 3], [0.1, 0.01]
    legacy = runner_utils.make_lr_schedule(0.1, epochs, factors)
    trace = _trace({"epochs": epochs, "factors": factors})
    current = None
    for epoch in range(4):
        current = legacy.get(epoch, current)
        assert trace[epoch * 10][0] == pytest.approx(current)
        assert trace[epoch * 10 + 9][0] == pytest.approx(current)


def test_cosine_with_warmup_and_min_factor():
    trace = [lr[0] for lr in _trace({"type": "cosine", "warmup_steps": 5, "min_factor": 0.1})]
    assert trace[0] == pytest.approx(0.1 * 1 / 5)       # warmup step 1 of 5
    assert trace[4] == pytest.approx(0.1)                # warmup done
    assert max(trace) == pytest.approx(0.1)
    assert trace[-1] == pytest.approx(0.01, rel=0.05)    # ends near min_factor
    assert all(a >= b for a, b in zip(trace[5:], trace[6:]))  # monotone decay


def test_warmup_epochs_and_linear():
    trace = [lr[0] for lr in _trace({"type": "linear", "warmup_epochs": 1})]
    assert trace[9] == pytest.approx(0.1)
    assert trace[-1] == pytest.approx(0.1 * (1 / 30), rel=1e-6)


def test_exponential_is_smooth():
    trace = [lr[0] for lr in _trace({"type": "exponential", "gamma": 0.5})]
    assert trace[10] == pytest.approx(0.05)
    assert trace[5] == pytest.approx(0.1 * 0.5 ** 0.5)


def test_group_ratios_are_kept():
    trace = _trace({"type": "cosine"}, lrs=(0.1, 0.01))
    assert all(a == pytest.approx(10 * b) for a, b in trace)


def test_torch_scheduler_with_substitution():
    spec = {"type": "torch", "class": "OneCycleLR",
            "kwargs": {"max_lr": 1.0, "total_steps": "{total_steps}"}}
    trace = [lr[0] for lr in _trace(spec)]
    assert len(trace) == 40 and max(trace) == pytest.approx(1.0, rel=1e-3)


def test_torch_epoch_interval():
    spec = {"type": "torch", "class": "torch.optim.lr_scheduler.StepLR",
            "kwargs": {"step_size": 1, "gamma": 0.5}, "interval": "epoch"}
    trace = [lr[0] for lr in _trace(spec)]
    assert trace[0] == pytest.approx(0.1) and trace[10] == pytest.approx(0.05)


@pytest.mark.parametrize("spec", [
    {"type": "nope"}, {"type": "step", "epochs": [1], "factors": []},
    {"type": "cosine", "warmup_epochs": 1, "warmup_steps": 2},
    {"type": "torch"}, {"type": "torch", "class": "StepLR", "warmup_steps": 3},
])
def test_invalid_specs(spec):
    with pytest.raises(ValueError):
        normalize_lr_schedule(spec)


def test_schedule_str_is_compact():
    assert lr_schedule_to_str(normalize_lr_schedule(
        {"type": "cosine", "warmup_epochs": 1, "min_factor": 0.01})) == \
        "cosine-warmupepochs1-minfactor0.01"
    assert not math.isnan(len(lr_schedule_to_str({"type": "constant"})))


def test_config_precedence():
    g = {"lr_schedule": {"type": "cosine", "warmup_epochs": 1}}
    opt = {"name": "A", "learning_rate": 1e-3}
    assert get_optimizer_settings(opt, "p", {}, g)["lr_schedule"]["type"] == "cosine"
    own = {**opt, "lr_schedule": {"epochs": [2], "factors": [0.1]}}
    s = get_optimizer_settings(own, "p", {}, g)
    assert s["lr_schedule"]["type"] == "step" and s["lr_sched_epochs"] == [2]
    ov = {"p": {"A": {"lr_schedule": None}}}
    assert get_optimizer_settings(own, "p", ov, g)["lr_schedule"] == {"type": "constant"}


def test_problem_level_schedule_precedence():
    from torchobs.benchmark import get_problem_settings
    g = {"lr_schedule": {"type": "cosine"}}
    own = {"name": "MyOpt", "learning_rate": 1e-3, "lr_schedule": {"type": "linear"}}
    plain = {"name": "SGD", "learning_rate": 1e-3}
    prob = get_problem_settings({"name": "p", "lr_schedule": None, "num_workers": 2}, g)
    assert "lr_schedule" not in prob["problem_params"]
    assert "num_workers" not in prob["problem_params"] and prob["num_workers"] == 2
    # problem entry beats optimizer entry and global default (null = constant)
    assert get_optimizer_settings(own, "p", {}, g, prob)["lr_schedule"] == {"type": "constant"}
    assert get_optimizer_settings(plain, "p", {}, g, prob)["lr_schedule"] == {"type": "constant"}
    # a problem x optimizer override still wins
    ov = {"p": {"MyOpt": {"lr_schedule": {"type": "exponential", "gamma": 0.9}}}}
    assert get_optimizer_settings(own, "p", ov, g, prob)["lr_schedule"]["type"] == "exponential"
    # problems without their own schedule keep the old precedence
    prob2 = get_problem_settings({"name": "q"}, g)
    assert get_optimizer_settings(own, "q", {}, g, prob2)["lr_schedule"]["type"] == "linear"

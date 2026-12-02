"""Checkpoint/resume, divergence early-stop and run labels of StandardRunner.

Uses the synthetic quadratic_deep problem on CPU (no downloads, deterministic).
"""

import glob
import json
import math
import os

import mlflow
import pytest
import torch

from torchobs.pytorch import config
from torchobs.pytorch.runners import StandardRunner


class CrashingAdam(torch.optim.Adam):
    """Adam that raises once after ``crash_after`` steps (simulated preemption)."""

    crash_after = None
    steps = 0

    def step(self, closure=None):
        type(self).steps += 1
        if self.crash_after is not None and type(self).steps > self.crash_after:
            type(self).crash_after = None
            raise RuntimeError("simulated crash")
        return super().step(closure)


class ExplodingSGD(torch.optim.SGD):
    """SGD whose parameters become NaN after a few steps."""

    def step(self, closure=None):
        super().step(closure)
        self._n = getattr(self, "_n", 0) + 1
        if self._n >= 12:
            with torch.no_grad():
                for g in self.param_groups:
                    for p in g["params"]:
                        p.fill_(float("nan"))


@pytest.fixture
def tmp_tracking(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.set_tracking_uri(uri)
    # sqlite stores put artifacts under ./mlruns unless the experiment says otherwise
    mlflow.create_experiment(
        "resume-test", artifact_location=str(tmp_path / "artifacts")
    )
    old_workers = config.get_num_workers()
    config.set_num_workers(0)
    yield tmp_path
    config.set_num_workers(old_workers)
    mlflow.set_tracking_uri(None)


def _run(runner, out, ckpt_dir, epochs=4, **kw):
    runner._run(
        testproblem="quadratic_deep",
        batch_size=32,
        num_epochs=epochs,
        learning_rate=0.01,
        lr_sched_epochs=None,
        lr_sched_factors=None,
        lr_schedule={"type": "cosine", "warmup_epochs": 1},
        random_seed=7,
        data_dir=None,
        output_dir=str(out),
        train_log_interval=5,
        print_train_iter=False,
        no_logs=False,
        experiment="resume-test",
        problem_params={"device": "cpu"},
        checkpoint_dir=str(ckpt_dir) if ckpt_dir else None,
        **kw,
    )
    files = sorted(glob.glob(os.path.join(out, "**", "*.json"), recursive=True))
    with open(files[-1]) as f:
        return json.load(f)


def test_resume_matches_uninterrupted_run(tmp_tracking):
    runner = StandardRunner(CrashingAdam, [])
    CrashingAdam.crash_after, CrashingAdam.steps = None, 0
    straight = _run(runner, tmp_tracking / "a", tmp_tracking / "ckpt_a")

    # Crash in the middle of epoch 3 (steps per epoch: len(train_loader)).
    import torchobs.pytorch.testproblems as tp

    p = tp.quadratic_deep(32, device="cpu")
    p.set_up()
    steps_per_epoch = len(p.dataset.train_loader)
    CrashingAdam.crash_after, CrashingAdam.steps = int(2.5 * steps_per_epoch), 0
    with pytest.raises(RuntimeError, match="simulated crash"):
        _run(runner, tmp_tracking / "b", tmp_tracking / "ckpt_b")
    assert len(os.listdir(tmp_tracking / "ckpt_b")) == 1  # checkpoint after epoch 2
    resumed = _run(runner, tmp_tracking / "b", tmp_tracking / "ckpt_b")

    assert resumed["test_losses"] == straight["test_losses"]
    assert resumed["train_losses"] == straight["train_losses"]
    assert len(resumed["epoch_times"]) == 4
    assert os.listdir(tmp_tracking / "ckpt_b") == []  # removed after finishing

    # The resumed run continued the same MLflow run.
    runs = mlflow.search_runs(experiment_names=["resume-test"])
    assert len(runs) == 2
    assert "tags.torchobs.resumed_at_epoch" in runs.columns


def test_checkpoint_of_other_settings_is_ignored(tmp_tracking):
    runner = StandardRunner(CrashingAdam, [])
    CrashingAdam.crash_after, CrashingAdam.steps = 40, 0
    with pytest.raises(RuntimeError):
        _run(runner, tmp_tracking / "a", tmp_tracking / "ckpt")
    assert len(os.listdir(tmp_tracking / "ckpt")) == 1
    # Same problem/optimizer/seed but another label: must start from scratch.
    other = StandardRunner(CrashingAdam, [], optimizer_name="CrashingAdam-v2")
    res = _run(other, tmp_tracking / "b", tmp_tracking / "ckpt")
    assert res["optimizer"] == "CrashingAdam-v2"
    assert len(res["test_losses"]) == 5
    # The first run's checkpoint is still there (different fingerprint).
    assert len(os.listdir(tmp_tracking / "ckpt")) == 1


def test_checkpoint_of_run_in_other_experiment_restarts(tmp_tracking):
    """A checkpoint whose MLflow run landed in another experiment is not resumed."""
    runner = StandardRunner(CrashingAdam, [])
    CrashingAdam.crash_after, CrashingAdam.steps = 40, 0
    with pytest.raises(RuntimeError):
        _run(runner, tmp_tracking / "a", tmp_tracking / "ckpt")
    assert len(os.listdir(tmp_tracking / "ckpt")) == 1
    # Move the crashed run's experiment out from under it: same name, new id.
    client = mlflow.tracking.MlflowClient()
    old = client.get_experiment_by_name("resume-test")
    client.rename_experiment(old.experiment_id, "resume-test-old")
    mlflow.create_experiment(
        "resume-test", artifact_location=str(tmp_tracking / "artifacts2")
    )
    res = _run(runner, tmp_tracking / "b", tmp_tracking / "ckpt")
    assert len(res["test_losses"]) == 5 and len(res["epoch_times"]) == 4
    assert os.listdir(tmp_tracking / "ckpt") == []
    runs = mlflow.search_runs(experiment_names=["resume-test"])
    assert len(runs) == 1
    assert "tags.torchobs.resumed_at_epoch" not in runs.columns


def test_divergence_stops_early_and_pads_with_nan(tmp_tracking):
    runner = StandardRunner(ExplodingSGD, [])
    res = _run(runner, tmp_tracking / "a", None, epochs=6)
    assert res["diverged"] is True
    assert len(res["test_losses"]) == 7
    assert math.isfinite(res["test_losses"][0])
    assert all(math.isnan(v) for v in res["test_losses"][res["diverged_epoch"] :])
    assert len(res["epoch_times"]) < 6  # did not train all epochs
    run = mlflow.search_runs(experiment_names=["resume-test"]).iloc[0]
    assert run["tags.torchobs.status"] == "diverged"
    assert math.isfinite(run["metrics.best_test_loss"])
    assert math.isnan(run["metrics.final_test_loss"])


def test_cost_metrics_and_label(tmp_tracking):
    runner = StandardRunner(torch.optim.Adam, [], optimizer_name="Adam-label")
    res = _run(runner, tmp_tracking / "a", None, epochs=2)
    assert res["optimizer"] == "Adam-label"
    assert res["optimizer_class"] == "torch.optim.adam.Adam"
    assert len(res["epoch_times"]) == 2 and all(t > 0 for t in res["epoch_times"])
    assert all(t is not None and t > 0 for t in res["opt_step_times"])  # CPU timing
    assert res["cost"]["optimizer_state_mb"] > 0
    assert res["num_workers"] == 0
    run = mlflow.search_runs(experiment_names=["resume-test"]).iloc[0]
    assert run["tags.torchobs.optimizer"] == "Adam-label"
    assert run["params.num_workers"] == "0"
    assert run["metrics.opt_step_ms"] > 0

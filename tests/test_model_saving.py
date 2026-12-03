"""StandardRunner keeps the best and final weights when ``model_dir`` is set."""

import glob
import os

import mlflow
import pytest
import torch

from torchobs.pytorch import config
from torchobs.pytorch.runners import StandardRunner, runner_utils


@pytest.fixture
def tracking(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("models", artifact_location=str(tmp_path / "artifacts"))
    old_workers = config.get_num_workers()
    config.set_num_workers(0)
    yield tmp_path
    config.set_num_workers(old_workers)
    mlflow.set_tracking_uri(None)


def _run(opt, tmp, lr=0.01):
    StandardRunner(opt, [])._run(
        testproblem="quadratic_deep",
        batch_size=32,
        num_epochs=3,
        learning_rate=lr,
        lr_sched_epochs=None,
        lr_sched_factors=None,
        random_seed=3,
        data_dir=None,
        output_dir=str(tmp / "out"),
        train_log_interval=5,
        print_train_iter=False,
        no_logs=False,
        experiment="models",
        problem_params={"device": "cpu"},
        model_dir=str(tmp / "models"),
    )
    return sorted(glob.glob(str(tmp / "models" / "*.pt")))


def test_best_and_final_weights_are_saved(tracking):
    files = _run(torch.optim.SGD, tracking)
    assert [os.path.basename(f).rsplit("__", 1)[1] for f in files] == [
        "best.pt",
        "final.pt",
    ]
    import torchobs.pytorch.testproblems as tp

    p = tp.quadratic_deep(32, device="cpu")
    p.set_up()
    p.model.load_state_dict(torch.load(files[1]))  # loads into a fresh model


def test_diverged_run_keeps_best_but_no_final(tracking):
    files = _run(torch.optim.SGD, tracking, lr=1e6)
    assert all(not f.endswith("__final.pt") for f in files)


def test_is_new_best():
    nan = float("nan")
    assert runner_utils.is_new_best([0.5], [1.0])
    assert runner_utils.is_new_best([0.5, 0.6], [1.0, 2.0])
    assert not runner_utils.is_new_best([0.5, 0.5], [1.0, 0.1])  # ties keep the first
    assert not runner_utils.is_new_best([0.5, nan], [1.0, nan])
    assert runner_utils.is_new_best([None, None], [2.0, 1.0])  # loss when no accuracy
    assert not runner_utils.is_new_best([None, None], [1.0, 2.0])

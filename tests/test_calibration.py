"""Expected calibration error collected by TestProblem and logged by StandardRunner."""

import math

import pytest
import torch

from torchobs.pytorch.testproblems.testproblem import TestProblem


class _Problem(TestProblem):
    """Minimal classification problem: the 'model' returns the inputs as logits."""

    def __init__(self):
        super().__init__(batch_size=4)
        self.model = torch.nn.Identity()

    def set_up(self):
        pass

    def _compute_loss(self, outputs, targets, reduction="mean"):
        return torch.nn.functional.cross_entropy(
            outputs.reshape(-1, outputs.size(-1)),
            targets.reshape(-1),
            reduction=reduction,
        )


def _logits(confidences):
    """Two-class logits whose class-0 softmax probability is each given confidence."""
    p = torch.tensor(confidences, dtype=torch.float64)
    return torch.stack([torch.log(p), torch.log1p(-p)], dim=-1).float()


def test_ece_matches_hand_computation():
    prob = _Problem()
    prob.start_calibration(num_bins=10)
    # Confidences 0.95, 0.95 (bin 9): one right, one wrong -> |0.5 - 0.95| * 2
    # Confidences 0.65, 0.65 (bin 6): both right -> |1.0 - 0.65| * 2
    prob.get_batch_loss_and_accuracy(
        (_logits([0.95, 0.95, 0.65, 0.65]), torch.tensor([0, 1, 0, 0]))
    )
    out = prob.stop_calibration()
    assert out["ece"] == pytest.approx((0.45 * 2 + 0.35 * 2) / 4, abs=1e-6)
    assert out["confidence"] == pytest.approx(0.8, abs=1e-6)


def test_ece_accumulates_over_batches_and_is_opt_in():
    prob = _Problem()
    batch = (_logits([0.95, 0.95]), torch.tensor([0, 1]))
    prob.get_batch_loss_and_accuracy(batch)  # not collecting: ignored
    assert prob.stop_calibration() is None
    prob.start_calibration(num_bins=10)
    prob.get_batch_loss_and_accuracy(batch)
    prob.get_batch_loss_and_accuracy((_logits([0.65, 0.65]), torch.tensor([0, 0])))
    assert prob.stop_calibration()["ece"] == pytest.approx(0.4, abs=1e-6)
    assert prob.stop_calibration() is None  # stop clears


def test_sequence_logits_one_hot_targets_and_nan():
    prob = _Problem()
    prob.start_calibration(num_bins=10)
    seq = _logits([0.95, 0.95, 0.65, 0.65]).reshape(2, 2, 2)  # (batch, seq, vocab)
    prob._record_calibration(seq, torch.tensor([[0, 1], [0, 0]]))
    assert prob.stop_calibration()["ece"] == pytest.approx(0.4, abs=1e-6)

    prob.start_calibration(num_bins=10)
    one_hot = torch.nn.functional.one_hot(torch.tensor([0, 1, 0, 0]), 2)
    logits = _logits([0.95, 0.95, 0.65, 0.65])
    logits[0] = float("nan")  # dropped
    prob._record_calibration(logits, one_hot)
    assert prob.stop_calibration()["ece"] == pytest.approx(
        (0.95 + 0.35 * 2) / 3, abs=1e-6
    )


def test_runner_logs_no_ece_without_class_logits(tmp_path):
    import json

    import mlflow

    from torchobs.pytorch import config
    from torchobs.pytorch.runners import StandardRunner

    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    mlflow.create_experiment("cal-test", artifact_location=str(tmp_path / "artifacts"))
    old_workers = config.get_num_workers()
    config.set_num_workers(0)
    try:
        StandardRunner(torch.optim.SGD, [])._run(
            testproblem="quadratic_deep",
            batch_size=32,
            num_epochs=1,
            learning_rate=0.01,
            lr_sched_epochs=None,
            lr_sched_factors=None,
            random_seed=1,
            data_dir=None,
            output_dir=str(tmp_path / "out"),
            train_log_interval=5,
            print_train_iter=False,
            no_logs=False,
            experiment="cal-test",
            problem_params={"device": "cpu"},
        )
    finally:
        config.set_num_workers(old_workers)
        mlflow.set_tracking_uri(None)
    (path,) = list((tmp_path / "out").rglob("*.json"))
    out = json.loads(path.read_text())
    assert "test_ece" not in out and math.isfinite(out["test_losses"][-1])

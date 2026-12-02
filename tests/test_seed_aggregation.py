"""Tests for seed aggregation in torchobs.analyze."""

import math

import pytest

from torchobs.analyze import aggregate_seeds, generate_html_report, write_summary_csv


def _meta(run_id, seed, opt="SGD", final_loss=1.0, acc=0.5):
    return {
        "run_id": run_id, "optimizer": opt, "testproblem": "p", "learning_rate": 1e-3,
        "num_epochs": 2, "batch_size": 8, "random_seed": seed, "lr_sched_epochs": None,
        "lr_sched_factors": None, "hparams": {"a": 1}, "final_test_loss": final_loss,
        "final_test_accuracy": acc, "best_test_loss": final_loss, "best_test_accuracy": acc,
        "start_time": None, "run_datetime": "",
    }


def test_mean_and_std_over_seeds(tmp_path):
    metas = [_meta("r1", 1, final_loss=1.0, acc=0.4), _meta("r2", 2, final_loss=3.0, acc=0.6),
             _meta("r3", 1, opt="AdamW")]
    ts = {
        "r1": {"test_losses": [2.0, 1.0, 0.5], "test_accuracies": [0.1, 0.4]},
        "r2": {"test_losses": [4.0, 3.0], "test_accuracies": [0.3, 0.6]},
        "r3": {"test_losses": [1.0, 1.0]},
    }
    agg, agg_ts = aggregate_seeds(metas, ts)
    sgd = next(m for m in agg if m["optimizer"] == "SGD")
    assert sgd["n_seeds"] == 2 and sgd["seeds"] == [1, 2]
    assert sgd["final_test_loss"] == pytest.approx(2.0)
    assert sgd["final_test_loss_std"] == pytest.approx(math.sqrt(2.0))
    series = agg_ts[sgd["run_id"]]
    assert series["test_losses"] == pytest.approx([3.0, 2.0])  # truncated to shortest
    assert series["test_losses_std"] == pytest.approx([math.sqrt(2.0)] * 2)
    adamw = next(m for m in agg if m["optimizer"] == "AdamW")
    assert adamw["n_seeds"] == 1 and adamw["final_test_loss_std"] == 0.0

    write_summary_csv(agg, str(tmp_path / "s.csv"))
    assert "final_test_loss_std" in (tmp_path / "s.csv").read_text()
    generate_html_report(agg, agg_ts, str(tmp_path / "r.html"))
    assert "std of 2 seeds" in (tmp_path / "r.html").read_text()  # plotly escapes ±


def test_diverged_runs_are_ignored_in_means():
    metas = [_meta("r1", 1, final_loss=1.0), _meta("r2", 2, final_loss=float("nan"))]
    ts = {"r1": {"test_losses": [1.0]}, "r2": {"test_losses": [float("inf")]}}
    agg, agg_ts = aggregate_seeds(metas, ts)
    assert agg[0]["n_diverged"] == 1
    assert agg[0]["final_test_loss"] == pytest.approx(1.0)
    assert agg_ts[agg[0]["run_id"]]["test_losses"] == pytest.approx([1.0])

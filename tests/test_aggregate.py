"""Tests for scores across problems (torchobs.aggregate)."""

import math

import numpy as np
import pytest

from torchobs.aggregate import PROFILE_TAUS, aggregate_scores
from torchobs.analyze import generate_html_report


def _m(problem, opt, acc=None, loss=1.0):
    return {
        "run_id": f"{problem}:{opt}",
        "testproblem": problem,
        "optimizer": opt,
        "best_test_accuracy": acc,
        "best_test_loss": loss,
        "final_test_loss": loss,
        "final_test_accuracy": acc,
        "learning_rate": 1e-3,
        "num_epochs": 2,
        "hparams": {},
        "lr_schedule": None,
        "lr_sched_epochs": None,
        "lr_sched_factors": None,
        "run_datetime": "",
    }


def test_ranks_scores_profile_speed(tmp_path):
    metas = [
        _m("a", "A", acc=0.90),
        _m("a", "B", acc=0.80),
        _m("a", "C", acc=None, loss=None),
        _m("b", "A", acc=0.50),
        _m("b", "B", acc=0.60),
        _m("b", "C", acc=0.60),
        _m("q", "A", loss=0.1),
        _m("q", "B", loss=0.3),
        _m("q", "C", loss=0.2),  # loss only
        _m("x", "A", acc=0.7),
        _m("x", "B", acc=0.7),  # C missing -> dropped
    ]
    ts = {
        "a:A": {"test_accuracies": [0.1, 0.8, 0.9]},
        "a:B": {"test_accuracies": [0.1, 0.5, 0.8]},
        "a:C": {"test_accuracies": [0.1, float("nan"), float("nan")]},
        "b:A": {"test_accuracies": [0.1, 0.5, 0.4]},
        "b:B": {"test_accuracies": [0.1, 0.6, 0.6]},
        "b:C": {"test_accuracies": [0.1, 0.3, 0.6]},
        "q:A": {"test_losses": [1.0, 0.1]},
        "q:B": {"test_losses": [1.0, 0.3]},
        "q:C": {"test_losses": [0.05, 0.2]},
    }
    agg = aggregate_scores(metas, ts, baseline="A")
    assert agg["problems"] == ["a", "b", "q"]
    assert "x" in agg["dropped"]

    r = agg["ranks"]
    assert list(r.loc["a"]) == [1, 2, 3]  # diverged C ranks last
    assert list(r.loc["b"]) == [3, 1.5, 1.5]  # tie averaged
    assert list(r.loc["q"]) == [1, 3, 2]  # lower loss is better
    s = agg["summary"]
    assert s.loc["A", "mean_rank"] == pytest.approx(5 / 3)
    assert s.loc["A", "wins"] == 2
    assert s.loc["C", "diverged_runs"] == 1 and s.loc["A", "diverged_runs"] == 0
    assert agg["normalized"].loc["q", "C"] == pytest.approx(0.5)
    assert agg["normalized"].loc["a", "C"] == 0.0

    # Profile over the two accuracy problems: A is best on a, 10 points behind on b.
    rho = dict(zip(PROFILE_TAUS, agg["profile"]["A"]))
    assert rho[0.0] == 0.5 and rho[10.0] == 1.0
    assert agg["profile"]["C"][-1] == 0.5  # never within 10 points on a

    # Speed: epochs to reach A's best curve value.
    sp = agg["speed"]
    assert sp.loc["a", "A"] == 2 and math.isnan(sp.loc["a", "B"])
    assert sp.loc["b", "B"] == 1 and sp.loc["b", "C"] == 2
    assert sp.loc["q", "C"] == 0
    assert s.loc["B", "reached_baseline_best"] == "1/3"  # only on b

    out = tmp_path / "r.html"
    generate_html_report(metas, ts, str(out), aggregate=agg)
    html = out.read_text()
    assert "Scores Across 3 Problems" in html and "Performance profile" in html


def test_default_baseline_and_no_timeseries():
    metas = [
        _m("a", "AdamW", acc=0.5),
        _m("a", "X", acc=0.6),
        _m("b", "AdamW", acc=0.5),
        _m("b", "X", acc=0.4),
    ]
    agg = aggregate_scores(metas)
    assert agg["baseline"] == "AdamW"
    assert np.isnan(agg["speed"].values).all()
    assert agg["summary"].loc["X", "mean_rank"] == 1.5

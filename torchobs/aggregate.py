"""Scores across test problems: ranks, normalized scores, a performance
profile and DeepOBS-style speed.

Input is the list of run metas that ``torchobs analyze`` builds (one per
(testproblem, optimizer), seed means after ``--average-seeds``) and their
time series.

* **Metric per problem**: best test accuracy where the problem reports
  accuracy, else best test loss (lower is better).
* **Rank** (1 = best, ties averaged) per problem; a run with no finite result
  (diverged on every seed) ranks last. A run that diverged after a good epoch
  keeps that epoch's value (best checkpoint), so ``diverged_runs`` counts
  diverged runs separately. Problems where one of the compared
  optimizers has no run at all are dropped and listed.
* **Normalized score** per problem: 1 for the best optimizer, 0 for the
  worst, linear in between (0 for a run with no result).
* **Performance profile** (accuracy problems only): for a gap ``tau`` in
  accuracy points, the fraction of problems where the optimizer is within
  ``tau`` of the best one. Loss ratios are not used: on the synthetic
  problems the optimum is near zero and ratios explode.
* **Speed**: the first epoch at which an optimizer's test curve reaches the
  best value of the baseline optimizer's curve (DeepOBS measured speed as
  epochs to reach a baseline's convergence performance).
"""

from collections import defaultdict

import numpy as np
import pandas as pd

PROFILE_TAUS = np.round(np.arange(0.0, 10.01, 0.1), 2)  # accuracy points


def _finite(x):
    return x is not None and np.isfinite(x)


def problem_scores(run_metas):
    """{problem: {"metric", "higher_is_better", "scores": {optimizer: value|None}}}."""
    by_problem = defaultdict(dict)
    for r in run_metas:
        if r["testproblem"] and r["optimizer"]:
            if r["optimizer"] in by_problem[r["testproblem"]]:
                print(
                    f"Warning: several runs of {r['optimizer']} on {r['testproblem']}; "
                    "using the first (use --average-seeds to average seeds)."
                )
                continue
            by_problem[r["testproblem"]][r["optimizer"]] = r
    out = {}
    for problem, metas in by_problem.items():
        use_acc = any(_finite(m.get("best_test_accuracy")) for m in metas.values())
        key = "best_test_accuracy" if use_acc else "best_test_loss"
        out[problem] = {
            "metric": key,
            "higher_is_better": use_acc,
            "scores": {
                o: (m.get(key) if _finite(m.get(key)) else None)
                for o, m in metas.items()
            },
            "metas": metas,
        }
    return out


def _n_diverged(meta):
    """Diverged runs behind a meta (seed-averaged metas carry ``n_diverged``)."""
    if "n_diverged" in meta:
        return int(meta["n_diverged"] or 0)
    return int(
        meta.get("status") == "diverged" or not _finite(meta.get("final_test_loss"))
    )


def _curve(ts, higher):
    key = "test_accuracies" if higher else "test_losses"
    vals = (ts or {}).get(key) or []
    return [v if _finite(v) else None for v in vals]


def aggregate_scores(
    run_metas, timeseries_by_run_id=None, optimizers=None, baseline=None
):
    """Compute cross-problem scores.

    Args:
        run_metas: run metas (one per problem and optimizer).
        timeseries_by_run_id: {run_id: time series}; needed for speed.
        optimizers: optimizers to compare (default: all present, sorted).
        baseline: optimizer whose best test value is the speed target
            (default: "AdamW" if present, else the first optimizer).

    Returns:
        dict with ``optimizers``, ``problems`` (used), ``dropped``
        ({problem: reason}), ``ranks`` and ``normalized`` (DataFrames, problems
        x optimizers), ``speed`` (epochs to reach the baseline's best, NaN if
        never), ``summary`` (DataFrame indexed by optimizer), ``profile``
        ({optimizer: rho over PROFILE_TAUS}), ``baseline``.
    """
    scores = problem_scores(run_metas)
    present = sorted({o for s in scores.values() for o in s["scores"]})
    optimizers = [o for o in (optimizers or present) if o in present]
    if baseline is None:
        baseline = (
            "AdamW"
            if "AdamW" in optimizers
            else (optimizers[0] if optimizers else None)
        )

    used, dropped = [], {}
    for problem in sorted(scores):
        missing = [o for o in optimizers if o not in scores[problem]["scores"]]
        if missing:
            dropped[problem] = "no runs for " + ", ".join(missing)
        else:
            used.append(problem)

    ranks = pd.DataFrame(index=used, columns=optimizers, dtype=float)
    normalized = pd.DataFrame(index=used, columns=optimizers, dtype=float)
    speed = pd.DataFrame(index=used, columns=optimizers, dtype=float)
    acc_gaps = {}  # problem -> {optimizer: gap in accuracy points (inf if none)}
    for problem in used:
        s = scores[problem]
        higher = s["higher_is_better"]
        vals = pd.Series({o: s["scores"][o] for o in optimizers}, dtype=float)
        ranks.loc[problem] = vals.rank(
            ascending=not higher, method="average", na_option="bottom"
        )
        finite = vals.dropna()
        if len(finite):
            best = finite.max() if higher else finite.min()
            worst = finite.min() if higher else finite.max()
            span = best - worst
            normalized.loc[problem] = [
                (
                    0.0
                    if np.isnan(v)
                    else (1.0 if span == 0 else 1 - abs(best - v) / abs(span))
                )
                for v in vals
            ]
            if higher:
                acc_gaps[problem] = {
                    o: (np.inf if np.isnan(v) else 100.0 * (best - v))
                    for o, v in vals.items()
                }
        else:
            normalized.loc[problem] = 0.0

        if timeseries_by_run_id is not None and baseline in optimizers:
            ts = {
                o: _curve(timeseries_by_run_id.get(s["metas"][o]["run_id"]), higher)
                for o in optimizers
            }
            base = [v for v in ts[baseline] if v is not None]
            if base:
                target = max(base) if higher else min(base)
                for o in optimizers:
                    hit = next(
                        (
                            e
                            for e, v in enumerate(ts[o])
                            if v is not None
                            and (v >= target if higher else v <= target)
                        ),
                        None,
                    )
                    speed.loc[problem, o] = np.nan if hit is None else hit

    profile = {}
    for o in optimizers:
        gaps = (
            np.array([acc_gaps[p][o] for p in acc_gaps]) if acc_gaps else np.array([])
        )
        profile[o] = (
            [float((gaps <= t + 1e-9).mean()) for t in PROFILE_TAUS]
            if len(gaps)
            else []
        )

    rows = []
    acc_problems = [p for p in used if scores[p]["higher_is_better"]]
    for o in optimizers:
        row = {
            "optimizer": o,
            "mean_rank": ranks[o].mean() if used else np.nan,
            "wins": float((ranks[o] == ranks.min(axis=1)).sum()) if used else 0.0,
            "mean_normalized_score": normalized[o].mean() if used else np.nan,
            "mean_rank_accuracy_problems": (
                ranks.loc[acc_problems, o].mean() if acc_problems else np.nan
            ),
            "mean_accuracy_gap_pp": (
                float(np.mean([min(acc_gaps[p][o], 100.0) for p in acc_gaps]))
                if acc_gaps
                else np.nan
            ),
            "reached_baseline_best": (
                f"{int(speed[o].notna().sum())}/{len(used)}"
                if timeseries_by_run_id is not None
                else ""
            ),
            "diverged_runs": float(
                sum(_n_diverged(scores[p]["metas"][o]) for p in used)
            ),
        }
        if timeseries_by_run_id is not None and o != baseline and used:
            both = speed[[o, baseline]].dropna()
            both = both[both[o] > 0]
            row["median_speedup_vs_baseline"] = (
                float((both[baseline] / both[o]).median()) if len(both) else np.nan
            )
        rows.append(row)
    summary = pd.DataFrame(rows).set_index("optimizer") if rows else pd.DataFrame()

    return {
        "optimizers": optimizers,
        "problems": used,
        "dropped": dropped,
        "ranks": ranks,
        "normalized": normalized,
        "speed": speed,
        "summary": summary,
        "profile": profile,
        "baseline": baseline,
        "n_accuracy_problems": len(acc_gaps),
    }


def print_aggregate(agg):
    print("\n" + "=" * 80)
    print(
        f"SCORES ACROSS {len(agg['problems'])} PROBLEMS "
        f"(rank 1 = best; speed baseline: {agg['baseline']})"
    )
    print("=" * 80)
    if agg["dropped"]:
        for p, why in agg["dropped"].items():
            print(f"  dropped {p}: {why}")
    if agg["summary"].empty:
        print("  nothing to compare")
        return
    with pd.option_context(
        "display.width",
        160,
        "display.max_columns",
        20,
        "display.float_format",
        "{:.3f}".format,
    ):
        print(agg["summary"].sort_values("mean_rank").to_string())
        print("\nRanks per problem:")
        print(agg["ranks"].to_string())


def write_aggregate_csv(agg, output_file):
    """Write the summary and the per-problem ranks/speed next to ``output_file``."""
    import os

    stem, _ = os.path.splitext(output_file)
    agg["summary"].to_csv(f"{stem}_aggregate.csv")
    per_problem = pd.concat(
        {
            "rank": agg["ranks"],
            "normalized": agg["normalized"],
            "speed_epochs": agg["speed"],
        },
        axis=1,
    )
    per_problem.to_csv(f"{stem}_per_problem.csv")
    print(f"Aggregate CSVs saved to: {stem}_aggregate.csv, {stem}_per_problem.csv")


def create_aggregate_figures(agg, color_map=None):
    """Plotly figures: summary table and accuracy performance profile."""
    import plotly.graph_objects as go

    figs = []
    if agg["summary"].empty:
        return figs
    s = agg["summary"].sort_values("mean_rank")

    def fmt(v):
        if isinstance(v, str):
            return v
        return (
            "—" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3g}"
        )

    headers = ["Optimizer"] + list(s.columns)
    cells = [list(s.index)] + [[fmt(v) for v in s[c]] for c in s.columns]
    figs.append(
        (
            "summary",
            go.Figure(
                data=[
                    go.Table(
                        header=dict(
                            values=headers,
                            fill_color="#2c3e50",
                            font=dict(color="white", size=12),
                            align="left",
                        ),
                        cells=dict(values=cells, align="left", font=dict(size=11)),
                    )
                ]
            ),
        )
    )
    figs[-1][1].update_layout(margin=dict(l=0, r=0, t=0, b=0), height=60 + 30 * len(s))

    r = agg["ranks"].round(2)
    figs.append(
        (
            "ranks",
            go.Figure(
                data=[
                    go.Table(
                        header=dict(
                            values=["Problem"] + list(r.columns),
                            fill_color="#2c3e50",
                            font=dict(color="white", size=12),
                            align="left",
                        ),
                        cells=dict(
                            values=[list(r.index)] + [list(r[c]) for c in r.columns],
                            align="left",
                            font=dict(size=11),
                        ),
                    )
                ]
            ),
        )
    )
    figs[-1][1].update_layout(margin=dict(l=0, r=0, t=0, b=0), height=60 + 24 * len(r))

    if agg["n_accuracy_problems"]:
        fig = go.Figure()
        for o, rho in agg["profile"].items():
            fig.add_trace(
                go.Scatter(
                    x=list(PROFILE_TAUS),
                    y=rho,
                    mode="lines",
                    name=o,
                    line=dict(shape="hv", color=(color_map or {}).get(o)),
                )
            )
        fig.update_layout(
            title=(
                f"Performance profile over {agg['n_accuracy_problems']} accuracy problems: "
                "fraction of problems within τ accuracy points of the best optimizer"
            ),
            xaxis_title="τ (accuracy points)",
            yaxis_title="fraction of problems",
            yaxis_range=[0, 1.02],
            template="plotly_white",
            height=450,
        )
        figs.append(("profile", fig))
    return figs

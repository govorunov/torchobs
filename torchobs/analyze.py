#!/usr/bin/env python
"""
TorchOBS result analysis: loads runs from MLflow, selects one run per
(testproblem, optimizer) group -- or one per seed and averages over seeds --
and generates an interactive HTML report (and optionally a CSV summary).
"""

import json
import os
import tempfile
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import mlflow
import mlflow.tracking
from mlflow.tracking import MlflowClient
from collections import defaultdict
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# ---------------------------------------------------------------------------
# Run loading and selection
# ---------------------------------------------------------------------------

def _parse_date(date_str):
    """Parse a YYYY-MM-DD string to a timezone-aware datetime at midnight UTC."""
    return datetime.strptime(date_str, "%Y-%m-%d").replace(tzinfo=timezone.utc)


def load_and_select_runs(
    experiment_names=None,
    problems=None,
    optimizers=None,
    strategy="latest",
    run_ids=None,
    after=None,
    before=None,
    tags=None,
    per_seed=False,
):
    """Query MLflow for runs and select one per (testproblem, optimizer) group.

    Args:
        experiment_names (list[str] | None): Limit to these experiments.
            None = search across all experiments (including Default).
        problems (list[str] | None): Keep only these test problems.
        optimizers (list[str] | None): Keep only these optimizer names.
        strategy (str): "latest" — most recent run per group;
                        "best"   — best final metric per group
                        (highest final_test_accuracy if present, else
                        lowest final_test_loss).
        run_ids (list[str] | None): Explicit run IDs. When provided, all
            other filters and strategy are ignored.
        after (str | None): "YYYY-MM-DD" — keep only runs started on or after.
        before (str | None): "YYYY-MM-DD" — keep only runs started on or before.
        tags (dict | None): Arbitrary tag key/value pairs; only runs that have
            all specified tags with matching values are included.
        per_seed (bool): Select one run per (testproblem, optimizer, random_seed)
            instead, for seed aggregation (see aggregate_seeds()).

    Returns:
        list[dict]: Selected run metadata dicts, one per (testproblem, optimizer)
            (or one per explicit run_id). Each dict has keys:
            run_id, optimizer, testproblem, learning_rate, num_epochs,
            batch_size, random_seed, lr_sched_epochs, lr_sched_factors,
            hparams (dict), final_test_loss, final_test_accuracy (or None),
            best_test_loss, best_test_accuracy (or None), start_time (datetime).
    """
    client = MlflowClient()

    # Resolve experiment IDs
    if experiment_names is not None:
        all_experiments = client.search_experiments()
        exp_name_to_id = {e.name: e.experiment_id for e in all_experiments}
        exp_ids = []
        for name in experiment_names:
            if name in exp_name_to_id:
                exp_ids.append(exp_name_to_id[name])
            else:
                print(f"Warning: experiment '{name}' not found — skipping.")
        if not exp_ids:
            print("No matching experiments found.")
            return []
    else:
        exp_ids = None  # search all

    # Build tag-based filter (fast — indexed by MLflow)
    filter_parts = []
    if problems:
        quoted = ", ".join(f"'{p}'" for p in problems)
        filter_parts.append(f"tags.`torchobs.testproblem` IN ({quoted})")
    if optimizers:
        quoted = ", ".join(f"'{o}'" for o in optimizers)
        filter_parts.append(f"tags.`torchobs.optimizer` IN ({quoted})")
    if tags:
        for k, v in tags.items():
            filter_parts.append(f"tags.`{k}` = '{v}'")
    filter_string = " AND ".join(filter_parts)

    runs_df = mlflow.search_runs(
        experiment_ids=exp_ids,
        filter_string=filter_string,
        order_by=["start_time DESC"],
    )

    if runs_df.empty:
        print("No runs found matching the specified criteria.")
        return []

    # Explicit run_id selection — bypass strategy and date filters
    if run_ids:
        runs_df = runs_df[runs_df["run_id"].isin(run_ids)]
        if runs_df.empty:
            print("None of the specified run IDs were found.")
            return []
        return _rows_to_run_dicts(runs_df)

    # Date filters
    if after:
        cutoff = _parse_date(after)
        runs_df = runs_df[runs_df["start_time"] >= cutoff]
    if before:
        cutoff_end = _parse_date(before).replace(hour=23, minute=59, second=59)
        runs_df = runs_df[runs_df["start_time"] <= cutoff_end]

    if runs_df.empty:
        print("No runs found after applying date filters.")
        return []

    # Require the two core tag columns to be present
    tag_problem  = "tags.torchobs.testproblem"
    tag_optimizer = "tags.torchobs.optimizer"
    needed = [tag_problem, tag_optimizer]
    missing = [c for c in needed if c not in runs_df.columns]
    if missing:
        print(f"Runs are missing expected tag columns: {missing}. "
              "Were they logged with an older version of TorchOBS?")
        return []

    runs_df = runs_df.dropna(subset=needed)

    # Strategy selection: one run per (testproblem, optimizer[, seed]) group
    group_cols = [tag_problem, tag_optimizer]
    if per_seed and "params.random_seed" in runs_df.columns:
        group_cols.append("params.random_seed")

    if strategy == "latest":
        selected_df = (
            runs_df
            .sort_values("start_time", ascending=False)
            .groupby(group_cols, as_index=False)
            .first()
        )

    elif strategy == "best":
        acc_col  = "metrics.final_test_accuracy"
        loss_col = "metrics.final_test_loss"

        # Runs that have an accuracy metric
        has_acc = acc_col in runs_df.columns and runs_df[acc_col].notna().any()

        if has_acc:
            acc_runs = runs_df[runs_df[acc_col].notna()].copy()
            acc_best = (
                acc_runs
                .sort_values(acc_col, ascending=False)
                .groupby(group_cols, as_index=False)
                .first()
            )
        else:
            acc_best = pd.DataFrame()

        # Runs without accuracy (or in groups not covered above)
        if has_acc:
            covered = set(zip(*(acc_best[c] for c in group_cols)))
            no_acc_mask = ~(
                runs_df.apply(
                    lambda r: tuple(r[c] for c in group_cols) in covered,
                    axis=1
                )
            )
            no_acc_runs = runs_df[no_acc_mask].copy()
        else:
            no_acc_runs = runs_df.copy()

        if not no_acc_runs.empty and loss_col in no_acc_runs.columns:
            loss_best = (
                no_acc_runs
                .sort_values(loss_col, ascending=True)
                .groupby(group_cols, as_index=False)
                .first()
            )
        else:
            loss_best = pd.DataFrame()

        selected_df = pd.concat([acc_best, loss_best], ignore_index=True)

    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Use 'latest' or 'best'.")

    return _rows_to_run_dicts(selected_df)


def _rows_to_run_dicts(df):
    """Convert a runs DataFrame to a list of clean metadata dicts."""
    results = []
    for _, row in df.iterrows():
        def param(name, cast=str, default=None):
            col = f"params.{name}"
            val = row.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return default
            try:
                return cast(val)
            except (ValueError, TypeError):
                return default

        def metric(name, default=None):
            col = f"metrics.{name}"
            val = row.get(col)
            if val is None or (isinstance(val, float) and np.isnan(val)):
                return default
            return float(val)

        # Collect all hp_* params generically — strip the "hp_" prefix
        hparams = {}
        for col in df.columns:
            if col.startswith("params.hp_"):
                hp_name = col[len("params.hp_"):]
                raw = row.get(col)
                if raw is not None and not (isinstance(raw, float) and np.isnan(raw)):
                    try:
                        hparams[hp_name] = json.loads(raw)
                    except (json.JSONDecodeError, TypeError):
                        hparams[hp_name] = raw

        # Parse start_time — MLflow returns a pandas Timestamp
        start_time = row.get("start_time")
        if hasattr(start_time, "to_pydatetime"):
            start_time = start_time.to_pydatetime()

        results.append({
            "run_id":            row.get("run_id", ""),
            "optimizer":         row.get("tags.torchobs.optimizer") or param("optimizer"),
            "testproblem":       row.get("tags.torchobs.testproblem") or param("testproblem"),
            "learning_rate":     param("learning_rate", cast=float),
            "num_epochs":        param("num_epochs", cast=int),
            "batch_size":        param("batch_size", cast=int),
            "random_seed":       param("random_seed", cast=int),
            "lr_sched_epochs":   _parse_json_param(param("lr_sched_epochs")),
            "lr_sched_factors":  _parse_json_param(param("lr_sched_factors")),
            "lr_schedule":       _parse_json_param(param("lr_schedule")),
            "hparams":           hparams,
            "final_test_loss":   metric("final_test_loss"),
            "final_test_accuracy": metric("final_test_accuracy"),
            "best_test_loss":    metric("best_test_loss"),
            "best_test_accuracy": metric("best_test_accuracy"),
            **{k: metric(k) for k in _COST_KEYS},
            "status":            row.get("tags.torchobs.status") or "",
            "start_time":        start_time,
            "run_datetime":      row.get("tags.torchobs.run_datetime", ""),
        })

    return results


def _parse_json_param(value):
    """Parse a JSON-stringified param value back to Python. Returns None on failure."""
    if value is None:
        return None
    try:
        parsed = json.loads(value)
        return parsed  # may be None (from "null"), a list, etc.
    except (json.JSONDecodeError, TypeError):
        return value


# ---------------------------------------------------------------------------
# Time-series loading
# ---------------------------------------------------------------------------

def load_run_timeseries(run_id):
    """Load full time-series data from the run_data.json artifact.

    Falls back to MLflow metric history if the artifact is not available
    (e.g. runs logged by older versions of TorchOBS).

    Args:
        run_id (str): MLflow run ID.

    Returns:
        dict with keys: train_losses, test_losses, minibatch_train_losses,
        train_accuracies (optional), test_accuracies (optional).
        Returns empty dict on error.
    """
    client = MlflowClient()

    # Primary: artifact JSON (one file read, faster than N metric-history calls)
    try:
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = client.download_artifacts(run_id, "run_data.json", tmpdir)
            with open(local_path) as f:
                return json.load(f)
    except Exception:
        pass

    # Fallback: reconstruct from MLflow metric history
    try:
        run = client.get_run(run_id)
        available_metrics = {k for k in run.data.metrics}

        def get_history(metric_name):
            if metric_name not in available_metrics:
                return None
            history = client.get_metric_history(run_id, metric_name)
            sorted_history = sorted(history, key=lambda m: m.step)
            return [m.value for m in sorted_history]

        data = {}
        for key, metric_name in [
            ("train_losses", "train_loss"),
            ("test_losses", "test_loss"),
            ("minibatch_train_losses", "minibatch_train_loss"),
            ("train_accuracies", "train_accuracy"),
            ("test_accuracies", "test_accuracy"),
        ]:
            values = get_history(metric_name)
            if values is not None:
                data[key] = values
        return data
    except Exception as e:
        print(f"Warning: could not load time-series for run {run_id}: {e}")
        return {}


# ---------------------------------------------------------------------------
# Seed aggregation
# ---------------------------------------------------------------------------

_SERIES_KEYS = ("train_losses", "test_losses", "train_accuracies", "test_accuracies",
                "minibatch_train_losses")
_SUMMARY_KEYS = ("final_test_loss", "final_test_accuracy", "best_test_loss",
                 "best_test_accuracy")
# Cost metrics (wall-clock ones only mean something for runs that did not
# share the device with other jobs).
_COST_KEYS = ("train_time_s", "opt_step_ms", "peak_memory_mb", "optimizer_state_mb")


def _mean_std(values):
    vals = [v for v in values if v is not None and np.isfinite(v)]
    if not vals:
        return None, None
    arr = np.asarray(vals, dtype=float)
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0


def aggregate_seeds(run_metas, timeseries_by_run_id):
    """Average runs of the same (testproblem, optimizer) over random seeds.

    Args:
        run_metas (list[dict]): Per-seed runs, e.g. from
            load_and_select_runs(..., per_seed=True).
        timeseries_by_run_id (dict): {run_id: timeseries} for those runs.

    Returns:
        (agg_metas, agg_timeseries): one meta per (testproblem, optimizer) with
        the usual keys holding seed means, plus ``<key>_std`` (sample std,
        0 for a single seed), ``n_seeds``, ``seeds`` and ``run_ids``. Its
        ``run_id`` is ``"mean:<testproblem>:<optimizer>"``. Each time series is
        the element-wise mean over seeds, truncated to the shortest run, with
        the std in ``<series>_std``. NaN/inf values (diverged runs) are ignored
        in the mean; ``n_diverged`` counts runs whose final test loss is not
        finite.
    """
    groups = defaultdict(list)
    for r in run_metas:
        groups[(r["testproblem"], r["optimizer"])].append(r)

    agg_metas, agg_ts = [], {}
    for (problem, optimizer), runs in groups.items():
        runs = sorted(runs, key=lambda r: (r["random_seed"] is None, r["random_seed"]))
        meta = dict(runs[0])
        meta["run_id"] = f"mean:{problem}:{optimizer}"
        meta["n_seeds"] = len(runs)
        meta["seeds"] = [r["random_seed"] for r in runs]
        meta["run_ids"] = [r["run_id"] for r in runs]
        meta["n_diverged"] = sum(
            1 for r in runs
            if r["final_test_loss"] is None or not np.isfinite(r["final_test_loss"])
        )
        if any(r["hparams"] != runs[0]["hparams"] or r["learning_rate"] != runs[0]["learning_rate"]
               for r in runs):
            print(f"Warning: {optimizer} on {problem}: seeds have different "
                  "hyperparameters; averaging anyway.")
        for key in _SUMMARY_KEYS + _COST_KEYS:
            meta[key], meta[f"{key}_std"] = _mean_std([r.get(key) for r in runs])

        series = {}
        for key in _SERIES_KEYS:
            curves = [timeseries_by_run_id.get(r["run_id"], {}).get(key) for r in runs]
            curves = [c for c in curves if c]
            if not curves:
                continue
            n = min(len(c) for c in curves)
            arr = np.array([[np.nan if v is None else v for v in c[:n]] for c in curves],
                           dtype=float)
            arr[~np.isfinite(arr)] = np.nan
            with np.errstate(all="ignore"), _warnings_suppressed():
                mean = np.nanmean(arr, axis=0)
                std = (np.nanstd(arr, axis=0, ddof=1) if len(curves) > 1
                       else np.zeros(n))
            series[key] = [None if np.isnan(v) else float(v) for v in mean]
            series[f"{key}_std"] = [0.0 if np.isnan(v) else float(v) for v in std]
        agg_metas.append(meta)
        agg_ts[meta["run_id"]] = series
    return agg_metas, agg_ts


class _warnings_suppressed:
    def __enter__(self):
        import warnings
        self._ctx = warnings.catch_warnings()
        self._ctx.__enter__()
        warnings.simplefilter("ignore", category=RuntimeWarning)

    def __exit__(self, *exc):
        return self._ctx.__exit__(*exc)


def write_summary_csv(run_metas, output_file):
    """Write one row per (testproblem, optimizer[, seed]) with final/best metrics."""
    cols = ["testproblem", "optimizer", "n_seeds", "seeds", "learning_rate", "lr_schedule"]
    for key in _SUMMARY_KEYS + _COST_KEYS:
        cols += [key, f"{key}_std"]
    cols += ["n_diverged", "run_ids"]
    rows = []
    for r in sorted(run_metas, key=lambda x: (x["testproblem"] or "", x["optimizer"] or "")):
        row = {c: r.get(c) for c in cols}
        row["lr_schedule"] = _schedule_str(r)
        row["n_seeds"] = r.get("n_seeds", 1)
        row["seeds"] = " ".join(map(str, r.get("seeds", [r.get("random_seed")])))
        row["run_ids"] = " ".join(r.get("run_ids", [r["run_id"]]))
        rows.append(row)
    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    pd.DataFrame(rows, columns=cols).to_csv(output_file, index=False)
    print(f"Summary CSV saved to: {output_file}")
    return output_file


# ---------------------------------------------------------------------------
# HTML report generation
# ---------------------------------------------------------------------------

_PLOTLY_COLORS = [
    '#636EFA', '#EF553B', '#00CC96', '#AB63FA', '#FFA15A',
    '#19D3F3', '#FF6692', '#B6E880', '#FF97FF', '#FECB52',
]


def _optimizer_color_map(run_metas, optimizer_order=None):
    """Assign a consistent Plotly color to each unique optimizer name.

    If optimizer_order is provided, colors are assigned in that order;
    any extra optimizers in the data are appended alphabetically.
    """
    present = {r["optimizer"] for r in run_metas if r["optimizer"]}
    if optimizer_order:
        ordered = [o for o in optimizer_order if o in present]
        ordered += sorted(present - set(ordered))
    else:
        ordered = sorted(present)
    return {opt: _PLOTLY_COLORS[i % len(_PLOTLY_COLORS)]
            for i, opt in enumerate(ordered)}


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _add_std_band(fig, ts, key, color, optimizer, row, col, scale=1.0):
    """Shaded mean ± std band for seed-aggregated series (no-op otherwise)."""
    std = ts.get(f"{key}_std")
    mean = ts.get(key)
    if not std or not mean or not any(std):
        return
    x = list(range(len(mean)))
    upper = [None if m is None else (m + s_) * scale for m, s_ in zip(mean, std)]
    lower = [None if m is None else (m - s_) * scale for m, s_ in zip(mean, std)]
    fig.add_trace(go.Scatter(x=x, y=upper, mode="lines", line=dict(width=0),
                             legendgroup=optimizer, showlegend=False, hoverinfo="skip"),
                  row=row, col=col)
    fig.add_trace(go.Scatter(x=x, y=lower, mode="lines", line=dict(width=0),
                             fill="tonexty", fillcolor=_rgba(color, 0.18),
                             legendgroup=optimizer, showlegend=False, hoverinfo="skip"),
                  row=row, col=col)


def _schedule_str(run_meta):
    """Short LR-schedule description for tables (handles pre-schedule runs)."""
    from torchobs.pytorch.runners.lr_schedules import lr_schedule_to_str, normalize_lr_schedule
    spec = run_meta.get("lr_schedule")
    try:
        if not isinstance(spec, dict):
            spec = normalize_lr_schedule(None, run_meta.get("lr_sched_epochs"),
                                         run_meta.get("lr_sched_factors"))
        return lr_schedule_to_str(normalize_lr_schedule(spec))
    except (ValueError, TypeError):
        return "?"


def _pm(mean, std, fmt, scale=1.0):
    """Format 'mean ± std' (std omitted when absent)."""
    if mean is None:
        return "—"
    if std is None:
        return format(mean * scale, fmt)
    return f"{format(mean * scale, fmt)} ± {format(std * scale, fmt)}"


def _format_hparams(hparams):
    """Format a hyperparameter dict as a compact string for hover text."""
    if not hparams:
        return ""
    parts = []
    for k, v in sorted(hparams.items()):
        if isinstance(v, float):
            parts.append(f"{k}={v:.3g}")
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)


def create_run_summary_table(run_metas):
    """Create a Plotly table figure showing all selected runs with their HPs.

    HP columns are discovered dynamically from whatever keys are present
    across the selected runs — no hardcoded assumptions.
    """
    if not run_metas:
        return None

    # Discover all HP keys present across all runs
    all_hp_keys = sorted({k for r in run_metas for k in r["hparams"]})

    aggregated = any("n_seeds" in r for r in run_metas)
    headers = (
        ["Run ID", "Optimizer", "Problem", "LR", "LR schedule", "Epochs"]
        + (["Seeds"] if aggregated else [])
        + all_hp_keys
        + ["Final Test Loss", "Final Test Acc (%)", "Date (UTC)"]
    )

    rows = defaultdict(list)
    for r in sorted(run_metas, key=lambda x: (x["testproblem"] or "", x["optimizer"] or "")):
        rows["Run ID"].append(r["run_id"][:8] if "n_seeds" not in r else "mean")
        rows["Optimizer"].append(r["optimizer"] or "")
        rows["Problem"].append(r["testproblem"] or "")
        rows["LR"].append(
            f"{r['learning_rate']:.2e}" if r["learning_rate"] is not None else "")
        rows["LR schedule"].append(_schedule_str(r))
        rows["Epochs"].append(str(r["num_epochs"]) if r["num_epochs"] is not None else "")
        if aggregated:
            seeds = ",".join(map(str, r.get("seeds", [])))
            div = f" ({r['n_diverged']} diverged)" if r.get("n_diverged") else ""
            rows["Seeds"].append(f"{r.get('n_seeds', 1)}: {seeds}{div}")
        for k in all_hp_keys:
            val = r["hparams"].get(k)
            if val is None:
                rows[k].append("—")
            elif isinstance(val, float):
                rows[k].append(f"{val:.3g}")
            else:
                rows[k].append(str(val))
        rows["Final Test Loss"].append(
            _pm(r["final_test_loss"], r.get("final_test_loss_std"), ".4f"))
        rows["Final Test Acc (%)"].append(
            _pm(r["final_test_accuracy"], r.get("final_test_accuracy_std"), ".2f", 100))
        rows["Date (UTC)"].append(r.get("run_datetime", "")[:19])  # trim seconds

    fig = go.Figure(data=[go.Table(
        header=dict(
            values=headers,
            fill_color='#2c3e50',
            font=dict(color='white', size=12),
            align='left',
        ),
        cells=dict(
            values=[rows[h] for h in headers],
            fill_color=[['#f8f9fa' if i % 2 == 0 else 'white'
                         for i in range(len(run_metas))]],
            align='left',
            font=dict(size=11),
        )
    )])
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    return fig


def create_learning_curve_figures(run_metas, timeseries_by_run_id, optimizer_order=None):
    """Create per-testproblem learning curve figures.

    Each figure contains up to four subplots arranged in a grid:
      Row 1: Test Loss | Test Accuracy (if available)
      Row 2: Train Loss | Train Accuracy (if available)

    Rows/columns that have no data for any optimizer are omitted.
    """
    figures = []
    color_map = _optimizer_color_map(run_metas, optimizer_order)

    # Group by testproblem
    by_problem = defaultdict(list)
    for r in run_metas:
        by_problem[r["testproblem"]].append(r)

    def _opt_sort_key(run_meta):
        opt = run_meta["optimizer"] or ""
        if optimizer_order and opt in optimizer_order:
            return (0, optimizer_order.index(opt))
        return (1, opt)

    for testproblem in sorted(by_problem.keys()):
        runs = sorted(by_problem[testproblem], key=_opt_sort_key)

        def _any_has(key):
            return any(key in timeseries_by_run_id.get(r["run_id"], {}) for r in runs)

        has_test_loss      = _any_has("test_losses")
        has_test_accuracy  = _any_has("test_accuracies")
        has_train_loss     = _any_has("train_losses")
        has_train_accuracy = _any_has("train_accuracies")

        has_row2 = has_train_loss or has_train_accuracy
        has_col2 = has_test_accuracy or has_train_accuracy

        nrows = 2 if has_row2 else 1
        ncols = 2 if has_col2 else 1

        # Build subplot titles in row-major order (left-to-right, top-to-bottom)
        subplot_titles = []
        subplot_titles.append(f"{testproblem} — Test Loss")
        if has_col2:
            subplot_titles.append(
                f"{testproblem} — Test Accuracy" if has_test_accuracy else ""
            )
        if has_row2:
            subplot_titles.append(
                f"{testproblem} — Train Loss" if has_train_loss else ""
            )
            if has_col2:
                subplot_titles.append(
                    f"{testproblem} — Train Accuracy" if has_train_accuracy else ""
                )

        fig = make_subplots(
            rows=nrows,
            cols=ncols,
            subplot_titles=subplot_titles,
            horizontal_spacing=0.12,
            vertical_spacing=0.18,
        )

        for run_meta in runs:
            optimizer = run_meta["optimizer"]
            color = color_map.get(optimizer, _PLOTLY_COLORS[0])
            ts = timeseries_by_run_id.get(run_meta["run_id"], {})

            hp_str = _format_hparams(run_meta["hparams"])
            lr = run_meta["learning_rate"]
            lr_str = f"lr={lr:.2e}" if lr is not None else ""
            if _schedule_str(run_meta) != "constant":
                lr_str += f" ({_schedule_str(run_meta)})"
            n_seeds = run_meta.get("n_seeds")
            legend_label = f"{optimizer} (n={n_seeds})" if n_seeds else optimizer
            seeds_str = f"mean ± std of {n_seeds} seeds" if n_seeds else ""
            hover_extra = "<br>".join(filter(None, [seeds_str, lr_str, hp_str]))
            if hover_extra:
                hover_extra = f"<br><i>{hover_extra}</i>"

            # --- Test Loss (row 1, col 1) ---
            if has_test_loss and "test_losses" in ts:
                _add_std_band(fig, ts, "test_losses", color, optimizer, 1, 1, 1.0)
                epochs = list(range(len(ts["test_losses"])))
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=ts["test_losses"],
                        mode="lines+markers",
                        name=legend_label,
                        legendgroup=optimizer,
                        showlegend=True,
                        line=dict(color=color),
                        marker=dict(color=color),
                        hovertemplate=(
                            f"<b>{optimizer}</b>{hover_extra}"
                            "<br>Epoch: %{x}<br>Test Loss: %{y:.4f}<extra></extra>"
                        ),
                    ),
                    row=1, col=1,
                )

            # --- Test Accuracy (row 1, col 2) ---
            if has_test_accuracy and "test_accuracies" in ts:
                _add_std_band(fig, ts, "test_accuracies", color, optimizer, 1, 2, 100.0)
                epochs = list(range(len(ts["test_accuracies"])))
                accs = [a * 100 if a is not None else None
                        for a in ts["test_accuracies"]]
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=accs,
                        mode="lines+markers",
                        name=legend_label,
                        legendgroup=optimizer,
                        showlegend=False,
                        line=dict(color=color),
                        marker=dict(color=color),
                        hovertemplate=(
                            f"<b>{optimizer}</b>{hover_extra}"
                            "<br>Epoch: %{x}<br>Test Acc: %{y:.2f}%<extra></extra>"
                        ),
                    ),
                    row=1, col=2,
                )

            # --- Train Loss (row 2, col 1) ---
            if has_train_loss and "train_losses" in ts:
                _add_std_band(fig, ts, "train_losses", color, optimizer, 2, 1, 1.0)
                epochs = list(range(len(ts["train_losses"])))
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=ts["train_losses"],
                        mode="lines+markers",
                        name=legend_label,
                        legendgroup=optimizer,
                        showlegend=not has_test_loss,
                        line=dict(color=color),
                        marker=dict(color=color),
                        hovertemplate=(
                            f"<b>{optimizer}</b>{hover_extra}"
                            "<br>Epoch: %{x}<br>Train Loss: %{y:.4f}<extra></extra>"
                        ),
                    ),
                    row=2, col=1,
                )

            # --- Train Accuracy (row 2, col 2) ---
            if has_train_accuracy and "train_accuracies" in ts:
                _add_std_band(fig, ts, "train_accuracies", color, optimizer, 2, 2, 100.0)
                epochs = list(range(len(ts["train_accuracies"])))
                accs = [a * 100 if a is not None else None
                        for a in ts["train_accuracies"]]
                fig.add_trace(
                    go.Scatter(
                        x=epochs,
                        y=accs,
                        mode="lines+markers",
                        name=legend_label,
                        legendgroup=optimizer,
                        showlegend=False,
                        line=dict(color=color),
                        marker=dict(color=color),
                        hovertemplate=(
                            f"<b>{optimizer}</b>{hover_extra}"
                            "<br>Epoch: %{x}<br>Train Acc: %{y:.2f}%<extra></extra>"
                        ),
                    ),
                    row=2, col=2,
                )

        # Axis labels
        fig.update_xaxes(title_text="Epoch", row=1, col=1)
        fig.update_yaxes(title_text="Test Loss", row=1, col=1)
        if has_test_accuracy:
            fig.update_xaxes(title_text="Epoch", row=1, col=2)
            fig.update_yaxes(title_text="Test Accuracy (%)", row=1, col=2)
        if has_train_loss:
            fig.update_xaxes(title_text="Epoch", row=2, col=1)
            fig.update_yaxes(title_text="Train Loss", row=2, col=1)
        if has_train_accuracy:
            fig.update_xaxes(title_text="Epoch", row=2, col=2)
            fig.update_yaxes(title_text="Train Accuracy (%)", row=2, col=2)

        fig.update_layout(
            height=400 * nrows,
            showlegend=True,
            hovermode="x unified",
            template="plotly_white",
        )
        figures.append((testproblem, fig))

    return figures


def create_comparison_bar_figure(run_metas, optimizer_order=None):
    """Create optimizer comparison bar charts (accuracy + loss)."""
    testproblems = sorted({r["testproblem"] for r in run_metas if r["testproblem"]})
    present = {r["optimizer"] for r in run_metas if r["optimizer"]}
    if optimizer_order:
        optimizers = [o for o in optimizer_order if o in present]
        optimizers += sorted(present - set(optimizers))
    else:
        optimizers = sorted(present)
    color_map = _optimizer_color_map(run_metas, optimizer_order)

    # Index: (testproblem, optimizer) → run meta
    index = {(r["testproblem"], r["optimizer"]): r for r in run_metas}

    has_accuracy = any(r["final_test_accuracy"] is not None for r in run_metas)

    if has_accuracy:
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Best Test Accuracy", "Best Test Loss"),
            horizontal_spacing=0.15,
        )
    else:
        fig = make_subplots(rows=1, cols=1,
                            subplot_titles=("Best Test Loss",))

    for optimizer in optimizers:
        color = color_map.get(optimizer, _PLOTLY_COLORS[0])
        accs   = []
        losses = []
        acc_err = []
        loss_err = []
        for tp in testproblems:
            r = index.get((tp, optimizer))
            acc_err.append((r.get("best_test_accuracy_std") or 0) * 100 if r else 0)
            loss_err.append((r.get("best_test_loss_std") or 0) if r else 0)
            accs.append(
                (r["best_test_accuracy"] * 100) if r and r["best_test_accuracy"] is not None else 0
            )
            losses.append(
                r["best_test_loss"] if r and r["best_test_loss"] is not None else 0
            )

        if has_accuracy:
            fig.add_trace(
                go.Bar(x=testproblems, y=accs, name=optimizer,
                       legendgroup=optimizer, showlegend=True,
                       error_y=dict(type="data", array=acc_err, visible=any(acc_err)),
                       marker=dict(color=color)),
                row=1, col=1,
            )
            fig.add_trace(
                go.Bar(x=testproblems, y=losses, name=optimizer,
                       legendgroup=optimizer, showlegend=False,
                       error_y=dict(type="data", array=loss_err, visible=any(loss_err)),
                       marker=dict(color=color)),
                row=1, col=2,
            )
        else:
            fig.add_trace(
                go.Bar(x=testproblems, y=losses, name=optimizer,
                       legendgroup=optimizer, showlegend=True,
                       error_y=dict(type="data", array=loss_err, visible=any(loss_err)),
                       marker=dict(color=color)),
                row=1, col=1,
            )

    fig.update_xaxes(tickangle=-45)
    if has_accuracy:
        fig.update_yaxes(title_text="Best Test Accuracy (%)", row=1, col=1)
        fig.update_yaxes(title_text="Best Test Loss", row=1, col=2)
    else:
        fig.update_yaxes(title_text="Best Test Loss", row=1, col=1)

    fig.update_layout(
        height=500,
        showlegend=True,
        barmode="group",
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def print_summary(run_metas, optimizer_order=None):
    """Print a text summary table of all selected runs."""
    print("\n" + "=" * 80)
    print("SELECTED RUNS SUMMARY")
    print("=" * 80)

    by_problem = defaultdict(list)
    for r in run_metas:
        by_problem[r["testproblem"]].append(r)

    def _opt_key(x):
        opt = x["optimizer"] or ""
        if optimizer_order and opt in optimizer_order:
            return (0, optimizer_order.index(opt))
        return (1, opt)

    for problem in sorted(by_problem.keys()):
        print(f"\n{problem.upper()}")
        print("-" * 80)
        for r in sorted(by_problem[problem], key=_opt_key):
            acc  = r["final_test_accuracy"]
            loss = r["final_test_loss"]
            lr   = r["learning_rate"]
            hp_str = _format_hparams(r["hparams"])
            acc_str  = (_pm(acc, r.get("final_test_accuracy_std"), ".2f", 100) + "%"
                        if acc is not None else "n/a")
            loss_str = _pm(loss, r.get("final_test_loss_std"), ".4f") if loss is not None else "n/a"
            lr_str   = f"{lr:.2e}"          if lr is not None else "n/a"
            print(f"  {r['optimizer']:<16} acc={acc_str:<10} loss={loss_str:<12} "
                  f"lr={lr_str:<10} {hp_str}")
            if "n_seeds" in r:
                print(f"  {'':16} mean of {r['n_seeds']} seeds {r['seeds']}"
                      + (f", {r['n_diverged']} diverged" if r.get("n_diverged") else ""))
            else:
                print(f"  {'':16} run_id={r['run_id'][:8]}  {r.get('run_datetime','')[:19]}")


def generate_html_report(run_metas, timeseries_by_run_id, output_file, optimizer_order=None,
                         aggregate=None):
    """Generate a self-contained HTML report.

    Args:
        run_metas (list[dict]): Selected run metadata from load_and_select_runs().
        timeseries_by_run_id (dict): {run_id: timeseries_dict} from load_run_timeseries().
        output_file (str): Output file path.
        optimizer_order (list[str] | None): Desired optimizer display order.
            When provided, optimizers appear in this order in charts and tables.
        aggregate (dict | None): Result of ``torchobs.aggregate.aggregate_scores``;
            adds a "Scores across problems" section.
    """
    print("Generating run summary table...")
    summary_fig = create_run_summary_table(run_metas)

    print("Generating comparison bar charts...")
    comparison_fig = create_comparison_bar_figure(run_metas, optimizer_order)

    print("Generating learning curve figures...")
    lc_figures = create_learning_curve_figures(run_metas, timeseries_by_run_id, optimizer_order)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    parts = []
    parts.append(f"""<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>TorchOBS Benchmark Results</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js" charset="utf-8"></script>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      max-width: 1400px;
      margin: 0 auto;
      padding: 20px;
      background-color: #f5f5f5;
    }}
    h1 {{ color: #333; border-bottom: 3px solid #007bff; padding-bottom: 10px; }}
    h2 {{ color: #555; margin-top: 40px; margin-bottom: 20px; }}
    .plot-container {{
      background: white;
      border-radius: 8px;
      padding: 20px;
      margin-bottom: 30px;
      box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }}
    .header {{ text-align: center; margin-bottom: 30px; }}
    .timestamp {{ color: #777; font-size: 14px; }}
  </style>
</head>
<body>
  <div class="header">
    <h1>TorchOBS Benchmark Results</h1>
    <p class="timestamp">Generated: {now_str}</p>
  </div>
""")

    parts.append('<h2>Selected Runs</h2>')
    parts.append('<div class="plot-container">')
    if summary_fig:
        parts.append(summary_fig.to_html(full_html=False, include_plotlyjs=False))
    parts.append('</div>')

    parts.append('<h2>Optimizer Comparison</h2>')
    parts.append('<div class="plot-container">')
    parts.append(comparison_fig.to_html(full_html=False, include_plotlyjs=False))
    parts.append('</div>')

    if aggregate is not None and not aggregate["summary"].empty:
        from torchobs.aggregate import create_aggregate_figures
        color_map = _optimizer_color_map(run_metas, optimizer_order)
        parts.append(f'<h2>Scores Across {len(aggregate["problems"])} Problems</h2>')
        note = ("Rank 1 = best (best test accuracy, or best test loss where a problem has "
                "no accuracy; a run without a finite result ranks last; a run that diverged "
                "after a good epoch keeps that value, counted in diverged_runs). Normalized score: "
                "1 = best, 0 = worst optimizer on the problem. Speed: epochs until the test "
                f"curve reaches the best value of {aggregate['baseline']}.")
        if aggregate["dropped"]:
            note += " Dropped (missing runs): " + "; ".join(
                f"{p} ({why})" for p, why in aggregate["dropped"].items()) + "."
        parts.append(f'<p>{note}</p>')
        for _, fig in create_aggregate_figures(aggregate, color_map):
            parts.append('<div class="plot-container">')
            parts.append(fig.to_html(full_html=False, include_plotlyjs=False))
            parts.append('</div>')

    parts.append('<h2>Learning Curves by Test Problem</h2>')
    for _, fig in lc_figures:
        parts.append('<div class="plot-container">')
        parts.append(fig.to_html(full_html=False, include_plotlyjs=False))
        parts.append('</div>')

    parts.append("</body>\n</html>")

    os.makedirs(os.path.dirname(os.path.abspath(output_file)), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(parts))

    print(f"\nHTML report saved to: {output_file}")
    return output_file

#!/usr/bin/env python
"""TorchOBS Command Line Interface"""

from __future__ import annotations

from typing import Optional

import typer

app = typer.Typer(
    name="torchobs",
    help="TorchOBS — Deep Learning Optimizer Benchmark Suite",
    no_args_is_help=True,
)
runs_app = typer.Typer(help="Manage MLflow runs", no_args_is_help=True)
app.add_typer(runs_app, name="runs")

VERSION = "1.2.0"


def _parse_list(value: str) -> list:
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_tags(value: str) -> dict:
    """Parse 'key=val,flag,...' into a dict. Bare flags are stored as key=true."""
    result = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, _, v = item.partition("=")
            result[k.strip()] = v.strip()
        else:
            result[item] = "true"
    return result


def _version_cb(value: bool):
    if value:
        typer.echo(f"TorchOBS {VERSION}")
        raise typer.Exit()


@app.callback()
def _root(
    version: bool = typer.Option(
        None, "--version", callback=_version_cb, is_eager=True, help="Show version and exit"
    ),
):
    pass


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------

@app.command()
def benchmark(
    config: str = typer.Argument("benchmark_config.yaml", help="YAML config file"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print what would run without executing"),
    problems: Optional[list] = typer.Option(None, "--problems", metavar="PROB[,...]", help="Comma-separated test problems to run", parser=_parse_list),
    optimizers: Optional[list] = typer.Option(None, "--optimizers", metavar="OPT[,...]", help="Comma-separated optimizers to run", parser=_parse_list),
    tags: Optional[dict] = typer.Option(None, "--tags", metavar="KEY=VAL[,...]", help="Extra tags to attach to every run (merged with YAML run_tags; CLI wins on conflicts)", parser=_parse_tags),
    experiment: Optional[str] = typer.Option(None, "--experiment", metavar="NAME", help="MLflow experiment name (overrides YAML global.experiment)"),
    seeds: Optional[list] = typer.Option(None, "--seeds", metavar="SEED[,...]", help="Comma-separated random seeds (overrides YAML global.random_seed(s))", parser=_parse_list),
    wandb: Optional[bool] = typer.Option(None, "--wandb/--no-wandb", help="Enable/disable Weights & Biases logging (overrides YAML global.wandb.enabled)"),
    wandb_project: Optional[str] = typer.Option(None, "--wandb-project", metavar="NAME", help="wandb project (overrides YAML global.wandb.project)"),
    wandb_mode: Optional[str] = typer.Option(None, "--wandb-mode", metavar="MODE", help="wandb mode: online, offline or disabled"),
    num_workers: Optional[int] = typer.Option(None, "--num-workers", metavar="N", help="DataLoader workers per run (overrides YAML global.num_workers and per-problem values)"),
    checkpoint_dir: Optional[str] = typer.Option(None, "--checkpoint-dir", metavar="DIR", help="Save a checkpoint every epoch and resume interrupted runs (overrides YAML global.checkpoint_dir)"),
):
    """Run optimizer benchmark suite."""
    import mlflow  # noqa: F401
    from torchobs.benchmark import (
        load_config, get_problem_settings,
        get_optimizer_settings, create_hyperparams_spec, run_single_benchmark,  # noqa: F401
        print_summary, get_seeds,
    )
    from datetime import datetime

    problems_filter  = problems
    optimizer_filter = optimizers

    print("=" * 80)
    print("TorchOBS Configuration-Driven Benchmark Suite")
    print("=" * 80)
    print(f"\nLoading configuration from: {config}")

    try:
        cfg = load_config(config)
    except Exception as e:
        typer.echo(f"Error loading configuration: {e}", err=True)
        raise typer.Exit(1)

    global_config  = cfg.get("global", {})
    test_problems  = cfg.get("test_problems", [])
    optimizer_list = cfg.get("optimizers", [])
    overrides      = cfg.get("overrides", {})

    if not test_problems:
        typer.echo("Error: No test problems specified in configuration", err=True)
        raise typer.Exit(1)
    if not optimizer_list:
        typer.echo("Error: No optimizers specified in configuration", err=True)
        raise typer.Exit(1)

    if problems_filter:
        available = {p["name"] for p in test_problems}
        invalid   = set(problems_filter) - available
        if invalid:
            typer.echo(f"Error: Unknown test problems: {', '.join(sorted(invalid))}", err=True)
            typer.echo(f"Available: {', '.join(sorted(available))}", err=True)
            raise typer.Exit(1)
        test_problems = [p for p in test_problems if p["name"] in set(problems_filter)]

    if optimizer_filter:
        available = {o["name"] for o in optimizer_list}
        invalid   = set(optimizer_filter) - available
        if invalid:
            typer.echo(f"Error: Unknown optimizers: {', '.join(sorted(invalid))}", err=True)
            typer.echo(f"Available: {', '.join(sorted(available))}", err=True)
            raise typer.Exit(1)
        optimizer_list = [o for o in optimizer_list if o["name"] in set(optimizer_filter)]

    wandb_cfg = dict(global_config.get("wandb") or {})
    if wandb is not None:
        wandb_cfg["enabled"] = wandb
    if wandb_project:
        wandb_cfg["project"] = wandb_project
    if wandb_mode:
        wandb_cfg["mode"] = wandb_mode
    global_config["wandb"] = wandb_cfg

    if checkpoint_dir:
        global_config["checkpoint_dir"] = checkpoint_dir
    if num_workers is not None:
        global_config["num_workers"] = num_workers
        for p in test_problems:
            p.pop("num_workers", None)

    experiment_name = experiment or global_config.get("experiment")
    run_tags        = {**(global_config.get("run_tags", {}) or {}), **(tags or {})}

    print(f"\nTest Problems ({len(test_problems)}):")
    for p in test_problems:
        print(f"  - {p['name']}")
    print(f"\nOptimizers ({len(optimizer_list)}):")
    for o in optimizer_list:
        print(f"  - {o['name']}")
    seed_list = [int(s) for s in seeds] if seeds else get_seeds(global_config)
    print(f"\nSeeds: {', '.join(map(str, seed_list))}")
    print(f"\nTotal runs: {len(test_problems) * len(optimizer_list) * len(seed_list)}")
    print(f"Output directory: {global_config.get('output_dir', './results')}")
    print(f"MLflow experiment: {experiment_name or 'Default'}")
    if wandb_cfg.get("enabled"):
        print(f"wandb: project={wandb_cfg.get('project')} mode={wandb_cfg.get('mode', 'online')}"
              f" group={wandb_cfg.get('group') or experiment_name or 'Default'}")

    if dry_run:
        print("\nDry run — no benchmarks executed.")
        return

    print("\nStarting benchmarks...")
    start_time = datetime.now()
    results = []

    for problem_config in test_problems:
        problem_name     = problem_config["name"]
        problem_settings = get_problem_settings(problem_config, global_config)

        for optimizer_config in optimizer_list:
            for seed in seed_list:
                success = run_single_benchmark(
                    problem_name, problem_settings, optimizer_config,
                    global_config, overrides,
                    experiment=experiment_name,
                    run_tags=run_tags,
                    random_seed=seed,
                )
                results.append((
                    problem_name,
                    f"{optimizer_config['name']} (seed {seed})",
                    success,
                    global_config.get("output_dir", "./results"),
                ))

    duration = datetime.now() - start_time
    print_summary(results)
    print(f"\nTotal time: {duration}")
    print("Run 'torchobs analyze' to generate an HTML report.")
    print("Run 'torchobs ui' to explore runs interactively.")

    if any(not s for _, _, s, _ in results):
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# analyze
# ---------------------------------------------------------------------------

@app.command()
def analyze(
    experiment: Optional[list] = typer.Option(None, "--experiment", metavar="NAME[,...]", help="Comma-separated MLflow experiments to include (default: all)", parser=_parse_list),
    strategy: str = typer.Option("latest", help="Run selection strategy: latest or best"),
    run_ids: Optional[list] = typer.Option(None, "--run-ids", metavar="ID[,...]", help="Comma-separated run IDs; bypasses strategy and filters", parser=_parse_list),
    problems: Optional[list] = typer.Option(None, "--problems", metavar="PROB[,...]", help="Comma-separated test problems to include", parser=_parse_list),
    optimizers: Optional[list] = typer.Option(None, "--optimizers", metavar="OPT[,...]", help="Comma-separated optimizer names to include", parser=_parse_list),
    after: Optional[str] = typer.Option(None, "--after", metavar="YYYY-MM-DD", help="Keep runs started on or after this date"),
    before: Optional[str] = typer.Option(None, "--before", metavar="YYYY-MM-DD", help="Keep runs started on or before this date"),
    tags: Optional[dict] = typer.Option(None, "--tags", metavar="KEY=VAL[,...]", help="Filter to runs that have all specified tags (e.g. group=ablation,version=v2)", parser=_parse_tags),
    output: str = typer.Option("./results/benchmark_report.html", "--output", metavar="FILE", help="Report output path"),
    average_seeds: bool = typer.Option(False, "--average-seeds", help="Select one run per seed (by --strategy) and report mean ± std over seeds"),
    csv: Optional[str] = typer.Option(None, "--csv", metavar="FILE", help="Also write a summary table (final/best metrics, ± std with --average-seeds) as CSV"),
    scores: bool = typer.Option(True, "--scores/--no-scores", help="Add scores across problems (ranks, normalized score, performance profile, speed)"),
    baseline: Optional[str] = typer.Option(None, "--baseline", metavar="OPT", help="Optimizer whose best test value is the speed target (default: AdamW if present)"),
):
    """Generate HTML report from tracked runs."""
    from torchobs.analyze import load_and_select_runs, load_run_timeseries, \
        generate_html_report, print_summary, aggregate_seeds, write_summary_csv

    print("=" * 80)
    print("TorchOBS Benchmark Results Analysis")
    print("=" * 80)
    print("\nLoading runs from MLflow...")

    run_metas = load_and_select_runs(
        experiment_names=experiment,
        problems=problems,
        optimizers=optimizers,
        strategy=strategy,
        run_ids=run_ids,
        after=after,
        before=before,
        tags=tags,
        per_seed=average_seeds,
    )

    if not run_metas:
        print("\nNo runs found — nothing to report.")
        raise typer.Exit(1)

    print(f"\nSelected {len(run_metas)} run(s) "
          f"({len({r['testproblem'] for r in run_metas})} problem(s), "
          f"{len({r['optimizer'] for r in run_metas})} optimizer(s))")

    print("\nLoading time-series data...")
    timeseries_by_run_id = {}
    for r in run_metas:
        print(f"  {r['run_id'][:8]}  {r['optimizer']} / {r['testproblem']}")
        timeseries_by_run_id[r["run_id"]] = load_run_timeseries(r["run_id"])

    if average_seeds:
        run_metas, timeseries_by_run_id = aggregate_seeds(run_metas, timeseries_by_run_id)
        print(f"\nAveraged into {len(run_metas)} (problem, optimizer) group(s)")

    print_summary(run_metas)
    if csv:
        write_summary_csv(run_metas, csv)

    agg = None
    n_opts = len({r["optimizer"] for r in run_metas})
    n_probs = len({r["testproblem"] for r in run_metas})
    if scores and n_opts > 1 and n_probs > 1:
        from torchobs.aggregate import aggregate_scores, print_aggregate, write_aggregate_csv
        agg = aggregate_scores(run_metas, timeseries_by_run_id, baseline=baseline)
        print_aggregate(agg)
        if csv:
            write_aggregate_csv(agg, csv)

    print("\n" + "=" * 80)
    print("Generating HTML report...")
    print("=" * 80 + "\n")

    output_file = generate_html_report(run_metas, timeseries_by_run_id, output, aggregate=agg)

    import os
    abs_path  = os.path.abspath(output_file)
    file_url  = f"file://{abs_path}"
    clickable = f"\033]8;;{file_url}\033\\{output_file}\033]8;;\033\\"
    print("\n" + "=" * 80)
    print("HTML report created successfully.")
    print(f"Open: {clickable}")
    print("=" * 80)


# ---------------------------------------------------------------------------
# runs list / runs delete
# ---------------------------------------------------------------------------

@runs_app.command("list")
def runs_list(
    experiment: Optional[list] = typer.Option(None, "--experiment", metavar="NAME[,...]", help="Comma-separated experiments to filter by", parser=_parse_list),
    optimizer: Optional[list] = typer.Option(None, "--optimizer", metavar="OPT[,...]", help="Comma-separated optimizers to filter by", parser=_parse_list),
    problem: Optional[list] = typer.Option(None, "--problem", metavar="PROB[,...]", help="Comma-separated test problems to filter by", parser=_parse_list),
    tags: Optional[dict] = typer.Option(None, "--tags", metavar="KEY=VAL[,...]", help="Filter to runs that have all specified tags (e.g. group=ablation,version=v2)", parser=_parse_tags),
    limit: int = typer.Option(50, "--limit", metavar="N", help="Maximum number of runs to show"),
):
    """List runs stored in MLflow."""
    import mlflow
    from mlflow.tracking import MlflowClient

    client          = MlflowClient()
    experiment_list = experiment
    optimizer_list  = optimizer
    problem_list    = problem

    if experiment_list:
        all_exps   = client.search_experiments()
        name_to_id = {e.name: e.experiment_id for e in all_exps}
        exp_ids    = [name_to_id[n] for n in experiment_list if n in name_to_id]
        missing    = [n for n in experiment_list if n not in name_to_id]
        if missing:
            typer.echo(f"Warning: experiments not found: {', '.join(missing)}", err=True)
        if not exp_ids:
            typer.echo("No matching experiments.", err=True)
            raise typer.Exit(1)
    else:
        exp_ids = None

    filter_parts = []
    if optimizer_list:
        filter_parts.append(
            f"tags.`torchobs.optimizer` IN ({', '.join(repr(o) for o in optimizer_list)})")
    if problem_list:
        filter_parts.append(
            f"tags.`torchobs.testproblem` IN ({', '.join(repr(p) for p in problem_list)})")
    if tags:
        for k, v in tags.items():
            filter_parts.append(f"tags.`{k}` = '{v}'")
    filter_string = " AND ".join(filter_parts)

    runs_df = mlflow.search_runs(
        experiment_ids=exp_ids,
        filter_string=filter_string,
        order_by=["start_time DESC"],
        max_results=limit or 1000,
    )

    if runs_df.empty:
        print("No runs found.")
        return

    col_run  = "run_id"
    col_opt  = "tags.torchobs.optimizer"
    col_prob = "tags.torchobs.testproblem"
    col_dt   = "tags.torchobs.run_datetime"
    col_loss = "metrics.final_test_loss"
    col_acc  = "metrics.final_test_accuracy"
    col_exp  = "experiment_id"

    all_exps = {e.experiment_id: e.name for e in client.search_experiments()}

    print(f"\n{'RUN ID':<10} {'EXPERIMENT':<20} {'OPTIMIZER':<16} "
          f"{'PROBLEM':<22} {'FINAL ACC':>10} {'FINAL LOSS':>11}  DATE (UTC)")
    print("-" * 105)

    for _, row in runs_df.iterrows():
        run_id   = str(row.get(col_run, ""))[:8]
        exp_name = all_exps.get(str(row.get(col_exp, "")), "?")[:18]
        opt      = str(row.get(col_opt, ""))[:14]
        prob     = str(row.get(col_prob, ""))[:20]
        dt       = str(row.get(col_dt, ""))[:19]
        acc      = row.get(col_acc)
        loss     = row.get(col_loss)
        acc_str  = f"{acc * 100:.2f}%" if acc is not None and acc == acc else "—"
        loss_str = f"{loss:.4f}"       if loss is not None and loss == loss else "—"
        print(f"{run_id:<10} {exp_name:<20} {opt:<16} {prob:<22} "
              f"{acc_str:>10} {loss_str:>11}  {dt}")

    print(f"\n{len(runs_df)} run(s) listed.")


@runs_app.command("delete")
def runs_delete(
    run_id: Optional[str] = typer.Option(None, "--run-id", metavar="ID", help="Delete a specific run by ID"),
    experiment: Optional[str] = typer.Option(None, "--experiment", metavar="NAME", help="Delete all runs in this experiment"),
    tags: Optional[dict] = typer.Option(None, "--tags", metavar="KEY=VAL[,...]", help="When used with --experiment, delete only runs that have all specified tags", parser=_parse_tags),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt"),
):
    """Delete a run or all runs in an experiment."""
    from mlflow.tracking import MlflowClient
    import mlflow

    client = MlflowClient()

    if run_id:
        if not yes:
            typer.confirm(f"Delete run {run_id}?", abort=True)
        client.delete_run(run_id)
        print(f"Run {run_id} deleted (soft-delete; run 'mlflow gc' to purge).")

    elif experiment:
        all_exps = {e.name: e.experiment_id for e in client.search_experiments()}
        if experiment not in all_exps:
            typer.echo(f"Experiment '{experiment}' not found.", err=True)
            raise typer.Exit(1)
        filter_parts = []
        if tags:
            for k, v in tags.items():
                filter_parts.append(f"tags.`{k}` = '{v}'")
        runs_df = mlflow.search_runs(
            experiment_ids=[all_exps[experiment]],
            filter_string=" AND ".join(filter_parts),
            order_by=["start_time DESC"],
        )
        if runs_df.empty:
            scope = f" matching tags {tags}" if tags else ""
            print(f"No runs in experiment '{experiment}'{scope}.")
            return
        n = len(runs_df)
        scope = f" matching tags {tags}" if tags else ""
        if not yes:
            typer.confirm(
                f"Delete {n} run(s) in experiment '{experiment}'{scope}?", abort=True
            )
        for rid in runs_df["run_id"]:
            client.delete_run(rid)
        print(f"Deleted {n} run(s) from '{experiment}'{scope} "
              "(soft-delete; run 'mlflow gc' to purge).")

    else:
        typer.echo("Provide --run-id or --experiment.", err=True)
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------

@app.command()
def experiments():
    """List MLflow experiments."""
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    exps   = client.search_experiments()

    print(f"\n{'EXPERIMENT':<30} {'ID':<6}  RUNS   LAST RUN (UTC)")
    print("-" * 75)

    for exp in sorted(exps, key=lambda e: e.name):
        runs_df = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=1,
        )
        n_df = mlflow.search_runs(
            experiment_ids=[exp.experiment_id],
            max_results=1000,
        )
        n_runs   = len(n_df)
        last_run = ""
        if not runs_df.empty:
            dt_col = "tags.torchobs.run_datetime"
            if dt_col in runs_df.columns:
                last_run = str(runs_df.iloc[0].get(dt_col, ""))[:19]
            elif "start_time" in runs_df.columns:
                ts = runs_df.iloc[0]["start_time"]
                last_run = str(ts)[:19] if ts else ""

        print(f"{exp.name:<30} {exp.experiment_id:<6}  {n_runs:<6} {last_run}")


# ---------------------------------------------------------------------------
# ui
# ---------------------------------------------------------------------------

@app.command()
def ui(
    port: int = typer.Option(5000, "--port", help="Port for the MLflow UI"),
):
    """Open MLflow web UI."""
    import subprocess
    import mlflow

    tracking_uri = mlflow.get_tracking_uri()
    cmd = ["mlflow", "ui", "--backend-store-uri", tracking_uri, "--port", str(port)]
    print(f"Starting MLflow UI on http://localhost:{port}")
    print(f"Tracking URI: {tracking_uri}")
    print("Press Ctrl+C to stop.")
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        pass


def main():
    app()


if __name__ == "__main__":
    main()

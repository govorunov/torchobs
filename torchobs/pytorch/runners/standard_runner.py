"""Module implementing StandardRunner for PyTorch."""

from __future__ import print_function

import os
import json
import math
import random
import time
import importlib
from datetime import datetime, timezone

import torch
import numpy as np
import mlflow
import mlflow.tracking

from .. import config
from .. import testproblems
from . import runner_utils
from .lr_schedules import LRScheduleRunner, lr_schedule_to_str, normalize_lr_schedule
from .wandb_logger import WandbLogger, flatten_config


class StandardRunner(object):
    """Provides functionality to run optimizers on TorchOBS testproblems including
    the logging of important performance metrics.

    This runner handles the complete training workflow:
    1. Parsing command-line arguments
    2. Setting up the test problem (dataset + model)
    3. Creating and configuring the optimizer
    4. Training loop with periodic evaluation
    5. Learning rate scheduling
    6. Divergence early-stop, per-epoch checkpoints (resume), cost metrics
       (epoch time, optimizer-step time, peak CUDA memory, state size)
    7. Metric logging — per-epoch and summary metrics logged to MLflow;
       full time-series also saved as a JSON artifact and optionally as a
       local JSON file for backward compatibility.

    Args:
        optimizer_class: PyTorch optimizer class (e.g., torch.optim.SGD).
        hyperparams (list): A list describing the optimizer's hyperparameters other
            than learning rate. Each entry of the list is a dictionary describing
            one of the hyperparameters. This dictionary is expected to have the
            following two fields:

              - hyperparams["name"] must contain the name of the parameter (i.e.,
                the exact name of the corresponding keyword argument to the
                optimizer class' init function).
              - hyperparams["type"] specifies the type of the parameter (e.g.,
                ``int``, ``float``, ``bool``).

            Optionally, the dictionary can have a third field indexed by the key
            "default", which specifies a default value for the hyperparameter.
        optimizer_name (str, optional): Name the runs are logged under
            (default: the class name).

    Example:
        >>> import torch.optim as optim
        >>> optimizer_class = optim.SGD
        >>> hyperparams = [
                {"name": "momentum", "type": float},
                {"name": "nesterov", "type": bool, "default": False}]
        >>> runner = StandardRunner(optimizer_class, hyperparams)
    """

    def __init__(self, optimizer_class, hyperparams, optimizer_name=None):
        self._optimizer_class = optimizer_class
        # Label used in MLflow/wandb/run folders. The benchmark passes the
        # config name, so two entries with the same class (e.g. "MyOpt" and
        # "MyOpt-noDropout") stay separate runs.
        self._optimizer_name = optimizer_name or optimizer_class.__name__
        self._hyperparams = hyperparams

    def run(self,
            testproblem,
            batch_size,
            num_epochs,
            learning_rate,
            lr_sched_epochs=None,
            lr_sched_factors=None,
            lr_schedule=None,
            random_seed=42,
            data_dir=None,
            output_dir="results",
            train_log_interval=10,
            print_train_iter=False,
            no_logs=False,
            experiment=None,
            run_tags=None,
            problem_params=None,
            wandb_settings=None,
            checkpoint_dir=None,
            model_dir=None,
            num_workers=None,
            stop_on_divergence=True,
            **optimizer_hyperparams):
        """Runs a given optimizer on a TorchOBS testproblem.

        Args:
            testproblem (str): Name of a TorchOBS test problem.
            batch_size (int): The mini-batch size to use.
            num_epochs (int): The number of epochs to train.
            learning_rate (float): The learning rate to use.
            lr_sched_epochs (list): Epoch numbers marking learning rate changes.
            lr_sched_factors (list): Factors by which to change the learning rate.
            lr_schedule (dict): Learning-rate schedule spec (see
                ``torchobs.pytorch.runners.lr_schedules``); takes precedence over
                ``lr_sched_epochs``/``lr_sched_factors``.
            random_seed (int): Random seed to use (default 42).
            data_dir (str): Path to the TorchOBS data directory.
            output_dir (str): Path to the output directory (default 'results').
            train_log_interval (int): Step interval for logging training loss.
            print_train_iter (bool): If True, print training loss to screen.
            no_logs (bool): If True, skip local JSON file writing.
            experiment (str): MLflow experiment name (default: "Default").
            run_tags (dict): Extra key/value tags applied to the MLflow run.
            problem_params (dict): Problem-specific parameters passed to the
                test problem constructor (e.g. ``{'dropout': 0.3, 'n_latent': 16}``).
                Two keys are handled by the runner for any classification
                problem instead: ``label_noise`` (fraction of training labels
                replaced by a random other class, fixed for the run) and
                ``label_noise_seed`` (default 0, independent of ``random_seed``).
            wandb_settings (dict): Weights & Biases settings (``enabled``,
                ``project``, ...); None or disabled skips wandb.
            checkpoint_dir (str): If set, save model, optimizer, schedule and
                metric state there after every epoch and resume from it when
                the same run (same settings) is started again. The file is
                deleted when the run finishes.
            model_dir (str): If set, keep the trained weights there (they are
                otherwise lost): ``<problem>__<optimizer>__s<seed>__<hash>__best.pt``
                (the epoch with the best test accuracy, or the lowest test loss
                without accuracy) and ``...__final.pt`` (not written for a
                diverged run). ``model.state_dict()`` only, on the CPU, so later
                metrics can be computed without retraining.
            num_workers (int): DataLoader worker processes (default:
                ``config.get_num_workers()``).
            stop_on_divergence (bool): Stop as soon as a loss is NaN/inf; the
                remaining epochs are recorded as NaN and the run is tagged
                ``diverged`` (default True).
            **optimizer_hyperparams: Keyword arguments for optimizer hyperparameters.
        """
        # Validate required optimizer hyperparams
        for hp in self._hyperparams:
            hp_name = hp["name"]
            if hp_name not in optimizer_hyperparams and "default" not in hp:
                raise ValueError(
                    f"Required hyperparameter '{hp_name}' for {self._optimizer_name} "
                    f"was not provided."
                )

        # Fill in defaults for optional optimizer hyperparams
        for hp in self._hyperparams:
            hp_name = hp["name"]
            if hp_name not in optimizer_hyperparams and "default" in hp:
                optimizer_hyperparams[hp_name] = hp["default"]

        self._run(
            testproblem=testproblem,
            batch_size=batch_size,
            num_epochs=num_epochs,
            learning_rate=learning_rate,
            lr_sched_epochs=lr_sched_epochs,
            lr_sched_factors=lr_sched_factors,
            lr_schedule=lr_schedule,
            random_seed=random_seed,
            data_dir=data_dir,
            output_dir=output_dir,
            train_log_interval=train_log_interval,
            print_train_iter=print_train_iter,
            no_logs=no_logs,
            experiment=experiment,
            run_tags=run_tags,
            problem_params=problem_params or {},
            wandb_settings=wandb_settings,
            checkpoint_dir=checkpoint_dir,
            model_dir=model_dir,
            num_workers=num_workers,
            stop_on_divergence=stop_on_divergence,
            **optimizer_hyperparams,
        )

    def _run(self, testproblem, batch_size, num_epochs,
             learning_rate, lr_sched_epochs, lr_sched_factors, random_seed,
             data_dir, output_dir, train_log_interval, print_train_iter,
             no_logs, experiment=None, run_tags=None, problem_params=None,
             wandb_settings=None, lr_schedule=None, checkpoint_dir=None, model_dir=None,
             num_workers=None, stop_on_divergence=True, **optimizer_hyperparams):
        """Performs the actual run, given all the arguments.

        Args:
            testproblem (str): Name of the test problem.
            batch_size (int): Batch size.
            num_epochs (int): Number of epochs to train.
            learning_rate (float): Initial learning rate.
            lr_sched_epochs (list): Epochs at which to change learning rate.
            lr_sched_factors (list): Factors by which to change learning rate.
            random_seed (int): Random seed.
            lr_schedule (dict): Learning-rate schedule spec; overrides the two
                legacy arguments above.
            data_dir (str): Data directory path.
            output_dir (str): Output directory path.
            train_log_interval (int): Logging interval.
            print_train_iter (bool): Whether to print training iterations.
            no_logs (bool): Whether to skip saving local JSON files.
            experiment (str): MLflow experiment name. None → "Default".
            run_tags (dict): Extra key/value tags for the MLflow run.
            problem_params (dict): Extra keyword arguments forwarded to the
                test problem constructor. Defaults to {}.
            checkpoint_dir, model_dir, num_workers, stop_on_divergence: see
            :meth:`run`.
            **optimizer_hyperparams: Additional optimizer hyperparameters.
        """

        if data_dir is not None:
            config.set_data_dir(data_dir)
        if num_workers is not None:
            config.set_num_workers(num_workers)
        num_workers = config.get_num_workers()

        # Reproducibility
        _seed_everything(random_seed)
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Load test problem
        try:
            testproblem_mod = importlib.import_module(testproblem)
            testproblem_cls = getattr(testproblem_mod, testproblem)
            print("Loading local testproblem.")
        except Exception:
            testproblem_cls = getattr(testproblems, testproblem)

        # label_noise / label_noise_seed are handled here (any classification
        # problem); everything else goes to the test problem's constructor.
        ctor_params = dict(problem_params or {})
        label_noise = float(ctor_params.pop("label_noise", 0.0) or 0.0)
        label_noise_seed = int(ctor_params.pop("label_noise_seed", 0))
        tproblem = testproblem_cls(batch_size, **ctor_params)
        tproblem.set_up()
        if label_noise > 0:
            tproblem.dataset.apply_label_noise(label_noise, seed=label_noise_seed)

        device = torch.device(tproblem.device)
        print(f"Using device: {device}")

        # Optimizers that need to know the model structure (e.g. Muon, which
        # must keep embeddings / output layer / 1D params on AdamW) can define
        # a classmethod `param_groups_from_model(model)` returning param groups.
        if hasattr(self._optimizer_class, "param_groups_from_model"):
            opt_params = self._optimizer_class.param_groups_from_model(tproblem.model)
        else:
            opt_params = tproblem.model.parameters()
        opt = self._optimizer_class(
            opt_params,
            lr=learning_rate,
            **optimizer_hyperparams
        )

        lr_schedule = normalize_lr_schedule(lr_schedule, lr_sched_epochs, lr_sched_factors)
        if lr_schedule["type"] == "step":  # keep the legacy fields in sync
            lr_sched_epochs, lr_sched_factors = lr_schedule["epochs"], lr_schedule["factors"]
        # Built before a checkpoint is loaded: it takes the base lrs from the
        # freshly created optimizer, not from a decayed one.
        scheduler = LRScheduleRunner(opt, lr_schedule, num_epochs,
                                     len(tproblem.dataset.train_loader))

        # --- Checkpoint / resume ---
        # The fingerprint identifies the run; a checkpoint written with other
        # settings is ignored, never resumed.
        opt_cls = self._optimizer_class
        fingerprint = {
            "testproblem": testproblem,
            "optimizer": self._optimizer_name,
            "optimizer_class": f"{opt_cls.__module__}.{opt_cls.__qualname__}",
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "learning_rate": learning_rate,
            "lr_schedule": lr_schedule,
            "random_seed": random_seed,
            "hyperparams": optimizer_hyperparams,
            "problem_params": problem_params or {},
            "experiment": experiment or "Default",
            "num_workers": num_workers,
        }
        ckpt_path = (runner_utils.checkpoint_path(checkpoint_dir, fingerprint)
                     if checkpoint_dir else None)
        ckpt = runner_utils.load_checkpoint(ckpt_path, fingerprint) if ckpt_path else None
        model_base = (runner_utils.checkpoint_path(model_dir, fingerprint)[:-len(".pt")]
                      if model_dir else None)

        # --- MLflow experiment + the run a checkpoint continues ---
        exp_name = experiment or "Default"
        active_exp = mlflow.set_experiment(exp_name)
        resume_run_id = ckpt.get("mlflow_run_id") if ckpt else None
        if resume_run_id:
            try:
                prev = mlflow.tracking.MlflowClient().get_run(resume_run_id)
            except Exception:
                print(f"MLflow run {resume_run_id} not found; logging to a new run.")
                resume_run_id = None
            else:
                if prev.info.experiment_id != active_exp.experiment_id:
                    # MLflow cannot continue a run of another experiment, and a new
                    # run would miss the first epochs: start this run from scratch.
                    print(f"Ignoring checkpoint {ckpt_path}: its MLflow run "
                          f"{resume_run_id} is not in experiment {exp_name}.")
                    ckpt, resume_run_id = None, None

        # Metric accumulators (saved in checkpoints)
        hist = {
            "train_losses": [], "test_losses": [], "minibatch_train_losses": [],
            "train_accuracies": [], "test_accuracies": [],
            "test_ece": [], "test_confidence": [],
            "epoch_times": [], "eval_times": [], "opt_step_times": [],
            "peak_memory_mb": [],
        }
        start_epoch, global_step = 0, 0  # global_step: monotonic across epochs
        if ckpt is not None:
            tproblem.model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            hist.update(ckpt["hist"])
            # Checkpoints from before calibration was logged: pad, keep epochs aligned.
            for key in ("test_ece", "test_confidence"):
                hist[key] += [None] * (len(hist["test_losses"]) - len(hist[key]))
            start_epoch, global_step = ckpt["next_epoch"], ckpt["global_step"]
            print(f"Resuming from checkpoint {ckpt_path} at epoch {start_epoch}.")

        # Prepare local JSON output path (written regardless of MLflow)
        if not no_logs:
            run_folder_name, file_name = runner_utils.make_run_name(
                batch_size, num_epochs, learning_rate,
                lr_sched_epochs, lr_sched_factors, random_seed,
                lr_schedule_str=(None if lr_schedule["type"] in ("constant", "step")
                                 else lr_schedule_to_str(lr_schedule)),
                **optimizer_hyperparams)
            directory = os.path.join(output_dir, testproblem,
                                     self._optimizer_name, run_folder_name)
            os.makedirs(directory, exist_ok=True)

        # --- MLflow run name ---
        run_name = "{optimizer}__{problem}__{ts}".format(
            optimizer=self._optimizer_name,
            problem=testproblem,
            ts=datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S"),
        )

        def evaluate(data_loader, is_test=True):
            tproblem.model.eval()
            total_loss = 0.0
            total_acc = 0.0
            num_batches = 0
            has_accuracy = False
            if is_test:
                tproblem.start_calibration()

            with torch.no_grad():
                for batch in data_loader:
                    loss, accuracy = tproblem.get_batch_loss_and_accuracy(
                        batch, reduction='mean')
                    total_loss += loss.item()
                    if accuracy is not None:
                        has_accuracy = True
                        total_acc += accuracy.item()
                    num_batches += 1

            avg_loss = total_loss / max(num_batches, 1)
            avg_acc = (total_acc / max(num_batches, 1)) if has_accuracy else None
            if is_test:
                calibration = tproblem.stop_calibration() or {}
                hist["test_ece"].append(calibration.get("ece"))
                hist["test_confidence"].append(calibration.get("confidence"))

            label = "TEST:" if is_test else "TRAIN:"
            if avg_acc is not None:
                print("{0:s} loss {1:g}, acc {2:f}".format(label, avg_loss, avg_acc))
            else:
                print("{0:s} loss {1:g}".format(label, avg_loss))

            return avg_loss, avg_acc

        start_kwargs = {"run_id": resume_run_id} if resume_run_id else {"run_name": run_name}
        with mlflow.start_run(**start_kwargs):
            if resume_run_id:
                mlflow.set_tag("torchobs.resumed_at_epoch", start_epoch)
            else:
                # --- Log standard params ---
                mlflow.log_params({
                    "testproblem":       testproblem,
                    "optimizer":         self._optimizer_name,
                    "optimizer_class":   fingerprint["optimizer_class"],
                    "batch_size":        batch_size,
                    "num_epochs":        num_epochs,
                    "random_seed":       random_seed,
                    "learning_rate":     learning_rate,
                    "lr_sched_epochs":   json.dumps(lr_sched_epochs),
                    "lr_sched_factors":  json.dumps(lr_sched_factors),
                    "lr_schedule":       json.dumps(lr_schedule, sort_keys=True),
                    "train_log_interval": train_log_interval,
                    "num_workers":       num_workers,
                })

                # --- Log optimizer-specific HPs generically (prefixed hp_) ---
                for hp_name, hp_value in optimizer_hyperparams.items():
                    mlflow.log_param(f"hp_{hp_name}", json.dumps(hp_value))

                # --- Log problem-specific params (prefixed pp_) ---
                for pp_name, pp_value in (problem_params or {}).items():
                    mlflow.log_param(f"pp_{pp_name}", json.dumps(pp_value))

                # --- Log tags (indexed separately, fast to filter on) ---
                mlflow.set_tags({
                    "torchobs.testproblem":  testproblem,
                    "torchobs.optimizer":    self._optimizer_name,
                    "torchobs.device":       _device_name(device),
                    "torchobs.run_datetime": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%d %H:%M:%S UTC"),
                    **(run_tags or {}),
                })

            # --- Optional Weights & Biases run (mirrors the MLflow run) ---
            wb = WandbLogger(
                wandb_settings,
                name=f"{self._optimizer_name}__{testproblem}__s{random_seed}",
                default_group=experiment or "Default",
                tags=run_tags,
                run_id=ckpt.get("wandb_run_id") if ckpt else None,
                config={
                    "testproblem": testproblem,
                    "optimizer": self._optimizer_name,
                    "optimizer_class": fingerprint["optimizer_class"],
                    "batch_size": batch_size,
                    "num_epochs": num_epochs,
                    "random_seed": random_seed,
                    "learning_rate": learning_rate,
                    "lr_sched_epochs": json.dumps(lr_sched_epochs),
                    "lr_sched_factors": json.dumps(lr_sched_factors),
                    "lr_schedule": json.dumps(lr_schedule, sort_keys=True),
                    "num_workers": num_workers,
                    "device": _device_name(device),
                    "mlflow_run_id": mlflow.active_run().info.run_id,
                    "mlflow_experiment": experiment or "Default",
                    **flatten_config("hp_", optimizer_hyperparams),
                    **flatten_config("pp_", problem_params),
                },
            )

            step_timer = _StepTimer(device)
            diverged_epoch = None  # index of the first evaluation that is (or would be) NaN

            # --- Training loop (wandb run finished with exit code 1 on error) ---
            try:
                for epoch in range(start_epoch, num_epochs + 1):
                    print("********************************")
                    print("Evaluating after {0:d} of {1:d} epochs...".format(
                        epoch, num_epochs))

                    t_eval = time.perf_counter()
                    tproblem.reset_state()
                    train_loss, train_acc = evaluate(
                        tproblem.dataset.train_eval_loader, is_test=False)
                    hist["train_losses"].append(train_loss)
                    hist["train_accuracies"].append(train_acc)

                    tproblem.reset_state()
                    test_loss, test_acc = evaluate(
                        tproblem.dataset.test_loader, is_test=True)
                    hist["test_losses"].append(test_loss)
                    hist["test_accuracies"].append(test_acc)
                    hist["eval_times"].append(time.perf_counter() - t_eval)

                    print("********************************")

                    # --- Per-epoch metrics ---
                    epoch_metrics = {
                        "train_loss": train_loss,
                        "test_loss":  test_loss,
                    }
                    if train_acc is not None:
                        epoch_metrics["train_accuracy"] = train_acc
                    if test_acc is not None:
                        epoch_metrics["test_accuracy"] = test_acc
                    if hist["test_ece"][-1] is not None:
                        epoch_metrics["test_ece"] = hist["test_ece"][-1]
                        epoch_metrics["test_confidence"] = hist["test_confidence"][-1]
                    epoch_metrics["lr"] = scheduler.current_lr()
                    mlflow.log_metrics(epoch_metrics, step=epoch)
                    if model_base and runner_utils.is_new_best(
                            hist["test_accuracies"], hist["test_losses"]):
                        runner_utils.save_model(tproblem.model, model_base + "__best.pt")
                    wb.log({**epoch_metrics, "epoch": epoch}, step=global_step)

                    if stop_on_divergence and not (math.isfinite(train_loss)
                                                   and math.isfinite(test_loss)):
                        diverged_epoch = epoch
                        print(f"Loss is not finite after {epoch} epochs: stopping (diverged).")
                        break
                    if epoch == num_epochs:
                        break

                    # Reseed every epoch from (seed, epoch): the data order and
                    # augmentation do not depend on how many random numbers the
                    # optimizer drew, and a resumed run continues exactly.
                    _seed_everything(random_seed * 1_000_003 + epoch + 1)
                    tproblem.reset_state()
                    tproblem.model.train()
                    step_count = 0
                    _synchronize(device)
                    t_epoch = time.perf_counter()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)
                    step_timer.start_epoch()

                    for batch in tproblem.dataset.train_loader:
                        losses, accuracy = tproblem.get_batch_loss_and_accuracy(
                            batch, reduction='none')
                        loss = losses.mean()

                        opt.zero_grad()
                        loss.backward()
                        scheduler.before_step()
                        step_timer.before()
                        opt.step()
                        step_timer.after()
                        scheduler.after_step()

                        if step_count % train_log_interval == 0:
                            loss_value = loss.item()
                            hist["minibatch_train_losses"].append(loss_value)
                            mlflow.log_metric("minibatch_train_loss", loss_value,
                                              step=global_step)
                            wb.log({"minibatch_train_loss": loss_value,
                                    "minibatch_lr": scheduler.current_lr()}, step=global_step)
                            wb.log_optimizer_histograms(opt, step=global_step)
                            if print_train_iter:
                                print("Epoch {0:d}, step {1:d}: loss {2:g}".format(
                                    epoch, step_count, loss_value))
                            if stop_on_divergence and not math.isfinite(loss_value):
                                diverged_epoch = epoch + 1
                                print(f"Minibatch loss is not finite in epoch {epoch + 1}: "
                                      "stopping (diverged).")
                                break

                        step_count += 1
                        global_step += 1
                    scheduler.end_epoch()

                    # --- Cost metrics of this training epoch ---
                    _synchronize(device)
                    epoch_time = time.perf_counter() - t_epoch
                    step_time = step_timer.end_epoch()
                    peak_mb = (torch.cuda.max_memory_allocated(device) / 2**20
                               if device.type == "cuda" else None)
                    hist["epoch_times"].append(epoch_time)
                    hist["opt_step_times"].append(step_time)
                    hist["peak_memory_mb"].append(peak_mb)
                    cost_metrics = {"epoch_time": epoch_time}
                    if step_time is not None:
                        cost_metrics["opt_step_time"] = step_time
                    if peak_mb is not None:
                        cost_metrics["peak_memory_mb"] = peak_mb
                    mlflow.log_metrics(cost_metrics, step=epoch + 1)
                    wb.log({**cost_metrics, "epoch": epoch + 1}, step=global_step)

                    if diverged_epoch is not None:
                        break
                    if ckpt_path:
                        runner_utils.save_checkpoint(ckpt_path, {
                            "fingerprint": fingerprint,
                            "next_epoch": epoch + 1,
                            "global_step": global_step,
                            "model": tproblem.model.state_dict(),
                            "optimizer": opt.state_dict(),
                            "scheduler": scheduler.state_dict(),
                            "hist": hist,
                            "mlflow_run_id": mlflow.active_run().info.run_id,
                            "wandb_run_id": wb.run_id,
                        })
            except BaseException:
                wb.finish(exit_code=1)
                raise

            if model_base and diverged_epoch is None:
                runner_utils.save_model(tproblem.model, model_base + "__final.pt")

            # A diverged run keeps full-length curves: the missing epochs are NaN.
            if diverged_epoch is not None:
                has_acc = any(a is not None for a in hist["test_accuracies"])
                while len(hist["test_losses"]) < num_epochs + 1:
                    hist["train_losses"].append(float("nan"))
                    hist["test_losses"].append(float("nan"))
                    hist["train_accuracies"].append(float("nan") if has_acc else None)
                    hist["test_accuracies"].append(float("nan") if has_acc else None)
                    hist["test_ece"].append(None)
                    hist["test_confidence"].append(None)

            test_losses = hist["test_losses"]
            test_accuracies = hist["test_accuracies"]

            # --- Summary metrics (no step — directly queryable in search_runs) ---
            # "best" ignores NaN epochs; "final" is NaN for a diverged run.
            finite_losses = [v for v in test_losses if math.isfinite(v)]
            accs = [a for a in test_accuracies if a is not None]
            finite_accs = [a for a in accs if math.isfinite(a)]
            summary_metrics = {
                "final_test_loss": test_losses[-1],
                "best_test_loss":  min(finite_losses) if finite_losses else float("nan"),
            }
            if accs:
                summary_metrics["final_test_accuracy"] = accs[-1]
                summary_metrics["best_test_accuracy"] = (
                    max(finite_accs) if finite_accs else float("nan"))
            eces = hist["test_ece"]
            if any(v is not None for v in eces):
                if eces[-1] is not None:
                    summary_metrics["final_test_ece"] = eces[-1]
                if finite_accs:  # ECE of the best-accuracy epoch (best-checkpoint protocol)
                    i_best = max((i for i, a in enumerate(test_accuracies)
                                  if a is not None and math.isfinite(a)),
                                 key=lambda i: test_accuracies[i])
                    if eces[i_best] is not None:
                        summary_metrics["best_accuracy_test_ece"] = eces[i_best]
            summary_metrics.update(_cost_summary(hist, global_step, opt))
            summary_metrics["diverged"] = float(diverged_epoch is not None)
            mlflow.log_metrics(summary_metrics)
            mlflow.set_tags({
                "torchobs.status": "diverged" if diverged_epoch is not None else "finished",
                **({"torchobs.diverged_epoch": diverged_epoch}
                   if diverged_epoch is not None else {}),
            })
            wb.summary(summary_metrics)
            wb.finish(exit_code=0)

            # --- Build output dict (same format as before) ---
            output = {
                "train_losses":           hist["train_losses"],
                "test_losses":            test_losses,
                "minibatch_train_losses": hist["minibatch_train_losses"],
            }
            if hist["train_accuracies"] and hist["train_accuracies"][0] is not None:
                output["train_accuracies"] = hist["train_accuracies"]
                output["test_accuracies"]  = test_accuracies
            if any(v is not None for v in hist["test_ece"]):
                output["test_ece"]        = hist["test_ece"]
                output["test_confidence"] = hist["test_confidence"]

            output["optimizer"]          = self._optimizer_name
            output["optimizer_class"]    = fingerprint["optimizer_class"]
            output["testproblem"]        = testproblem
            output["batch_size"]         = batch_size
            output["num_epochs"]         = num_epochs
            output["learning_rate"]      = learning_rate
            output["lr_sched_epochs"]    = lr_sched_epochs
            output["lr_sched_factors"]   = lr_sched_factors
            output["lr_schedule"]        = lr_schedule
            output["random_seed"]        = random_seed
            output["train_log_interval"] = train_log_interval
            output["hyperparams"]        = optimizer_hyperparams
            output["problem_params"]     = problem_params or {}
            output["num_workers"]        = num_workers
            output["device"]             = _device_name(device)
            output["diverged"]           = diverged_epoch is not None
            output["diverged_epoch"]     = diverged_epoch
            for key in ("epoch_times", "eval_times", "opt_step_times", "peak_memory_mb"):
                output[key] = hist[key]
            output["cost"] = {k: v for k, v in summary_metrics.items()
                              if k in _COST_KEYS}

            # Log full time-series as artifact (single file, faster to load than
            # N get_metric_history() calls when building HTML reports)
            mlflow.log_dict(output, "run_data.json")

        if ckpt_path and os.path.exists(ckpt_path):
            os.remove(ckpt_path)

        # --- Local JSON file (backward compat, unchanged format) ---
        if not no_logs:
            output_path = os.path.join(directory, file_name + ".json")
            with open(output_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"\nResults saved to: {output_path}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_COST_KEYS = ("train_time_s", "eval_time_s", "opt_step_time_s", "opt_step_ms",
              "peak_memory_mb", "optimizer_state_mb", "num_params")


def _seed_everything(seed):
    """Seed Python, NumPy and torch (CPU and all accelerators)."""
    seed = int(seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA / MPS generators


def _synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return device.type


class _StepTimer:
    """Time spent in ``optimizer.step()`` per epoch.

    CUDA: events around each step, read once per epoch (no per-step sync).
    CPU: wall-clock. MPS: not measured (it would need a sync every step).
    """

    def __init__(self, device):
        self.kind = device.type if device.type in ("cuda", "cpu") else None
        self._pairs, self._total, self._t0 = [], 0.0, None

    def start_epoch(self):
        self._pairs, self._total = [], 0.0

    def before(self):
        if self.kind == "cuda":
            self._t0 = torch.cuda.Event(enable_timing=True)
            self._t0.record()
        elif self.kind == "cpu":
            self._t0 = time.perf_counter()

    def after(self):
        if self.kind == "cuda":
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._pairs.append((self._t0, end))
        elif self.kind == "cpu":
            self._total += time.perf_counter() - self._t0

    def end_epoch(self):
        """Seconds spent in optimizer steps this epoch (None if not measured)."""
        if self.kind == "cuda":
            torch.cuda.synchronize()
            return sum(s.elapsed_time(e) for s, e in self._pairs) / 1000.0
        if self.kind == "cpu":
            return self._total
        return None


def _optimizer_state_mb(opt):
    total = 0
    for state in opt.state.values():
        for v in state.values():
            if torch.is_tensor(v):
                total += v.numel() * v.element_size()
    return total / 2**20


def _cost_summary(hist, global_step, opt):
    """Run-level cost metrics. Wall-clock numbers are only meaningful for
    comparing optimizers when runs do not share the device with other jobs."""
    out = {
        "train_time_s": float(sum(hist["epoch_times"])),
        "eval_time_s": float(sum(hist["eval_times"])),
        "optimizer_state_mb": _optimizer_state_mb(opt),
        "num_params": float(sum(p.numel() for g in opt.param_groups for p in g["params"])),
    }
    step_times = [t for t in hist["opt_step_times"] if t is not None]
    if step_times and global_step:
        out["opt_step_time_s"] = float(sum(step_times))
        out["opt_step_ms"] = 1000.0 * sum(step_times) / global_step
    peaks = [m for m in hist["peak_memory_mb"] if m is not None]
    if peaks:
        out["peak_memory_mb"] = float(max(peaks))
    return out

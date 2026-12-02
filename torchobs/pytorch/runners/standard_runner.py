"""Module implementing StandardRunner for PyTorch."""

from __future__ import print_function

import os
import json
import importlib
from datetime import datetime, timezone

import torch
import numpy as np
import mlflow
import mlflow.tracking

from .. import config
from .. import testproblems
from . import runner_utils


class StandardRunner(object):
    """Provides functionality to run optimizers on TorchOBS testproblems including
    the logging of important performance metrics.

    This runner handles the complete training workflow:
    1. Parsing command-line arguments
    2. Setting up the test problem (dataset + model)
    3. Creating and configuring the optimizer
    4. Training loop with periodic evaluation
    5. Learning rate scheduling
    6. Metric logging — per-epoch and summary metrics logged to MLflow;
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

    Example:
        >>> import torch.optim as optim
        >>> optimizer_class = optim.SGD
        >>> hyperparams = [
                {"name": "momentum", "type": float},
                {"name": "nesterov", "type": bool, "default": False}]
        >>> runner = StandardRunner(optimizer_class, hyperparams)
    """

    def __init__(self, optimizer_class, hyperparams):
        self._optimizer_class = optimizer_class
        self._optimizer_name = optimizer_class.__name__
        self._hyperparams = hyperparams

    def run(self,
            testproblem,
            batch_size,
            num_epochs,
            learning_rate,
            lr_sched_epochs=None,
            lr_sched_factors=None,
            random_seed=42,
            data_dir=None,
            output_dir="results",
            train_log_interval=10,
            print_train_iter=False,
            no_logs=False,
            experiment=None,
            run_tags=None,
            problem_params=None,
            **optimizer_hyperparams):
        """Runs a given optimizer on a TorchOBS testproblem.

        Args:
            testproblem (str): Name of a TorchOBS test problem.
            batch_size (int): The mini-batch size to use.
            num_epochs (int): The number of epochs to train.
            learning_rate (float): The learning rate to use.
            lr_sched_epochs (list): Epoch numbers marking learning rate changes.
            lr_sched_factors (list): Factors by which to change the learning rate.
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
            random_seed=random_seed,
            data_dir=data_dir,
            output_dir=output_dir,
            train_log_interval=train_log_interval,
            print_train_iter=print_train_iter,
            no_logs=no_logs,
            experiment=experiment,
            run_tags=run_tags,
            problem_params=problem_params or {},
            **optimizer_hyperparams,
        )

    def _run(self, testproblem, batch_size, num_epochs,
             learning_rate, lr_sched_epochs, lr_sched_factors, random_seed,
             data_dir, output_dir, train_log_interval, print_train_iter,
             no_logs, experiment=None, run_tags=None, problem_params=None,
             **optimizer_hyperparams):
        """Performs the actual run, given all the arguments.

        Args:
            testproblem (str): Name of the test problem.
            batch_size (int): Batch size.
            num_epochs (int): Number of epochs to train.
            learning_rate (float): Initial learning rate.
            lr_sched_epochs (list): Epochs at which to change learning rate.
            lr_sched_factors (list): Factors by which to change learning rate.
            random_seed (int): Random seed.
            data_dir (str): Data directory path.
            output_dir (str): Output directory path.
            train_log_interval (int): Logging interval.
            print_train_iter (bool): Whether to print training iterations.
            no_logs (bool): Whether to skip saving local JSON files.
            experiment (str): MLflow experiment name. None → "Default".
            run_tags (dict): Extra key/value tags for the MLflow run.
            problem_params (dict): Extra keyword arguments forwarded to the
                test problem constructor. Defaults to {}.
            **optimizer_hyperparams: Additional optimizer hyperparameters.
        """

        if data_dir is not None:
            config.set_data_dir(data_dir)

        # Reproducibility
        torch.manual_seed(random_seed)
        np.random.seed(random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(random_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # Load test problem
        try:
            testproblem_mod = importlib.import_module(testproblem)
            testproblem_cls = getattr(testproblem_mod, testproblem)
            print("Loading local testproblem.")
        except Exception:
            testproblem_cls = getattr(testproblems, testproblem)

        tproblem = testproblem_cls(batch_size, **(problem_params or {}))
        tproblem.set_up()

        device = tproblem.device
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

        lr_schedule = runner_utils.make_lr_schedule(
            learning_rate, lr_sched_epochs, lr_sched_factors)

        # Prepare local JSON output path (written regardless of MLflow)
        if not no_logs:
            run_folder_name, file_name = runner_utils.make_run_name(
                batch_size, num_epochs, learning_rate,
                lr_sched_epochs, lr_sched_factors, random_seed,
                **optimizer_hyperparams)
            directory = os.path.join(output_dir, testproblem,
                                     self._optimizer_name, run_folder_name)
            os.makedirs(directory, exist_ok=True)

        # --- MLflow setup ---
        mlflow.set_experiment(experiment or "Default")
        run_name = "{optimizer}__{problem}__{ts}".format(
            optimizer=self._optimizer_name,
            problem=testproblem,
            ts=datetime.now(timezone.utc).strftime("%Y-%m-%d-%H-%M-%S"),
        )

        # Metric accumulators
        train_losses = []
        test_losses = []
        minibatch_train_losses = []
        train_accuracies = []
        test_accuracies = []

        def evaluate(data_loader, is_test=True):
            tproblem.model.eval()
            total_loss = 0.0
            total_acc = 0.0
            num_batches = 0
            has_accuracy = False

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

            label = "TEST:" if is_test else "TRAIN:"
            if avg_acc is not None:
                print("{0:s} loss {1:g}, acc {2:f}".format(label, avg_loss, avg_acc))
            else:
                print("{0:s} loss {1:g}".format(label, avg_loss))

            return avg_loss, avg_acc

        with mlflow.start_run(run_name=run_name):
            # --- Log standard params ---
            mlflow.log_params({
                "testproblem":       testproblem,
                "optimizer":         self._optimizer_name,
                "batch_size":        batch_size,
                "num_epochs":        num_epochs,
                "random_seed":       random_seed,
                "learning_rate":     learning_rate,
                "lr_sched_epochs":   json.dumps(lr_sched_epochs),
                "lr_sched_factors":  json.dumps(lr_sched_factors),
                "train_log_interval": train_log_interval,
            })

            # --- Log optimizer-specific HPs generically (prefixed hp_) ---
            # optimizer_hyperparams may be empty or contain any keys —
            # no assumptions about which params exist.
            for hp_name, hp_value in optimizer_hyperparams.items():
                mlflow.log_param(f"hp_{hp_name}", json.dumps(hp_value))

            # --- Log problem-specific params (prefixed pp_) ---
            for pp_name, pp_value in (problem_params or {}).items():
                mlflow.log_param(f"pp_{pp_name}", json.dumps(pp_value))

            # --- Log tags (indexed separately, fast to filter on) ---
            mlflow.set_tags({
                "torchobs.testproblem":  testproblem,
                "torchobs.optimizer":    self._optimizer_name,
                "torchobs.run_datetime": datetime.now(timezone.utc).strftime(
                    "%Y-%m-%d %H:%M:%S UTC"),
                **(run_tags or {}),
            })

            global_step = 0  # monotonic step counter across all epochs

            # --- Training loop ---
            for epoch in range(num_epochs + 1):
                print("********************************")
                print("Evaluating after {0:d} of {1:d} epochs...".format(
                    epoch, num_epochs))

                tproblem.reset_state()
                train_loss, train_acc = evaluate(
                    tproblem.dataset.train_eval_loader, is_test=False)
                train_losses.append(train_loss)
                train_accuracies.append(train_acc)

                tproblem.reset_state()
                test_loss, test_acc = evaluate(
                    tproblem.dataset.test_loader, is_test=True)
                test_losses.append(test_loss)
                test_accuracies.append(test_acc)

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
                mlflow.log_metrics(epoch_metrics, step=epoch)

                if epoch == num_epochs:
                    break

                # LR schedule
                if epoch in lr_schedule:
                    new_lr = lr_schedule[epoch]
                    for param_group in opt.param_groups:
                        param_group['lr'] = new_lr
                    print("Setting learning rate to {0:f}".format(new_lr))

                tproblem.reset_state()
                tproblem.model.train()
                step_count = 0

                for batch in tproblem.dataset.train_loader:
                    losses, accuracy = tproblem.get_batch_loss_and_accuracy(
                        batch, reduction='none')
                    loss = losses.mean()

                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                    if step_count % train_log_interval == 0:
                        minibatch_train_losses.append(loss.item())
                        mlflow.log_metric("minibatch_train_loss", loss.item(),
                                          step=global_step)
                        if print_train_iter:
                            print("Epoch {0:d}, step {1:d}: loss {2:g}".format(
                                epoch, step_count, loss.item()))

                    step_count += 1
                    global_step += 1

            # --- Summary metrics (no step — directly queryable in search_runs) ---
            valid_test_accs = [a for a in test_accuracies if a is not None]
            summary_metrics = {
                "final_test_loss": test_losses[-1],
                "best_test_loss":  min(test_losses),
            }
            if valid_test_accs:
                summary_metrics["final_test_accuracy"] = valid_test_accs[-1]
                summary_metrics["best_test_accuracy"]  = max(valid_test_accs)
            mlflow.log_metrics(summary_metrics)

            # --- Build output dict (same format as before) ---
            output = {
                "train_losses":           train_losses,
                "test_losses":            test_losses,
                "minibatch_train_losses": minibatch_train_losses,
            }
            if train_accuracies and train_accuracies[0] is not None:
                output["train_accuracies"] = train_accuracies
                output["test_accuracies"]  = test_accuracies

            output["optimizer"]          = self._optimizer_name
            output["testproblem"]        = testproblem
            output["batch_size"]         = batch_size
            output["num_epochs"]         = num_epochs
            output["learning_rate"]      = learning_rate
            output["lr_sched_epochs"]    = lr_sched_epochs
            output["lr_sched_factors"]   = lr_sched_factors
            output["random_seed"]        = random_seed
            output["train_log_interval"] = train_log_interval
            output["hyperparams"]        = optimizer_hyperparams

            # Log full time-series as artifact (single file, faster to load than
            # N get_metric_history() calls when building HTML reports)
            mlflow.log_dict(output, "run_data.json")

        # --- Local JSON file (backward compat, unchanged format) ---
        if not no_logs:
            output_path = os.path.join(directory, file_name + ".json")
            with open(output_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"\nResults saved to: {output_path}")

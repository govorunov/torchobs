"""Optional Weights & Biases logging for TorchOBS runs (alongside MLflow).

Enabled through the benchmark config::

    global:
      wandb:
        enabled: true
        project: my-project      # required when enabled
        entity: my-team          # optional (default: your wandb default entity)
        mode: online             # online | offline | disabled
        group: null              # default: the MLflow experiment name
        log_histograms: true     # log 1-D tensors named *_hist in optimizer param groups (bins over [0, 1])

or ``torchobs benchmark ... --wandb --wandb-project my-project``.

Authentication follows wandb's usual rules (``wandb login`` or the
``WANDB_API_KEY`` environment variable). If wandb is not installed or cannot
start, a warning is printed and the run continues with MLflow only.
"""

from __future__ import annotations

import json
import warnings
from typing import Any, Dict, Optional


class WandbLogger:
    """Thin wrapper around a wandb run; every method is a no-op when disabled."""

    def __init__(self, settings: Optional[Dict[str, Any]], *, name: str,
                 config: Dict[str, Any], tags: Optional[Dict[str, Any]] = None,
                 default_group: Optional[str] = None, run_id: Optional[str] = None):
        self.run = None
        self.log_histograms = False
        settings = dict(settings or {})
        if not settings.get("enabled", False) or settings.get("mode") == "disabled":
            return
        try:
            import wandb
        except ImportError:
            warnings.warn("wandb logging requested but wandb is not installed "
                          "(pip install 'torchobs[wandb]'); continuing without it.")
            return
        self._wandb = wandb
        self.log_histograms = bool(settings.get("log_histograms", True))
        tag_list = [f"{k}={v}" if v not in (True, "true") else str(k)
                    for k, v in (tags or {}).items()]
        try:
            self.run = wandb.init(
                project=settings.get("project"),
                entity=settings.get("entity"),
                mode=settings.get("mode", "online"),
                group=settings.get("group") or default_group,
                job_type=config.get("testproblem"),
                name=name,
                tags=tag_list or None,
                config=config,
                reinit="finish_previous",
                **({"id": run_id, "resume": "allow"} if run_id else {}),
            )
        except Exception as e:  # noqa: BLE001 - never break a benchmark over logging
            warnings.warn(f"wandb.init failed ({e}); continuing without wandb.")
            self.run = None
            return
        self.run.define_metric("epoch")
        for key in ("train_loss", "test_loss", "train_accuracy", "test_accuracy", "lr",
                    "epoch_time", "opt_step_time", "peak_memory_mb"):
            self.run.define_metric(key, step_metric="epoch")

    @property
    def run_id(self) -> Optional[str]:
        return self.run.id if self.run is not None else None

    @property
    def enabled(self) -> bool:
        return self.run is not None

    def log(self, metrics: Dict[str, Any], step: int) -> None:
        if self.run is not None:
            self.run.log(metrics, step=step)

    def log_optimizer_histograms(self, optimizer, step: int) -> None:
        """Log 1-D tensors stored as ``<name>_hist`` in optimizer param groups."""
        if self.run is None or not self.log_histograms:
            return
        import torch
        payload = {}
        for i, group in enumerate(optimizer.param_groups):
            for key, value in group.items():
                if key.endswith("_hist") and isinstance(value, torch.Tensor) and value.ndim == 1:
                    counts = value.detach().float().cpu().numpy()
                    bins = [j / len(counts) for j in range(len(counts) + 1)]
                    payload[f"optimizer/{key}/group{i}"] = self._wandb.Histogram(
                        np_histogram=(counts, bins))
        if payload:
            self.run.log(payload, step=step)

    def summary(self, metrics: Dict[str, Any]) -> None:
        if self.run is not None:
            for k, v in metrics.items():
                self.run.summary[k] = v

    def finish(self, exit_code: int = 0) -> None:
        if self.run is not None:
            self.run.finish(exit_code=exit_code)
            self.run = None


def flatten_config(prefix: str, values: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``{"lr": 1}`` -> ``{"<prefix>lr": 1}``, JSON-encoding non-scalar values."""
    out = {}
    for k, v in (values or {}).items():
        out[f"{prefix}{k}"] = v if isinstance(v, (int, float, str, bool, type(None))) \
            else json.dumps(v)
    return out

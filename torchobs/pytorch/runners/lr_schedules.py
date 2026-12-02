"""Learning-rate schedules for TorchOBS runs.

A schedule is a dict (from the benchmark YAML, ``lr_schedule:``) turned into a
multiplier of each parameter group's initial learning rate. Multipliers are
applied **every optimizer step**, so warmup and smooth decays are exact, and
param groups with different learning rates keep their ratios.

Schedule types (``type``):

``constant`` (default when no schedule is given)
    multiplier 1.
``step``
    piecewise constant: ``epochs: [e1, e2, ...]`` and ``factors: [f1, f2, ...]``;
    from the start of epoch ``e_i`` the lr is ``f_i * lr`` (factors are absolute
    multipliers of the base lr, as in the original DeepOBS). A dict with only
    ``epochs``/``factors`` (the legacy format) is a step schedule.
``cosine``
    cosine decay from 1 to ``min_factor`` (default 0) over the training run
    after warmup.
``linear``
    linear decay from 1 to ``min_factor`` (default 0) after warmup.
``exponential``
    multiplier ``gamma ** epoch`` with fractional epochs (smooth), e.g.
    ``gamma: 0.95``.
``torch``
    any ``torch.optim.lr_scheduler`` class: ``class`` (import path or a name in
    ``torch.optim.lr_scheduler``), ``kwargs`` and ``interval`` (``step`` or
    ``epoch``, default ``step``). String kwargs ``"{total_steps}"``,
    ``"{steps_per_epoch}"`` and ``"{num_epochs}"`` are substituted, e.g.
    ``OneCycleLR`` with ``max_lr`` and ``total_steps: "{total_steps}"``.

Warmup (all types except ``torch``): ``warmup_epochs`` (float) or
``warmup_steps`` (int); the multiplier rises linearly from
``warmup_start_factor`` (default 0) to the schedule's value. Decays (``cosine``,
``linear``) start after the warmup.

Examples::

    lr_schedule: {type: cosine, warmup_epochs: 1, min_factor: 0.01}
    lr_schedule: {epochs: [30, 40], factors: [0.1, 0.01]}          # legacy step
    lr_schedule: {type: torch, class: OneCycleLR,
                  kwargs: {max_lr: 0.01, total_steps: "{total_steps}"}}
"""

from __future__ import annotations

import bisect
import importlib
import json
import math
from typing import Any, Dict, Optional

import torch

SCHEDULE_TYPES = ("constant", "step", "cosine", "linear", "exponential", "torch")


def normalize_lr_schedule(spec: Optional[Dict[str, Any]] = None,
                          lr_sched_epochs=None, lr_sched_factors=None) -> Dict[str, Any]:
    """Validate a schedule spec and fill in its type.

    ``spec=None`` falls back to the legacy ``lr_sched_epochs``/``lr_sched_factors``
    arguments, and to a constant schedule if those are empty too.
    """
    if not spec:
        if lr_sched_epochs or lr_sched_factors:
            spec = {"epochs": lr_sched_epochs, "factors": lr_sched_factors}
        else:
            return {"type": "constant"}
    spec = dict(spec)
    kind = spec.setdefault("type", "step" if "epochs" in spec else "constant")
    if kind not in SCHEDULE_TYPES:
        raise ValueError(f"Unknown lr_schedule type {kind!r}; use one of {SCHEDULE_TYPES}")
    if kind == "step":
        epochs, factors = spec.get("epochs"), spec.get("factors")
        if not isinstance(epochs, list) or not isinstance(factors, list) or len(epochs) != len(factors):
            raise ValueError("step lr_schedule needs lists 'epochs' and 'factors' of equal length")
        order = sorted(range(len(epochs)), key=lambda i: epochs[i])
        spec["epochs"] = [int(epochs[i]) for i in order]
        spec["factors"] = [float(factors[i]) for i in order]
    if "warmup_epochs" in spec and "warmup_steps" in spec:
        raise ValueError("Give either warmup_epochs or warmup_steps, not both")
    if kind == "torch":
        if "class" not in spec:
            raise ValueError("torch lr_schedule needs 'class'")
        if "warmup_epochs" in spec or "warmup_steps" in spec:
            raise ValueError("Warmup is not supported with type: torch (use SequentialLR)")
        if spec.setdefault("interval", "step") not in ("step", "epoch"):
            raise ValueError("torch lr_schedule interval must be 'step' or 'epoch'")
    return spec


def lr_schedule_to_str(spec: Dict[str, Any]) -> str:
    """Compact, filename-safe description (used in run folder names)."""
    kind = spec.get("type", "constant")
    parts = [kind]
    if kind == "step":
        parts += [f"{e}x{f:g}" for e, f in zip(spec["epochs"], spec["factors"])]
    elif kind == "torch":
        parts.append(str(spec["class"]).rsplit(".", 1)[-1])
    for key in ("warmup_epochs", "warmup_steps", "min_factor", "gamma"):
        if key in spec:
            parts.append(f"{key.replace('_', '')}{spec[key]:g}")
    return "-".join(parts)


class LRScheduleRunner:
    """Applies a schedule to an optimizer, one call to :meth:`step` per update.

    Args:
        optimizer: The optimizer; each group's current ``lr`` is taken as its
            base learning rate.
        spec: A schedule spec (see module docstring), already normalized or not.
        num_epochs: Number of training epochs.
        steps_per_epoch: Optimizer steps per epoch (``len(train_loader)``).
    """

    def __init__(self, optimizer, spec: Optional[Dict[str, Any]], num_epochs: int,
                 steps_per_epoch: int):
        self.optimizer = optimizer
        self.spec = normalize_lr_schedule(spec)
        self.num_epochs = num_epochs
        self.steps_per_epoch = max(1, int(steps_per_epoch))
        self.total_steps = max(1, self.num_epochs * self.steps_per_epoch)
        self.base_lrs = [g["lr"] for g in optimizer.param_groups]
        self._torch = None
        if self.spec["type"] == "torch":
            self._torch = self._build_torch_scheduler()
        if "warmup_steps" in self.spec:
            self.warmup_steps = int(self.spec["warmup_steps"])
        else:
            self.warmup_steps = int(round(float(self.spec.get("warmup_epochs", 0)) * self.steps_per_epoch))
        self.global_step = 0
        if self._torch is None:
            self._apply(0)

    # -- multiplier -------------------------------------------------------------
    def multiplier(self, global_step: int) -> float:
        """Schedule multiplier before the update with index ``global_step``."""
        s = self.spec
        kind = s["type"]
        if kind == "step":
            epoch = global_step // self.steps_per_epoch
            i = bisect.bisect_right(s["epochs"], epoch) - 1
            value = 1.0 if i < 0 else s["factors"][i]
        elif kind in ("cosine", "linear"):
            span = max(1, self.total_steps - self.warmup_steps)
            progress = min(1.0, max(0.0, (global_step - self.warmup_steps) / span))
            lo = float(s.get("min_factor", 0.0))
            shape = 0.5 * (1 + math.cos(math.pi * progress)) if kind == "cosine" else 1 - progress
            value = lo + (1 - lo) * shape
        elif kind == "exponential":
            value = float(s["gamma"]) ** (global_step / self.steps_per_epoch)
        else:
            value = 1.0
        if self.warmup_steps > 0 and global_step < self.warmup_steps:
            start = float(s.get("warmup_start_factor", 0.0))
            value *= start + (1 - start) * (global_step + 1) / self.warmup_steps
        return value

    def _apply(self, global_step: int) -> None:
        m = self.multiplier(global_step)
        for group, base in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base * m

    # -- hooks called by the runner -----------------------------------------------
    def before_step(self) -> None:
        """Set the learning rate for the coming optimizer update."""
        if self._torch is None:
            self._apply(self.global_step)

    def after_step(self) -> None:
        self.global_step += 1
        if self._torch is not None and self.spec["interval"] == "step":
            self._torch.step()

    def end_epoch(self) -> None:
        if self._torch is not None and self.spec["interval"] == "epoch":
            self._torch.step()

    def current_lr(self) -> float:
        return self.optimizer.param_groups[0]["lr"]

    def state_dict(self) -> Dict[str, Any]:
        """Position in the schedule (for checkpoints)."""
        return {"global_step": self.global_step,
                "torch": self._torch.state_dict() if self._torch is not None else None}

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        self.global_step = int(state["global_step"])
        if self._torch is not None and state.get("torch") is not None:
            self._torch.load_state_dict(state["torch"])
        elif self._torch is None:
            self._apply(self.global_step)

    def _build_torch_scheduler(self):
        path = str(self.spec["class"])
        if "." in path:
            module, name = path.rsplit(".", 1)
            cls = getattr(importlib.import_module(module), name)
        else:
            cls = getattr(torch.optim.lr_scheduler, path)
        subs = {"total_steps": self.total_steps, "steps_per_epoch": self.steps_per_epoch,
                "num_epochs": self.num_epochs}
        kwargs = {}
        for k, v in (self.spec.get("kwargs") or {}).items():
            if isinstance(v, str) and v.startswith("{") and v.endswith("}") and v[1:-1] in subs:
                v = subs[v[1:-1]]
            kwargs[k] = v
        return cls(self.optimizer, **kwargs)


def lr_schedule_json(spec: Optional[Dict[str, Any]]) -> str:
    return json.dumps(normalize_lr_schedule(spec), sort_keys=True)

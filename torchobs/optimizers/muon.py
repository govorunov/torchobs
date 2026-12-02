"""Muon with an AdamW fallback, usable on every TorchOBS test problem.

Muon (Jordan et al., 2024, https://kellerjordan.github.io/posts/muon/) only
applies to the hidden weight matrices of a network. Embeddings, the output
layer, biases and normalization parameters must be trained by another
optimizer, usually AdamW. ``torch.optim.Muon`` accepts only 2D parameters, so it
cannot be dropped into a benchmark as is.

:class:`Muon` here is a single ``torch.optim.Optimizer`` that holds both kinds
of parameters:

- groups with ``use_muon=True``: Muon update (Nesterov momentum, Newton-Schulz
  orthogonalization). Parameters with more than 2 dims (convolution kernels)
  are flattened to ``(out_channels, -1)`` for the orthogonalization.
- groups with ``use_muon=False``: AdamW update.

Learning rate: by default (``adjust_lr_fn="match_rms_adamw"``) the Muon update
is rescaled by ``0.2 * sqrt(max(rows, cols))`` so its RMS matches a typical
AdamW update (Liu et al., 2025, "Muon is Scalable for LLM Training"). One
``lr`` and one ``weight_decay`` then serve both parts, with AdamW-like values
(e.g. lr=1e-3), which keeps the benchmark tuning comparable to AdamW.

The TorchOBS runner calls :meth:`Muon.param_groups_from_model` to split the
model's parameters; see :func:`split_muon_params` for the rule.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, List, Optional, Tuple

import torch
from torch import nn
from torch.optim.optimizer import Optimizer

NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)


def zeropower_via_newtonschulz5(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """Approximately orthogonalize a 2D matrix (quintic Newton-Schulz iteration).

    Reference: https://github.com/KellerJordan/Muon (same coefficients as
    ``torch.optim.Muon``). Runs in bfloat16 like the reference.
    """
    assert G.ndim == 2
    a, b, c = NS_COEFFICIENTS
    X = G.bfloat16()
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    X = X.div(X.norm().clamp(min=eps))
    for _ in range(steps):
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)  # b*A + c*A@A
        X = torch.addmm(X, B, X, beta=a)  # a*X + B@X
    if transposed:
        X = X.T
    return X


def _adjusted_lr(lr: float, adjust_lr_fn: Optional[str], shape: Tuple[int, int]) -> float:
    rows, cols = shape
    if adjust_lr_fn == "match_rms_adamw":
        return lr * 0.2 * math.sqrt(max(rows, cols))
    if adjust_lr_fn in (None, "original"):
        return lr * math.sqrt(max(1.0, rows / cols))
    raise ValueError(f"Unknown adjust_lr_fn: {adjust_lr_fn}")


def split_muon_params(model: nn.Module) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """Split a model's trainable parameters into (muon_params, adamw_params).

    Rule (the same for every test problem):

    - Muon: every parameter with ``ndim >= 2`` (linear, convolution and
      recurrent weight matrices) ...
    - ... except ``nn.Embedding`` weights and the weights of the *output layer*,
      defined as the last module (in registration order) that owns a parameter
      with ``ndim >= 2``. These go to AdamW, as in the Muon reference recipe.
    - AdamW: everything with ``ndim < 2`` (biases, normalization scales, ...).
    """
    owners = []  # (module, name, param) for direct parameters, registration order
    for module in model.modules():
        for name, p in module.named_parameters(recurse=False):
            if p.requires_grad:
                owners.append((module, name, p))

    matrix_modules = [m for m, _, p in owners if p.ndim >= 2]
    output_module = matrix_modules[-1] if matrix_modules else None

    muon, adamw, seen = [], [], set()
    for module, _, p in owners:
        if id(p) in seen:  # tied weights
            continue
        seen.add(id(p))
        is_matrix = p.ndim >= 2
        excluded = isinstance(module, nn.Embedding) or module is output_module
        (muon if is_matrix and not excluded else adamw).append(p)
    return muon, adamw


class Muon(Optimizer):
    """Muon for hidden weight matrices, AdamW for all other parameters.

    Args:
        params: Parameters or parameter groups. Each group may set
            ``use_muon``; groups without it are split per parameter
            (``ndim >= 2`` -> Muon). Prefer :meth:`param_groups_from_model`,
            which also keeps embeddings and the output layer on AdamW.
        lr: Learning rate shared by both parts (see ``adjust_lr_fn``).
        weight_decay: Decoupled weight decay for both parts
            (``p *= 1 - lr * weight_decay``).
        momentum: Muon momentum.
        nesterov: Use Nesterov momentum for Muon.
        ns_steps: Newton-Schulz iterations.
        adjust_lr_fn: ``"match_rms_adamw"`` (default) or ``"original"``
            (Keller Jordan's ``sqrt(max(1, rows/cols))`` scaling, which needs a
            much larger lr, ~0.02, than the AdamW part).
        adamw_betas: AdamW betas for the non-Muon parameters.
        adamw_eps: AdamW epsilon.
    """

    def __init__(
        self,
        params: Iterable,
        lr: float = 1e-3,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adjust_lr_fn: Optional[str] = "match_rms_adamw",
        adamw_betas: Tuple[float, float] = (0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum: {momentum}")
        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adjust_lr_fn=adjust_lr_fn,
            adamw_betas=tuple(adamw_betas),
            adamw_eps=adamw_eps,
        )
        super().__init__(_split_groups(params), defaults)

    @classmethod
    def param_groups_from_model(cls, model: nn.Module) -> List[dict]:
        """Parameter groups for ``model`` (hook used by the TorchOBS runner)."""
        muon, adamw = split_muon_params(model)
        groups = []
        if muon:
            groups.append({"params": muon, "use_muon": True})
        if adamw:
            groups.append({"params": adamw, "use_muon": False})
        return groups

    @torch.no_grad()
    def step(self, closure: Optional[Callable] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._muon_step(group)
            else:
                self._adamw_step(group)
        return loss

    def _muon_step(self, group: dict) -> None:
        lr, wd, mom = group["lr"], group["weight_decay"], group["momentum"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf = state["momentum_buffer"]
            buf.lerp_(grad, 1 - mom)
            update = grad.lerp(buf, mom) if group["nesterov"] else buf
            matrix = update.reshape(update.size(0), -1)
            ortho = zeropower_via_newtonschulz5(matrix, steps=group["ns_steps"])
            p.mul_(1 - lr * wd)
            p.add_(
                ortho.view_as(p).to(p.dtype),
                alpha=-_adjusted_lr(lr, group["adjust_lr_fn"], tuple(matrix.shape)),
            )

    def _adamw_step(self, group: dict) -> None:
        lr, wd = group["lr"], group["weight_decay"]
        beta1, beta2 = group["adamw_betas"]
        eps = group["adamw_eps"]
        for p in group["params"]:
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] += 1
            t = state["step"]
            exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
            exp_avg.lerp_(grad, 1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            bias1 = 1 - beta1**t
            bias2 = 1 - beta2**t
            denom = (exp_avg_sq / bias2).sqrt_().add_(eps)
            p.mul_(1 - lr * wd)
            p.addcdiv_(exp_avg, denom, value=-lr / bias1)


def _split_groups(params: Iterable) -> List[dict]:
    """Normalize params into groups that all carry ``use_muon``."""
    params = list(params)
    if not params:
        raise ValueError("Optimizer got an empty parameter list")
    if not isinstance(params[0], dict):
        params = [{"params": params}]
    groups = []
    for g in params:
        g = dict(g)
        ps = list(g.pop("params"))
        if "use_muon" in g:
            groups.append({**g, "params": ps})
            continue
        muon = [p for p in ps if p.ndim >= 2]
        other = [p for p in ps if p.ndim < 2]
        if muon:
            groups.append({**g, "params": muon, "use_muon": True})
        if other:
            groups.append({**g, "params": other, "use_muon": False})
    return groups

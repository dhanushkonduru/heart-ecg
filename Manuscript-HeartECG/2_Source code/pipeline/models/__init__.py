"""Model construction, dispatched on the output head declared in the config.

Callers ask for a model for an adapter and get one whose output distribution
matches the domain's task. Everything downstream then talks to it only through
the likelihood interface — `model.nll(x, y)` and `model.train_loss(x, y)` —
so the unlearning objectives and both attacks are written once and would run
over a different output distribution without modification.
"""

from __future__ import annotations

from .device import pick_device

_HEADS = {"bernoulli"}


def build(adapter, n_features: int):
    head = str(adapter.cfg["model"].get("head", "bernoulli")).lower()
    if head not in _HEADS:
        raise ValueError(f"unknown model head {head!r}; expected one of "
                         f"{sorted(_HEADS)}")
    from .ecg_net import build as _build
    return _build(adapter, n_features)


__all__ = ["build", "pick_device"]

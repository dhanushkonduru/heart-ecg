"""Adversarial verification.

Two attacks decide whether a candidate model has erased the withdrawn owner's
knowledge or merely suppressed it. The distinction is invisible to loss and
accuracy, which is the whole reason this module exists.

  relearning_attack   briefly fine-tunes the candidate on a sample of the
                      withdrawn data and measures how much predictive
                      performance comes back. Compared against the oracle,
                      which never saw the data: recovery far above the
                      oracle's means the knowledge was hidden, not removed.

  membership_inference asks whether the withdrawn records can still be told
                      apart from records the model never saw, by prediction
                      error alone. Near chance means no residual footprint.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch

from adapters.base import Windows
from models import pick_device
from models.train import make_loader


@dataclass
class RelearnResult:
    error_start: float
    error_end: float
    error_reference: float
    recovered: float          # fraction of the gap to the original closed
    steps: int

    def summary(self) -> str:
        return (f"relearn: {self.error_start:.2f} -> {self.error_end:.2f} "
                f"(reference {self.error_reference:.2f}), "
                f"recovered {self.recovered * 100:.0f}%")


def relearning_attack(model, adapter, forget: Windows, reference_error: float,
                      steps: int = 60, lr: float = 5e-4,
                      sample_entities: int = 8,
                      seed: int = 42) -> RelearnResult:
    """Fine-tune briefly on a *sample* of the withdrawn data and see how much
    comes back.

    `reference_error` is the error the original, never-unlearned model
    achieved on this set — the ceiling of what could be recovered. Recovery
    is expressed as the fraction of the distance back to that ceiling.
    """
    rng = np.random.default_rng(seed)
    entities = np.unique(forget.entity_id)
    take = rng.choice(entities, size=min(sample_entities, len(entities)),
                      replace=False)
    attack_set = forget.for_entities(take)

    device = pick_device()
    work = copy.deepcopy(model).to(device)
    work.train()
    opt = torch.optim.Adam(work.parameters(), lr=lr)

    start = adapter.probe(work, forget)["error"]
    loader = make_loader(attack_set, 128, True, device)

    it, done = iter(loader), 0
    while done < steps:
        try:
            xb, yb = next(it)
        except StopIteration:
            it = iter(loader)
            continue
        xb, yb = xb.to(device), yb.to(device)
        loss = work.train_loss(xb, yb).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(work.parameters(), 1.0)
        opt.step()
        done += 1

    work.eval()
    end = adapter.probe(work, forget)["error"]

    gap = start - reference_error
    recovered = 0.0 if abs(gap) < 1e-9 else float((start - end) / gap)
    return RelearnResult(error_start=start, error_end=end,
                         error_reference=reference_error,
                         recovered=max(0.0, min(1.5, recovered)), steps=steps)


def _per_window_loss(model, w: Windows) -> np.ndarray:
    device = pick_device()
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(w), 1024):
            xb = torch.from_numpy(w.x[i:i + 1024]).to(device)
            yb = torch.from_numpy(w.y[i:i + 1024]).to(device)
            out.append(model.nll(xb, yb).cpu().numpy())
    return np.concatenate(out)


def auc_lower_loss_is_member(member: np.ndarray,
                             nonmember: np.ndarray) -> float:
    """Probability that a random member scores lower loss than a random
    non-member. 0.5 is indistinguishable."""
    lo, hi = np.asarray(member), np.asarray(nonmember)
    if len(lo) == 0 or len(hi) == 0:
        return float("nan")
    # rank-based, equivalent to Mann-Whitney U
    allv = np.concatenate([lo, hi])
    order = allv.argsort()
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(allv) + 1)
    r_member = ranks[:len(lo)].sum()
    u = r_member - len(lo) * (len(lo) + 1) / 2.0
    return float(1.0 - u / (len(lo) * len(hi)))


def membership_inference(model, forget: Windows, holdout: Windows) -> float:
    """AUC for distinguishing withdrawn records from never-seen records by
    prediction loss alone."""
    if len(forget) == 0 or len(holdout) == 0:
        return float("nan")
    n = min(len(forget), len(holdout), 4000)
    rng = np.random.default_rng(0)
    fi = rng.choice(len(forget), n, replace=False)
    hi = rng.choice(len(holdout), n, replace=False)
    m = _per_window_loss(model, forget.subset(fi))
    nm = _per_window_loss(model, holdout.subset(hi))
    return auc_lower_loss_is_member(m, nm)

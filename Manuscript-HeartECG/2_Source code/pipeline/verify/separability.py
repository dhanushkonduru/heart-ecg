"""Separability measure and feasibility signal.

Selective removal is only possible when the withdrawn owner's data is
distinguishable from everyone else's. If two owners contribute recordings from
one site, one machine and one patient population, the model has learned one
pattern supported by both, and no parameter update can reduce the influence of
one without damaging the other. The same holds, more sharply, for a single
patient against a population of thousands.

This module measures that in advance and raises a feasibility signal, so the
operator is told before a request is accepted that it cannot be discharged by
selective removal and that retraining from initialisation is required.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

from adapters.base import Windows


@dataclass
class SeparabilityResult:
    accuracy: float           # balanced accuracy
    majority_class: float     # chance level, 0.5 by construction
    lift: float               # balanced accuracy above chance
    separability: float       # normalised to [0, 1]
    feasible: bool
    threshold: float
    reliable: bool = True     # False when the forget set is too small to probe
    note: str = ""

    def summary(self) -> str:
        if not self.reliable:
            return f"separability NOT MEASURABLE — {self.note}"
        verdict = "FEASIBLE" if self.feasible else "NOT FEASIBLE"
        return (f"separability {self.separability:.3f} "
                f"(balanced accuracy {self.accuracy:.3f} vs chance "
                f"{self.majority_class:.3f})  ->  {verdict}")


def measure(adapter, forget: Windows, retain: Windows,
            threshold: float = 0.15, max_samples: int = 8000,
            seed: int = 0, min_units: int = 30) -> SeparabilityResult:
    """How distinguishable is the target set from the retained set?

    A linear probe on summary features. Deliberately weak: if even a linear
    model can separate the two, a deep network certainly has, and the
    knowledge is localisable. If a linear model cannot, that is a warning
    rather than a proof, which is why the signal is advisory.

    Which summary features is the domain's call — `adapter.separability_
    features`. Hardcoding the window mean here would silently report every
    partition of a zero-mean signal as inseparable.
    """
    # Validity floor. Below a handful of distinct records the estimate is not
    # measuring separability, and reporting a number anyway is worse than
    # reporting nothing.
    #
    # Measured on PTB-XL patients (experiments/patient_boundary.py): single
    # patients scored a mean 0.72-0.94 and 705 of 706 cleared this very
    # threshold — above the 0.437 that the whole four-hospital partition
    # scores. Separability that *falls* as the forget set grows is
    # backwards, and the inversion is the tell. With 4-40 forget windows
    # against ~17,000 retained ones, each fold carries 1-7 positives, so a
    # class-weighted probe (weight ~750 per positive) contorts to fit them
    # and balanced accuracy quantises to 0, 0.5 or 1. Two patients with three
    # recordings each scored 0.16 and 0.83 on the same instrument.
    #
    # So the probe cannot adjudicate a single-patient request. That does not
    # make such a request feasible — it makes it unmeasurable here, which is
    # the same practical answer the system already gives (refuse, retrain
    # instead) but reached honestly rather than by a number that happened to
    # land the right way.
    n_units = len(np.unique(forget.entity_id))
    if n_units < min_units:
        return SeparabilityResult(
            accuracy=float("nan"), majority_class=0.5, lift=float("nan"),
            separability=float("nan"), feasible=False, threshold=threshold,
            reliable=False,
            note=(f"forget set holds {n_units} record(s); at least "
                  f"{min_units} are needed for the probe to estimate "
                  f"separability. Not measurable, therefore not attempted."))

    xf = adapter.separability_features(forget)
    xr = adapter.separability_features(retain)
    X = np.concatenate([xf, xr])
    y = np.concatenate([np.ones(len(xf)), np.zeros(len(xr))])

    rng = np.random.default_rng(seed)
    if len(y) > max_samples:
        idx = rng.choice(len(y), max_samples, replace=False)
        X, y = X[idx], y[idx]

    X = StandardScaler().fit_transform(X)

    # Balanced accuracy under a class-weighted probe, not plain accuracy.
    # A withdrawing owner is a minority of the population — one site in four,
    # one hospital in a federation — so an unweighted probe minimises loss by
    # predicting "retained" for everything, scores exactly the majority rate,
    # and the normalised separability collapses to zero however distinct that
    # owner really is. Measured that way three of the four sites here scored
    # 0.00 while a class-weighted probe separated every one of them at AUC
    # 0.70-0.83. The artefact grows with the imbalance, which is to say it is
    # worst exactly when a request is most routine.
    acc = float(cross_val_score(
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        X, y, cv=3, scoring="balanced_accuracy").mean())
    chance = 0.5                      # balanced accuracy is chance-centred

    lift = acc - chance
    # Normalise: 0 at chance, 1 when perfectly separable.
    sep = float(max(0.0, min(1.0, lift / chance)))

    return SeparabilityResult(accuracy=acc, majority_class=chance,
                              lift=lift, separability=sep,
                              feasible=sep >= threshold, threshold=threshold,
                              reliable=True, note="")

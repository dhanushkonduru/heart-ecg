"""Two audits of *what the model learned to look at*, rather than how well it scores.

Both exist because a diagnostic network can reach a good likelihood by reading
something other than the physiology, and neither NLL nor AUROC will say so.

  1. `site_decodability` asks whether the site a recording came from can be
     read back out of the network's own internal representation. A model that
     encodes "this is a Ningbo trace" has a shortcut available: Ningbo carries
     12,670 sinus bradycardia labels and zero atrial fibrillation, so guessing
     the site and then guessing the site's base rate scores well without
     reading a single QRS complex. This is the machine counterpart of a
     clinician pattern-matching on where a trace came from instead of on the
     trace.

  2. `lead_plausibility` asks whether the evidence the network used for a
     diagnosis sits in the leads where that diagnosis is visible. Right bundle
     branch block shows in V1 and V2. A confident RBBB call driven by aVR is
     arithmetically fine and physiologically wrong, and it is exactly the kind
     of finding that survives every aggregate metric.

Neither audit is a gate. Both produce evidence a human reads, and the second
depends on a lead map that is a clinical policy decision, not a fact this file
is entitled to assert. See `config/lead_map.yaml`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from adapters.base import Windows
from models import pick_device
from verify.attribution import lead_ablation

LEAD_MAP = "config/lead_map.yaml"


# ------------------------------------------------------------ representation
def representation(model, x: np.ndarray, batch: int = 256) -> np.ndarray:
    """The pooled vector the classification head sees, one row per window.

    Taken from inside `forward` rather than from the logits: logits are only
    26 numbers already shaped by the label space, so a probe fitted on them
    would mostly rediscover the label distribution. The pooled representation
    is what the head was given to work with, and it is where a site signature
    would live if the network had learned one.
    """
    device = pick_device()
    model = model.to(device).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(device)
            h = model.blocks(model.stem(xb.transpose(1, 2)))
            pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
            out.append(pooled.cpu().numpy())
    return np.concatenate(out, axis=0)


@dataclass
class SiteDecodability:
    """How readable the contributing site is from the network's own features."""

    macro_balanced_accuracy: float
    chance: float
    per_owner_auc: dict[str, float] = field(default_factory=dict)
    n_train_windows: int = 0
    n_test_windows: int = 0
    seconds: float = 0.0

    @property
    def lift(self) -> float:
        return self.macro_balanced_accuracy - self.chance

    def row(self) -> dict:
        return {"macro_balanced_accuracy": round(self.macro_balanced_accuracy, 4),
                "chance": round(self.chance, 4),
                "lift": round(self.lift, 4),
                "per_owner_auc": {k: round(v, 4)
                                  for k, v in self.per_owner_auc.items()},
                "n_train_windows": self.n_train_windows,
                "n_test_windows": self.n_test_windows,
                "seconds": round(self.seconds, 2)}


def site_decodability(model, adapter, windows: Windows,
                      per_owner: int = 400, seed: int = 0,
                      test_fraction: float = 0.3) -> SiteDecodability:
    """Fit a linear probe from the model's representation to the owning site.

    The split is by *recording*, never by window. Four windows cut from one
    five-second trace share their morphology almost exactly, so a window-level
    split would let the probe memorise recordings and report a decodability
    that is really a leak. This is the same discipline the training split uses.

    A linear probe is deliberate. If a linear map recovers the site, the
    representation carries it explicitly; a deep probe finding it would leave
    open whether the probe had merely learned the task itself.
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)

    blocks = adapter.owners()
    train_ids, test_ids, label_of = [], [], {}
    for k, b in enumerate(blocks):
        ids = np.array(sorted(set(b.entity_ids) & set(windows.entity_id.tolist())))
        if len(ids) == 0:
            continue
        take = rng.permutation(ids)[:per_owner]
        cut = int(len(take) * (1.0 - test_fraction))
        train_ids.extend(take[:cut].tolist())
        test_ids.extend(take[cut:].tolist())
        for e in take:
            label_of[int(e)] = k

    def pack(ids):
        w = windows.for_entities(ids)
        y = np.array([label_of[int(e)] for e in w.entity_id])
        return w, y

    w_tr, y_tr = pack(train_ids)
    w_te, y_te = pack(test_ids)

    f_tr = representation(model, w_tr.x)
    f_te = representation(model, w_te.x)

    scaler = StandardScaler().fit(f_tr)
    # Class weighting for the same reason the separability probe needs it: an
    # unweighted fit on uneven owner counts optimises by predicting the
    # largest owner and reports the majority rate as if it were a finding.
    clf = LogisticRegression(max_iter=2000, class_weight="balanced",
                             multi_class="multinomial")
    clf.fit(scaler.transform(f_tr), y_tr)

    proba = clf.predict_proba(scaler.transform(f_te))
    pred = proba.argmax(axis=1)

    aucs = {}
    for k, b in enumerate(blocks):
        if k not in set(y_te.tolist()):
            continue
        try:
            aucs[b.owner] = float(roc_auc_score((y_te == k).astype(int),
                                                proba[:, k]))
        except ValueError:
            continue

    return SiteDecodability(
        macro_balanced_accuracy=float(balanced_accuracy_score(y_te, pred)),
        chance=1.0 / max(1, len(set(y_te.tolist()))),
        per_owner_auc=aucs,
        n_train_windows=len(y_tr), n_test_windows=len(y_te),
        seconds=time.perf_counter() - t0)


# ------------------------------------------------------- lead plausibility
@dataclass
class PlausibilityResult:
    """Whether confident calls rested on leads the finding is visible in."""

    n_examined: int
    n_plausible: int
    n_implausible: int
    per_code: dict[str, dict] = field(default_factory=dict)
    examples: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    @property
    def plausible_fraction(self) -> float:
        return self.n_plausible / self.n_examined if self.n_examined else float("nan")

    def row(self) -> dict:
        return {"n_examined": self.n_examined,
                "n_plausible": self.n_plausible,
                "n_implausible": self.n_implausible,
                "plausible_fraction": round(self.plausible_fraction, 4)
                if self.n_examined else None,
                "per_code": self.per_code,
                "examples": self.examples[:12],
                "seconds": round(self.seconds, 2)}


def load_lead_map(path: str = LEAD_MAP) -> dict:
    try:
        with open(path) as fh:
            return yaml.safe_load(fh) or {}
    except FileNotFoundError:
        return {}


def lead_plausibility(model, adapter, windows: Windows,
                      lead_map: dict | None = None,
                      threshold: float = 0.5, top_k: int = 2,
                      max_records: int = 240, seed: int = 0
                      ) -> PlausibilityResult:
    """Fraction of confident calls whose strongest evidence sits where it should.

    Restricted to diagnoses whose lead localisation is textbook and
    unambiguous, listed in the lead map. Rhythm findings and diffuse
    repolarisation changes are excluded, because "which lead should carry the
    evidence" has no single defensible answer for them and an audit that
    invents one would manufacture failures.

    A call counts as plausible when at least one of its `top_k` most
    influential leads, ranked by absolute attribution, appears in the expected
    set for that diagnosis.
    """
    t0 = time.perf_counter()
    cfg = lead_map if lead_map is not None else load_lead_map()
    expected = {k: set(v) for k, v in (cfg.get("expected_leads") or {}).items()}
    if not expected:
        return PlausibilityResult(0, 0, 0, seconds=time.perf_counter() - t0)

    names = adapter.class_names()
    device = pick_device()
    model = model.to(device).eval()

    rng = np.random.default_rng(seed)
    ids = np.unique(windows.entity_id)
    ids = rng.permutation(ids)[:max_records]

    per_code: dict[str, dict] = {}
    examples: list[dict] = []
    n_ok = n_bad = 0

    for eid in ids:
        idx = np.where(windows.entity_id == eid)[0]
        if len(idx) == 0:
            continue
        i = int(idx[0])
        with torch.no_grad():
            xb = torch.from_numpy(windows.x[i][None]).to(device)
            probs = torch.sigmoid(model(xb))[0].cpu().numpy()

        for c, name in enumerate(names):
            if name not in expected or probs[c] < threshold:
                continue
            rec = lead_ablation(model, adapter, windows.x[i], c)
            ranked = sorted(rec.top_channels(12),
                            key=lambda ch: -abs(ch.influence))[:top_k]
            leads = [adapter.active_channels[ch.channel] for ch in ranked]
            ok = bool(set(leads) & expected[name])

            slot = per_code.setdefault(name, {"examined": 0, "plausible": 0})
            slot["examined"] += 1
            slot["plausible"] += int(ok)
            n_ok += int(ok)
            n_bad += int(not ok)
            if not ok and len(examples) < 40:
                examples.append({"entity_id": int(eid), "code": name,
                                 "p": round(float(probs[c]), 4),
                                 "top_leads": leads,
                                 "expected": sorted(expected[name])})

    for slot in per_code.values():
        slot["fraction"] = round(slot["plausible"] / slot["examined"], 4) \
            if slot["examined"] else None

    return PlausibilityResult(n_examined=n_ok + n_bad, n_plausible=n_ok,
                              n_implausible=n_bad, per_code=per_code,
                              examples=examples,
                              seconds=time.perf_counter() - t0)

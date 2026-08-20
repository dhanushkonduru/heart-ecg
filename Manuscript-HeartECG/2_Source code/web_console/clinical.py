"""Scoped label unlearning, and the grounded assistant summary.

Two things live here because they share one constraint: neither may assert
anything the trained model did not already produce.
"""

from __future__ import annotations

import copy
import csv
import time

import numpy as np
import torch

from models import pick_device

# ------------------------------------------------------------------ taxonomy
_DX_PATH = "data/dx_mapping_scored.csv"


def load_taxonomy() -> dict[str, dict]:
    """Abbreviation -> full clinical term and SNOMED code.

    Read from the challenge's own scored-diagnosis mapping, so the expansion
    of "NSR" to "sinus rhythm" is the benchmark's wording and a SNOMED code
    the reviewer can look up, not a phrase invented here.
    """
    out: dict[str, dict] = {}
    try:
        with open(_DX_PATH) as fh:
            for row in csv.DictReader(fh):
                ab = (row.get("Abbreviation") or "").strip()
                if ab:
                    out[ab] = {"term": (row.get("Dx") or "").strip(),
                               "snomed": (row.get("SNOMEDCTCode") or "").strip()}
    except FileNotFoundError:
        pass
    return out


# ------------------------------------------------------------------ assistant
def assistant_summary(label: str, prob: float, leads: list[dict],
                      taxonomy: dict[str, dict], threshold: float = 0.5
                      ) -> dict:
    """One grounded sentence for one candidate diagnosis.

    GROUNDING RULE, and a deviation from the spec's worked example.

    The spec illustrates the desired output with "Sinus rhythm regular at
    ~485ms QRS interval, driven primarily by leads V3 and V1". The second
    clause is fine — lead attribution is real model output. The QRS interval
    is not: this model is a 26-way Bernoulli classifier over 2.5 s windows and
    never measures an interval, so a sentence stating one would be a new
    clinical claim invented by the presentation layer. That is the exact thing
    the spec's own rule forbids, so intervals are not generated.

    What a sentence may contain, all of it already on screen:
      * the diagnosis abbreviation expanded via the challenge's mapping,
      * the model's probability and whether it clears the decision threshold,
      * the leads that carried the most attribution weight, with direction.

    Adding a real interval measurement would mean adding a delineation model
    and validating it, which is a separate build, not a phrasing change.
    """
    meta = taxonomy.get(label, {})
    term = meta.get("term") or label
    ranked = sorted(leads, key=lambda l: -abs(l["influence"]))[:2]

    if prob >= threshold:
        stance = "supports"
        strength = ("high confidence" if prob >= 0.9 else
                    "moderate confidence" if prob >= 0.7 else "low confidence")
    else:
        stance = "does not support"
        strength = "below the 0.50 decision threshold"

    if ranked:
        drivers = " and ".join(
            f"{l['lead']} ({'+' if l['influence'] >= 0 else '−'}"
            f"{abs(l['influence']):.3f})" for l in ranked)
        tail = f", weighted most by {drivers}"
    else:
        tail = ""

    sentence = (f"Model {stance} {term} at p={prob:.3f} "
                f"({strength}){tail}.")

    return {"label": label, "term": term, "snomed": meta.get("snomed", ""),
            "probability": round(float(prob), 4),
            "above_threshold": bool(prob >= threshold),
            "sentence": sentence,
            "top_leads": [{"lead": l["lead"],
                           "influence": round(l["influence"], 4)}
                          for l in ranked]}


# ------------------------------------------------------------------ unlearning
def unlearn_label(model, adapter, windows, entity_id: int, label_index: int,
                  steps: int = 40, lr: float = 2e-5) -> dict:
    """Remove one recording's contribution to one diagnosis dimension.

    Gradient ascent on the joint log-likelihood, masked so only the target
    class contributes: the Bernoulli head makes the per-class terms separable,
    so a single dimension can be pushed down while the other 25 are left out
    of the objective entirely.

    The retain probe is what stops this being reckless. Every few steps the
    error on a sample of other recordings is measured, and the update rolls
    back to the last good state the moment it degrades them — the same
    utility-floor discipline the group-scale procedures use.

    Returns what changed. It does not decide whether the result is deployable;
    that call belongs to the caller, and at n=1 the answer is no. See the
    module docstring in service/review.py.
    """
    t0 = time.perf_counter()
    device = pick_device()
    work = copy.deepcopy(model).to(device).train()

    idx = np.where(windows.entity_id == entity_id)[0]
    if len(idx) == 0:
        raise ValueError(f"no windows for recording {entity_id}")

    x = torch.from_numpy(windows.x[idx]).to(device)
    y = torch.from_numpy(windows.y[idx]).to(device).float()

    # A retain sample: other recordings, so the floor is measured not assumed.
    rng = np.random.default_rng(0)
    others = np.setdiff1d(np.unique(windows.entity_id), [entity_id])
    keep = rng.choice(others, size=min(96, len(others)), replace=False)
    r_idx = np.where(np.isin(windows.entity_id, keep))[0]
    xr = torch.from_numpy(windows.x[r_idx]).to(device)
    yr = torch.from_numpy(windows.y[r_idx]).to(device).float()

    def masked_nll(m, xb, yb) -> torch.Tensor:
        logits = m(xb)[:, label_index]
        return torch.nn.functional.binary_cross_entropy_with_logits(
            logits, yb[:, label_index], reduction="none")

    with torch.no_grad():
        before = float(masked_nll(work, x, y).mean().item())
        retain_before = float(work.nll(xr, yr).mean().item())
        p_before = float(torch.sigmoid(work(x)[:, label_index]).mean().item())

    opt = torch.optim.Adam(work.parameters(), lr=lr)
    floor = retain_before * 1.05
    best = copy.deepcopy(work.state_dict())
    rolled = False

    for step in range(steps):
        opt.zero_grad()
        (-masked_nll(work, x, y).mean()).backward()
        opt.step()
        if (step + 1) % 8 == 0:
            with torch.no_grad():
                work.eval()
                r = float(work.nll(xr, yr).mean().item())
                work.train()
            if r > floor:
                work.load_state_dict(best)
                rolled = True
                break
            best = copy.deepcopy(work.state_dict())

    work.eval()
    with torch.no_grad():
        after = float(masked_nll(work, x, y).mean().item())
        retain_after = float(work.nll(xr, yr).mean().item())
        p_after = float(torch.sigmoid(work(x)[:, label_index]).mean().item())

    return {"model": work,
            "error_before": round(before, 4), "error_after": round(after, 4),
            "probability_before": round(p_before, 4),
            "probability_after": round(p_after, 4),
            "retain_before": round(retain_before, 4),
            "retain_after": round(retain_after, 4),
            "rolled_back": rolled,
            "windows": int(len(idx)),
            "seconds": round(time.perf_counter() - t0, 2)}

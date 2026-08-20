"""Knowledge attribution engine (component 160).

Answers, for a given prediction: which assets, which sensor channels, and
whose data drove it — with an influence weight on each.

Two roles, and it matters that they are separate:

  * Evidence. The compliance certificate must state what was removed and why
    it qualified. Attribution supplies that justification.
  * Not discovery. The target set of an erasure request is resolved by indexed
    lookup of provenance recorded at ingestion, never by attribution. This is
    the distinction from prior art that identifies removal candidates by
    similarity search over training data.

Three techniques are provided because they trade fidelity against cost
differently and the right choice is empirical.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from adapters.base import Windows
from models import pick_device


@dataclass
class ChannelAttribution:
    channel: int
    influence: float


@dataclass
class OwnerAttribution:
    owner: str
    unlearning_group: str
    influence: float          # share of total learned information gain
    n_assets: int
    gain: float = 0.0         # raw gain in nats, before normalisation


@dataclass
class AttributionRecord:
    """The evidence trail behind one prediction or one owner's contribution."""

    method: str
    seconds: float
    prediction: float | None = None
    entity_id: int | None = None
    label: str | None = None          # the diagnosis being explained
    channels: list[ChannelAttribution] = field(default_factory=list)
    owners: list[OwnerAttribution] = field(default_factory=list)

    def top_channels(self, k: int = 5) -> list[ChannelAttribution]:
        return sorted(self.channels, key=lambda c: -abs(c.influence))[:k]

    def render(self, adapter=None) -> str:
        names = None
        if adapter is not None:
            names = getattr(adapter, "active_channels", None)
        lines = [f"attribution ({self.method}, {self.seconds * 1000:.0f} ms)"]
        if self.entity_id is not None:
            lines.append(f"  prediction for record {self.entity_id}: "
                         f"p({self.label or 'class'}) = {self.prediction:.3f}")
        if self.channels:
            lines.append("  contributing channels:")
            for c in self.top_channels():
                nm = names[c.channel] if names and c.channel < len(names) \
                    else f"f_{c.channel}"
                bar = "#" * max(1, int(abs(c.influence) * 28))
                lines.append(f"    {nm:<12s} {c.influence:6.3f}  {bar}")
        if self.owners:
            lines.append("  contributing owners:")
            for o in sorted(self.owners, key=lambda o: -o.influence):
                bar = "#" * max(1, int(o.influence * 28))
                lines.append(f"    {o.owner:<14s} {o.unlearning_group:<7s} "
                             f"{o.influence * 100:5.1f}%  {bar}")
        return "\n".join(lines)


# ------------------------------------------------------------ per-prediction
def integrated_gradients(model, adapter, window: np.ndarray,
                         target: int, steps: int = 48) -> AttributionRecord:
    """Per-lead influence on a single diagnosis.

    Integrates the gradient of one class logit along a straight path from an
    all-zero baseline to the actual window, then sums over time within each
    lead. `target` is the index of the diagnosis being explained: with a
    multi-label head there is no single scalar output to attribute, and
    summing over all 26 logits would mix the evidence for a right bundle
    branch block with the evidence against atrial fibrillation.

    The zero baseline is the absence of signal after per-lead z-scoring, which
    is the natural reference here — it is a flat trace, not an average patient.
    """
    t0 = time.perf_counter()
    device = pick_device()
    model = model.to(device).eval()

    x = torch.from_numpy(window[None]).to(device)          # (1, T, C)
    baseline = torch.zeros_like(x)
    total = torch.zeros_like(x)

    # torch.autograd.grad rather than .backward(): we only want the gradient
    # with respect to the input, and accumulating into parameter .grad buffers
    # breaks on some backends when the model is loaded in eval mode.
    for a in np.linspace(1.0 / steps, 1.0, steps):
        xi = (baseline + float(a) * (x - baseline)).clone().requires_grad_(True)
        with torch.enable_grad():
            logit = model(xi)[:, int(target)]
            g = torch.autograd.grad(logit.sum(), xi, retain_graph=False,
                                    create_graph=False)[0]
        total = total + g.detach()

    ig = ((x - baseline) * total / steps).squeeze(0)        # (T, C)
    per_channel = ig.sum(dim=0).cpu().numpy()               # (C,)
    denom = np.abs(per_channel).sum() or 1.0
    per_channel = per_channel / denom

    with torch.no_grad():
        prob = torch.sigmoid(model(x)[:, int(target)])

    return AttributionRecord(
        method="integrated_gradients",
        seconds=time.perf_counter() - t0,
        prediction=float(prob.item()),
        channels=[ChannelAttribution(int(i), float(v))
                  for i, v in enumerate(per_channel)],
    )


def lead_ablation(model, adapter, window: np.ndarray,
                  target: int) -> AttributionRecord:
    """Per-lead influence by ablation: zero one lead, measure the logit drop.

    This replaces integrated gradients for per-lead attribution, because IG is
    unsound on this architecture and the failure is total rather than
    marginal.

    The encoder group-normalises immediately after the stem, which makes the
    network scale-invariant: measured on a real recording, the NSR logit is
    -6.99 at the all-zero baseline and +3.87 at every scale from 0.01x to
    1.0x. All of the evidence sits in a near-discontinuity at the origin, and
    the straight path from a zero baseline spends its entire length on the
    plateau. IG's 48 samples therefore integrate almost nothing: the raw
    per-lead attributions summed to +0.0005 against a true logit gap of
    +10.86, so after normalisation the twelve leads cancelled to exactly zero
    no matter what the model predicted. The numbers looked like a
    decomposition and were not one.

    Ablation asks a question with no baseline path in it — how much worse is
    the prediction without this lead — so scale invariance cannot swallow it.
    On the same recording the drops sum to +3.63 against a logit of +3.87,
    and lead II ranks first for sinus rhythm, which is the lead rhythm is
    read from clinically. IG had ranked it fourth.

    Positive means the lead supported the diagnosis: removing it cost
    confidence. Negative means the lead argued against it.
    """
    t0 = time.perf_counter()
    device = pick_device()
    model = model.to(device).eval()

    x = torch.from_numpy(window[None]).to(device)
    with torch.no_grad():
        full = float(model(x)[0, int(target)])
        prob = float(torch.sigmoid(torch.tensor(full)))

        drops = []
        for c in range(x.shape[-1]):
            xa = x.clone()
            xa[0, :, c] = 0.0
            drops.append(full - float(model(xa)[0, int(target)]))

    per_channel = np.asarray(drops, dtype=np.float32)
    denom = np.abs(per_channel).sum() or 1.0
    per_channel = per_channel / denom

    return AttributionRecord(
        method="lead_ablation",
        seconds=time.perf_counter() - t0,
        prediction=prob,
        channels=[ChannelAttribution(int(i), float(v))
                  for i, v in enumerate(per_channel)],
    )


# ------------------------------------------------------------ per-owner
def owner_influence(model, adapter, windows: Windows, store=None,
                    sample_per_owner: int = 800,
                    seed: int = 0) -> AttributionRecord:
    """How much of the model's competence is attributable to each owner.

    Measured as *learned information gain*: the reduction in negative
    log-likelihood on an owner's own data between an untrained model of
    identical architecture and the trained model. It answers directly the
    question the compliance record has to answer — how much did the model
    learn from this party — and is high when the model knows a lot about that
    owner.

    An earlier version of this function used residual gradient mass, which is
    a standard influence proxy but is *inverted* for this purpose: an owner
    the model has fitted tightly produces almost no residual gradient and was
    therefore ranked least influential. That is the opposite of what a
    compliance officer needs, so it is retained only as a secondary signal.
    """
    from models import build

    t0 = time.perf_counter()
    device = pick_device()
    model = model.to(device).eval()
    rng = np.random.default_rng(seed)

    # Untrained reference of identical architecture, fixed seed.
    torch.manual_seed(1234)
    naive = build(adapter, windows.x.shape[-1]).to(device).eval()

    gains: dict[str, float] = {}
    meta: dict[str, tuple[str, int]] = {}

    for block in adapter.owners():
        sub = windows.for_entities(block.entity_ids)
        if len(sub) == 0:
            continue
        idx = rng.choice(len(sub), min(sample_per_owner, len(sub)),
                         replace=False)
        sub = sub.subset(idx)
        xb = torch.from_numpy(sub.x).to(device)
        yb = torch.from_numpy(sub.y).to(device)

        with torch.no_grad():
            nll_trained = model.nll(xb, yb).mean().item()
            nll_naive = naive.nll(xb, yb).mean().item()

        gains[block.owner] = max(0.0, nll_naive - nll_trained)
        meta[block.owner] = (block.unlearning_group, len(block.entity_ids))

    total = sum(gains.values()) or 1.0
    owners = [OwnerAttribution(owner=o, unlearning_group=meta[o][0],
                               influence=v / total, n_assets=meta[o][1],
                               gain=v)
              for o, v in gains.items()]

    return AttributionRecord(method="learned_information_gain",
                             seconds=time.perf_counter() - t0,
                             owners=owners)


# ------------------------------------------------------------ validation
def attribution_shift(model_before, model_after, adapter, windows: Windows,
                      target_group: str, seed: int = 0) -> dict:
    """Does attribution detect the removal it exists to document?

    Ground truth is exact here, because ownership is declared at ingestion
    rather than inferred: we know which owner was withdrawn. So the question
    with a checkable answer is whether the withdrawn owner's learned
    information gain falls furthest between the deployed model and the
    unlearned one.

    An earlier version of this check asked instead whether the *withdrawing*
    owner ranked first by influence, and reported "not top-1" when it did
    not. That measured nothing. Which owner withdraws is a legal event; how
    much the model learned from an owner is a property of the data. Nothing
    ties the two together, and with owners balanced by design — deliberately,
    so that influence cannot be confounded with contribution size — the shares
    sit near 1/n and their residual ordering tracks how well the model fits
    each site, not who asked to leave. The metric could only fail, and its
    failure would have carried no information.

    Both models are scored against one untrained reference of identical
    architecture and a fixed seed, on the same sampled windows, so the two
    passes are comparable. Raw gain in nats is the primary signal; the
    normalised share is compositional — one owner's fall lifts every other
    owner's share arithmetically — and is reported second.
    """
    before = owner_influence(model_before, adapter, windows, seed=seed)
    after = owner_influence(model_after, adapter, windows, seed=seed)

    b = {o.unlearning_group: o for o in before.owners}
    a = {o.unlearning_group: o for o in after.owners}

    deltas = {}
    for g, ob in b.items():
        if g not in a:
            continue
        deltas[g] = {
            "owner": ob.owner,
            "gain_before": ob.gain,
            "gain_after": a[g].gain,
            "gain_delta": a[g].gain - ob.gain,
            "share_before": ob.influence,
            "share_after": a[g].influence,
            "share_delta": a[g].influence - ob.influence,
        }

    # Largest fall in raw gain first.
    ranked = sorted(deltas, key=lambda g: deltas[g]["gain_delta"])
    rank = ranked.index(target_group) + 1 if target_group in ranked else -1

    return {
        "target_group": target_group,
        "rank_of_target": rank,
        "n_owners": len(ranked),
        "detected": bool(rank == 1),
        "target_gain_delta": deltas.get(target_group, {}).get("gain_delta"),
        "largest_retained_gain_delta": min(
            (d["gain_delta"] for g, d in deltas.items() if g != target_group),
            default=None),
        "per_owner": {deltas[g]["owner"]: {
            k: round(v, 4) for k, v in deltas[g].items() if k != "owner"}
            for g in ranked},
        "seconds": before.seconds + after.seconds,
    }

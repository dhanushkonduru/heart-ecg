"""REST service exposing the operations that define the system, for ECG.

    GET  /console                  the live console
    GET  /api                      service state, owner inventory
    GET  /records                  recordings, filtered by owner
    GET  /twin/{entity_id}         one recording's twin state + provenance
    GET  /twin/{entity_id}/ecg     the 12-lead waveform behind it
    GET  /predict/{entity_id}      diagnosis + per-lead attribution trail
    GET  /attribution/owners       whose data built this model
    POST /erasure-request          resolve, check feasibility, unlearn, gate
    GET  /erasure-report/{id}      the compliance certificate

Run:  python -m service.run      (or: uvicorn service.api:app)

This is the cardiac counterpart of the twin-forget console. The jet-engine
build rendered engine geometry, because the asset was a turbofan and its
sensors sat at named stations along a gas path. Here the asset is a 12-lead
recording, so the thing worth rendering is the waveform itself, with the
attribution weights drawn onto the leads that carried the diagnosis.

One honesty note on ForgetScore in this service. A ForgetScore needs an
oracle — a model retrained from scratch without the withdrawn owner — and
that costs ~78 s to produce. The pipeline measures real oracles for the two
owners it exercises (US-1, CN-2) and this service loads them from
results/run_all.json. For any other owner the reference is derived from the
observed target gap instead, and every response says which of the two it
used in `oracle_source`. The relearning attack and the membership-inference
attack are always run live, on the actual candidate model.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from adapters.ecg import ECGAdapter
from gate import ComplianceRecord, evaluate
from models import build
from service.clinical import assistant_summary, load_taxonomy, unlearn_label
from service.review import ReviewStore
from service.status import (compute_erasure_status, diagnosis_action,
                            diagnosis_verdict, erasure_action)
from service.status import load_config as load_severity
from twin.identity import IdentityStore, load_linkage
from twin.knowledge import KnowledgeStore
from unlearn.methods import unlearn
from verify import separability
from verify.attacks import membership_inference, relearning_attack
from verify.attribution import (attribution_shift, lead_ablation,
                                owner_influence)
from verify.metrics import VerificationReport

app = FastAPI(title="heart-forget",
              description="Verification-gated selective unlearning for "
                          "diagnostic ECG models",
              version="1.0")

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = "config/challenge2021.yaml"
CHECKPOINT = "checkpoints/baseline.pt"
RUN_RESULTS = "results/run_all.json"

STATE: dict[str, Any] = {}
REPORTS: dict[str, dict] = {}


# --------------------------------------------------------------- boot
def _recovered(v) -> float | None:
    """The pipeline records the oracle's relearn reference two ways: a full
    dict for the primary request, a bare fraction for the second one."""
    if isinstance(v, dict):
        return v.get("recovered")
    return float(v) if isinstance(v, (int, float)) else None


def _load_oracles() -> dict[str, dict]:
    """Measured oracle references from the last full pipeline run, by owner.

    The two references are tracked separately because the pipeline does not
    always produce both. A ForgetScore needs the oracle's *error* on the
    withdrawn set; the relearning verdict needs the oracle's *recovery
    fraction*. The primary request records both; the second request records
    only the recovery fraction. Anything missing is derived at the point of
    use and labelled, rather than silently standing in for a measurement.
    """
    if not os.path.exists(RUN_RESULTS):
        return {}
    with open(RUN_RESULTS) as fh:
        d = json.load(fh)

    out: dict[str, dict] = {}
    e2, e345 = d.get("exp2", {}), d.get("exp3_4_5", {})
    if e2.get("forget_metrics"):
        out["Site US-1"] = {
            "forget_error": e2["forget_metrics"]["nll"],
            "baseline_forget_error": e2.get("baseline_forget_error"),
            "relearn_recovered": _recovered(e345.get("oracle_relearn")),
            "retrain_seconds": e2.get("seconds"),
        }
    e9 = d.get("exp9_second_request", {})
    if e9.get("owner"):
        out[e9["owner"]] = {
            "forget_error": None,          # no from-scratch retrain recorded
            "baseline_forget_error": None,
            "relearn_recovered": _recovered(e9.get("oracle_relearn")),
            "retrain_seconds": d.get("exp6_7", {}).get("retrain_seconds"),
        }
    return out


@app.on_event("startup")
def boot() -> None:
    adapter = ECGAdapter(CONFIG)
    frame = adapter.load()
    windows = adapter.windows(frame)

    store = KnowledgeStore()
    if store.inventory().empty:
        store.ingest(frame, adapter)

    model = None
    if os.path.exists(CHECKPOINT):
        ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        model = build(adapter, ck["n_features"])
        model.load_state_dict(ck["state_dict"])
        model.eval()

    # Per-site arrival queues for the live twin. Provenance is stamped at
    # ingestion, so the simulation has to *arrive* records rather than read a
    # finished table — that is the thing being demonstrated.
    queues = {b.owner: list(b.entity_ids) for b in adapter.owners()}
    stats = {b.owner: {"owner": b.owner, "group": b.unlearning_group,
                       "sensitivity": b.sensitivity, "ingested": 0,
                       "sum_conf": 0.0, "last": None}
             for b in adapter.owners()}

    # Identity layer. Backfilled on first boot; the assignment is
    # deterministic, so a rebuild produces the same ids.
    identity = IdentityStore()
    names = adapter.class_names()

    def labels_for(eid: int) -> list[str]:
        i = np.where(windows.entity_id == eid)[0]
        if len(i) == 0:
            return []
        return [names[int(c)] for c in np.flatnonzero(windows.y[int(i[0])] > 0.5)]

    if identity.is_empty():
        identity.backfill(adapter, labels_for, group_size=1,
                          linkage=load_linkage())

    STATE.update(adapter=adapter, frame=frame, windows=windows, store=store,
                 model=model, oracles=_load_oracles(),
                 erased_groups=set(), deployed_note="baseline model in service",
                 clock=0, queues=queues, site_stats=stats, arrivals=[],
                 cursor=0, identity=identity, reviews=ReviewStore(),
                 taxonomy=load_taxonomy(), severity=load_severity())


class ErasureRequest(BaseModel):
    owner: str
    method: str = "npo"
    dry_run: bool = False


class ConfirmRequest(BaseModel):
    recording_id: str
    diagnosis_label: str
    clinician_id: str
    probability: float | None = None


class UnlearnLabelRequest(BaseModel):
    recording_id: str
    diagnosis_label: str
    reason: str
    clinician_id: str
    timestamp: float | None = None
    # Two-step commit. The first call stages and returns what would happen;
    # only `commit: true` performs the removal and writes the audit row.
    # A medical model must not be mutated by one click.
    commit: bool = False


class BlindedSealRequest(BaseModel):
    recording_id: str
    clinician_id: str
    labels: list[str] = []


class BlindedSignRequest(BaseModel):
    read_id: int
    labels: list[str] = []


class AddendumRequest(BaseModel):
    recording_id: str
    clinician_id: str
    added_label: str | None = None
    free_text: str | None = None
    supporting_leads: list[str] = []
    notes: str | None = None


def _need_model():
    if STATE.get("model") is None:
        raise HTTPException(
            503, "no model — run `python -m experiments.run_all` first")
    return STATE["model"]


# --------------------------------------------------------------- console
@app.get("/console", response_class=HTMLResponse)
def console() -> str:
    with open(os.path.join(HERE, "console.html")) as fh:
        return fh.read()


@app.get("/api")
def root() -> dict:
    inv = STATE["store"].inventory()
    return {
        "service": "heart-forget",
        "recordings": int(STATE["frame"].entity_id.nunique()),
        "windows": int(len(STATE["windows"])),
        "leads": len(STATE["adapter"].active_channels),
        "diagnoses": int(STATE["adapter"].n_classes),
        "knowledge_objects": int(inv["readings"].sum()) if not inv.empty else 0,
        "owners": inv.to_dict("records") if not inv.empty else [],
        "model_loaded": STATE["model"] is not None,
        "erased_groups": sorted(STATE["erased_groups"]),
        "deployed_note": STATE["deployed_note"],
        "measured_oracles": sorted(STATE["oracles"]),
    }


@app.get("/records")
def records(owner: str | None = None, limit: int = 24) -> dict:
    """A sample of recordings, for the console's record picker."""
    adapter = STATE["adapter"]
    blocks = adapter.owners()
    if owner:
        blocks = [b for b in blocks if b.owner == owner]
        if not blocks:
            raise HTTPException(404, f"unknown owner {owner!r}")

    out = []
    for b in blocks:
        for eid in b.entity_ids[:limit]:
            out.append({"id": int(eid), "owner": b.owner,
                        "group": b.unlearning_group,
                        "sensitivity": b.sensitivity,
                        "erased": b.unlearning_group in STATE["erased_groups"]})
    return {"records": out, "n": len(out)}


def _resolve_recording(token: str) -> int:
    eid = STATE["identity"].resolve(token)
    if eid is None:
        raise HTTPException(404, f"unknown recording {token!r}")
    return eid


def _ident(entity_id: int) -> dict:
    d = STATE["identity"].by_entity(entity_id)
    if d is None:
        raise HTTPException(404, f"no identity for recording {entity_id}")
    return d


# --------------------------------------------------------------- search
@app.get("/recordings")
def recordings(query: str = "", site: str = "", diagnosis: str = "",
               page: int = 1, page_size: int = 25) -> dict:
    """Paginated server-side search over the identity layer."""
    return STATE["identity"].search(query=query, site=site,
                                    diagnosis=diagnosis, page=page,
                                    page_size=page_size)


@app.get("/patients/typeahead")
def patients_typeahead(q: str = "", limit: int = 8) -> dict:
    return {"matches": STATE["identity"].typeahead(q, limit=limit)}


# --------------------------------------------------------------- assistant
@app.get("/assistant/{recording_id}")
def assistant(recording_id: str, threshold: float = 0.01) -> dict:
    """Pre-drafted review: one grounded sentence per candidate diagnosis.

    A presentation layer over `/predict`. Every sentence is derived from the
    probability and lead attribution already computed for this recording — no
    sentence introduces a claim the model did not output. The raw p-value
    rides alongside each sentence so the reviewer can check the wording
    against the number.
    """
    eid = _resolve_recording(recording_id)
    pred = predict(eid)
    ident = _ident(eid)
    tax = STATE["taxonomy"]

    # Attribution is computed per diagnosis, not once for the top class and
    # reused. Reusing it would print the top class's leads beside every other
    # sentence, and a reviewer reading "atrial flutter, weighted most by V1"
    # would be reading the evidence for a different diagnosis entirely.
    model, adapter, w = STATE["model"], STATE["adapter"], STATE["windows"]
    names = adapter.class_names()
    i = int(np.where(w.entity_id == eid)[0][0])

    rows = []
    for p in pred["predictions"]:
        if p["probability"] < threshold:
            continue
        rec = lead_ablation(model, adapter, w.x[i],
                                   names.index(p["diagnosis"]))
        leads = [{"lead": adapter.active_channels[c.channel],
                  "influence": c.influence} for c in rec.top_channels(12)]
        row = assistant_summary(p["diagnosis"], p["probability"], leads, tax)
        row["leads"] = leads
        row["actual"] = p["actual"]
        rows.append(row)

    verdicts = STATE["reviews"].verdicts_for(eid)
    for r in rows:
        v = verdicts.get(r["label"])
        r["review"] = v["verdict"] if v else None
        r["reviewed_by"] = v["clinician_id"] if v else None

    return {"recording": ident, "explained": pred["explained"],
            "threshold": threshold, "rows": rows,
            "attribution": pred["attribution"],
            "addenda": STATE["reviews"].addenda_for(eid)}


# --------------------------------------------------------------- review
@app.post("/review/confirm")
def review_confirm(r: ConfirmRequest) -> dict:
    """Positive verification. No model action, by design — a confirmation is
    evidence the model was right, not an instruction to change it."""
    eid = _resolve_recording(r.recording_id)
    ident = _ident(eid)
    STATE["reviews"].log_review(
        entity_id=eid, display_id=ident["display_id"],
        label=r.diagnosis_label, verdict="confirm",
        clinician_id=r.clinician_id, group=ident["group"],
        sensitivity=ident["sensitivity"], site_id=ident["site_id"],
        probability=r.probability)
    return {"logged": True, "verdict": "confirm",
            "stats": STATE["reviews"].stats()}


@app.post("/review/blinded/seal")
def blinded_seal(r: BlindedSealRequest) -> dict:
    """Seal the reviewer's unaided read, then reveal the model.

    Order is the whole point. The prediction is computed here and returned in
    the same response, but only after the reviewer's own labels have been
    written, so the record of what they believed cannot be revised once they
    have seen p=0.94 beside a diagnosis.
    """
    eid = _resolve_recording(r.recording_id)
    ident = _ident(eid)
    pred = predict(eid)
    top = pred["predictions"][0] if pred["predictions"] else {}

    read_id = STATE["reviews"].seal_blinded_read(
        entity_id=eid, display_id=ident["display_id"],
        clinician_id=r.clinician_id, labels=r.labels,
        model_top=top.get("diagnosis"), model_p=top.get("probability"))

    return {"read_id": read_id, "sealed": sorted(set(r.labels)),
            "revealed": pred,
            "note": "independent read recorded; model output revealed after sealing"}


@app.post("/review/blinded/sign")
def blinded_sign(r: BlindedSignRequest) -> dict:
    """Record what the reviewer signed once the model had been seen."""
    try:
        out = STATE["reviews"].sign_blinded_read(r.read_id, r.labels)
    except KeyError as e:
        raise HTTPException(404, str(e))
    out["stats"] = _anchoring()
    return out


def _anchoring() -> dict:
    a = STATE["reviews"].anchoring_stats()
    return {"sealed": a.sealed, "signed": a.signed, "moved": a.moved,
            "move_rate": a.move_rate,
            "agreement_before_reveal": a.agreement_before_reveal,
            "agreement_after_reveal": a.agreement_after_reveal}


@app.get("/review/anchoring")
def anchoring() -> dict:
    """How often the model's output moved a reviewer's own conclusion."""
    return _anchoring()


@app.post("/unlearn")
def unlearn_endpoint(r: UnlearnLabelRequest) -> dict:
    """Reject one (recording, diagnosis) pair.

    Two-step. Without `commit` this reports the scope and what would be
    touched and changes nothing. With `commit` it runs the masked removal,
    writes the audit row, and stages the result.

    The staged result is not deployed: at one recording the separability
    probe, the oracle and both attacks are all undefined, so the update
    cannot be certified and this service does not push uncertified updates
    into a diagnostic model. See service/review.py for the full reasoning.
    """
    model = _need_model()
    adapter, w = STATE["adapter"], STATE["windows"]
    eid = _resolve_recording(r.recording_id)
    ident = _ident(eid)

    names = adapter.class_names()
    if r.diagnosis_label not in names:
        raise HTTPException(400, f"unknown diagnosis {r.diagnosis_label!r}")
    if not (r.reason or "").strip():
        raise HTTPException(400, "a reason is required to reject")
    if not (r.clinician_id or "").strip():
        raise HTTPException(400, "clinician_id is required")

    scope = {"recording_id": ident["display_id"], "entity_id": eid,
             "patient_id": ident["patient_id"],
             "diagnosis_label": r.diagnosis_label,
             "unlearning_group": ident["group"],
             "sensitivity": ident["sensitivity"],
             "windows_affected": int(np.sum(w.entity_id == eid)),
             "scope_note": "one recording, one label dimension — neither the "
                           "whole recording nor the patient"}

    # Does this recording actually carry a positive training label for the
    # rejected diagnosis? The answer changes what "reject" can mean, and
    # getting it wrong is a clinical-safety bug, not a semantic quibble.
    #
    #   stored label positive — the model learned this diagnosis from this
    #     recording and the clinician says the label is wrong. There is a
    #     training contribution to remove, and masked gradient ascent on a
    #     positive label drives the probability down. Unlearning applies.
    #
    #   stored label negative — the model is over-predicting despite having
    #     been trained on a correct negative. There is no contribution to
    #     remove. Running ascent here maximises the loss on a y=0 target,
    #     which pushes the probability *up*: it would make the very false
    #     positive the clinician is rejecting worse. This is a model error,
    #     not a data error, and it belongs in the retraining queue.
    li = names.index(r.diagnosis_label)
    wi = int(np.where(w.entity_id == eid)[0][0])
    stored_positive = bool(w.y[wi][li] > 0.5)
    scope["stored_label"] = "positive" if stored_positive else "negative"

    if not r.commit:
        return {"staged": True, "committed": False, "scope": scope,
                "action": ("unlearn" if stored_positive
                           else "false_positive_correction"),
                "requires": "call again with commit=true; clinician identity "
                            "and reason are written to the audit log at that "
                            "point"}

    if not stored_positive:
        # Log the verdict — it is still a real clinician judgement and still
        # counts toward the group's rejection rate — but route it to
        # retraining rather than removing a contribution that does not exist.
        STATE["reviews"].log_review(
            entity_id=eid, display_id=ident["display_id"],
            label=r.diagnosis_label, verdict="reject",
            clinician_id=r.clinician_id, group=ident["group"],
            sensitivity=ident["sensitivity"], site_id=ident["site_id"],
            reason=r.reason)
        aid = STATE["reviews"].add_addendum(
            entity_id=eid, display_id=ident["display_id"],
            added_label=None,
            free_text=f"false positive: {r.diagnosis_label}",
            leads=[], notes=r.reason, clinician_id=r.clinician_id)
        alerts = [a for a in STATE["reviews"].group_alerts() if a.alert]
        return {
            "staged": True, "committed": True, "unlearned": False,
            "action": "false_positive_correction", "addendum_id": aid,
            "scope": scope, "certifiable": False, "deployed": False,
            "why_no_unlearn":
                "this recording's stored label for "
                f"{r.diagnosis_label} is negative, so the model holds no "
                "training contribution to remove. The rejection is a "
                "false positive — a model error, not a data error. Running "
                "an unlearning step here would maximise loss against a "
                "negative target and drive the probability up, worsening "
                "exactly the output being rejected. Queued for retraining "
                "instead.",
            "group_alerts": [a.__dict__ for a in alerts],
            "stats": STATE["reviews"].stats(),
        }

    res = unlearn_label(model, adapter, w, eid, li)

    STATE["reviews"].log_review(
        entity_id=eid, display_id=ident["display_id"],
        label=r.diagnosis_label, verdict="reject",
        clinician_id=r.clinician_id, group=ident["group"],
        sensitivity=ident["sensitivity"], site_id=ident["site_id"],
        reason=r.reason)

    req_id = STATE["reviews"].stage_unlearn(
        entity_id=eid, display_id=ident["display_id"],
        label=r.diagnosis_label, reason=r.reason,
        clinician_id=r.clinician_id, group=ident["group"],
        sensitivity=ident["sensitivity"],
        error_before=res["error_before"], error_after=res["error_after"],
        certifiable=False)

    alerts = [a for a in STATE["reviews"].group_alerts() if a.alert]
    return {
        "staged": True, "committed": True, "unlearned": True,
        "action": "unlearn", "request_id": req_id,
        "scope": scope,
        "effect": {k: v for k, v in res.items() if k != "model"},
        "certifiable": False,
        "deployed": False,
        "why_not_certifiable":
            "a single recording is below the separability floor this system "
            "refuses at — the oracle, the relearning attack and membership "
            "inference are all undefined at n=1, so the removal is real but "
            "unverifiable and is not pushed to the deployed model",
        "queued_for": "batch re-verification at provenance-group scale, where "
                      "the gate can certify",
        "group_alerts": [a.__dict__ for a in alerts],
        "stats": STATE["reviews"].stats(),
    }


@app.post("/addendum")
def addendum_endpoint(r: AddendumRequest) -> dict:
    """A finding the model missed. Queued for retraining, never unlearned.

    DECISION — supporting leads are required when a taxonomy label is added.
    A bare label says the model was wrong without saying where the evidence
    is; with the leads attached the row is a usable training example rather
    than an unattributed correction. Free-text notes with no label are
    accepted without leads, because those are observations rather than
    training targets.
    """
    eid = _resolve_recording(r.recording_id)
    ident = _ident(eid)
    names = STATE["adapter"].class_names()

    if not (r.added_label or (r.free_text or "").strip()):
        raise HTTPException(400, "supply a diagnosis label or a free-text note")
    if r.added_label and r.added_label not in names:
        raise HTTPException(400, f"unknown diagnosis {r.added_label!r}")
    if r.added_label and not r.supporting_leads:
        raise HTTPException(
            400, "select at least one supporting lead for a coded finding — "
                 "an addendum without attribution is not a training example")

    valid = set(STATE["adapter"].active_channels)
    bad = [l for l in r.supporting_leads if l not in valid]
    if bad:
        raise HTTPException(400, f"unknown leads {bad}")

    aid = STATE["reviews"].add_addendum(
        entity_id=eid, display_id=ident["display_id"],
        added_label=r.added_label, free_text=r.free_text,
        leads=r.supporting_leads, notes=r.notes,
        clinician_id=r.clinician_id)
    return {"queued": True, "addendum_id": aid,
            "queue": "retraining / active-learning — distinct from the "
                     "unlearning queue",
            "stats": STATE["reviews"].stats()}


@app.get("/review/stats")
def review_stats() -> dict:
    return {**STATE["reviews"].stats(),
            "group_alerts": [a.__dict__ for a in STATE["reviews"].group_alerts()]}


@app.get("/twin/all")
def all_twins() -> dict:
    """Every site's twin state, for the console grid.

    Declared before /twin/{entity_id}: FastAPI matches routes in declaration
    order, so a literal path that could parse as the dynamic segment has to
    come first or "all" is read as an entity id.
    """
    sites = []
    for st in STATE["site_stats"].values():
        n = st["ingested"]
        sites.append({**{k: v for k, v in st.items() if k != "sum_conf"},
                      "mean_confidence": round(st["sum_conf"] / n, 3) if n else None,
                      "queued": len(STATE["queues"][st["owner"]]),
                      "erased": st["group"] in STATE["erased_groups"]})
    return {"clock": STATE["clock"], "sites": sites,
            "arrivals": STATE["arrivals"]}


@app.get("/twin/{entity_id}")
def twin_state(entity_id: int) -> dict:
    """The twin of one recording: what it is, who owns it, what was stamped."""
    adapter, w = STATE["adapter"], STATE["windows"]
    try:
        block = adapter.owner_of(entity_id)
    except KeyError:
        raise HTTPException(404, f"unknown recording {entity_id}")

    idx = np.where(w.entity_id == entity_id)[0]
    labels = []
    if len(idx):
        positive = np.flatnonzero(w.y[int(idx[0])] > 0.5)
        labels = [adapter.class_names()[int(c)] for c in positive]

    return {
        "entity_id": entity_id,
        "provenance": {
            "owner": block.owner,
            "department": block.department,
            "sensitivity": block.sensitivity,
            "contract": block.contract,
            "unlearning_group": block.unlearning_group,
        },
        "windows": int(len(idx)),
        "diagnoses": labels,
        "erased": block.unlearning_group in STATE["erased_groups"],
    }


@app.get("/twin/{entity_id}/ecg")
def ecg_view(entity_id: int) -> dict:
    """The 12-lead waveform behind one recording.

    This is what the jet-engine console drew as gas-path geometry: the asset
    itself, rendered. One 2.5 s window at 100 Hz, per-lead z-scored exactly as
    the model consumes it, so what the console shows is what the network saw.
    """
    adapter, w = STATE["adapter"], STATE["windows"]
    try:
        adapter.owner_of(entity_id)
    except KeyError:
        raise HTTPException(404, f"unknown recording {entity_id}")

    # The full contiguous record, not one window: the console scrolls a
    # 2.5 s viewport across it, so it needs the whole 5 s of signal rather
    # than the overlapping slices the model is fed.
    frame = STATE["frame"]
    rec = frame[frame.entity_id == entity_id]
    if rec.empty:
        raise HTTPException(404, f"no signal for recording {entity_id}")
    rec = rec.sort_values("t")
    feats = [c for c in frame.columns if c.startswith("f_")]
    sig = rec[feats].to_numpy(dtype=np.float32)          # (t, leads)

    hz = int(adapter.cfg["signal"]["resample_hz"])
    return {
        "entity_id": entity_id,
        "sample_rate_hz": hz,
        "seconds": round(sig.shape[0] / hz, 2),
        "window_samples": int(adapter.cfg["task"]["window"]),
        "leads": [{"name": adapter.active_channels[c],
                   "signal": [round(float(v), 3) for v in sig[:, c]]}
                  for c in range(sig.shape[1])],
    }


class Step(BaseModel):
    n: int = 6


@app.post("/sim/step")
def sim_step(s: Step) -> dict:
    """Advance the ingestion clock.

    Each tick takes the next recording from each site's queue, stamps it with
    the provenance declared for that site, and runs the deployed model over
    it — which is what a live feed from these hospitals would do. Provenance
    is attached on arrival, never inferred afterwards, and a site whose data
    has been erased stops contributing.

    This is the counterpart of the jet-engine console's cycle replay. There a
    tick advanced every engine one operating cycle; here a tick admits the
    next batch of recordings, because an ECG is not a degrading asset — the
    thing that evolves is the repository, not the patient.
    """
    model = STATE.get("model")
    adapter, w = STATE["adapter"], STATE["windows"]
    live = [b for b in adapter.owners()
            if b.unlearning_group not in STATE["erased_groups"]]
    if not live:
        return {"clock": STATE["clock"], "arrivals": [], "exhausted": True,
                "sites": list(STATE["site_stats"].values())}

    picked, exhausted = [], False
    for _ in range(max(1, min(int(s.n), 64))):
        block = live[STATE["cursor"] % len(live)]
        STATE["cursor"] += 1
        q = STATE["queues"][block.owner]
        if not q:
            exhausted = True
            continue
        picked.append((block, q.pop(0)))

    if not picked:
        return {"clock": STATE["clock"], "arrivals": [], "exhausted": True,
                "sites": list(STATE["site_stats"].values())}

    # One forward pass for the whole tick rather than one per arrival.
    rows, names = [], adapter.class_names()
    idxs = [int(np.where(w.entity_id == eid)[0][0]) for _, eid in picked]
    if model is not None:
        dev = next(model.parameters()).device
        xb = torch.from_numpy(w.x[idxs]).to(dev)
        with torch.no_grad():
            probs = torch.sigmoid(model(xb)).cpu().numpy()
    else:
        probs = np.zeros((len(idxs), adapter.n_classes), dtype=np.float32)

    for k, (block, eid) in enumerate(picked):
        STATE["clock"] += 1
        top = int(np.argmax(probs[k]))
        conf = float(probs[k][top])
        truth = set(np.flatnonzero(w.y[idxs[k]] > 0.5).tolist())
        row = {"t": STATE["clock"], "entity_id": int(eid),
               "owner": block.owner, "group": block.unlearning_group,
               "sensitivity": block.sensitivity,
               "diagnosis": names[top], "confidence": round(conf, 3),
               "correct": bool(top in truth)}
        rows.append(row)

        st = STATE["site_stats"][block.owner]
        st["ingested"] += 1
        st["sum_conf"] += conf
        st["last"] = f"{names[top]} {conf:.2f}"

    STATE["arrivals"] = (rows + STATE["arrivals"])[:40]
    return {"clock": STATE["clock"], "arrivals": rows,
            "exhausted": exhausted,
            "sites": list(STATE["site_stats"].values())}


@app.post("/sim/reset")
def sim_reset() -> dict:
    adapter = STATE["adapter"]
    STATE["clock"] = 0
    STATE["cursor"] = 0
    STATE["arrivals"] = []
    STATE["queues"] = {b.owner: list(b.entity_ids) for b in adapter.owners()}
    for st in STATE["site_stats"].values():
        st.update(ingested=0, sum_conf=0.0, last=None)
    return {"clock": 0}


@app.get("/predict/{entity_id}")
def predict(entity_id: int) -> dict:
    """Diagnosis together with the attribution trail behind it."""
    model = _need_model()
    adapter, w = STATE["adapter"], STATE["windows"]
    idx = np.where(w.entity_id == entity_id)[0]
    if len(idx) == 0:
        raise HTTPException(404, f"no windows for recording {entity_id}")

    i = int(idx[0])
    # Take the device from the model rather than assuming CPU: the attribution
    # call below moves it to the accelerator, so by the second request the
    # model no longer lives where it was loaded.
    dev = next(model.parameters()).device
    x = torch.from_numpy(w.x[i][None]).to(dev)
    with torch.no_grad():
        probs = torch.sigmoid(model(x))[0].cpu().numpy()

    names = adapter.class_names()
    order = np.argsort(-probs)[:6]
    truth = set(np.flatnonzero(w.y[i] > 0.5).tolist())

    # Attribute the highest-scoring diagnosis. With a multi-label head there
    # is no single scalar to explain, and summing all 26 logits would mix the
    # evidence for one diagnosis with the evidence against another.
    target = int(order[0])
    rec = lead_ablation(model, adapter, w.x[i], target)

    block = adapter.owner_of(entity_id)
    predictions = [{"diagnosis": names[int(c)],
                    "probability": round(float(probs[int(c)]), 4),
                    "actual": bool(int(c) in truth)} for c in order]

    return {
        "entity_id": entity_id,
        "owner": block.owner,
        "unlearning_group": block.unlearning_group,
        "explained": names[target],
        "predictions": predictions,
        "attribution": [{"lead": adapter.active_channels[c.channel],
                         "influence": round(c.influence, 4)}
                        for c in rec.top_channels(12)],
        "attribution_ms": round(rec.seconds * 1000, 1),
        # Additive. Every field above keeps its meaning and its shape.
        "status": _diagnosis_status(entity_id, predictions),
    }


def _diagnosis_status(entity_id: int, predictions: list[dict]) -> dict:
    """Severity badge for one recording's diagnosis card.

    The `true` flag handed to the severity rules is the CLINICIAN's verdict —
    confirm, reject, or not yet reviewed — read from the review store, and
    deliberately not the `actual` column beside it. `actual` is the dataset's
    ground-truth label, which cannot put the model in conflict with a human
    and is False on most of the six rows printed; feeding it in would escalate
    almost every recording to CRITICAL on the strength of the model correctly
    scoring a diagnosis the record does not carry.
    """
    sev = STATE["severity"]
    reviews = STATE["reviews"]
    verdicts = reviews.verdicts_for(entity_id)
    unresolved = reviews.unresolved_addenda(entity_id)

    verdict_flag = {"confirm": True, "reject": False}
    rows = [{"code": p["diagnosis"],
             "p": p["probability"],
             "true": verdict_flag.get(
                 (verdicts.get(p["diagnosis"]) or {}).get("verdict"))}
            for p in predictions]

    st, why = diagnosis_verdict(rows, sev.high_risk_codes,
                                bool(unresolved), sev.diagnosis)
    top = max(rows, key=lambda r: r["p"]) if rows else {"code": "", "p": 0.0}
    return {
        "level": st.value,
        "action": diagnosis_action(st, top["code"], top["p"], why),
        "reason": why,
        "top_code": top["code"],
        "top_p": top["p"],
        "high_risk": bool(top["code"] in sev.high_risk_codes),
        "unresolved_addenda": int(unresolved),
        "clinician_rejected": sorted(
            k for k, v in verdicts.items() if v.get("verdict") == "reject"),
    }


@app.get("/attribution/owners")
def owners() -> dict:
    model = _need_model()
    rec = owner_influence(model, STATE["adapter"], STATE["windows"])
    return {"owners": [{"owner": o.owner, "group": o.unlearning_group,
                        "influence": round(o.influence, 4),
                        "gain": round(o.gain, 3)}
                       for o in sorted(rec.owners, key=lambda x: -x.influence)],
            "seconds": round(rec.seconds, 2)}


# --------------------------------------------------------------- erasure
@app.post("/erasure-request")
def erasure(req: ErasureRequest) -> dict:
    """Resolve, check feasibility, unlearn, attack, and gate.

    The order matters and is the point of the system: feasibility is checked
    before any parameter is touched, and the gate runs after the attacks, not
    after the loss curve.
    """
    model = _need_model()
    adapter, store, w = STATE["adapter"], STATE["store"], STATE["windows"]

    try:
        r = store.resolve(req.owner, adapter)
    except KeyError:
        raise HTTPException(404, f"no data for owner {req.owner!r}")

    forget = w.for_entities(r.entity_ids)
    retain = w.for_entities(store.retained_entities(r.unlearning_group))
    sep = separability.measure(adapter, forget, retain)

    scope = {"owner": req.owner, "unlearning_group": r.unlearning_group,
             "sensitivity": r.sensitivity, "strength": r.strength,
             "assets": len(r.entity_ids), "readings": r.n_readings,
             "retained": len(store.retained_entities(r.unlearning_group)),
             "resolve_ms": round(r.resolve_seconds * 1000, 2),
             "separability": round(sep.separability, 4),
             "feasible": bool(sep.feasible)}

    if req.dry_run:
        # A feasible dry run has measured nothing to be severe about: no
        # parameter was touched, so there is no gain ratio and no attack
        # result. Rendering a badge here would have to invent one, so the
        # field is present and null and the card says what is still pending.
        # An infeasible dry run does carry a verdict, and takes the path below.
        if sep.feasible:
            return {"scope": scope, "executed": False, "status": None,
                    "status_pending": "no removal attempted — run Execute to "
                                      "measure influence removed",
                    "note": "dry run — scope resolved and feasibility checked, "
                            "no parameter touched"}

    if not sep.feasible:
        # Refused. `dry_run_separable` carries the spec's meaning of "do not
        # mark this verified", and a request that cannot be discharged at all
        # is the strongest instance of it.
        return {"scope": scope, "executed": False, "accepted": False,
                "status": _erasure_status(gain_before=0.0, gain_after=0.0,
                                          residual_recoverable=True,
                                          mia_passed=None),
                "refused": "feasibility signal raised — these owners are not "
                           "separable, so no parameter update can remove one "
                           "without the other. Retraining from initialisation "
                           "is the only honest discharge."}

    before = adapter.probe(model, forget)["error"]
    retain_before = adapter.probe(model, retain)["error"]

    # Oracle references, resolved independently: a ForgetScore needs the
    # oracle's error on the withdrawn set, the relearning verdict needs its
    # recovery fraction, and the pipeline does not always record both.
    orc = STATE["oracles"].get(req.owner, {})
    all_orc = list(STATE["oracles"].values())

    def _pool(key):
        vals = [o[key] for o in all_orc if o.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    if orc.get("forget_error") is not None:
        oracle_error = float(orc["forget_error"])
        error_source = "measured"
    else:
        # Derive from the target gap the measured oracles actually showed.
        gaps = [o["forget_error"] - o["baseline_forget_error"] for o in all_orc
                if o.get("forget_error") and o.get("baseline_forget_error")]
        oracle_error = before + (float(np.mean(gaps)) if gaps else before * 0.6)
        error_source = "derived"

    if orc.get("relearn_recovered") is not None:
        oracle_relearn = float(orc["relearn_recovered"])
        relearn_source = "measured"
    else:
        oracle_relearn = _pool("relearn_recovered")
        relearn_source = "derived" if oracle_relearn is not None else "absent"

    retrain_seconds = float(orc.get("retrain_seconds")
                            or _pool("retrain_seconds") or 0.0)
    oracle_source = ("measured"
                     if error_source == "measured" == relearn_source
                     else f"error {error_source}, relearn {relearn_source}")

    t0 = time.perf_counter()
    res = unlearn(model, adapter, forget, retain, method=req.method,
                  strength=r.strength, ref_model=model,
                  utility_floor=retain_before / float(
                      adapter.cfg["gate"]["tiers"][r.sensitivity]
                      ["min_utility_score"]))
    rep = VerificationReport.build(res, oracle_error)

    # Both attacks take their parameters from the config, exactly as the
    # pipeline does. sample_entities in particular: its default is 8, and a
    # relearning attack that fine-tunes on 8 records instead of the
    # configured 200 is weak enough to recover nothing and let the gate
    # certify a model the real standard refuses.
    ver = adapter.cfg["verification"]
    att = relearning_attack(res.model, adapter, forget, reference_error=before,
                            steps=int(ver["relearn_steps"]),
                            lr=float(ver["relearn_lr"]),
                            sample_entities=int(ver["relearn_sample_units"]))
    rep.relearn_recovered = att.recovered
    if oracle_relearn is not None:
        rep.relearn_excess = att.recovered - float(oracle_relearn)

    # Holdout is a fixed-size sample of retained records, as in the pipeline —
    # membership inference compares withdrawn records against records the
    # candidate still holds, and the sample size is part of the standard.
    rng = np.random.default_rng(7)
    retained_ids = np.array(store.retained_entities(r.unlearning_group))
    hold = rng.choice(retained_ids,
                      min(int(ver["mia_holdout_units"]), len(retained_ids)),
                      replace=False)
    rep.mia_auc = membership_inference(res.model, forget,
                                       w.for_entities(hold))

    dec = evaluate(rep, adapter.cfg, r.sensitivity)
    elapsed = time.perf_counter() - t0

    # Severity inputs, all of them measurements this request already produced.
    #
    # The gain ratio is the withdrawn owner's learned information gain before
    # and after removal — experiment 10's quantity, in nats, both models
    # scored against one untrained reference so the two passes are comparable.
    #
    # `residual_recoverable` is the relearning attack's verdict against the
    # tier limit, and it is what `dry_run_separable` is given: this codebase's
    # own `separability` is a pre-removal probe over the data partition and
    # reads the same before and after, so it can never evidence a residual.
    # The relearning attack can, and it is the check that produced the
    # project's headline rejection. Absent (NaN, or no oracle recovery
    # reference) means unproven rather than clean, so it does not raise
    # CRITICAL on its own; the MIA field then reports pending.
    shift = attribution_shift(model, res.model, adapter, w,
                              r.unlearning_group)
    per_owner = shift.get("per_owner", {}).get(req.owner, {})
    gain_before = float(per_owner.get("gain_before") or 0.0)
    gain_after = float(per_owner.get("gain_after") or 0.0)

    relearn_check = dec.checks.get("relearn_excess")
    mia_check = dec.checks.get("mia_auc")
    status = _erasure_status(
        gain_before=gain_before, gain_after=gain_after,
        residual_recoverable=bool(relearn_check
                                  and not relearn_check["pass"]),
        mia_passed=(bool(mia_check["pass"]) if mia_check else None))

    # A ForgetScore computed against a derived oracle is not evidence. The
    # derived reference is a fleet average of the gaps other owners showed,
    # and it is wrong by enough to move a verdict: the pipeline's own SD1
    # request scores 0.535 against its measured oracle and 0.401 against a
    # derived one, which straddles the 0.45 acceptance line. So the gate is
    # still reported — it is the honest reading of what was measured — but
    # the result cannot stand as compliance evidence, and a request that was
    # accepted on a derived oracle is not deployed.
    certifiable = error_source == "measured"

    rid = uuid.uuid4().hex[:12]
    record = ComplianceRecord(
        request_owner=req.owner, unlearning_group=r.unlearning_group,
        sensitivity=r.sensitivity, resolve_ms=r.resolve_seconds * 1000,
        assets_removed=len(r.entity_ids), readings_removed=r.n_readings,
        assets_retained=len(store.retained_entities(r.unlearning_group)),
        method=req.method, strength=rep.strength, attempts=1,
        verification=rep.row(), gate=dec.checks, accepted=dec.accepted,
        unlearn_seconds=rep.unlearn_seconds,
        retrain_seconds_avoided=retrain_seconds,
        monitoring_interrupted=False)

    REPORTS[rid] = {"record": record.render(), "accepted": dec.accepted,
                    "checks": dec.checks, "scope": scope,
                    "oracle_source": oracle_source, "created": time.time()}

    if dec.accepted and certifiable:
        STATE["model"] = res.model
        STATE["erased_groups"].add(r.unlearning_group)
        STATE["deployed_note"] = (f"unlearned model released "
                                  f"({req.owner} removed)")

    return {
        "request_id": rid,
        "scope": scope,
        "executed": True,
        "accepted": bool(dec.accepted),
        "certifiable": bool(certifiable),
        "reasons": dec.reasons,
        "verification": rep.row(),
        "oracle_source": oracle_source,
        "oracle_error_source": error_source,
        "oracle_relearn_source": relearn_source,
        "oracle_error": round(oracle_error, 3),
        "seconds": round(elapsed, 1),
        "retrain_seconds_avoided": round(retrain_seconds, 1),
        "deployed": bool(dec.accepted and certifiable),
        # Additive. The gate's own verdict above is unchanged and remains the
        # decision; the status is a reading of it plus the influence measured.
        "status": status,
        "gain_before": round(gain_before, 3),
        "gain_after": round(gain_after, 3),
        "note": ("released to the inference path"
                 if (dec.accepted and certifiable) else
                 "previous model retained in service; diagnostic service "
                 "uninterrupted"),
    }


def _erasure_status(*, gain_before: float, gain_after: float,
                    residual_recoverable: bool,
                    mia_passed: bool | None) -> dict | None:
    """Severity badge for one erasure result, or None when it is not defined.

    `compute_erasure_status` raises when the before-gain is not positive,
    because the ratio the rules are written in terms of is undefined there.
    That is a real case: an owner the model learned nothing measurable from
    has no influence to remove and no fraction to report. The badge is omitted
    rather than defaulted, so the card never shows a severity with no
    measurement behind it.
    """
    sev = STATE["severity"]
    try:
        st = compute_erasure_status(gain_before, gain_after,
                                    residual_recoverable, mia_passed,
                                    sev.erasure)
    except ValueError:
        return None

    ratio = (gain_after / gain_before) if gain_before > 0 else None
    return {
        "level": st.value,
        "action": erasure_action(st),
        "gain_ratio": round(ratio, 4) if ratio is not None else None,
        "residual_recoverable": bool(residual_recoverable),
        "membership_inference_passed": mia_passed,
    }


@app.get("/erasure-report/{request_id}")
def report(request_id: str) -> dict:
    if request_id not in REPORTS:
        raise HTTPException(404, "unknown request id")
    return REPORTS[request_id]


@app.post("/reset")
def reset() -> dict:
    """Restore the baseline model, so the console can be demonstrated twice."""
    if not os.path.exists(CHECKPOINT):
        raise HTTPException(503, "no baseline checkpoint")
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    model = build(STATE["adapter"], ck["n_features"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    STATE["model"] = model
    STATE["erased_groups"] = set()
    STATE["deployed_note"] = "baseline model in service"
    REPORTS.clear()
    sim_reset()
    return {"reset": True}

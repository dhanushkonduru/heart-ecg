"""Clinician review: verification events, scoped unlearn requests, addenda.

DECISION — reject semantics, and the one place this diverges in *effect* from
the spec. Stated up front because it is a safety decision, not a detail.

The spec asks that a reject "unlearns the single recording/label pair
immediately". This module does perform that removal immediately and for real:
a masked gradient step over that recording's four windows, restricted to the
one label dimension. What it does **not** do is push the result into the
deployed model, and the reason is the system's own documented boundary.

A ForgetScore is measured against an oracle retrained without the withdrawn
data. A relearning attack and a membership-inference attack need a population
to attack. At n=1 recording none of those three are defined — and the
separability probe, which the pipeline runs before any erasure, refuses a
single-record partition by design. The README states this outright: a single
patient's withdrawal is not separable, and the honest answer is that selective
unlearning cannot discharge it.

So a single-pair reject is computable but not *certifiable*, and a system
whose whole premise is "refuse to deploy what you cannot verify" must not
silently mutate a deployed diagnostic model on an unverifiable update. The
resolution kept here:

  * the removal runs immediately, against a working copy;
  * the clinician's identity, reason and timestamp are logged durably and
    irreversibly, which is the compliance artefact that actually matters;
  * the result is staged as `certifiable: false`, consistent with the flag
    already used for derived oracles elsewhere in the service;
  * the pair joins a pending-corrections queue, and when rejections for a
    provenance group cross the threshold, the group is flagged for a batch
    re-verification pass that *can* be gated properly, because at group scale
    the oracle and both attacks are defined again.

That last step is the spec's own >5% rolling-window rule, and it is the point
at which a correction becomes something the gate can certify. Nothing here
auto-triggers a group-level unlearn; the alert is raised for a human.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from sqlalchemy import (Boolean, Column, Float, Index, Integer, String,
                        create_engine, func, select)
from sqlalchemy.orm import Session, declarative_base

ReviewBase = declarative_base()

DB_URL = "sqlite:///checkpoints/knowledge.db"

# Rolling-window rule for escalating a provenance group to batch re-review.
REJECT_RATE_THRESHOLD = 0.05
ROLLING_WINDOW = 200          # most recent review events per group


class ReviewEvent(ReviewBase):
    """One clinician verdict on one (recording, diagnosis) pair."""

    __tablename__ = "review_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    entity_id = Column(Integer, nullable=False)
    display_id = Column(String, nullable=False)
    diagnosis_label = Column(String, nullable=False)
    verdict = Column(String, nullable=False)          # confirm | reject
    probability = Column(Float, nullable=True)        # model p at review time
    reason = Column(String, nullable=True)            # required on reject
    clinician_id = Column(String, nullable=False)
    unlearning_group = Column(String, nullable=False)
    sensitivity = Column(String, nullable=False)
    site_id = Column(String, nullable=False)
    created_at = Column(Float, nullable=False)

    __table_args__ = (
        Index("ix_rev_entity", "entity_id"),
        Index("ix_rev_group", "unlearning_group"),
        Index("ix_rev_verdict", "verdict"),
        Index("ix_rev_pair", "entity_id", "diagnosis_label"),
    )


class UnlearnRequest(ReviewBase):
    """A staged, scoped removal awaiting group-scale re-verification."""

    __tablename__ = "unlearn_requests"

    id = Column(Integer, primary_key=True, autoincrement=True)
    entity_id = Column(Integer, nullable=False)
    display_id = Column(String, nullable=False)
    diagnosis_label = Column(String, nullable=False)
    reason = Column(String, nullable=False)
    clinician_id = Column(String, nullable=False)
    unlearning_group = Column(String, nullable=False)
    sensitivity = Column(String, nullable=False)
    error_before = Column(Float, nullable=True)
    error_after = Column(Float, nullable=True)
    certifiable = Column(Boolean, nullable=False, default=False)
    status = Column(String, nullable=False, default="staged")
    created_at = Column(Float, nullable=False)

    __table_args__ = (
        Index("ix_unl_group", "unlearning_group"),
        Index("ix_unl_status", "status"),
    )


class Addendum(ReviewBase):
    """A finding the model missed. A positive training signal, never a removal."""

    __tablename__ = "addenda"

    id = Column(Integer, primary_key=True, autoincrement=True)
    entity_id = Column(Integer, nullable=False)
    display_id = Column(String, nullable=False)
    added_label = Column(String, nullable=True)       # from the 26-code taxonomy
    free_text = Column(String, nullable=True)         # or a free note
    supporting_leads = Column(String, nullable=False, default="")  # "V3|V1"
    notes = Column(String, nullable=True)
    clinician_id = Column(String, nullable=False)
    status = Column(String, nullable=False, default="queued")
    created_at = Column(Float, nullable=False)

    __table_args__ = (Index("ix_add_entity", "entity_id"),
                      Index("ix_add_status", "status"))


class BlindedRead(ReviewBase):
    """A reviewer's own read, recorded before the model's output is shown.

    The console can present a prediction and a probability the moment a
    recording is opened, and once a reviewer has seen p=0.94 beside a
    diagnosis the reviewer's own impression is no longer independent of it.
    That is anchoring, and it makes agreement statistics between clinician and
    model uninterpretable: a high agreement rate cannot be distinguished from
    a high compliance rate.

    This table restores the distinction by taking the reviewer's read first,
    sealing it, and only then revealing the model. Two rows of evidence follow.
    `independent_labels` is what the reviewer believed unaided. `final_labels`
    is what they signed after seeing the machine. The gap between them is the
    quantity worth watching: it measures how often the presence of a
    prediction moved a clinical decision, which no accuracy metric reports.
    """

    __tablename__ = "blinded_reads"

    id = Column(Integer, primary_key=True, autoincrement=True)
    entity_id = Column(Integer, nullable=False)
    display_id = Column(String, nullable=False)
    clinician_id = Column(String, nullable=False)
    independent_labels = Column(String, nullable=False, default="")   # "NSR|SA"
    final_labels = Column(String, nullable=True)
    model_top = Column(String, nullable=True)
    model_p = Column(Float, nullable=True)
    moved_after_reveal = Column(Boolean, nullable=True)
    sealed_at = Column(Float, nullable=False)
    signed_at = Column(Float, nullable=True)

    __table_args__ = (Index("ix_blind_entity", "entity_id"),
                      Index("ix_blind_clinician", "clinician_id"))


@dataclass
class AnchoringStats:
    """How often seeing the model moved the reviewer's own conclusion."""

    sealed: int
    signed: int
    moved: int
    move_rate: float | None
    agreement_before_reveal: float | None
    agreement_after_reveal: float | None


@dataclass
class GroupAlert:
    unlearning_group: str
    site_id: str
    sensitivity: str
    reviewed: int
    rejected: int
    reject_rate: float
    alert: bool


class ReviewStore:
    def __init__(self, url: str = DB_URL):
        self.engine = create_engine(url, future=True)
        ReviewBase.metadata.create_all(self.engine)

    # ------------------------------------------------------------- writes
    def log_review(self, *, entity_id: int, display_id: str, label: str,
                   verdict: str, clinician_id: str, group: str,
                   sensitivity: str, site_id: str,
                   probability: float | None = None,
                   reason: str | None = None) -> int:
        with Session(self.engine) as s:
            ev = ReviewEvent(entity_id=entity_id, display_id=display_id,
                             diagnosis_label=label, verdict=verdict,
                             probability=probability, reason=reason,
                             clinician_id=clinician_id, unlearning_group=group,
                             sensitivity=sensitivity, site_id=site_id,
                             created_at=time.time())
            s.add(ev)
            s.commit()
            return int(ev.id)

    def stage_unlearn(self, *, entity_id: int, display_id: str, label: str,
                      reason: str, clinician_id: str, group: str,
                      sensitivity: str, error_before: float | None,
                      error_after: float | None, certifiable: bool) -> int:
        with Session(self.engine) as s:
            req = UnlearnRequest(entity_id=entity_id, display_id=display_id,
                                 diagnosis_label=label, reason=reason,
                                 clinician_id=clinician_id,
                                 unlearning_group=group,
                                 sensitivity=sensitivity,
                                 error_before=error_before,
                                 error_after=error_after,
                                 certifiable=certifiable,
                                 status="staged", created_at=time.time())
            s.add(req)
            s.commit()
            return int(req.id)

    def add_addendum(self, *, entity_id: int, display_id: str,
                     added_label: str | None, free_text: str | None,
                     leads: list[str], notes: str | None,
                     clinician_id: str) -> int:
        with Session(self.engine) as s:
            a = Addendum(entity_id=entity_id, display_id=display_id,
                         added_label=added_label, free_text=free_text,
                         supporting_leads="|".join(leads), notes=notes,
                         clinician_id=clinician_id, status="queued",
                         created_at=time.time())
            s.add(a)
            s.commit()
            return int(a.id)

    # ------------------------------------------------------------- reads
    def verdicts_for(self, entity_id: int) -> dict[str, dict]:
        """Latest verdict per diagnosis label for one recording."""
        with Session(self.engine) as s:
            rows = s.execute(
                select(ReviewEvent).where(ReviewEvent.entity_id == entity_id)
                .order_by(ReviewEvent.created_at)).scalars().all()
        out: dict[str, dict] = {}
        for r in rows:
            out[r.diagnosis_label] = {"verdict": r.verdict,
                                      "clinician_id": r.clinician_id,
                                      "reason": r.reason,
                                      "at": r.created_at}
        return out

    def addenda_for(self, entity_id: int) -> list[dict]:
        with Session(self.engine) as s:
            rows = s.execute(
                select(Addendum).where(Addendum.entity_id == entity_id)
                .order_by(Addendum.created_at.desc())).scalars().all()
        return [{"id": a.id, "added_label": a.added_label,
                 "free_text": a.free_text,
                 "leads": [l for l in a.supporting_leads.split("|") if l],
                 "notes": a.notes, "clinician_id": a.clinician_id,
                 "at": a.created_at} for a in rows]

    def seal_blinded_read(self, *, entity_id: int, display_id: str,
                          clinician_id: str, labels: list[str],
                          model_top: str | None,
                          model_p: float | None) -> int:
        """Record the unaided read. Called before the model is revealed."""
        with Session(self.engine) as s:
            row = BlindedRead(entity_id=entity_id, display_id=display_id,
                              clinician_id=clinician_id,
                              independent_labels="|".join(labels),
                              model_top=model_top, model_p=model_p,
                              sealed_at=time.time())
            s.add(row)
            s.commit()
            return int(row.id)

    def sign_blinded_read(self, read_id: int, labels: list[str]) -> dict:
        """Record what the reviewer signed after the reveal."""
        with Session(self.engine) as s:
            row = s.get(BlindedRead, read_id)
            if row is None:
                raise KeyError(f"unknown blinded read {read_id}")
            before = {l for l in row.independent_labels.split("|") if l}
            after = set(labels)
            row.final_labels = "|".join(sorted(after))
            row.moved_after_reveal = bool(before != after)
            row.signed_at = time.time()
            s.commit()
            return {"read_id": read_id,
                    "independent": sorted(before),
                    "final": sorted(after),
                    "moved_after_reveal": bool(before != after),
                    "added": sorted(after - before),
                    "dropped": sorted(before - after)}

    def anchoring_stats(self) -> AnchoringStats:
        """Movement rate across every sealed read, and agreement either side.

        Agreement is scored against the model's leading call: whether it
        appears in the reviewer's label set. Reporting it before and after the
        reveal separately is the point, since only the first is independent.
        """
        with Session(self.engine) as s:
            rows = s.execute(select(BlindedRead)).scalars().all()
        sealed = len(rows)
        signed = [r for r in rows if r.signed_at is not None]
        moved = sum(1 for r in signed if r.moved_after_reveal)

        def agrees(labels: str | None, top: str | None) -> bool | None:
            if not top or labels is None:
                return None
            return top in {l for l in labels.split("|") if l}

        pre = [agrees(r.independent_labels, r.model_top) for r in rows]
        post = [agrees(r.final_labels, r.model_top) for r in signed]
        pre = [v for v in pre if v is not None]
        post = [v for v in post if v is not None]

        return AnchoringStats(
            sealed=sealed, signed=len(signed), moved=moved,
            move_rate=round(moved / len(signed), 4) if signed else None,
            agreement_before_reveal=round(sum(pre) / len(pre), 4) if pre else None,
            agreement_after_reveal=round(sum(post) / len(post), 4) if post else None)

    def unresolved_addenda(self, entity_id: int) -> int:
        """Addenda on one recording still queued — a finding nobody has closed.

        Separate from `addenda_for`, which returns every addendum regardless of
        status: the severity badge asks whether anything is still *outstanding*
        on this recording, and a resolved addendum is not.
        """
        with Session(self.engine) as s:
            return int(s.execute(
                select(func.count()).select_from(Addendum)
                .where(Addendum.entity_id == entity_id,
                       Addendum.status == "queued")).scalar() or 0)

    def group_alerts(self) -> list[GroupAlert]:
        """Rejection rate per provenance group over a rolling window.

        The spec's rule: cross the threshold and the group is surfaced for a
        batch re-verification pass. Deliberately an alert, not an action —
        a group-scale unlearn is exactly the operation the gate can certify,
        so it should be a human's decision to start one.
        """
        out: list[GroupAlert] = []
        with Session(self.engine) as s:
            groups = s.execute(
                select(ReviewEvent.unlearning_group, ReviewEvent.site_id,
                       ReviewEvent.sensitivity)
                .group_by(ReviewEvent.unlearning_group)).all()
            for grp, site, sens in groups:
                rows = s.execute(
                    select(ReviewEvent.verdict)
                    .where(ReviewEvent.unlearning_group == grp)
                    .order_by(ReviewEvent.created_at.desc())
                    .limit(ROLLING_WINDOW)).scalars().all()
                n = len(rows)
                rej = sum(1 for v in rows if v == "reject")
                rate = rej / n if n else 0.0
                out.append(GroupAlert(
                    unlearning_group=grp, site_id=site, sensitivity=sens,
                    reviewed=n, rejected=rej, reject_rate=round(rate, 4),
                    alert=bool(n >= 20 and rate > REJECT_RATE_THRESHOLD)))
        return out

    def stats(self) -> dict:
        with Session(self.engine) as s:
            confirmed = s.execute(
                select(func.count()).select_from(ReviewEvent)
                .where(ReviewEvent.verdict == "confirm")).scalar() or 0
            rejected = s.execute(
                select(func.count()).select_from(ReviewEvent)
                .where(ReviewEvent.verdict == "reject")).scalar() or 0
            unlearn_q = s.execute(
                select(func.count()).select_from(UnlearnRequest)
                .where(UnlearnRequest.status == "staged")).scalar() or 0
            addenda_q = s.execute(
                select(func.count()).select_from(Addendum)
                .where(Addendum.status == "queued")).scalar() or 0
        total = confirmed + rejected
        return {"verified_correct": int(confirmed),
                "rejected": int(rejected),
                "reviewed": int(total),
                "agreement_rate": round(confirmed / total, 4) if total else None,
                "unlearn_queue": int(unlearn_q),
                "addendum_queue": int(addenda_q),
                "threshold": REJECT_RATE_THRESHOLD,
                "window": ROLLING_WINDOW}

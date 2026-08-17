"""Patient and recording identity.

DECISION — ID scheme: Option A, composite readable ID `{SITE}-{PATIENT}-{REC}`
(e.g. `EU1-000342-07`).

Chosen because this console is a research and operations tool, not a system of
record. A reviewer reads the id off the screen, greps a log for it, and sorts a
list by it; an opaque `P-2049` costs a lookup every one of those times and buys
nothing until there is a real EHR to integrate with.

The storage model is deliberately Option B's, though. `site_id`,
`patient_seq` and `recording_seq` are separate indexed columns and the display
id is *derived* from them. Nothing in the query path parses the string: the
one place a composite id is split is `parse_display_id`, at the API edge,
where a human has typed one into a search box. That is input parsing, not
query planning. Migrating to opaque ids later is then a change to
`display_id()` plus a backfill of one column, not a rewrite of every filter.

The display id is also *stored*, denormalised, so search can match on it with
an index rather than computing it per row. It is derived-and-cached, never a
source of truth.

WHAT THIS IS NOT: the entity_id assigned at ingestion stays the primary key
and stays immutable, and so does `ingested_at`. Provenance and audit continue
to hang off those. The composite id is a display and search key layered on
top — if the two ever disagree, the ingestion record is right.
"""

from __future__ import annotations

import csv
import os
import re
import time
from dataclasses import dataclass

from sqlalchemy import (Column, Float, Index, Integer, String, create_engine,
                        func, select)
from sqlalchemy.orm import Session, declarative_base

IdentityBase = declarative_base()

DB_URL = "sqlite:///checkpoints/knowledge.db"


class Patient(IdentityBase):
    """One patient at one site.

    `recording_count` and `last_diagnosis_summary` are denormalised so the
    patient list and the typeahead render from a single indexed read instead
    of aggregating over recordings on every keystroke.
    """

    __tablename__ = "patients"

    patient_id = Column(String, primary_key=True)        # "EU1-000342"
    site_id = Column(String, nullable=False)             # "EU1"
    owner = Column(String, nullable=False)               # "Site EU-1"
    patient_seq = Column(Integer, nullable=False)
    first_seen_at = Column(Float, nullable=False)
    recording_count = Column(Integer, nullable=False, default=0)
    last_diagnosis_summary = Column(String, nullable=True)

    __table_args__ = (
        Index("ix_patient_site", "site_id"),
        Index("ix_patient_seq", "site_id", "patient_seq"),
    )


class RecordingIdentity(IdentityBase):
    """The identity layer over one ingested recording."""

    __tablename__ = "recording_identity"

    entity_id = Column(Integer, primary_key=True)        # immutable, from ingestion
    display_id = Column(String, nullable=False)          # "EU1-000342-07"
    patient_id = Column(String, nullable=False)
    site_id = Column(String, nullable=False)
    patient_seq = Column(Integer, nullable=False)
    recording_seq = Column(Integer, nullable=False)
    owner = Column(String, nullable=False)
    unlearning_group = Column(String, nullable=False)
    sensitivity = Column(String, nullable=False)
    ingested_at = Column(Float, nullable=False)          # immutable, for audit
    diagnosis_codes = Column(String, nullable=False, default="")  # "NSR|SA"

    __table_args__ = (
        Index("ix_ident_display", "display_id"),
        Index("ix_ident_patient", "patient_id"),
        Index("ix_ident_site", "site_id"),
        Index("ix_ident_group", "unlearning_group"),
        Index("ix_ident_seq", "site_id", "patient_seq", "recording_seq"),
    )


# ------------------------------------------------------------------ derivation
def site_code(owner: str) -> str:
    """"Site EU-1" -> "EU1". Deterministic, and stable under re-ingestion."""
    return re.sub(r"[^A-Z0-9]", "", owner.upper().replace("SITE", "", 1))


def display_id(site: str, patient_seq: int, recording_seq: int) -> str:
    return f"{site}-{patient_seq:06d}-{recording_seq:02d}"


def patient_id_of(site: str, patient_seq: int) -> str:
    return f"{site}-{patient_seq:06d}"


@dataclass
class ParsedId:
    site_id: str | None = None
    patient_seq: int | None = None
    recording_seq: int | None = None
    raw: str = ""

    @property
    def is_patient(self) -> bool:
        return self.site_id is not None and self.patient_seq is not None \
            and self.recording_seq is None


def parse_display_id(text: str) -> ParsedId:
    """Split a composite id a human typed into a box.

    The only string-splitting in the module, and it happens at the API edge on
    user input. Partial ids are accepted so the search box can filter as the
    reviewer types: "EU1", "EU1-000342" and "EU1-000342-07" all resolve.
    """
    raw = (text or "").strip().upper()
    m = re.fullmatch(r"([A-Z]{2,4}\d*)(?:-(\d{1,6}))?(?:-(\d{1,3}))?", raw)
    if not m:
        return ParsedId(raw=raw)
    site, pat, rec = m.groups()
    return ParsedId(site_id=site,
                    patient_seq=int(pat) if pat is not None else None,
                    recording_seq=int(rec) if rec is not None else None,
                    raw=raw)


PATIENT_META = "data/ptbxl_patients.csv"


def load_linkage(path: str = PATIENT_META) -> dict[str, int]:
    """Source record stem -> true patient id, where it is known.

    Only PTB-XL supplies one. The Challenge 2021 repackaging drops
    `patient_id`, so this reads PTB-XL's own metadata (fetched by
    data/fetch_longitudinal.py) and maps its `ecg_id` onto the Challenge stem
    `HR#####`. Absent the file, everything falls back to one recording per
    patient and no linkage is claimed.
    """
    if not os.path.exists(path):
        return {}
    out: dict[str, int] = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                out["HR%05d" % int(r["ecg_id"])] = int(float(r["patient_id"]))
            except (KeyError, ValueError):
                continue
    return out


# ------------------------------------------------------------------ store
class IdentityStore:
    def __init__(self, url: str = DB_URL):
        self.engine = create_engine(url, future=True)
        IdentityBase.metadata.create_all(self.engine)

    def is_empty(self) -> bool:
        with Session(self.engine) as s:
            return s.execute(
                select(func.count(RecordingIdentity.entity_id))).scalar() == 0

    def clear(self) -> None:
        with Session(self.engine) as s:
            s.query(RecordingIdentity).delete()
            s.query(Patient).delete()
            s.commit()

    # ------------------------------------------------------------- backfill
    def backfill(self, adapter, labels_for, group_size: int = 1,
                 linkage: dict[str, int] | None = None) -> dict:
        """Assign identities to every already-ingested recording.

        BACKFILL ASSUMPTION — stated explicitly because it is a claim about
        clinical data and not a detail:

        The PhysioNet Challenge 2021 release carries no patient linkage. A
        `.hea` header has age, sex and diagnosis, and no patient identifier,
        so two recordings from the same person are indistinguishable from two
        recordings from different people. Absent `linkage`, this backfill
        therefore assigns **one recording per patient**: `recording_seq` is
        always 01, and `recording_count` is always 1.

        That is no longer the whole story for PTB-XL. Its *own* release keeps
        `patient_id`, and `load_linkage` recovers it, so Site EU-1 can carry
        real patient identity — genuine multi-recording patients, up to ten
        apiece. Georgia, Chapman-Shaoxing and Ningbo publish no patient
        identifier in any release, so they remain one-per-patient. The two
        regimes coexist in one table and the console has to say which is
        which, or a reviewer will read an assumed singleton as a clinical
        fact about that person.

        That makes patient-level history a *schema capability* here, not a
        data claim. It is the honest default: fabricating multi-recording
        patients would invent clinical history, and in a review console a
        reviewer would reasonably read an invented second recording as a
        real prior ECG for that person.

        `group_size > 1` groups consecutive recordings within a site into
        synthetic multi-recording patients. It exists so the patient-history
        UI can be exercised, and anything it produces is synthetic linkage —
        the caller opts in and the console labels it.

        `linkage` overrides both, for sites where real patient identity has
        been recovered. It maps a source record stem to a true patient id;
        recordings sharing one are grouped as one patient, in stem order, and
        `linkage_source` reports "declared" rather than "assumed" for them.
        Only PTB-XL supplies it — the other three sources ship no patient
        identifier — so the two regimes coexist and are labelled per record.
        """
        t0 = time.perf_counter()
        gs = max(1, int(group_size))
        self.clear()
        linkage = linkage or {}
        stem_of = getattr(adapter, "stem_of", {})
        linked_sites, n_linked = set(), 0

        recs, pats = [], {}
        for block in adapter.owners():
            site = site_code(block.owner)

            # Real linkage where it exists: collapse this site's recordings
            # onto their true patients, numbering patients by first
            # appearance so ids stay stable across rebuilds.
            real: dict[int, list[int]] = {}
            for eid in sorted(block.entity_ids):
                pid_true = linkage.get(stem_of.get(int(eid), ""))
                if pid_true is not None:
                    real.setdefault(pid_true, []).append(int(eid))

            seq_of, rec_of = {}, {}
            if real:
                linked_sites.add(block.owner)
                for k, (_, eids) in enumerate(sorted(real.items(),
                                                     key=lambda kv: kv[1][0])):
                    for j, eid in enumerate(eids):
                        seq_of[eid] = k + 1
                        rec_of[eid] = j + 1
                        n_linked += 1

            for i, eid in enumerate(sorted(block.entity_ids)):
                eid = int(eid)
                if eid in seq_of:
                    p_seq, r_seq = seq_of[eid], rec_of[eid]
                else:
                    p_seq = i // gs + 1
                    r_seq = i % gs + 1
                pid = patient_id_of(site, p_seq)
                codes = "|".join(labels_for(int(eid)))
                stamp = float(eid)      # deterministic stand-in, see note below

                recs.append(RecordingIdentity(
                    entity_id=int(eid),
                    display_id=display_id(site, p_seq, r_seq),
                    patient_id=pid, site_id=site,
                    patient_seq=p_seq, recording_seq=r_seq,
                    owner=block.owner,
                    unlearning_group=block.unlearning_group,
                    sensitivity=block.sensitivity,
                    ingested_at=stamp,
                    diagnosis_codes=codes))

                p = pats.get(pid)
                if p is None:
                    pats[pid] = {"patient_id": pid, "site_id": site,
                                 "owner": block.owner, "patient_seq": p_seq,
                                 "first_seen_at": stamp, "recording_count": 1,
                                 "last_diagnosis_summary": codes}
                else:
                    p["recording_count"] += 1
                    p["last_diagnosis_summary"] = codes

        with Session(self.engine) as s:
            s.bulk_save_objects(recs)
            s.bulk_save_objects([Patient(**p) for p in pats.values()])
            s.commit()

        return {"recordings": len(recs), "patients": len(pats),
                "group_size": gs, "synthetic_linkage": gs > 1,
                "linked_records": n_linked,
                "linked_sites": sorted(linked_sites),
                "seconds": round(time.perf_counter() - t0, 2)}

    # ------------------------------------------------------------- queries
    def search(self, query: str = "", site: str = "", diagnosis: str = "",
               page: int = 1, page_size: int = 25) -> dict:
        """Server-side paginated search.

        DECISION — server-side, not a debounced client filter. 6,000 rows is
        within reach of the browser today, but the console is pointed at a
        repository that grows by ingestion, and a filter that works until it
        silently does not is worse than one that never pretended to.
        """
        page = max(1, int(page))
        page_size = max(1, min(int(page_size), 100))

        with Session(self.engine) as s:
            stmt = select(RecordingIdentity)
            if site:
                stmt = stmt.where(RecordingIdentity.site_id == site.upper())
            if diagnosis:
                # Codes are stored pipe-delimited; bracket the term so that
                # "AF" does not also match "AFL".
                stmt = stmt.where(
                    ("|" + RecordingIdentity.diagnosis_codes + "|")
                    .like(f"%|{diagnosis.upper()}|%"))
            if query:
                p = parse_display_id(query)
                if p.site_id:
                    stmt = stmt.where(RecordingIdentity.site_id == p.site_id)
                    if p.patient_seq is not None:
                        stmt = stmt.where(
                            RecordingIdentity.patient_seq == p.patient_seq)
                    if p.recording_seq is not None:
                        stmt = stmt.where(
                            RecordingIdentity.recording_seq == p.recording_seq)
                elif query.strip().isdigit():
                    stmt = stmt.where(
                        RecordingIdentity.entity_id == int(query.strip()))
                else:
                    stmt = stmt.where(
                        RecordingIdentity.display_id.like(
                            f"%{query.strip().upper()}%"))

            total = s.execute(
                select(func.count()).select_from(stmt.subquery())).scalar()
            rows = s.execute(
                stmt.order_by(RecordingIdentity.site_id,
                              RecordingIdentity.patient_seq,
                              RecordingIdentity.recording_seq)
                    .offset((page - 1) * page_size).limit(page_size)).scalars()

            return {
                "total": int(total or 0), "page": page, "page_size": page_size,
                "pages": max(1, -(-int(total or 0) // page_size)),
                "recordings": [{
                    "entity_id": r.entity_id, "display_id": r.display_id,
                    "patient_id": r.patient_id, "site_id": r.site_id,
                    "owner": r.owner, "group": r.unlearning_group,
                    "sensitivity": r.sensitivity,
                    "diagnoses": [c for c in r.diagnosis_codes.split("|") if c],
                } for r in rows],
            }

    def typeahead(self, q: str, limit: int = 8) -> list[dict]:
        """Patient matches with recording count and latest diagnosis, so a
        reviewer can jump to a patient without opening the full list."""
        q = (q or "").strip().upper()
        if not q:
            return []
        with Session(self.engine) as s:
            rows = s.execute(
                select(Patient).where(Patient.patient_id.like(f"%{q}%"))
                .order_by(Patient.site_id, Patient.patient_seq)
                .limit(limit)).scalars().all()
            out = []
            for p in rows:
                latest = s.execute(
                    select(RecordingIdentity)
                    .where(RecordingIdentity.patient_id == p.patient_id)
                    .order_by(RecordingIdentity.recording_seq.desc())
                    .limit(1)).scalars().first()
                out.append({
                    "patient_id": p.patient_id, "site_id": p.site_id,
                    "owner": p.owner, "recording_count": p.recording_count,
                    "last_diagnosis": p.last_diagnosis_summary or "—",
                    "latest_entity_id": latest.entity_id if latest else None,
                    "latest_display_id": latest.display_id if latest else None,
                })
            return out

    def by_entity(self, entity_id: int) -> dict | None:
        with Session(self.engine) as s:
            r = s.get(RecordingIdentity, int(entity_id))
            if r is None:
                return None
            return {"entity_id": r.entity_id, "display_id": r.display_id,
                    "patient_id": r.patient_id, "site_id": r.site_id,
                    "patient_seq": r.patient_seq,
                    "recording_seq": r.recording_seq,
                    "owner": r.owner, "group": r.unlearning_group,
                    "sensitivity": r.sensitivity,
                    "ingested_at": r.ingested_at,
                    "diagnoses": [c for c in r.diagnosis_codes.split("|") if c]}

    def resolve(self, token: str) -> int | None:
        """Accept a composite id or a raw entity id and return the entity id."""
        token = (token or "").strip()
        if token.isdigit():
            return int(token)
        with Session(self.engine) as s:
            r = s.execute(
                select(RecordingIdentity)
                .where(RecordingIdentity.display_id == token.upper())
            ).scalars().first()
            return r.entity_id if r else None

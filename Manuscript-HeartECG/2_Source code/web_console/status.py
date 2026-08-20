"""Unified severity status for the console — one badge over data already shown.

Two pure functions, no side effects and no I/O beyond reading the config once,
so both are unit-testable in isolation: `compute_diagnosis_status` and
`compute_erasure_status`. Each returns a `Status` and each has a matching
`*_action` helper producing the one-line suggested next step rendered under
the pill.

The badge is a *layer over* existing signals, never a replacement for one.
Lead attribution keeps its raw signed blue/orange bars; the gate keeps its own
ACCEPTED/REJECTED verdict and its reasons. Nothing here can accept a candidate
the gate rejected, and nothing here is compliance evidence.

FOUR PLACES THE SPEC AND THIS SYSTEM DISAGREE, resolved here and documented
because each one changes what an operator sees.

1. `dry_run_separable` is inverted relative to this codebase's `separability`.
   The spec reads separable-after-a-dry-run as "unlearning provably failed".
   In heart-forget, `verify.separability` is a probe over window *shape
   statistics* run BEFORE any parameter is touched, and a high value means the
   owners can be told apart, which is the precondition for removal to be
   possible at all — feasible is the healthy state, and the pipeline refuses
   the request when it is low. It is also a property of the data partition,
   not of the model, so it reads identically before and after removal and can
   never evidence a residual.

   So the parameter keeps its name and its rule (True -> CRITICAL), and the
   caller passes the signal that does carry the spec's meaning: the withdrawn
   knowledge is still recoverable from the candidate. That is the relearning
   attack the gate already runs, which is the system's headline result — a
   candidate scoring ForgetScore 1.00 and a better-than-oracle membership AUC,
   whose knowledge a brief fine-tune recovered anyway. `residual_recoverable`
   in `service/api.py` is that wiring, and the refusal path feeds it too: a
   request refused as infeasible is equally "do not mark verified".

2. GOOD is unreachable under a literal reading of the diagnosis rules.
   The spec's OK branch is "p > 0.65 but NOT high-risk", the GOOD branch is
   "p >= 0.85, NOT high-risk, no addenda", and the rules are first-match-wins
   top to bottom — so every case GOOD describes is caught by OK first and GOOD
   can never be returned. Since the spec also asks for tests covering all four
   branches, the intent is unambiguous: OK's confidence clause is bounded
   above by the GOOD threshold. Implemented as 0.65 < p < 0.85 for OK's first
   clause; the addenda clause is unbounded, as written.

3. Two input regions match no rule at all, and take a documented fallback.
   A top call below 0.35 with nothing outstanding, and a high-risk call
   between 0.65 and 0.85, both fall through every branch. Both are cases where
   the model has not made a call worth closing on, so both return BAD — the
   status whose action line asks for a second read. The alternative, defaulting
   to OK or GOOD, would file an unread finding as safe.

   The erasure rules have one such region: a ratio at or below deep_forget
   whose membership-inference check *failed*. Deep removal with the records
   still identifiable is contradictory evidence, not a clean forget, so it is
   BAD rather than GOOD.

4. Two statuses have two causes each but one action line, which made the card
   state things that were not true. CRITICAL fires either on a confident
   high-risk call or on the model contradicting a clinician, and the spec's
   single line asserts the second: a high-risk finding on a recording nobody
   has reviewed printed "conflicts with clinician review" when there was no
   review to conflict with. OK fires either on an open addendum or on a call
   confident but below the sign-off bar, and its line asserts the first — a
   live record at p=0.82 with no addenda printed "Unresolved addenda pending".

   Both spec strings are kept verbatim for the cause they actually describe,
   and each second cause gets its own line. `compute_diagnosis_status` still
   returns a bare `Status` as specified; the cause travels separately, via
   `diagnosis_verdict`, so the status contract is unchanged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum

import yaml

CONFIG = os.environ.get("HEART_FORGET_SEVERITY_CONFIG", "config/severity.yaml")


class Status(str, Enum):
    """Severity of what the card is showing, worst to best."""

    CRITICAL = "critical"
    BAD = "bad"
    OK = "ok"
    GOOD = "good"


@dataclass(frozen=True)
class DiagnosisThresholds:
    high_confidence: float = 0.85
    override_conflict: float = 0.5
    ambiguous_low: float = 0.35
    ambiguous_high: float = 0.65


@dataclass(frozen=True)
class ErasureThresholds:
    partial_forget: float = 0.5
    deep_forget: float = 0.1


@dataclass(frozen=True)
class SeverityConfig:
    high_risk_codes: frozenset[str]
    diagnosis: DiagnosisThresholds
    erasure: ErasureThresholds


def load_config(path: str = CONFIG) -> SeverityConfig:
    """Read `config/severity.yaml`. Falls back to the dataclass defaults.

    The defaults exist so that a missing config file degrades to the documented
    thresholds rather than crashing the console, but the high-risk set is left
    EMPTY in that case rather than guessed: silently escalating nothing is
    visible in the badge, whereas a hardcoded fallback list would be a clinical
    policy invented here and invisible to whoever edits the config.
    """
    try:
        with open(path) as fh:
            raw = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        raw = {}

    return SeverityConfig(
        high_risk_codes=frozenset(raw.get("high_risk_codes") or []),
        diagnosis=DiagnosisThresholds(**(raw.get("diagnosis") or {})),
        erasure=ErasureThresholds(**(raw.get("erasure") or {})),
    )


# ------------------------------------------------------------- action text
# Templates, not sentences built at the call site, so the wording for a status
# is one edit in one place. {top_code} and {p} interpolate.
DIAGNOSIS_ACTIONS = {
    Status.CRITICAL: ("High-confidence {top_code} conflicts with clinician "
                      "review — escalate before sign-off"),
    Status.BAD: ("{top_code} confidence is borderline (p={p}) — flag for "
                 "second read"),
    Status.OK: ("Unresolved addenda pending — confirm or reject before "
                "closing"),
    Status.GOOD: "High-confidence, no open findings — safe to confirm and close",
}

# Overrides for the second cause behind a status, so the line never asserts a
# clinician review or an addendum that does not exist. Keyed by the `Reason`
# the rules recorded; anything absent falls back to the status template above.
DIAGNOSIS_ACTIONS_BY_REASON = {
    "high_risk_confident": ("High-risk {top_code} at p={p} — escalate before "
                            "sign-off"),
    "confident_below_bar": ("{top_code} at p={p} is under the sign-off bar — "
                            "confirm to close"),
    "low_confidence": ("No confident call ({top_code} p={p}) — flag for "
                       "second read"),
    "high_risk_unconfident": ("High-risk {top_code} at p={p} is not "
                              "confident — flag for second read"),
    "no_diagnoses": "No diagnosis returned for this recording — nothing to close",
}

ERASURE_ACTIONS = {
    Status.CRITICAL: ("Residual influence still separable — unlearning did "
                      "not succeed, do not mark verified"),
    Status.BAD: ("Only partial forget achieved — re-run with a stronger "
                 "procedure"),
    Status.OK: ("Partial forget confirmed — awaiting membership-inference "
                "re-check"),
    Status.GOOD: ("Forget verified clean — safe to increment the verified "
                  "counter"),
}

# The spec asks for at most 80 characters and then supplies an 85-character
# string: the erasure CRITICAL line. Truncating it to 80 cuts exactly "do not
# mark verified" — the instruction the line exists to give, on the one status
# where getting it wrong deploys a model whose knowledge is still recoverable.
# So the budget is the longest supplied string rather than the stated 80, and
# the card's column is laid out for that. Anything longer still truncates, but
# on a word boundary, so a clipped line never ends mid-instruction.
ACTION_MAX_CHARS = 88


def _fit(text: str) -> str:
    """Hold the action line to the budget the card lays out for."""
    if len(text) <= ACTION_MAX_CHARS:
        return text
    cut = text[:ACTION_MAX_CHARS - 1]
    head, sep, _ = cut.rpartition(" ")
    return (head if sep and len(head) >= ACTION_MAX_CHARS // 2 else cut).rstrip() + "…"


def diagnosis_action(status: Status, top_code: str = "", p: float = 0.0,
                     reason: str | None = None) -> str:
    """The line under the pill. `reason` selects between the two causes a
    status can have; omitted, it falls back to the status's own template."""
    tpl = DIAGNOSIS_ACTIONS_BY_REASON.get(reason or "",
                                          DIAGNOSIS_ACTIONS[status])
    return _fit(tpl.format(top_code=top_code, p=f"{float(p):.2f}"))


def erasure_action(status: Status) -> str:
    return _fit(ERASURE_ACTIONS[status])


# --------------------------------------------------------------- diagnosis
def compute_diagnosis_status(diagnoses: list[dict],
                             high_risk_codes: set[str],
                             has_unresolved_addenda: bool,
                             thresholds: DiagnosisThresholds | None = None,
                             ) -> Status:
    """Severity of one recording's diagnosis card.

    `diagnoses` is a list of `{"code": str, "p": float, "true": bool | None}`.
    `true` is the CLINICIAN's verdict on that code — False meaning reviewed and
    rejected, None meaning not yet reviewed — and not the dataset's ground-truth
    label. The two are different things and only the first can put the model in
    conflict with a human; `service/api.py` sources it from the review store,
    while the `actual` column the card already prints stays the dataset label.

    The top diagnosis is the highest-p entry, taken by value rather than by
    position so the result does not depend on the caller's sort order. Rules
    are first-match-wins, in the order written.
    """
    return diagnosis_verdict(diagnoses, high_risk_codes,
                             has_unresolved_addenda, thresholds)[0]


def diagnosis_verdict(diagnoses: list[dict],
                      high_risk_codes: set[str],
                      has_unresolved_addenda: bool,
                      thresholds: DiagnosisThresholds | None = None,
                      ) -> tuple[Status, str]:
    """The same rules, returning which cause fired alongside the status.

    `compute_diagnosis_status` is the spec's contract and returns only the
    status. The cause is needed by the action line, because two statuses have
    two causes each and one wording cannot be true of both; see the module
    docstring.
    """
    t = thresholds or DiagnosisThresholds()
    if not diagnoses:
        # Nothing to read is not something to close on.
        return Status.BAD, "no_diagnoses"

    top = max(diagnoses, key=lambda d: float(d["p"]))
    p = float(top["p"])
    top_is_high_risk = top["code"] in high_risk_codes

    # CRITICAL — a confident high-risk call, or the model contradicting a
    # clinician who already rejected that finding.
    if top_is_high_risk and p >= t.high_confidence:
        return Status.CRITICAL, "high_risk_confident"
    if any(d.get("true") is False and float(d["p"]) >= t.override_conflict
           for d in diagnoses):
        return Status.CRITICAL, "clinician_conflict"

    # BAD — an ambiguous call, inclusive at both ends.
    if t.ambiguous_low <= p <= t.ambiguous_high:
        return Status.BAD, "ambiguous"

    # OK — confident but not yet closeable, or something outstanding on it.
    # The confidence clause stops at high_confidence so GOOD stays reachable;
    # see the module docstring. An open addendum is reported as the cause even
    # when the confidence clause also matched: it is the actionable one.
    if has_unresolved_addenda:
        return Status.OK, "addenda_pending"
    if t.ambiguous_high < p < t.high_confidence and not top_is_high_risk:
        return Status.OK, "confident_below_bar"

    # GOOD — confident, not high-risk, nothing outstanding.
    if p >= t.high_confidence and not top_is_high_risk \
            and not has_unresolved_addenda:
        return Status.GOOD, "clean"

    # Falls through: p below the ambiguous band, or a high-risk call between
    # the ambiguous band and high confidence. Neither is a finding to close on.
    return Status.BAD, ("high_risk_unconfident" if top_is_high_risk
                        else "low_confidence")


# ----------------------------------------------------------------- erasure
def compute_erasure_status(gain_nats_before: float,
                           gain_nats_after: float,
                           dry_run_separable: bool,
                           membership_inference_passed: bool | None,
                           thresholds: ErasureThresholds | None = None,
                           ) -> Status:
    """Severity of one erasure request's result.

    `gain_nats_*` are the withdrawn owner's learned information gain before and
    after removal — the same quantity experiment 10 reports, in nats, measured
    against an untrained model of identical architecture.

    `dry_run_separable` means the withdrawn knowledge is still recoverable from
    the candidate, which in this codebase is the relearning attack's verdict
    and not the pre-removal feasibility probe of the same name; see the module
    docstring for why.

    Raises ValueError when `gain_nats_before` is not positive, because the
    ratio the remaining rules are written in terms of is undefined there and a
    status returned anyway would be a severity with no measurement behind it.
    The caller omits the badge in that case.
    """
    t = thresholds or ErasureThresholds()

    if dry_run_separable:
        return Status.CRITICAL

    if gain_nats_before <= 0:
        raise ValueError("gain_nats_before must be positive to form a ratio; "
                         f"got {gain_nats_before!r}")

    ratio = gain_nats_after / gain_nats_before

    if ratio > t.partial_forget:
        return Status.BAD

    if t.deep_forget <= ratio <= t.partial_forget \
            or membership_inference_passed is None:
        return Status.OK

    if ratio <= t.deep_forget and membership_inference_passed is True:
        return Status.GOOD

    # Falls through: a deep forget whose membership-inference check failed.
    # The records are still identifiable, so this is not a clean forget.
    return Status.BAD

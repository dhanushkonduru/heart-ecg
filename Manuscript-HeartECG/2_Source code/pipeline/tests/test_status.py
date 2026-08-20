"""Unit tests for the two severity functions.

Both are pure, so every case here is a literal input and a literal expectation.
Thresholds are passed explicitly rather than read from `config/severity.yaml`,
so editing the deployed policy cannot silently rewrite what these tests assert.
The boundary cases are the point: 0.35, 0.5, 0.65 and 0.85 for diagnosis, 0.1
and 0.5 for the erasure ratio, each checked ON the value and on both sides.
"""

from __future__ import annotations

import pytest

from service.status import (ACTION_MAX_CHARS, DiagnosisThresholds,
                            ErasureThresholds, Status,
                            compute_diagnosis_status, compute_erasure_status,
                            diagnosis_action, diagnosis_verdict,
                            erasure_action, load_config)

DT = DiagnosisThresholds()
ET = ErasureThresholds()
HIGH_RISK = {"AF", "AFL", "LBBB", "PVC"}


def dx(code: str, p: float, true=None) -> dict:
    return {"code": code, "p": p, "true": true}


def status(diagnoses, addenda=False, high_risk=HIGH_RISK) -> Status:
    return compute_diagnosis_status(diagnoses, high_risk, addenda, DT)


# ------------------------------------------------------- diagnosis: branches
class TestDiagnosisBranches:
    def test_critical_high_risk_confident(self):
        assert status([dx("AF", 0.91)]) is Status.CRITICAL

    def test_critical_model_contradicts_clinician_rejection(self):
        # Top call is unremarkable; a *rejected* finding the model still
        # asserts at 0.62 is what makes this critical.
        assert status([dx("NSR", 0.95), dx("TAb", 0.62, true=False)]) \
            is Status.CRITICAL

    def test_bad_ambiguous_band(self):
        assert status([dx("NSR", 0.50)]) is Status.BAD

    def test_ok_confident_not_high_risk(self):
        assert status([dx("NSR", 0.75)]) is Status.OK

    def test_ok_unresolved_addenda_outrank_confidence(self):
        # Would be GOOD on confidence alone; the open addendum holds it at OK.
        assert status([dx("NSR", 0.97)], addenda=True) is Status.OK

    def test_good_confident_clean(self):
        assert status([dx("NSR", 0.94)]) is Status.GOOD

    def test_all_four_branches_are_reachable(self):
        # Guards the spec's unreachable-GOOD defect from coming back: if OK's
        # confidence clause loses its upper bound, GOOD disappears and this
        # collapses to three.
        seen = {
            status([dx("AF", 0.90)]),
            status([dx("NSR", 0.50)]),
            status([dx("NSR", 0.75)]),
            status([dx("NSR", 0.94)]),
        }
        assert seen == {Status.CRITICAL, Status.BAD, Status.OK, Status.GOOD}


# ----------------------------------------------------- diagnosis: boundaries
class TestDiagnosisBoundaries:
    @pytest.mark.parametrize("p,expected", [
        # Below the line a high-risk call is not OK — OK excludes high-risk,
        # so it takes the documented fallback rather than reading as healthy.
        (0.8499, Status.BAD),
        (0.85, Status.CRITICAL),    # ON the boundary — rule is >=
        (0.8501, Status.CRITICAL),
    ])
    def test_high_risk_at_high_confidence(self, p, expected):
        assert status([dx("AF", p)]) is expected

    @pytest.mark.parametrize("p,expected", [
        (0.8499, Status.OK),
        (0.85, Status.GOOD),        # ON the boundary — GOOD is >=
        (0.8501, Status.GOOD),
    ])
    def test_non_high_risk_at_high_confidence(self, p, expected):
        assert status([dx("NSR", p)]) is expected

    @pytest.mark.parametrize("p,expected", [
        (0.4999, Status.GOOD),      # rejected finding below the conflict line
        (0.50, Status.CRITICAL),    # ON the boundary — rule is >=
        (0.5001, Status.CRITICAL),
    ])
    def test_override_conflict_boundary(self, p, expected):
        assert status([dx("NSR", 0.95), dx("TAb", p, true=False)]) is expected

    @pytest.mark.parametrize("p,expected", [
        (0.3499, Status.BAD),       # below the band — fallback, also BAD
        (0.35, Status.BAD),         # ON the lower edge — inclusive
        (0.3501, Status.BAD),
    ])
    def test_ambiguous_low_boundary(self, p, expected):
        assert status([dx("NSR", p)]) is expected

    @pytest.mark.parametrize("p,expected", [
        (0.6499, Status.BAD),
        (0.65, Status.BAD),         # ON the upper edge — inclusive
        (0.6501, Status.OK),        # just past it
    ])
    def test_ambiguous_high_boundary(self, p, expected):
        assert status([dx("NSR", p)]) is expected

    def test_ambiguous_band_beats_high_risk(self):
        # A high-risk code inside the band is BAD, not CRITICAL: BAD is
        # evaluated first and the call is not confident enough to escalate.
        assert status([dx("AF", 0.50)]) is Status.BAD


# ------------------------------------------------------- diagnosis: fallback
class TestDiagnosisFallback:
    def test_low_confidence_falls_back_to_bad(self):
        # p < 0.35, nothing outstanding: matches no rule as written.
        assert status([dx("NSR", 0.20)]) is Status.BAD

    def test_high_risk_between_band_and_confidence_falls_back_to_bad(self):
        # 0.65 < p < 0.85 and high-risk: OK excludes it, CRITICAL needs 0.85.
        assert status([dx("AF", 0.75)]) is Status.BAD

    def test_low_confidence_with_addenda_is_ok(self):
        # The addenda clause is unbounded, so it catches this before fallback.
        assert status([dx("NSR", 0.20)], addenda=True) is Status.OK

    def test_empty_diagnoses_is_bad(self):
        assert status([]) is Status.BAD


# --------------------------------------------------------- diagnosis: inputs
class TestDiagnosisInputs:
    def test_top_is_by_probability_not_position(self):
        # Unsorted input: AF at 0.92 is the top call even though it is last.
        assert status([dx("NSR", 0.10), dx("SA", 0.05), dx("AF", 0.92)]) \
            is Status.CRITICAL

    def test_unreviewed_none_is_not_a_rejection(self):
        # true=None means not yet reviewed; only an explicit False conflicts.
        assert status([dx("NSR", 0.95), dx("TAb", 0.80, true=None)]) \
            is Status.GOOD

    def test_clinician_confirmation_is_not_a_conflict(self):
        assert status([dx("NSR", 0.95), dx("TAb", 0.80, true=True)]) \
            is Status.GOOD

    def test_empty_high_risk_set_never_escalates_on_risk(self):
        assert compute_diagnosis_status([dx("AF", 0.99)], set(), False, DT) \
            is Status.GOOD

    def test_high_risk_membership_is_exact_not_substring(self):
        # "AFL" must not match on "AF" being a prefix of it.
        assert compute_diagnosis_status([dx("AFL", 0.99)], {"AF"}, False, DT) \
            is Status.GOOD


# --------------------------------------------------------- erasure: branches
def erasure(before, after, separable=False, mia=True) -> Status:
    return compute_erasure_status(before, after, separable, mia, ET)


class TestErasureBranches:
    def test_critical_residual_still_recoverable(self):
        # Beats every other rule, including a ratio that would otherwise pass.
        assert erasure(13.5, 0.1, separable=True) is Status.CRITICAL

    def test_bad_less_than_half_removed(self):
        # The README's own measured cycle: 13.536 -> 9.903 nats, ratio 0.73.
        assert erasure(13.536, 9.903) is Status.BAD

    def test_ok_partial_forget(self):
        assert erasure(10.0, 3.0) is Status.OK

    def test_ok_membership_check_pending(self):
        # Deep enough for GOOD on ratio alone; pending MIA holds it at OK.
        assert erasure(10.0, 0.5, mia=None) is Status.OK

    def test_good_deep_forget_mia_passed(self):
        assert erasure(10.0, 0.5) is Status.GOOD

    def test_all_four_branches_are_reachable(self):
        seen = {
            erasure(10.0, 0.1, separable=True),
            erasure(10.0, 8.0),
            erasure(10.0, 3.0),
            erasure(10.0, 0.5),
        }
        assert seen == {Status.CRITICAL, Status.BAD, Status.OK, Status.GOOD}


# ------------------------------------------------------- erasure: boundaries
class TestErasureBoundaries:
    @pytest.mark.parametrize("ratio,expected", [
        (0.5001, Status.BAD),       # just above — "less than half removed"
        (0.5, Status.OK),           # ON the boundary — BAD is strictly >
        (0.4999, Status.OK),
    ])
    def test_partial_forget_boundary(self, ratio, expected):
        assert erasure(10.0, 10.0 * ratio) is expected

    @pytest.mark.parametrize("ratio,expected", [
        (0.1001, Status.OK),
        (0.1, Status.OK),           # ON the boundary — OK's range is inclusive
        (0.0999, Status.GOOD),      # just below, MIA passed
    ])
    def test_deep_forget_boundary(self, ratio, expected):
        assert erasure(10.0, 10.0 * ratio) is expected

    @pytest.mark.parametrize("ratio", [0.1, 0.0999])
    def test_deep_forget_boundary_when_mia_pending(self, ratio):
        # Pending MIA is OK on both sides of the deep-forget line.
        assert erasure(10.0, 10.0 * ratio, mia=None) is Status.OK

    def test_exact_zero_ratio_is_good(self):
        assert erasure(10.0, 0.0) is Status.GOOD


# --------------------------------------------------------- erasure: fallback
class TestErasureFallback:
    def test_deep_forget_with_failed_mia_is_bad(self):
        # Contradictory evidence: influence gone, records still identifiable.
        assert erasure(10.0, 0.05, mia=False) is Status.BAD

    def test_separable_beats_a_failed_mia(self):
        assert erasure(10.0, 0.05, separable=True, mia=False) is Status.CRITICAL

    @pytest.mark.parametrize("before", [0.0, -1.0])
    def test_non_positive_gain_before_raises(self, before):
        with pytest.raises(ValueError, match="must be positive"):
            erasure(before, 0.0)

    def test_non_positive_gain_before_still_reports_critical(self):
        # The residual check needs no ratio, so it is answered before the guard.
        assert erasure(0.0, 0.0, separable=True) is Status.CRITICAL


# ------------------------------------------------------------- action text
class TestActionText:
    @pytest.mark.parametrize("s", list(Status))
    def test_every_status_has_an_action_within_budget(self, s):
        assert 0 < len(diagnosis_action(s, "NSR", 0.5)) <= ACTION_MAX_CHARS
        assert 0 < len(erasure_action(s)) <= ACTION_MAX_CHARS

    def test_the_erasure_critical_line_is_never_clipped(self):
        # It is 85 chars against a stated 80-char cap, and the clipped form
        # ends "...do not mark ve…", dropping the instruction itself.
        got = erasure_action(Status.CRITICAL)
        assert got.endswith("do not mark verified")
        assert "…" not in got

    def test_diagnosis_action_interpolates(self):
        got = diagnosis_action(Status.BAD, "AF", 0.4231)
        assert "AF" in got and "p=0.42" in got

    def test_action_is_truncated_not_overflowed(self):
        long = diagnosis_action(Status.CRITICAL, "X" * 200, 0.9)
        assert len(long) <= ACTION_MAX_CHARS and long.endswith("…")

    def test_truncation_falls_on_a_word_boundary(self):
        # A long code pushes the tail past the budget; the clip must not land
        # inside a word.
        got = diagnosis_action(Status.CRITICAL, "AF" * 20, 0.9)
        assert got.endswith("…")
        assert not got[:-1].endswith(" ")
        assert " " in got


# ------------------------------------------------------- action truthfulness
class TestActionMatchesCause:
    """Each line must be true of the case that produced it.

    These are regressions for two lines that asserted a clinician review and
    an addendum that did not exist. Both were reachable from live data.
    """

    def reason(self, diagnoses, addenda=False):
        return diagnosis_verdict(diagnoses, HIGH_RISK, addenda, DT)[1]

    def line(self, diagnoses, addenda=False):
        st, why = diagnosis_verdict(diagnoses, HIGH_RISK, addenda, DT)
        top = max(diagnoses, key=lambda d: d["p"])
        return diagnosis_action(st, top["code"], top["p"], why)

    def test_high_risk_critical_does_not_claim_a_clinician_conflict(self):
        # Nobody has reviewed this recording; there is no conflict to cite.
        got = self.line([dx("AF", 0.93)])
        assert "clinician" not in got.lower()
        assert "AF" in got and "escalate" in got

    def test_clinician_conflict_keeps_the_spec_wording(self):
        got = self.line([dx("NSR", 0.95), dx("TAb", 0.71, true=False)])
        assert got == ("High-confidence NSR conflicts with clinician review — "
                       "escalate before sign-off")

    def test_confident_below_bar_does_not_claim_pending_addenda(self):
        # The live case: p=0.82, nothing queued.
        got = self.line([dx("LAD", 0.8168)])
        assert "addend" not in got.lower()
        assert "LAD" in got

    def test_addenda_ok_keeps_the_spec_wording(self):
        got = self.line([dx("NSR", 0.97)], addenda=True)
        assert got == ("Unresolved addenda pending — confirm or reject "
                       "before closing")

    def test_addenda_is_reported_over_the_confidence_clause(self):
        # Both clauses match at p=0.75 with an open addendum; the actionable
        # cause is the addendum.
        assert self.reason([dx("NSR", 0.75)], addenda=True) == "addenda_pending"

    def test_low_confidence_line_does_not_say_borderline(self):
        # p=0.12 is not "borderline", it is no call at all.
        got = self.line([dx("NSR", 0.12)])
        assert "borderline" not in got.lower()

    def test_every_reason_has_a_line_within_budget(self):
        cases = [
            ([dx("AF", 0.93)], False),
            ([dx("NSR", 0.95), dx("TAb", 0.71, true=False)], False),
            ([dx("NSR", 0.50)], False),
            ([dx("NSR", 0.97)], True),
            ([dx("NSR", 0.75)], False),
            ([dx("NSR", 0.94)], False),
            ([dx("NSR", 0.12)], False),
            ([dx("AF", 0.75)], False),
        ]
        reasons = set()
        for diagnoses, addenda in cases:
            st, why = diagnosis_verdict(diagnoses, HIGH_RISK, addenda, DT)
            reasons.add(why)
            top = max(diagnoses, key=lambda d: d["p"])
            line = diagnosis_action(st, top["code"], top["p"], why)
            assert 0 < len(line) <= 80, (why, line)
        assert len(reasons) == 8, reasons

    def test_empty_diagnoses_line_is_honest(self):
        st, why = diagnosis_verdict([], HIGH_RISK, False, DT)
        assert why == "no_diagnoses"
        assert "nothing to close" in diagnosis_action(st, "", 0.0, why)


class TestVerdictAgreesWithStatus:
    @pytest.mark.parametrize("diagnoses,addenda", [
        ([dx("AF", 0.93)], False),
        ([dx("NSR", 0.50)], False),
        ([dx("NSR", 0.75)], False),
        ([dx("NSR", 0.94)], False),
        ([dx("NSR", 0.97)], True),
        ([dx("NSR", 0.12)], False),
        ([dx("AF", 0.75)], False),
        ([], False),
    ])
    def test_same_status_from_both_entry_points(self, diagnoses, addenda):
        assert (compute_diagnosis_status(diagnoses, HIGH_RISK, addenda, DT)
                is diagnosis_verdict(diagnoses, HIGH_RISK, addenda, DT)[0])


# ----------------------------------------------------------------- config
class TestConfig:
    def test_shipped_config_loads_and_is_populated(self):
        c = load_config()
        assert "AF" in c.high_risk_codes
        assert c.diagnosis.high_confidence == 0.85
        assert c.erasure.deep_forget == 0.1

    def test_missing_config_falls_back_without_guessing_risk_codes(self):
        c = load_config("config/does_not_exist.yaml")
        assert c.high_risk_codes == frozenset()
        assert c.diagnosis.high_confidence == 0.85

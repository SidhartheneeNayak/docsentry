from datetime import date, timedelta

from docsentry.extraction.schemas import ClaimFields, LineItem, PolicyContext
from docsentry.verify.rules import evaluate_rules, retrieval_queries

START = date(2026, 1, 1)


def claim(days_after=400, **kw) -> ClaimFields:
    adm = START + timedelta(days=days_after)
    base = dict(patient_name="A", admission_date=adm, discharge_date=adm + timedelta(days=3),
                claim_submission_date=adm + timedelta(days=10), diagnosis="Dengue fever",
                total_claimed_amount=1000.0, line_items=[LineItem(description="x", amount=1000.0)])
    base.update(kw)
    return ClaimFields(**base)


def rules(f, **ctx):
    findings, checks, facts = evaluate_rules(f, PolicyContext(policy_start_date=START, **ctx))
    return {x.rule for x in findings}, {c.name: c.passed for c in checks}, facts


def test_clean_claim_fires_nothing():
    fired, checks, facts = rules(claim())
    assert fired == set()
    assert all(checks.values())
    assert facts["days_since_policy_start"] == 400


def test_initial_wait_and_accident_exception():
    assert "initial_30_day_wait" in rules(claim(10))[0]
    assert "initial_30_day_wait" not in rules(claim(10, is_accident=True))[0]


def test_prior_cover_waives_initial_wait():
    assert "initial_30_day_wait" not in rules(claim(10), prior_continuous_cover_months=18)[0]


def test_specific_disease_wait_boundary():
    assert "specific_disease_wait" in rules(claim(200, diagnosis="Senile cataract"))[0]
    assert "specific_disease_wait" not in rules(claim(400, diagnosis="Senile cataract"))[0]


def test_ped_wait_and_addon():
    f = claim(500, pre_existing_condition=True)
    assert "pre_existing_disease_wait" in rules(f)[0]
    assert "pre_existing_disease_wait" not in rules(f, addons=["ped_cover"])[0]
    assert "pre_existing_disease_wait" not in rules(claim(1200, pre_existing_condition=True))[0]


def test_permanent_exclusions():
    assert "diagnostics_only_admission" in rules(claim(admission_purpose="diagnostics_only"))[0]
    assert "alcohol_substance" in rules(claim(alcohol_or_substance_related=True))[0]
    assert "refractive_error" in rules(claim(procedure="LASIK refractive surgery"))[0]


def test_late_filing_is_review_not_reject():
    f = claim(claim_submission_date=START + timedelta(days=400 + 3 + 45))
    findings, _, facts = evaluate_rules(f, PolicyContext(policy_start_date=START))
    late = [x for x in findings if x.rule == "late_filing"]
    assert late and late[0].effect == "review" and facts["filing_delay_days"] == 45


def test_consistency_checks():
    _, checks, _ = rules(claim(total_claimed_amount=5000.0))
    assert checks["bill_total_matches_items"] is False
    adm = START + timedelta(days=400)
    _, checks, _ = rules(claim(discharge_date=adm - timedelta(days=1)))
    assert checks["date_order"] is False
    _, checks, _ = rules(claim(diagnosis=None))
    assert checks["required_fields"] is False


def test_retrieval_queries_follow_findings():
    f = claim(10, diagnosis="Hernia")
    findings, _, _ = evaluate_rules(f, PolicyContext(policy_start_date=START))
    qs = retrieval_queries(f, findings)
    assert any("30-day" in q for q in qs) and any("12 months" in q for q in qs)

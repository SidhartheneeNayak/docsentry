"""Deterministic checks. LLMs are bad at date arithmetic and good at reading clauses, so code
computes every number (days since inception, filing delay, bill totals) and proposes which clause
*should* apply. The reasoning model then has to confirm against the retrieved clause text.
The router automates a decision only when code and model agree.

The waiting periods and lists below mirror the ICICI Lombard Group Health (Floater) wording in
data/policies. In a multi-policy system they would be extracted per policy into a config table.
"""

from __future__ import annotations

from datetime import date

from docsentry.extraction.schemas import ClaimFields, PolicyContext, RuleFinding, VerificationCheck

SPECIFIC_WAITING_CONDITIONS = [
    "cataract", "benign prostatic hypertrophy", "prostatic hypertrophy", "hysterectomy", "fibromyoma",
    "menorrhagia", "hernia", "hydrocele", "fistula", "piles", "haemorrhoid", "hemorrhoid", "sinusitis",
]
PED_WAIT_MONTHS = 36
PED_ADDON_WAIT_MONTHS = 12
SPECIFIC_WAIT_MONTHS = 12
INITIAL_WAIT_DAYS = 30
FILING_DEADLINE_DAYS = 30
REFRACTIVE_TERMS = ["spectacle", "contact lens", "refractive", "lasik"]
DENTAL_TERMS = ["dental", "tooth", "teeth", "root canal"]


def months_between(a: date, b: date) -> float:
    return (b - a).days / 30.4375


def _text(f: ClaimFields) -> str:
    return " ".join(filter(None, [f.diagnosis, f.procedure, *[i.description for i in f.line_items]])).lower()


def evaluate_rules(f: ClaimFields, p: PolicyContext) -> tuple[list[RuleFinding], list[VerificationCheck], dict]:
    findings: list[RuleFinding] = []
    checks: list[VerificationCheck] = []
    facts: dict = {}
    text = _text(f)

    # ---- completeness / consistency ----------------------------------------------------------
    required = ["patient_name", "admission_date", "discharge_date", "diagnosis", "total_claimed_amount"]
    missing = [k for k in required if getattr(f, k) in (None, "")]
    checks.append(VerificationCheck(name="required_fields", passed=not missing,
                                    detail=f"missing: {missing}" if missing else "all present"))
    if f.admission_date and f.discharge_date:
        ok = f.discharge_date >= f.admission_date
        checks.append(VerificationCheck(name="date_order", passed=ok,
                                        detail="discharge before admission" if not ok else "ok",
                                        severity="review" if not ok else "info"))
        facts["length_of_stay_days"] = (f.discharge_date - f.admission_date).days
    if f.line_items and f.total_claimed_amount:
        s = round(sum(i.amount for i in f.line_items), 2)
        ok = abs(s - f.total_claimed_amount) <= max(1.0, 0.01 * f.total_claimed_amount)
        checks.append(VerificationCheck(name="bill_total_matches_items", passed=ok,
                                        detail=f"items sum {s} vs claimed {f.total_claimed_amount}",
                                        severity="review" if not ok else "info"))
    if f.total_claimed_amount and f.total_claimed_amount > p.sum_insured:
        checks.append(VerificationCheck(name="within_sum_insured", passed=False,
                                        detail=f"claimed {f.total_claimed_amount} > sum insured {p.sum_insured}"))

    # ---- waiting periods (need admission date) -----------------------------------------------
    if f.admission_date:
        days = (f.admission_date - p.policy_start_date).days
        months = months_between(p.policy_start_date, f.admission_date) + p.prior_continuous_cover_months
        facts.update(days_since_policy_start=days, effective_cover_months=round(months, 1))
        accident = bool(f.is_accident)

        if days < INITIAL_WAIT_DAYS and not accident and p.prior_continuous_cover_months <= 12:
            findings.append(RuleFinding(rule="initial_30_day_wait", clause_hint="Excl03", effect="reject",
                                        detail=f"admitted {days} days after policy start, illness (not accident)"))
        matched = [c for c in SPECIFIC_WAITING_CONDITIONS if c in text]
        if matched and months < SPECIFIC_WAIT_MONTHS and not accident:
            findings.append(RuleFinding(rule="specific_disease_wait", clause_hint="Excl02", effect="reject",
                                        detail=f"'{matched[0]}' within {months:.1f} months (< {SPECIFIC_WAIT_MONTHS})"))
        if f.pre_existing_condition:
            # the "Cover for Pre-Existing Diseases" add-on shortens the wait to 1 year
            wait = PED_ADDON_WAIT_MONTHS if "ped_cover" in p.addons else PED_WAIT_MONTHS
            if months < wait:
                findings.append(RuleFinding(rule="pre_existing_disease_wait", clause_hint="Excl01", effect="reject",
                                            detail=f"pre-existing condition, {months:.1f} months cover (< {wait})"))

    # ---- permanent exclusions -----------------------------------------------------------------
    if f.admission_purpose == "diagnostics_only":
        findings.append(RuleFinding(rule="diagnostics_only_admission", clause_hint="Excl04", effect="reject",
                                    detail="admission primarily for investigation/evaluation"))
    if f.alcohol_or_substance_related:
        findings.append(RuleFinding(rule="alcohol_substance", clause_hint="Excl12", effect="reject",
                                    detail="treatment related to alcohol/substance use"))
    if any(t in text for t in REFRACTIVE_TERMS):
        findings.append(RuleFinding(rule="refractive_error", clause_hint="Excl15", effect="reject",
                                    detail="spectacles / refractive error correction"))
    if any(t in text for t in DENTAL_TERMS) and "dental" not in p.addons and facts.get("length_of_stay_days", 1) == 0:
        findings.append(RuleFinding(rule="dental_without_hospitalisation", clause_hint="Specific Exclusions #3",
                                    effect="reject", detail="dental treatment without inpatient stay"))

    # ---- filing deadline (discretionary waiver -> human) --------------------------------------
    if f.discharge_date and f.claim_submission_date:
        delay = (f.claim_submission_date - f.discharge_date).days
        facts["filing_delay_days"] = delay
        if delay > FILING_DEADLINE_DAYS:
            findings.append(RuleFinding(rule="late_filing", clause_hint="III) CLAIM ADMINISTRATION #4",
                                        effect="review",
                                        detail=f"filed {delay} days after discharge (> {FILING_DEADLINE_DAYS}); "
                                               f"waiver is discretionary"))
    return findings, checks, facts


def retrieval_queries(f: ClaimFields, findings: list[RuleFinding]) -> list[str]:
    """Multi-query retrieval: one query about the medical event, one per rule that fired."""
    base = " ".join(filter(None, [f.diagnosis, f.procedure]))
    queries = [f"exclusions and waiting periods applicable to {base}" if base else "general exclusions"]
    templates = {
        "initial_30_day_wait": "30-day waiting period illness within 30 days of policy commencement except accident",
        "specific_disease_wait": f"specific waiting period 12 months listed conditions {base}",
        "pre_existing_disease_wait": "pre-existing diseases excluded until 36 months of continuous coverage",
        "diagnostics_only_admission": "admission primarily for diagnostics and evaluation purposes excluded",
        "alcohol_substance": "treatment for alcoholism drug or substance abuse excluded",
        "refractive_error": "refractive error spectacles contact lenses excluded",
        "dental_without_hospitalisation": "dental treatment or surgery unless requiring hospitalisation",
        "late_filing": "claim must be filed within 30 days from completion of treatment waiver",
    }
    queries += [templates[x.rule] for x in findings if x.rule in templates]
    return list(dict.fromkeys(queries))

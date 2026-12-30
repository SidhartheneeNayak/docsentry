"""Offline stand-in for the LLM (LLM_PROVIDER=fake).

Purpose: run the *whole* system - graph, DB, queue, API, eval harness - with no API key, in CI
and on first setup. It is NOT a model and its numbers are not results:
- extraction: a multi-layout label parser for the synthetic document templates. It cannot read
  images, so scanned documents come back empty and those claims (correctly) go to human review.
- reasoning: mirrors the code's rule findings and cites their clause if it was retrieved.
Real metrics come from running the eval with a real LLM_PROVIDER.
"""

from __future__ import annotations

import json
import re

from docsentry.extraction.classify import keyword_scores
from docsentry.extraction.extract import parse_date


def _g(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def _d(pattern: str, text: str) -> str | None:
    v = parse_date(_g(pattern, text) or "")
    if v is None:
        raw = _g(pattern, text)
        if raw:
            for fmt_try in (raw.replace("-", " "),):
                v = parse_date(fmt_try)
    return v.isoformat() if v else None


def _checkbox(label: str, text: str) -> bool | None:
    line = _g(rf"^{label}\s*:?\s*(.+)$", text)
    if line is None:
        return None
    if "[X] Yes" in line:
        return True
    if "[X] No" in line:
        return False
    return line.lower().startswith("y")


def _num(s: str | None) -> float | None:
    if not s:
        return None
    m = re.search(r"\d[\d,]*(?:\.\d+)?", s)
    return float(m.group(0).replace(",", "")) if m else None


def parse_document(text: str) -> dict:
    out: dict = {}
    out["patient_name"] = (_g(r"^Name of Patient\s*:\s*(.+)$", text) or _g(r"Member / Insured Person:\s*(.+?)\s{2,}", text)
                           or _g(r"^Patient Name\s*-\s*(.+)$", text) or _g(r"Patient:\s*([A-Z][a-z]+ [A-Z][a-z]+)", text))
    out["policy_number"] = _g(r"^Policy No\.?\s*:\s*(\S+)", text) or _g(r"Policy Ref:\s*(\S+)", text)
    out["hospital_name"] = (_g(r"^Name of Hospital\s*:\s*(.+)$", text) or _g(r"^Hospital:\s*(.+)$", text))
    if not out["hospital_name"]:
        first = text.strip().splitlines()[0] if text.strip() else ""
        if any(w in first.lower() for w in ("hospital", "centre", "institute", "speciality")):
            out["hospital_name"] = first.title() if first.isupper() else first
    out["hospital_pincode"] = _g(r"^[A-Za-z ,.]+-\s*(\d{6})\s*$", text)
    out["admission_date"] = (_d(r"Date of Admission\s*:\s*(.+)$", text) or _d(r"DOA:\s*(\S+)", text)
                             or _d(r"Admitted:\s*(\S+)", text) or _d(r"Period of stay\s*-\s*(\S+)", text)
                             or _d(r"Date of admission:\s*([^.]+)\.", text))
    out["discharge_date"] = (_d(r"Date of Discharge\s*:\s*(.+)$", text) or _d(r"DOD:\s*(\S+)", text)
                             or _d(r"Discharged:\s*(\S+)", text) or _d(r"Period of stay\s*-\s*\S+ to (\S+)", text)
                             or _d(r"Date of discharge:\s*([^.]+)\.", text))
    out["claim_submission_date"] = _d(r"Date of Claim Submission\s*:\s*(.+)$", text) or _d(r"Submitted on:\s*(\S+)", text)
    out["diagnosis"] = (_g(r"^Diagnosis\s*:\s*(.+)$", text) or _g(r"^Ailment / Illness:\s*(.+)$", text)
                        or _g(r"^Final diagnosis:\s*(.+?)\.?$", text))
    course = _g(r"^Course in hospital:\s*\n(.+)$", text)
    if course:
        out["procedure"] = course.split(". ")[0]
        out["admission_purpose"] = "diagnostics_only" if "evaluation and investigations only" in course else "treatment"
    out["is_accident"] = _checkbox(r"(?:Is this due to an accident\?|Injury due to accident)", text)
    out["pre_existing_condition"] = _checkbox(r"(?:Is the ailment pre-existing\?|Condition existed before policy start)",
                                              text)
    out["first_diagnosis_date"] = (_d(r"Date of First Diagnosis\s*:\s*(.+)$", text)
                                   or _d(r"first diagnosed on:\s*(\S+)", text))
    out["alcohol_or_substance_related"] = _checkbox(
        r"(?:Related to alcohol / substance use\?|Linked to consumption of alcohol/drugs)", text)
    out["total_claimed_amount"] = _num(_g(r"Total Amount Claimed\s*:\s*(.+)$", text)
                                       or _g(r"Claim amount \(INR\):\s*([\d,]+)", text))
    out["bank_ifsc"] = _g(r"IFSC(?: Code)?\s*:\s*([A-Z0-9]{11})", text)
    items = [{"description": d.strip(), "amount": _num(a)}
             for d, a in re.findall(r"^\d+\.\s+(.+?)\s{2,}([\d,]+\.\d{2})\s*$", text, re.MULTILINE)]
    items += [{"description": d.strip(), "amount": _num(a)}
              for d, a in re.findall(r"^- (.+?) \.{3,} INR ([\d,]+)$", text, re.MULTILINE)]
    out["line_items"] = items
    return {k: v for k, v in out.items() if v not in (None, "", [])} | {"line_items": items}


def oracle_responder(task: str, system: str, user: str) -> dict:
    if task == "classify":
        scores = keyword_scores(user)
        return {"doc_type": max(scores, key=scores.get), "confidence": 0.6}
    if task == "extract":
        text = user.split("<<<", 1)[-1].rsplit(">>>", 1)[0]
        return parse_document(text)
    if task == "extract_image":
        return {}  # the oracle cannot see images
    if task == "reason":
        rules_txt = user.split("RULE FINDINGS (from code)\n", 1)[1].split("\n\nRETRIEVED POLICY CLAUSES", 1)[0]
        findings = [] if rules_txt.strip() == "none fired" else json.loads(rules_txt)
        retrieved = set(re.findall(r"^\[([^\]]+)\] \(pages", user, re.MULTILINE))
        if any(f["effect"] == "review" for f in findings):
            return {"decision": "needs_review", "cited_clause_ids": [f["clause_hint"] for f in findings
                                                                      if f["clause_hint"] in retrieved],
                    "rationale": "Discretionary condition; human review needed.", "confidence": 0.8}
        rejects = [f["clause_hint"] for f in findings if f["effect"] == "reject"]
        if rejects:
            cited = [c for c in rejects if c in retrieved]
            if cited:
                return {"decision": "reject", "cited_clause_ids": cited,
                        "rationale": f"Clause {cited[0]} applies.", "confidence": 0.9}
            return {"decision": "needs_review", "cited_clause_ids": [], "rationale": "Clause not retrieved.",
                    "confidence": 0.5}
        return {"decision": "approve", "cited_clause_ids": [], "rationale": "No exclusion applies.",
                "confidence": 0.9}
    return {}

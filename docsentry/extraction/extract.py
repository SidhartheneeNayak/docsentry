"""Field extraction.

- extract_with_llm: text documents -> LLM; scanned/photographed documents -> vision LLM on page images.
- extract_with_regex: the "classic OCR + regex" baseline the LLM path is compared against in evals.
  It is written against one form layout on purpose: that is how these systems are built in practice,
  and the eval shows how it degrades when layouts change.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime

from pydantic import ValidationError

from docsentry.agent.prompts import EXTRACT_SYSTEM, EXTRACT_USER, EXTRACT_USER_IMAGE
from docsentry.extraction.schemas import ClaimFields, LineItem
from docsentry.llm import LLM

log = logging.getLogger("docsentry.extract")


def _coerce(raw: dict) -> ClaimFields:
    """Validate model output; drop individual bad fields instead of failing the whole document."""
    try:
        return ClaimFields(**raw)
    except ValidationError as exc:
        bad = {e["loc"][0] for e in exc.errors() if e["loc"]}
        log.info("Dropping unparseable fields from model output: %s", sorted(map(str, bad)))
        return ClaimFields(**{k: v for k, v in raw.items() if k not in bad and k in ClaimFields.model_fields})


def extract_with_llm(llm: LLM, doc_type: str, text: str | None = None,
                     images: list[bytes] | None = None) -> ClaimFields:
    if images:
        raw = llm.complete_json(EXTRACT_SYSTEM, EXTRACT_USER_IMAGE.format(doc_type=doc_type), images=images,
                                task="extract_image")
    else:
        raw = llm.complete_json(EXTRACT_SYSTEM, EXTRACT_USER.format(doc_type=doc_type, text=(text or "")[:12000]),
                                task="extract")
    return _coerce(raw)


# ----------------------------------------------------------------------------------------------
# Regex baseline
# ----------------------------------------------------------------------------------------------
_DATE_FORMATS = ("%d/%m/%Y", "%d-%m-%Y", "%Y-%m-%d", "%d.%m.%Y", "%d %b %Y", "%d %B %Y")


def parse_date(s: str | None) -> date | None:
    if not s:
        return None
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s.strip().rstrip(".,"))
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _grab(pattern: str, text: str) -> str | None:
    m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def _yes_no(v: str | None) -> bool | None:
    if v is None:
        return None
    return v.strip().lower().startswith("y")


def extract_with_regex(text: str) -> ClaimFields:
    """Hand-written patterns for the insurer's standard claim form + bill layout."""
    amount = _grab(r"^Total Amount Claimed\s*:\s*(?:Rs\.?|INR)?\s*([\d,]+(?:\.\d+)?)", text)
    items = [LineItem(description=d.strip(), amount=float(a.replace(",", "")))
             for d, a in re.findall(r"^\s*\d+\.\s+(.+?)\s{2,}([\d,]+\.\d{2})\s*$", text, re.MULTILINE)]
    purpose = _grab(r"^Purpose of Admission\s*:\s*(.+)$", text)
    return ClaimFields(
        patient_name=_grab(r"^Name of Patient\s*:\s*(.+)$", text),
        policy_number=_grab(r"^Policy No\.?\s*:\s*(\S+)", text),
        hospital_name=_grab(r"^Name of Hospital\s*:\s*(.+)$", text),
        hospital_pincode=_grab(r"^[A-Za-z ,.]+-\s*(\d{6})\s*$", text),
        admission_date=parse_date(_grab(r"^Date of Admission\s*:\s*(.+)$", text)),
        discharge_date=parse_date(_grab(r"^Date of Discharge\s*:\s*(.+)$", text)),
        claim_submission_date=parse_date(_grab(r"^Date of Claim Submission\s*:\s*(.+)$", text)),
        diagnosis=_grab(r"^Diagnosis\s*:\s*(.+)$", text),
        procedure=_grab(r"^Procedure\s*/?\s*Treatment\s*:\s*(.+)$", text),
        is_accident=_yes_no(_grab(r"^Is this due to an accident\??\s*:\s*(\w+)", text)),
        pre_existing_condition=_yes_no(_grab(r"^Is the ailment pre-existing\??\s*:\s*(\w+)", text)),
        first_diagnosis_date=parse_date(_grab(r"^Date of First Diagnosis\s*:\s*(.+)$", text)),
        alcohol_or_substance_related=_yes_no(_grab(r"^Related to alcohol / substance use\??\s*:\s*(\w+)", text)),
        admission_purpose=("diagnostics_only" if purpose and "diagnos" in purpose.lower() else
                           "treatment" if purpose else None),
        line_items=items,
        total_claimed_amount=float(amount.replace(",", "")) if amount else None,
        bank_ifsc=_grab(r"^IFSC Code\s*:\s*([A-Z0-9]{11})", text),
    )

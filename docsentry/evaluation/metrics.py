"""Scoring helpers shared by the eval runners."""

from __future__ import annotations

import re
import statistics
from difflib import SequenceMatcher


def norm(s) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def text_match(pred, gold, fuzzy: bool = False) -> bool:
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return p == g
    if p == g:
        return True
    if fuzzy:
        p2, g2 = re.sub(r"[^a-z0-9 ]", "", p), re.sub(r"[^a-z0-9 ]", "", g)
        return g2 in p2 or p2 in g2 or SequenceMatcher(None, p2, g2).ratio() >= 0.85
    return False


FIELD_KIND = {
    "patient_name": "text", "policy_number": "exact", "hospital_name": "fuzzy", "hospital_pincode": "exact",
    "admission_date": "exact", "discharge_date": "exact", "claim_submission_date": "exact",
    "diagnosis": "fuzzy", "procedure": "fuzzy", "is_accident": "exact", "pre_existing_condition": "exact",
    "first_diagnosis_date": "exact", "alcohol_or_substance_related": "exact", "admission_purpose": "exact",
    "total_claimed_amount": "number", "bank_ifsc": "exact", "line_items": "items",
}


def field_match(name: str, pred, gold) -> bool:
    kind = FIELD_KIND.get(name, "exact")
    if kind == "number":
        try:
            return pred is not None and abs(float(pred) - float(gold)) <= 1.0
        except (TypeError, ValueError):
            return False
    if kind == "items":
        pred = pred or []
        if len(pred) != len(gold):
            return False
        return abs(sum(float(i["amount"]) for i in pred) - sum(float(i["amount"]) for i in gold)) <= 1.0
    if kind in ("text", "fuzzy"):
        return text_match(pred, gold, fuzzy=(kind == "fuzzy"))
    if isinstance(gold, str):
        return norm(pred).replace(" ", "") == norm(gold).replace(" ", "")
    return pred == gold


def percentile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summary_stats(xs: list[float]) -> dict:
    return {"mean": round(statistics.mean(xs), 4) if xs else 0, "p50": round(percentile(xs, 0.5), 4),
            "p95": round(percentile(xs, 0.95), 4)}

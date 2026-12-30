"""Document-type classification: cheap deterministic first pass, model only when unsure.

Routing matters because each document type feeds different fields. Spending an LLM call to
recognise "HOSPITAL BILL" written in 20pt letters at the top of a page is waste, so keyword
scoring runs first and the model is consulted only when the margin is small.
"""

from __future__ import annotations

import re

import httpx

from docsentry.config import Settings
from docsentry.llm import LLM

KEYWORDS: dict[str, list[str]] = {
    "claim_form": ["claim form", "reimbursement claim", "declaration by the insured", "details of insured",
                   "bank account", "ifsc", "policy no", "signature of the insured"],
    "hospital_bill": ["hospital bill", "final bill", "invoice", "bill no", "room rent", "pharmacy",
                      "amount (inr)", "total amount", "gst", "net payable"],
    "discharge_summary": ["discharge summary", "date of discharge", "course in hospital", "chief complaints",
                          "condition at discharge", "history of present illness", "advice on discharge"],
}
LABELS = {"claim_form": "insurance claim form", "hospital_bill": "hospital bill or invoice",
          "discharge_summary": "hospital discharge summary", "other": "other document"}


def keyword_scores(text: str) -> dict[str, int]:
    low = re.sub(r"\s+", " ", text.lower())
    return {t: sum(low.count(k) for k in kws) for t, kws in KEYWORDS.items()}


def classify(text: str, settings: Settings, llm: LLM | None = None) -> tuple[str, float, str]:
    """Return (doc_type, confidence, method)."""
    scores = keyword_scores(text)
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    (top, s1), (_, s2) = ranked[0], ranked[1]
    if s1 >= 2 and s1 >= 2 * max(1, s2):
        return top, min(0.99, 0.6 + 0.08 * (s1 - s2)), "keywords"

    if settings.classifier == "hf_zeroshot" and settings.hf_token:
        return _hf_zero_shot(text, settings)
    if llm is not None:
        out = llm.complete_json(
            "You classify documents submitted with health insurance claims. "
            'Reply as JSON: {"doc_type": "claim_form|hospital_bill|discharge_summary|other", "confidence": 0-1}',
            text[:3000],
            task="classify",
        )
        dt = out.get("doc_type", "other")
        return (dt if dt in KEYWORDS or dt == "other" else "other"), float(out.get("confidence", 0.5)), "llm"
    return (top if s1 > 0 else "other"), 0.4, "keywords_low_margin"


def _hf_zero_shot(text: str, settings: Settings) -> tuple[str, float, str]:
    """facebook/bart-large-mnli via the HF router (the Phase 1 exercise, productionised)."""
    url = "https://router.huggingface.co/hf-inference/models/facebook/bart-large-mnli"
    resp = httpx.post(url, headers={"Authorization": f"Bearer {settings.hf_token}"}, timeout=30,
                      json={"inputs": text[:1500], "parameters": {"candidate_labels": list(LABELS.values())}})
    resp.raise_for_status()
    best = max(resp.json(), key=lambda r: r["score"])
    inv = {v: k for k, v in LABELS.items()}
    return inv[best["label"]], float(best["score"]), "hf_zeroshot"

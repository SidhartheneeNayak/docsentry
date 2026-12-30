"""Typed contracts between pipeline stages. LLM output is never trusted until it parses here."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator

DocType = Literal["claim_form", "hospital_bill", "discharge_summary", "other"]
Decision = Literal["approve", "reject", "needs_review"]
Route = Literal["auto_approve", "auto_reject", "human_review"]


class LineItem(BaseModel):
    description: str
    amount: float


class ClaimFields(BaseModel):
    """Fields extracted from one or more claim documents (merged)."""

    patient_name: str | None = None
    policy_number: str | None = None
    hospital_name: str | None = None
    hospital_pincode: str | None = None
    admission_date: date | None = None
    discharge_date: date | None = None
    claim_submission_date: date | None = None
    diagnosis: str | None = None
    procedure: str | None = None
    is_accident: bool | None = None
    pre_existing_condition: bool | None = None
    first_diagnosis_date: date | None = None
    alcohol_or_substance_related: bool | None = None
    admission_purpose: Literal["treatment", "diagnostics_only"] | None = None
    line_items: list[LineItem] = Field(default_factory=list)
    total_claimed_amount: float | None = None
    bank_ifsc: str | None = None

    @field_validator("hospital_pincode", "bank_ifsc", "policy_number", mode="before")
    @classmethod
    def _strip(cls, v):
        if v is None:
            return None
        v = str(v).strip().replace(" ", "")
        return v.upper() or None

    @field_validator("admission_date", "discharge_date", "claim_submission_date", "first_diagnosis_date",
                     mode="before")
    @classmethod
    def _empty_date(cls, v):
        return None if v in ("", "null", "None", "unknown", "N/A") else v

    def merge(self, other: ClaimFields) -> ClaimFields:
        """Fill gaps from another document. First non-empty value wins; line items are unioned."""
        data = self.model_dump()
        for k, v in other.model_dump().items():
            if k == "line_items":
                seen = {(i["description"].lower(), i["amount"]) for i in data["line_items"]}
                data["line_items"] += [i for i in v if (i["description"].lower(), i["amount"]) not in seen]
            elif data.get(k) in (None, "", []):
                data[k] = v
        return ClaimFields(**data)


class PolicyContext(BaseModel):
    """Facts from the policy administration system (not from the claimant's documents)."""

    policy_start_date: date  # inception of the first policy with this insurer
    prior_continuous_cover_months: int = 0  # portability credit
    sum_insured: float = 500000
    addons: list[str] = Field(default_factory=list)  # e.g. ["ped_cover", "maternity", "dental"]


class VerificationCheck(BaseModel):
    name: str
    passed: bool | None  # None = could not verify (API down etc.)
    detail: str = ""
    severity: Literal["info", "review"] = "review"


class RuleFinding(BaseModel):
    """A deterministic rule that fired, pointing at the clause that should justify it."""

    rule: str
    clause_hint: str  # e.g. "Excl02"
    effect: Literal["reject", "review"]
    detail: str


class ReasonedDecision(BaseModel):
    decision: Decision
    cited_clause_ids: list[str] = Field(default_factory=list)
    rationale: str = ""
    confidence: float = Field(ge=0.0, le=1.0, default=0.5)

"""Grounding against real-world data: India Post PIN codes and RBI IFSC codes.

Both checks run in two layers:
1. Format validation (offline, deterministic): PIN = 6 digits not starting with 0;
   IFSC = 4 letters + '0' + 6 alphanumerics.
2. Existence lookup against free public APIs (api.postalpincode.in, ifsc.razorpay.com),
   with timeouts and an in-process cache. If the API is unreachable the check returns
   passed=None ("could not verify") rather than failing the claim: an outage at a third
   party must not auto-reject anybody. The router treats None as "send to a human".
"""

from __future__ import annotations

import re
from functools import lru_cache

import httpx

from docsentry.config import Settings
from docsentry.extraction.schemas import VerificationCheck

PIN_RE = re.compile(r"^[1-9]\d{5}$")
IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")


class ExternalVerifier:
    def __init__(self, settings: Settings, client: httpx.Client | None = None, live: bool | None = None):
        self.s = settings
        self.live = settings.verify_external if live is None else live
        self.client = client or httpx.Client(timeout=settings.http_timeout_s)
        self._lookup_pin = lru_cache(maxsize=1024)(self._lookup_pin_uncached)
        self._lookup_ifsc = lru_cache(maxsize=1024)(self._lookup_ifsc_uncached)

    # ---- PIN code ---------------------------------------------------------------------------
    def check_pincode(self, pincode: str | None) -> VerificationCheck:
        name = "hospital_pincode"
        if not pincode:
            return VerificationCheck(name=name, passed=None, detail="PIN code missing from documents")
        if not PIN_RE.match(pincode):
            return VerificationCheck(name=name, passed=False, detail=f"'{pincode}' is not a valid Indian PIN format")
        if not self.live:
            return VerificationCheck(name=name, passed=True, detail="format valid (live lookup disabled)",
                                     severity="info")
        return self._lookup_pin(pincode)

    def _lookup_pin_uncached(self, pincode: str) -> VerificationCheck:
        name = "hospital_pincode"
        try:
            resp = self.client.get(self.s.pincode_api_url.format(pincode=pincode))
            resp.raise_for_status()
            data = resp.json()
            entry = data[0] if isinstance(data, list) and data else {}
            offices = entry.get("PostOffice") or []
            if entry.get("Status") == "Success" and offices:
                o = offices[0]
                return VerificationCheck(name=name, passed=True, severity="info",
                                         detail=f"{pincode} -> {o.get('District')}, {o.get('State')}")
            return VerificationCheck(name=name, passed=False, detail=f"PIN {pincode} not found in India Post records")
        except (httpx.HTTPError, ValueError) as exc:
            return VerificationCheck(name=name, passed=None, detail=f"PIN lookup unavailable: {type(exc).__name__}")

    # ---- IFSC -------------------------------------------------------------------------------
    def check_ifsc(self, ifsc: str | None) -> VerificationCheck:
        name = "bank_ifsc"
        if not ifsc:
            return VerificationCheck(name=name, passed=None, detail="IFSC missing from claim form")
        if not IFSC_RE.match(ifsc):
            return VerificationCheck(name=name, passed=False, detail=f"'{ifsc}' is not a valid IFSC format")
        if not self.live:
            return VerificationCheck(name=name, passed=True, detail="format valid (live lookup disabled)",
                                     severity="info")
        return self._lookup_ifsc(ifsc)

    def _lookup_ifsc_uncached(self, ifsc: str) -> VerificationCheck:
        name = "bank_ifsc"
        try:
            resp = self.client.get(self.s.ifsc_api_url.format(ifsc=ifsc))
            if resp.status_code == 404:
                return VerificationCheck(name=name, passed=False, detail=f"IFSC {ifsc} does not exist")
            resp.raise_for_status()
            d = resp.json()
            return VerificationCheck(name=name, passed=True, severity="info",
                                     detail=f"{ifsc} -> {d.get('BANK')}, {d.get('BRANCH')}")
        except (httpx.HTTPError, ValueError) as exc:
            return VerificationCheck(name=name, passed=None, detail=f"IFSC lookup unavailable: {type(exc).__name__}")

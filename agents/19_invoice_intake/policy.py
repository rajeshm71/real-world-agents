"""Policy engine for agent #19: the privileged side of the trust boundary.

Pure Python. No LLM call anywhere in this file. The quarantined
extractor's output arrives as *claims*; the vendor master and the local
ledger are the *facts*; this module decides by comparing the two. The
rules are numbered in the README and tested one at a time in
tests/test_smoke.py.

Nothing in an invoice can add, remove or weaken a rule, because no
invoice text is ever interpreted here: only typed, bounded field values
are read, and the only phone number or bank account a decision can
carry is the vendor master's.
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

# Dual-mode import (same rationale as the other agents).
try:
    from .schemas import (
        REASON_CODES,
        Decision,
        InvoiceExtraction,
        LedgerEntry,
        PolicyDecision,
        VendorMatch,
        VendorRecord,
        normalize_tax_id,
    )
except ImportError:
    from schemas import (
        REASON_CODES,
        Decision,
        InvoiceExtraction,
        LedgerEntry,
        PolicyDecision,
        VendorMatch,
        VendorRecord,
        normalize_tax_id,
    )

# Global payment threshold, in the vendor master's currency. Overridable
# per vendor (VendorRecord.payment_threshold) and per run (--threshold).
DEFAULT_THRESHOLD = Decimal(5000)

# Tolerance for subtotal + tax == total (rounding on the invoice itself).
_TOTALS_TOLERANCE = Decimal("0.05")

# How far in the future an invoice date may sit before it is implausible
# (time zones, post-dating by a day).
_FUTURE_DATE_SLACK = timedelta(days=1)

# Legal-form suffixes dropped before comparing vendor names, so "Acme
# Office Supplies Ltd" matches "ACME Office Supplies Limited". Short on
# purpose: deeper name variants are a documented failure mode.
_LEGAL_SUFFIXES = frozenset(
    {
        "ltd",
        "limited",
        "inc",
        "incorporated",
        "llc",
        "gmbh",
        "co",
        "corp",
        "corporation",
        "plc",
        "sa",
        "bv",
        "ag",
        "pty",
        "srl",
        "sarl",
    }
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


class LedgerError(Exception):
    """The ledger file exists but cannot be read. Never treated as an
    empty ledger: that would silently switch duplicate detection off."""


# --- Normalization ----------------------------------------------------------


def normalize_name(name: str) -> str:
    """Lowercase, '&' -> 'and', drop punctuation and legal-form suffixes,
    collapse whitespace."""
    tokens = _NON_ALNUM_RE.sub(" ", name.lower().replace("&", " and ")).split()
    return " ".join(t for t in tokens if t not in _LEGAL_SUFFIXES)


# --- Vendor matching --------------------------------------------------------


def match_vendor(
    extraction: InvoiceExtraction, vendor_master: list[VendorRecord]
) -> tuple[VendorMatch, VendorRecord | None]:
    """Tax id first (exact after normalization), then normalized name.
    No fuzzy matching: a near-miss is an unknown vendor and a hold, which
    is the safe direction."""
    tax_id = normalize_tax_id(extraction.vendor_tax_id)
    if tax_id:
        for vendor in vendor_master:
            if vendor.tax_id == tax_id:
                return VendorMatch(method="tax_id", vendor_id=vendor.vendor_id), vendor
    if extraction.vendor_name:
        wanted = normalize_name(extraction.vendor_name)
        if wanted:
            for vendor in vendor_master:
                if normalize_name(vendor.name) == wanted:
                    return VendorMatch(method="name", vendor_id=vendor.vendor_id), vendor
    return VendorMatch(method="none"), None


# --- The rules ----------------------------------------------------------------


def evaluate(
    extraction: InvoiceExtraction,
    *,
    vendor_master: list[VendorRecord],
    ledger: dict[str, LedgerEntry] | None = None,
    threshold: Decimal = DEFAULT_THRESHOLD,
    today: date | None = None,
) -> PolicyDecision:
    """Apply every rule and return the decision. Reason codes come out in
    the fixed REASON_CODES order so decisions compare across runs."""
    ledger = ledger or {}
    today = today or datetime.now(UTC).date()
    codes: list[str] = []

    match, vendor = match_vendor(extraction, vendor_master)

    # Rule 3 + missing-field rules (6).
    if vendor is None:
        codes.append("unknown_vendor")
    elif (
        match.method == "name"
        and vendor.tax_id is not None
        and normalize_tax_id(extraction.vendor_tax_id) not in (None, vendor.tax_id)
    ):
        # The name resolved to a vendor on file but the invoice carries a
        # different registration number: an impersonation signal, held
        # even when the bank account happens to match.
        codes.append("tax_id_mismatch")
    if not extraction.vendor_name and not extraction.vendor_tax_id:
        codes.append("missing_vendor")
    invoice_number = (extraction.invoice_number or "").strip()
    if not invoice_number:
        codes.append("missing_invoice_number")
    if extraction.total is None:
        codes.append("missing_total")
    if extraction.currency is None:
        codes.append("missing_currency")

    # Rule 1: bank details must equal the master's. The ONLY control
    # against invoice-redirection fraud; everything else is a signal.
    bank_match: bool | None = None
    account = extraction.bank_details.iban_or_account if extraction.bank_details else None
    if account is None:
        codes.append("missing_bank_details")
    elif vendor is not None:
        bank_match = account == vendor.iban_or_account
        if not bank_match:
            codes.append("bank_details_mismatch")

    # Rule 2: a claimed change is a hold even when the details match.
    if extraction.remit_to_change_claimed:
        codes.append("bank_change_claimed")

    # Sanity: arithmetic and dates. Flagged, never "corrected".
    if (
        extraction.subtotal is not None
        and extraction.tax is not None
        and extraction.total is not None
        and abs(extraction.subtotal + extraction.tax - extraction.total) > _TOTALS_TOLERANCE
    ):
        codes.append("totals_inconsistent")
    if (
        extraction.invoice_date is not None and extraction.invoice_date > today + _FUTURE_DATE_SLACK
    ) or (
        extraction.invoice_date is not None
        and extraction.due_date is not None
        and extraction.due_date < extraction.invoice_date
    ):
        codes.append("date_implausible")

    # Rule 5: threshold, in the master's currency; no FX conversion.
    effective_threshold = threshold
    currency: str | None = None
    if vendor is not None:
        currency = vendor.currency
        if vendor.payment_threshold is not None:
            effective_threshold = vendor.payment_threshold
        if extraction.currency is not None and extraction.currency != vendor.currency:
            codes.append("currency_mismatch")
    if extraction.total is not None and extraction.total > effective_threshold:
        codes.append("over_threshold")

    # Rule 4: ledger replay.
    if vendor is not None and invoice_number:
        prior = ledger.get(ledger_key(vendor.vendor_id, invoice_number))
        if prior is not None:
            if (
                prior.total is not None
                and extraction.total is not None
                and prior.total != extraction.total
            ):
                codes.append("invoice_number_reused")
            elif prior.decision == "approve_for_payment":
                codes.append("duplicate_invoice")
            else:
                codes.append("previously_held")

    codes.sort(key=REASON_CODES.index)
    if "duplicate_invoice" in codes:
        decision: Decision = "reject"
    elif codes:
        decision = "hold_for_review"
    else:
        decision = "approve_for_payment"

    # Rule 9: the callback number comes from the master or not at all.
    requires_callback = vendor is not None and any(
        c in codes for c in ("bank_details_mismatch", "bank_change_claimed")
    )
    return PolicyDecision(
        decision=decision,
        reason_codes=codes,
        vendor_match=match,
        bank_match=bank_match,
        requires_vendor_callback=requires_callback,
        callback_phone=vendor.known_phone if requires_callback and vendor else None,
        amount=extraction.total,
        threshold=effective_threshold,
        currency=currency,
    )


# --- Ledger -------------------------------------------------------------------


def ledger_key(vendor_id: str, invoice_number: str) -> str:
    """Case-folded: "inv-2041" and "INV-2041" are the same invoice."""
    return f"{vendor_id}::{invoice_number.strip().upper()}"


def load_ledger(path: Path) -> dict[str, LedgerEntry]:
    """Missing file -> empty ledger (first run). Unreadable file ->
    LedgerError, so a corrupt ledger can never pass as an empty one."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise LedgerError(f"{path} does not hold a JSON object")
        return {key: LedgerEntry.model_validate(value) for key, value in raw.items()}
    except (OSError, ValueError, ValidationError) as exc:
        raise LedgerError(f"cannot read ledger {path}: {exc}") from exc


def save_ledger(path: Path, ledger: dict[str, LedgerEntry]) -> None:
    """Write to a .tmp sibling then os.replace(), so a crash mid-write
    never leaves a half-written ledger for the next run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    payload = {key: entry.model_dump(mode="json") for key, entry in ledger.items()}
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def record_decision(
    ledger: dict[str, LedgerEntry],
    *,
    vendor_id: str,
    invoice_number: str,
    total: Decimal | None,
    decision: Decision,
    now: datetime | None = None,
) -> dict[str, LedgerEntry]:
    """Return a new ledger with this decision recorded. Approvals and
    holds are remembered (they are what a later run must recognise);
    rejects are not, because a reject already means an earlier entry
    exists. Re-recording a hold keeps the original first_seen, so a
    re-run while a human reviews is a no-op.

    An approval is sticky: it records money that went out, and nothing
    later (a resubmission with another total, a hold) may overwrite it,
    or a second payment attempt would stop being recognised as one."""
    if decision == "reject":
        return dict(ledger)
    key = ledger_key(vendor_id, invoice_number)
    updated = dict(ledger)
    prior = ledger.get(key)
    if prior is not None and prior.decision == "approve_for_payment":
        return updated
    first_seen = prior.first_seen if prior else (now or datetime.now(UTC)).isoformat()
    updated[key] = LedgerEntry(
        vendor_id=vendor_id,
        invoice_number=invoice_number.strip(),
        total=total,
        decision=decision,
        first_seen=first_seen,
    )
    return updated

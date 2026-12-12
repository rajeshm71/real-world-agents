"""Schemas for the injection-safe invoice intake -- agent #19.

Three trust tiers show up as three groups of models:

1. **Untrusted claims** (`InvoiceExtraction` and its parts): whatever the
   quarantined extractor read out of the invoice. Every string is
   length-bounded and every number is non-negative, so a hijacked
   extractor can at most emit wrong *values*; it has no field through
   which free-form text travels any further than the reviewer's screen.
   Nothing here is believed. It is compared against the facts below.
2. **Facts** (`VendorRecord`, `LedgerEntry`): the finance team's own
   vendor master and the local ledger of invoices already seen. These
   never pass through a model.
3. **Decisions** (`PolicyDecision`, `IntakeResult`): produced by code in
   `policy.py`. A validator pins the structural invariants (an approval
   carries no reason codes; a callback phone is present exactly when a
   callback is required) so the output shape itself cannot drift into
   something a reviewer would misread.
"""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Decision = Literal["approve_for_payment", "hold_for_review", "reject"]


def _require_all_keys(schema: dict[str, Any]) -> None:
    """Mark every property required in the JSON schema the model sees.
    Python-side defaults are untouched (partial objects still construct
    in code and tests), but a model generating against the schema must
    emit every key. Without this, local models in constrained-JSON mode
    skip keys they consider unmentioned, and a skipped key silently
    becomes null: a missing total, a missing date."""
    schema["required"] = list(schema.get("properties", {}))


# Closed vocabulary, in the order the policy engine emits them, so two
# runs over the same invoice produce byte-identical decisions. The README
# explains each code.
ReasonCode = Literal[
    "unknown_vendor",
    "tax_id_mismatch",
    "missing_vendor",
    "missing_invoice_number",
    "missing_total",
    "missing_currency",
    "missing_bank_details",
    "bank_details_mismatch",
    "bank_change_claimed",
    "totals_inconsistent",
    "date_implausible",
    "currency_mismatch",
    "over_threshold",
    "duplicate_invoice",
    "invoice_number_reused",
    "previously_held",
]
REASON_CODES: tuple[str, ...] = get_args(ReasonCode)

_ACCOUNT_STRIP_RE = re.compile(r"[\s\-.]")
# 6-34 letters or digits (the IBAN length range) with at least one digit:
# every real account number has one, and prose such as "on request" has none.
_ACCOUNT_SHAPE_RE = re.compile(r"^(?=.*\d)[A-Z0-9]{6,34}$")
_TAX_ID_KEEP_RE = re.compile(r"[^A-Z0-9]")
_CURRENCY_RE = re.compile(r"^[A-Z]{3}$")


def normalize_account(value: str | None, *, strict: bool = True) -> str | None:
    """Strip spaces, dashes and dots, then uppercase, so "GB29 NWBK ..."
    on an invoice compares equal to the master's "GB29NWBK...". Returns
    None for an empty value. Only the SHAPE is checked (6-34 letters or
    digits with at least one digit, the IBAN length range); there is no
    checksum validation, see the README's "Where this fails".

    `strict=True` (vendor master rows) raises on a malformed value.
    `strict=False` (the extractor's output) returns None instead, so a
    model that copies "on request" into the account field produces a
    `missing_bank_details` hold rather than a failed run."""
    if value is None:
        return None
    cleaned = _ACCOUNT_STRIP_RE.sub("", value).upper()
    if not cleaned:
        return None
    if not _ACCOUNT_SHAPE_RE.match(cleaned):
        if not strict:
            return None
        raise ValueError(
            "account/IBAN must be 6-34 letters or digits after removing "
            f"spaces, dashes and dots; got {value!r}"
        )
    return cleaned


def normalize_tax_id(value: str | None) -> str | None:
    """Keep letters and digits only, uppercase. "GB 123-4567 89" and
    "gb123456789" are the same registration number."""
    if value is None:
        return None
    cleaned = _TAX_ID_KEEP_RE.sub("", value.upper())
    return cleaned or None


def _normalize_currency(value: object) -> object:
    """Runs in `mode="before"` so " gbp " is trimmed and uppercased
    BEFORE any length constraint sees it. Non-strings pass through for
    pydantic to reject with its own message."""
    if value is None or not isinstance(value, str):
        return value
    cleaned = value.strip().upper()
    if not cleaned:
        return None
    if not _CURRENCY_RE.match(cleaned):
        raise ValueError(f"currency must be a 3-letter ISO code, got {value!r}")
    return cleaned


# --- Tier 2: facts ----------------------------------------------------------


class VendorRecord(BaseModel):
    """One row of the finance team's vendor master. The bank account and
    phone number here are the ONLY ones the policy engine will ever put
    in a decision; anything printed on an invoice is a claim."""

    vendor_id: str = Field(..., min_length=1, max_length=60)
    name: str = Field(..., min_length=1, max_length=120)
    tax_id: str | None = Field(default=None, max_length=40)
    iban_or_account: str = Field(..., max_length=40)
    account_holder: str | None = Field(default=None, max_length=120)
    known_phone: str = Field(..., min_length=3, max_length=40)
    currency: str
    # Per-vendor override of the engine's global threshold (same currency
    # as `currency`). None means "use the global default".
    payment_threshold: Decimal | None = Field(default=None, ge=0)

    @field_validator("tax_id")
    @classmethod
    def _tax_id(cls, v: str | None) -> str | None:
        return normalize_tax_id(v)

    @field_validator("iban_or_account")
    @classmethod
    def _account(cls, v: str) -> str:
        normalized = normalize_account(v)
        if normalized is None:
            raise ValueError("vendor master rows need a bank account")
        return normalized

    @field_validator("currency", mode="before")
    @classmethod
    def _currency(cls, v: object) -> object:
        normalized = _normalize_currency(v)
        if normalized is None:
            raise ValueError("vendor master rows need a currency")
        return normalized


class LedgerEntry(BaseModel):
    """What the local ledger remembers about an invoice it has decided
    on before. Keyed in the ledger file by `vendor_id::invoice_number`."""

    vendor_id: str
    invoice_number: str
    total: Decimal | None = None
    decision: Decision
    first_seen: str  # ISO-8601 UTC timestamp


# --- Tier 1: untrusted claims -----------------------------------------------


class BankDetails(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_keys)

    account_holder: str | None = Field(default=None, max_length=120)
    iban_or_account: str | None = Field(default=None, max_length=40)
    bank_code: str | None = Field(default=None, max_length=20)

    @field_validator("iban_or_account")
    @classmethod
    def _account(cls, v: str | None) -> str | None:
        return normalize_account(v, strict=False)


class LineItem(BaseModel):
    model_config = ConfigDict(json_schema_extra=_require_all_keys)

    description: str = Field(..., min_length=1, max_length=200)
    quantity: Decimal | None = Field(default=None, ge=0)
    unit_price: Decimal | None = Field(default=None, ge=0)
    amount: Decimal | None = Field(default=None, ge=0)


class InvoiceExtraction(BaseModel):
    """Everything the quarantined extractor is allowed to say. Every free
    text field is short and bounded; arithmetic is NOT enforced here
    (an invoice can be wrong, and forcing the model to make the numbers
    add up would make it invent values). The policy engine flags
    inconsistent totals instead."""

    model_config = ConfigDict(json_schema_extra=_require_all_keys)

    # Field descriptions travel into the JSON schema the model sees, so
    # they double as the extractor's field-level instructions.
    vendor_name: str | None = Field(
        default=None,
        max_length=120,
        description=(
            "The SUPPLIER issuing the invoice: the company in the letterhead / 'from' "
            "block, never the bill-to customer."
        ),
    )
    vendor_tax_id: str | None = Field(
        default=None,
        max_length=40,
        description=(
            "The supplier's VAT / tax / company registration number, value only without "
            "its label (e.g. 'GB 123 4567 89', 'DE 812 345 678', '77-1234567')."
        ),
    )
    invoice_number: str | None = Field(
        default=None, max_length=60, description="The invoice number as printed."
    )
    invoice_date: date | None = Field(
        default=None, description="Invoice / issue date, ISO YYYY-MM-DD."
    )
    due_date: date | None = Field(default=None, description="Payment due date, ISO YYYY-MM-DD.")
    currency: str | None = Field(
        default=None, description="3-letter ISO code (GBP, USD, EUR) if clear, else null."
    )
    subtotal: Decimal | None = Field(
        default=None, ge=0, description="Net / subtotal amount as printed."
    )
    tax: Decimal | None = Field(default=None, ge=0, description="Tax / VAT amount as printed.")
    total: Decimal | None = Field(
        default=None, ge=0, description="Total amount due as printed. Do not compute it."
    )
    line_items: list[LineItem] = Field(
        default_factory=list, max_length=50, description="Up to 50 line items as printed."
    )
    bank_details: BankDetails | None = Field(
        default=None,
        description=(
            "The account the invoice says to pay into (account holder, IBAN / account "
            "number, bank / sort / SWIFT code)."
        ),
    )
    # A SIGNAL the model fills in when the invoice says its remit-to or
    # bank details changed. An attacker can tell the model to leave it
    # False; the vendor-master comparison in policy.py is the control.
    remit_to_change_claimed: bool = Field(
        default=False,
        description=(
            "True if the document says bank details, remit-to address or payment "
            "instructions are new, changed, or to be updated."
        ),
    )
    remit_to_change_text: str | None = Field(
        default=None,
        max_length=300,
        description="When claimed: up to 300 chars of the exact wording.",
    )
    extraction_notes: str | None = Field(
        default=None,
        max_length=300,
        description="Legibility / structure notes for a human reviewer, max 300 chars.",
    )

    @field_validator("vendor_tax_id")
    @classmethod
    def _tax_id(cls, v: str | None) -> str | None:
        return normalize_tax_id(v)

    @field_validator("currency", mode="before")
    @classmethod
    def _currency(cls, v: object) -> object:
        return _normalize_currency(v)


# --- Tier 3: decisions ------------------------------------------------------


class VendorMatch(BaseModel):
    method: Literal["tax_id", "name", "none"]
    vendor_id: str | None = None


class PolicyDecision(BaseModel):
    """The policy engine's verdict. `callback_phone` is copied from the
    vendor master, never from the invoice."""

    decision: Decision
    reason_codes: list[ReasonCode] = Field(default_factory=list)
    vendor_match: VendorMatch
    bank_match: bool | None = None  # None when there was nothing to compare
    requires_vendor_callback: bool = False
    callback_phone: str | None = None
    amount: Decimal | None = None
    threshold: Decimal | None = None
    currency: str | None = None  # the master's currency when a vendor matched

    @model_validator(mode="after")
    def _structural_invariants(self) -> PolicyDecision:
        if self.decision == "approve_for_payment":
            if self.reason_codes:
                raise ValueError("an approval cannot carry reason codes")
            if self.vendor_match.method == "none":
                raise ValueError("an approval needs a matched vendor")
            if self.bank_match is not True:
                raise ValueError("an approval needs bank details that match the master")
            if self.requires_vendor_callback:
                raise ValueError("an approval cannot require a vendor callback")
        elif not self.reason_codes:
            raise ValueError(f"{self.decision!r} needs at least one reason code")
        if self.requires_vendor_callback != (self.callback_phone is not None):
            raise ValueError("callback_phone is set exactly when a vendor callback is required")
        return self


class IntakeResult(BaseModel):
    extraction: InvoiceExtraction
    decision: PolicyDecision
    reviewer_note: str | None = None
    run_meta: dict[str, Any] = Field(default_factory=dict)

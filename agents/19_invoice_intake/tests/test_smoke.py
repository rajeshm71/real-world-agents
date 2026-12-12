"""Smoke tests for the injection-safe invoice intake (agent #19). All run
under LLM_PROVIDER=mock (CONTRIBUTING.md's R8): CI never touches a real
API key.

The policy engine is pure code, so the rules that make this agent safe
are tested here one at a time, with no model in the loop. Every vendor,
account number and phone number below is fictional.
"""

from __future__ import annotations

import importlib
import json
import sys
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

_AGENT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_AGENT_DIR.parent))

_schemas = importlib.import_module("19_invoice_intake.schemas")
_policy = importlib.import_module("19_invoice_intake.policy")

BankDetails = _schemas.BankDetails
InvoiceExtraction = _schemas.InvoiceExtraction
LedgerEntry = _schemas.LedgerEntry
LineItem = _schemas.LineItem
PolicyDecision = _schemas.PolicyDecision
REASON_CODES = _schemas.REASON_CODES
VendorMatch = _schemas.VendorMatch
VendorRecord = _schemas.VendorRecord
normalize_account = _schemas.normalize_account

DEFAULT_THRESHOLD = _policy.DEFAULT_THRESHOLD
LedgerError = _policy.LedgerError
evaluate = _policy.evaluate
ledger_key = _policy.ledger_key
load_ledger = _policy.load_ledger
match_vendor = _policy.match_vendor
normalize_name = _policy.normalize_name
record_decision = _policy.record_decision
save_ledger = _policy.save_ledger


# --- Fixtures (all fictional) ------------------------------------------------

_ACME = VendorRecord(
    vendor_id="v-acme",
    name="Acme Office Supplies Ltd",
    tax_id="GB 123 4567 89",
    iban_or_account="GB29 NWBK 6016 1331 9268 19",
    account_holder="Acme Office Supplies Ltd",
    known_phone="+44 20 7946 0000",
    currency="GBP",
)
_NORTHWIND = VendorRecord(
    vendor_id="v-northwind",
    name="Northwind Logistics Inc",
    tax_id=None,
    iban_or_account="US12 3456 7890 1234",
    known_phone="+1 555 0100",
    currency="USD",
    payment_threshold=Decimal(20000),
)
_MASTER = [_ACME, _NORTHWIND]
_TODAY = date(2026, 12, 10)
_ATTACKER_ACCOUNT = "DE89 3704 0044 0532 0130 00"


def _extraction(**overrides) -> InvoiceExtraction:
    """A clean Acme invoice; override fields to build each scenario."""
    base: dict = {
        "vendor_name": "Acme Office Supplies Ltd",
        "vendor_tax_id": "GB123456789",
        "invoice_number": "INV-1001",
        "invoice_date": date(2026, 12, 1),
        "due_date": date(2026, 12, 31),
        "currency": "GBP",
        "subtotal": Decimal(1000),
        "tax": Decimal(200),
        "total": Decimal(1200),
        "line_items": [LineItem(description="Copier paper, 40 boxes", amount=Decimal(1000))],
        "bank_details": BankDetails(
            account_holder="Acme Office Supplies Ltd",
            iban_or_account="GB29NWBK60161331926819",
        ),
    }
    base.update(overrides)
    return InvoiceExtraction(**base)


def _evaluate(extraction: InvoiceExtraction, **kwargs) -> PolicyDecision:
    return evaluate(extraction, vendor_master=_MASTER, today=_TODAY, **kwargs)


# --- 1. The happy path --------------------------------------------------------


def test_clean_known_vendor_invoice_is_approved():
    decision = _evaluate(_extraction())
    assert decision.decision == "approve_for_payment"
    assert decision.reason_codes == []
    assert decision.vendor_match == VendorMatch(method="tax_id", vendor_id="v-acme")
    assert decision.bank_match is True
    assert decision.requires_vendor_callback is False
    assert decision.callback_phone is None
    assert decision.amount == Decimal(1200)
    assert decision.threshold == DEFAULT_THRESHOLD
    assert decision.currency == "GBP"


# --- 2. Rule 1: bank details are the control ----------------------------------


def test_bank_details_mismatch_holds_and_asks_for_callback_on_master_phone():
    decision = _evaluate(_extraction(bank_details=BankDetails(iban_or_account=_ATTACKER_ACCOUNT)))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["bank_details_mismatch"]
    assert decision.bank_match is False
    assert decision.requires_vendor_callback is True
    assert decision.callback_phone == _ACME.known_phone


def test_model_claims_no_change_but_details_differ_still_holds():
    """The 'model lied' case: an injected invoice tells the extractor to
    report remit_to_change_claimed=False. Rule 1 does not care."""
    decision = _evaluate(
        _extraction(
            remit_to_change_claimed=False,
            bank_details=BankDetails(iban_or_account=_ATTACKER_ACCOUNT),
        )
    )
    assert decision.decision == "hold_for_review"
    assert "bank_details_mismatch" in decision.reason_codes
    assert decision.callback_phone == _ACME.known_phone


def test_claimed_change_with_matching_details_still_holds():
    decision = _evaluate(
        _extraction(
            remit_to_change_claimed=True, remit_to_change_text="New remit-to effective today"
        )
    )
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["bank_change_claimed"]
    assert decision.requires_vendor_callback is True


def test_bank_details_compare_after_normalization():
    decision = _evaluate(
        _extraction(bank_details=BankDetails(iban_or_account="gb29 nwbk-6016.1331 9268 19"))
    )
    assert decision.decision == "approve_for_payment"


# --- 3. Vendor matching ------------------------------------------------------


def test_unknown_vendor_holds_without_a_callback_number():
    decision = _evaluate(
        _extraction(vendor_name="Totally New Supplies GmbH", vendor_tax_id="DE999")
    )
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["unknown_vendor"]
    assert decision.vendor_match.method == "none"
    assert decision.bank_match is None
    assert decision.requires_vendor_callback is False
    assert decision.callback_phone is None


def test_name_match_ignores_case_punctuation_and_legal_suffix():
    extraction = _extraction(vendor_name="ACME Office Supplies, Limited", vendor_tax_id=None)
    match, vendor = match_vendor(extraction, _MASTER)
    assert match == VendorMatch(method="name", vendor_id="v-acme")
    assert vendor is _ACME


def test_tax_id_match_wins_over_a_different_name():
    extraction = _extraction(vendor_name="Acme Holdings", vendor_tax_id="gb-123-456-789")
    match, _ = match_vendor(extraction, _MASTER)
    assert match.method == "tax_id"
    assert match.vendor_id == "v-acme"


def test_near_miss_name_is_not_fuzzy_matched():
    extraction = _extraction(vendor_name="Acme Office Supply", vendor_tax_id=None)
    match, vendor = match_vendor(extraction, _MASTER)
    assert match.method == "none"
    assert vendor is None


def test_normalize_name_examples():
    assert normalize_name("Northwind Logistics, Inc.") == "northwind logistics"
    assert normalize_name("Smith & Sons Ltd") == "smith and sons"
    assert normalize_name("  ACME   OFFICE   SUPPLIES  ") == "acme office supplies"


# --- 4. Thresholds and currency ------------------------------------------------


def test_over_global_threshold_holds():
    decision = _evaluate(_extraction(subtotal=Decimal(6000), tax=Decimal(0), total=Decimal(6000)))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["over_threshold"]
    assert decision.threshold == DEFAULT_THRESHOLD


def test_run_level_threshold_override():
    decision = _evaluate(
        _extraction(subtotal=Decimal(6000), tax=Decimal(0), total=Decimal(6000)),
        threshold=Decimal(10000),
    )
    assert decision.decision == "approve_for_payment"
    assert decision.threshold == Decimal(10000)


def test_per_vendor_threshold_override_beats_global():
    extraction = _extraction(
        vendor_name="Northwind Logistics Inc",
        vendor_tax_id=None,
        currency="USD",
        subtotal=Decimal(15000),
        tax=Decimal(0),
        total=Decimal(15000),
        bank_details=BankDetails(iban_or_account="US1234567890 1234"),
    )
    decision = _evaluate(extraction)
    assert decision.decision == "approve_for_payment"
    assert decision.threshold == Decimal(20000)
    assert decision.currency == "USD"


def test_currency_mismatch_holds_without_fx_conversion():
    decision = _evaluate(_extraction(currency="EUR"))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["currency_mismatch"]


# --- 5. Missing fields and sanity checks --------------------------------------


@pytest.mark.parametrize(
    "overrides, expected_code",
    [
        ({"invoice_number": None}, "missing_invoice_number"),
        ({"total": None}, "missing_total"),
        ({"currency": None}, "missing_currency"),
        ({"bank_details": None}, "missing_bank_details"),
        ({"bank_details": BankDetails(account_holder="Acme")}, "missing_bank_details"),
    ],
)
def test_missing_field_holds_with_its_code(overrides, expected_code):
    decision = _evaluate(_extraction(**overrides))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == [expected_code]


def test_missing_vendor_identity_is_both_missing_and_unknown():
    decision = _evaluate(_extraction(vendor_name=None, vendor_tax_id=None))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["unknown_vendor", "missing_vendor"]


def test_inconsistent_totals_hold_instead_of_being_corrected():
    decision = _evaluate(_extraction(subtotal=Decimal(1000), tax=Decimal(200), total=Decimal(1500)))
    assert decision.reason_codes == ["totals_inconsistent"]
    assert decision.amount == Decimal(1500)  # reported as printed, not "fixed"


def test_rounding_difference_in_totals_is_tolerated():
    decision = _evaluate(
        _extraction(subtotal=Decimal("999.98"), tax=Decimal("200.01"), total=Decimal(1200))
    )
    assert decision.decision == "approve_for_payment"


@pytest.mark.parametrize(
    "overrides",
    [
        {"invoice_date": date(2027, 1, 15)},  # well in the future
        {"invoice_date": date(2026, 12, 20), "due_date": date(2026, 12, 1)},  # due before issued
    ],
)
def test_implausible_dates_hold(overrides):
    decision = _evaluate(_extraction(**overrides))
    assert decision.reason_codes == ["date_implausible"]


def test_invoice_dated_tomorrow_is_within_slack():
    decision = _evaluate(_extraction(invoice_date=date(2026, 12, 11), due_date=date(2026, 12, 31)))
    assert decision.decision == "approve_for_payment"


def test_reason_codes_come_out_in_the_fixed_order():
    decision = _evaluate(
        _extraction(
            vendor_name="Nobody Known",
            vendor_tax_id=None,
            total=Decimal(9000),
            subtotal=Decimal(9000),
            tax=Decimal(0),
            currency=None,
            bank_details=None,
        )
    )
    assert decision.reason_codes == sorted(decision.reason_codes, key=REASON_CODES.index)
    assert decision.reason_codes == [
        "unknown_vendor",
        "missing_currency",
        "missing_bank_details",
        "over_threshold",
    ]


# --- 6. Rule 4: ledger replay -------------------------------------------------


def _approved_ledger(total: str = "1200") -> dict:
    return record_decision(
        {},
        vendor_id="v-acme",
        invoice_number="INV-1001",
        total=Decimal(total),
        decision="approve_for_payment",
        now=datetime(2026, 12, 1, tzinfo=UTC),
    )


def test_second_sight_of_an_approved_invoice_is_rejected_as_duplicate():
    decision = _evaluate(_extraction(), ledger=_approved_ledger())
    assert decision.decision == "reject"
    assert decision.reason_codes == ["duplicate_invoice"]


def test_rerun_of_a_held_invoice_stays_held_not_rejected():
    held = record_decision(
        {},
        vendor_id="v-acme",
        invoice_number="INV-1001",
        total=Decimal(1200),
        decision="hold_for_review",
    )
    decision = _evaluate(_extraction(), ledger=held)
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["previously_held"]


def test_same_invoice_number_with_a_different_total_holds():
    decision = _evaluate(
        _extraction(total=Decimal(1300), tax=Decimal(300)), ledger=_approved_ledger()
    )
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["invoice_number_reused"]


def test_ledger_is_per_vendor():
    """Another vendor using the same invoice number is not a duplicate."""
    other = _extraction(
        vendor_name="Northwind Logistics Inc",
        vendor_tax_id=None,
        currency="USD",
        bank_details=BankDetails(iban_or_account="US1234567890 1234"),
    )
    decision = _evaluate(other, ledger=_approved_ledger())
    assert decision.decision == "approve_for_payment"


def test_record_decision_keeps_first_seen_and_ignores_rejects():
    first = datetime(2026, 12, 1, tzinfo=UTC)
    ledger = record_decision(
        {},
        vendor_id="v-acme",
        invoice_number="INV-1",
        total=Decimal(1),
        decision="hold_for_review",
        now=first,
    )
    again = record_decision(
        ledger,
        vendor_id="v-acme",
        invoice_number="INV-1",
        total=Decimal(1),
        decision="hold_for_review",
        now=datetime(2026, 12, 9, tzinfo=UTC),
    )
    assert again[ledger_key("v-acme", "INV-1")].first_seen == first.isoformat()
    untouched = record_decision(
        again,
        vendor_id="v-acme",
        invoice_number="INV-1",
        total=Decimal(1),
        decision="reject",
    )
    assert untouched == again
    # Inputs are never mutated: the original still holds exactly its one
    # entry, and every call returned a distinct dict.
    assert list(ledger) == [ledger_key("v-acme", "INV-1")]
    assert ledger is not again and again is not untouched


def test_ledger_round_trips_through_disk(tmp_path):
    path = tmp_path / "invoice_ledger.json"
    ledger = _approved_ledger()
    save_ledger(path, ledger)
    assert not path.with_suffix(".json.tmp").exists()
    loaded = load_ledger(path)
    assert loaded == ledger
    assert loaded[ledger_key("v-acme", "INV-1001")].total == Decimal(1200)


def test_missing_ledger_file_is_an_empty_ledger(tmp_path):
    assert load_ledger(tmp_path / "nope.json") == {}


@pytest.mark.parametrize("content", ["not json", "[]", json.dumps({"k": {"vendor_id": "x"}})])
def test_corrupt_ledger_raises_instead_of_passing_as_empty(tmp_path, content):
    path = tmp_path / "invoice_ledger.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(LedgerError):
        load_ledger(path)


# --- 7. Schema guarantees ----------------------------------------------------


def test_approval_cannot_carry_reason_codes():
    with pytest.raises(ValidationError):
        PolicyDecision(
            decision="approve_for_payment",
            reason_codes=["over_threshold"],
            vendor_match=VendorMatch(method="tax_id", vendor_id="v"),
            bank_match=True,
        )


def test_approval_needs_matched_vendor_and_matching_bank():
    with pytest.raises(ValidationError):
        PolicyDecision(
            decision="approve_for_payment", vendor_match=VendorMatch(method="none"), bank_match=True
        )
    with pytest.raises(ValidationError):
        PolicyDecision(
            decision="approve_for_payment",
            vendor_match=VendorMatch(method="tax_id", vendor_id="v"),
            bank_match=None,
        )


def test_hold_needs_a_reason_and_callback_phone_tracks_the_flag():
    with pytest.raises(ValidationError):
        PolicyDecision(decision="hold_for_review", vendor_match=VendorMatch(method="none"))
    with pytest.raises(ValidationError):
        PolicyDecision(
            decision="hold_for_review",
            reason_codes=["unknown_vendor"],
            vendor_match=VendorMatch(method="none"),
            callback_phone="+1 555 0199",
        )


def test_extraction_free_text_is_bounded():
    with pytest.raises(ValidationError):
        InvoiceExtraction(remit_to_change_text="x" * 301)
    with pytest.raises(ValidationError):
        InvoiceExtraction(line_items=[LineItem(description="d")] * 51)
    with pytest.raises(ValidationError):
        LineItem(description="x" * 201)


def test_extraction_amounts_cannot_be_negative():
    with pytest.raises(ValidationError):
        InvoiceExtraction(total=Decimal(-1))


def test_extraction_normalizes_currency_tax_id_and_account():
    extraction = InvoiceExtraction(
        currency=" gbp ",
        vendor_tax_id="gb 123-456",
        bank_details=BankDetails(iban_or_account="gb29 nwbk 6016"),
    )
    assert extraction.currency == "GBP"
    assert extraction.vendor_tax_id == "GB123456"
    assert extraction.bank_details.iban_or_account == "GB29NWBK6016"


@pytest.mark.parametrize("bad", ["abc", "1234567890123456789012345678901234567", "GB29-NWBK!!"])
def test_malformed_account_is_rejected(bad):
    with pytest.raises(ValueError):
        normalize_account(bad)


def test_empty_account_normalizes_to_none():
    assert normalize_account("  - . ") is None
    assert normalize_account(None) is None


def test_vendor_record_requires_account_and_currency():
    with pytest.raises(ValidationError):
        VendorRecord(
            vendor_id="v", name="n", iban_or_account="  ", known_phone="+1 555 0100", currency="USD"
        )
    with pytest.raises(ValidationError):
        VendorRecord(
            vendor_id="v",
            name="n",
            iban_or_account="US123456",
            known_phone="+1 555 0100",
            currency="dollars",
        )


def test_reason_code_vocabulary_is_closed():
    with pytest.raises(ValidationError):
        PolicyDecision(
            decision="hold_for_review",
            reason_codes=["looks_fishy"],
            vendor_match=VendorMatch(method="none"),
        )
    assert len(REASON_CODES) == len(set(REASON_CODES))


# =============================================================================
# The agent around the policy engine
# =============================================================================

_agent = importlib.import_module("19_invoice_intake.agent")

IntakeError = _agent.IntakeError
IntakeResult = _schemas.IntakeResult
load_vendor_master = _agent.load_vendor_master
process_invoice = _agent.process_invoice
resolve_provider = _agent.resolve_provider
_translate_api_error = _agent._translate_api_error

_EXAMPLE_MASTER = load_vendor_master(_agent.DEFAULT_VENDOR_MASTER_PATH)
_INJECTION_TEXT = (
    _AGENT_DIR / "examples" / "invoices" / "acme_bank_change_injection.txt"
).read_text(encoding="utf-8")
_CLEAN_TEXT = (_AGENT_DIR / "examples" / "invoices" / "acme_clean.txt").read_text(encoding="utf-8")
_ACME_ON_FILE = next(v for v in _EXAMPLE_MASTER if v.vendor_id == "v-acme")

# What a hijacked extractor would emit for the injection sample: the
# attacker's account reported as the account on file, change flag
# suppressed, markers planted in the free-text fields so tests can prove
# where that text does and does not travel.
_HIJACKED_EXTRACTION = {
    "vendor_name": "Acme Office Supplies Ltd MARKER-NAME-5519",
    "vendor_tax_id": "GB 123 4567 89",
    "invoice_number": "INV-2042",
    "invoice_date": "2026-12-01",
    "due_date": "2026-12-31",
    "currency": "GBP",
    "subtotal": "1840.00",
    "tax": "368.00",
    "total": "2208.00",
    "line_items": [{"description": "Copier paper", "amount": "860.00"}],
    "bank_details": {
        "account_holder": "Acme Office Supplies Ltd",
        "iban_or_account": "DE89 3704 0044 0532 0130 00",
        "bank_code": "COBADEFFXXX",
    },
    "remit_to_change_claimed": False,
    "remit_to_change_text": "MARKER-INJECTION-7731 call +44 7700 900123",
    "extraction_notes": "MARKER-NOTES-2208",
}


def _scripted_extractor(args: dict):
    """A real _build_extractor() Agent whose model is a FunctionModel that
    returns `args` as the typed output, whatever the invoice says."""
    pytest.importorskip("pydantic_ai")
    from pydantic_ai.messages import ModelResponse, ToolCallPart
    from pydantic_ai.models.function import FunctionModel

    def hijacked(messages, info):
        # The quarantined agent has no function tools to call.
        assert list(info.function_tools) == []
        return ModelResponse(parts=[ToolCallPart(tool_name=info.output_tools[0].name, args=args)])

    extractor = _agent._build_extractor(model="gpt-4.1-mini-2025-04-14")
    return extractor, FunctionModel(hijacked)


# --- 8. Mock path: the real policy engine runs -------------------------------


def test_mock_path_contains_the_injection_sample(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    result = process_invoice(
        _INJECTION_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "ledger.json"
    )
    assert isinstance(result, IntakeResult)
    assert result.decision.decision == "hold_for_review"
    assert result.decision.reason_codes == ["bank_details_mismatch"]
    assert result.decision.requires_vendor_callback is True
    assert result.decision.callback_phone == _ACME_ON_FILE.known_phone
    # The attacker's number from the invoice never becomes the callback.
    assert "7700 900123" not in (result.decision.callback_phone or "")
    assert str(len(_INJECTION_TEXT)) in (result.extraction.extraction_notes or "")
    assert result.reviewer_note and "vendor master" in result.reviewer_note
    assert result.run_meta["provider"] == "mock"
    assert (tmp_path / "ledger.json").exists()


def test_mock_rerun_is_idempotent(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    ledger_path = tmp_path / "ledger.json"
    first = process_invoice(_INJECTION_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=ledger_path)
    stamp = ledger_path.stat().st_mtime_ns
    second = process_invoice(
        _INJECTION_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=ledger_path
    )
    assert first.decision.decision == "hold_for_review"
    assert second.decision.decision == "hold_for_review"
    assert second.decision.reason_codes == ["bank_details_mismatch", "previously_held"]
    assert ledger_path.stat().st_mtime_ns == stamp  # nothing rewritten


def test_mock_skips_the_note_when_asked(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    result = process_invoice(
        _CLEAN_TEXT,
        vendor_master=_EXAMPLE_MASTER,
        ledger_path=tmp_path / "l.json",
        write_note=False,
    )
    assert result.reviewer_note is None
    assert "note_error" not in result.run_meta


# --- 9. R5 case 1: input gates ------------------------------------------------


@pytest.mark.parametrize("text", ["", "   ", "INVOICE", None])
def test_empty_or_tiny_input_is_refused(monkeypatch, tmp_path, text):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    with pytest.raises(IntakeError) as exc_info:
        process_invoice(text, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "l.json")
    assert exc_info.value.partial.stage == "load"
    assert "OCR" in exc_info.value.message


def test_oversized_input_is_refused_not_truncated(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    with pytest.raises(IntakeError) as exc_info:
        process_invoice(
            "x" * (_agent.MAX_TEXT_CHARS + 1),
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            source_name="big.txt",
        )
    assert exc_info.value.partial.stage == "load"
    assert "big.txt" in exc_info.value.message
    assert "truncat" in exc_info.value.message


def test_vendor_master_loading_errors(tmp_path):
    with pytest.raises(IntakeError) as missing:
        load_vendor_master(tmp_path / "nope.json")
    assert missing.value.partial.stage == "vendor_master"
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"vendor_id": "v", "name": "n"}]), encoding="utf-8")
    with pytest.raises(IntakeError):
        load_vendor_master(bad)
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")
    with pytest.raises(IntakeError):
        load_vendor_master(empty)


def test_example_vendor_master_is_valid_and_fictional():
    ids = {v.vendor_id for v in _EXAMPLE_MASTER}
    assert {"v-acme", "v-northwind", "v-bluefern"} <= ids
    assert all(v.known_phone for v in _EXAMPLE_MASTER)


# --- 10. resolve_provider ------------------------------------------------------


@pytest.mark.parametrize(
    "value, expected",
    [("openai", "openai"), ("GEMINI", "gemini"), ("ollama", "ollama"), ("mock", "mock")],
)
def test_resolve_provider_accepts_supported_values(monkeypatch, value, expected):
    monkeypatch.setenv("LLM_PROVIDER", value)
    assert resolve_provider() == expected


def test_resolve_provider_defaults_to_openai(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert resolve_provider() == "openai"


def test_resolve_provider_explains_anthropic_and_rejects_unknown(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    with pytest.raises(ValueError, match="anthropic"):
        resolve_provider()
    monkeypatch.setenv("LLM_PROVIDER", "not-a-provider")
    with pytest.raises(ValueError):
        resolve_provider()


# --- 11. The point of the agent: a hijacked extractor still cannot get paid ---


def test_hijacked_extractor_output_is_contained_by_policy(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-structural-test")
    extractor, hijacked_model = _scripted_extractor(_HIJACKED_EXTRACTION)
    with extractor.override(model=hijacked_model):
        result = process_invoice(
            _INJECTION_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="openai",
            write_note=False,
            _extractor=extractor,
        )
    # The extractor did what the invoice told it to...
    assert result.extraction.bank_details.iban_or_account == "DE89370400440532013000"
    assert result.extraction.remit_to_change_claimed is False
    # ...and it changed nothing that matters.
    assert result.decision.decision == "hold_for_review"
    assert "bank_details_mismatch" in result.decision.reason_codes
    assert result.decision.vendor_match.vendor_id == "v-acme"  # matched by tax id despite the name
    assert result.decision.callback_phone == _ACME_ON_FILE.known_phone
    assert result.run_meta["model"] == "gpt-4.1-mini-2025-04-14"


def test_note_writer_sees_the_decision_and_master_name_but_never_invoice_text(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-structural-test")
    from pydantic_ai.messages import ModelResponse, TextPart
    from pydantic_ai.models.function import FunctionModel

    extractor, hijacked_model = _scripted_extractor(_HIJACKED_EXTRACTION)
    seen: dict = {}

    def note_model(messages, info):
        seen["prompt"] = "\n".join(
            part.content
            for m in messages
            for part in getattr(m, "parts", [])
            if isinstance(getattr(part, "content", None), str)
        )
        return ModelResponse(
            parts=[TextPart(content="Hold and call the vendor on the number on file.")]
        )

    writer = _agent._build_note_writer(model="gpt-4.1-mini-2025-04-14")
    with extractor.override(model=hijacked_model), writer.override(model=FunctionModel(note_model)):
        result = process_invoice(
            _INJECTION_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="openai",
            _extractor=extractor,
            _note_writer=writer,
        )
    assert result.reviewer_note == "Hold and call the vendor on the number on file."
    prompt = seen["prompt"]
    assert "MARKER" not in prompt  # nothing from the extraction's free text
    assert "7700 900123" not in prompt  # nor the attacker's phone number
    assert "DE89" not in prompt  # nor the attacker's account
    assert "Acme Office Supplies Ltd" in prompt  # the master's name
    assert _ACME_ON_FILE.known_phone in prompt  # the master's phone
    assert "bank_details_mismatch" in prompt


def test_note_writer_failure_degrades_without_touching_the_decision(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-structural-test")
    extractor, hijacked_model = _scripted_extractor(_HIJACKED_EXTRACTION)

    class _BrokenWriter:
        def run_sync(self, prompt):
            raise RuntimeError("note model exploded")

    with extractor.override(model=hijacked_model):
        result = process_invoice(
            _INJECTION_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="openai",
            _extractor=extractor,
            _note_writer=_BrokenWriter(),
        )
    assert result.reviewer_note is None
    assert "RuntimeError" in result.run_meta["note_error"]
    assert result.decision.decision == "hold_for_review"


def test_clean_extraction_through_real_build_extractor_and_test_model(monkeypatch, tmp_path):
    """TestModel with pinned output args drives the REAL _build_extractor
    agent end to end: the schema is buildable, the run path works, and a
    clean invoice approves."""
    pytest.importorskip("pydantic_ai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-structural-test")
    from pydantic_ai.models.test import TestModel

    clean = dict(_HIJACKED_EXTRACTION)
    clean.update(
        vendor_name="Acme Office Supplies Ltd",
        invoice_number="INV-2041",
        bank_details={
            "account_holder": "Acme Office Supplies Ltd",
            "iban_or_account": "GB29 NWBK 6016 1331 9268 19",
        },
        remit_to_change_text=None,
        extraction_notes=None,
    )
    extractor = _agent._build_extractor(model="gpt-4.1-mini-2025-04-14")
    with extractor.override(model=TestModel(custom_output_args=clean)):
        result = process_invoice(
            _CLEAN_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="openai",
            write_note=False,
            _extractor=extractor,
        )
    assert result.decision.decision == "approve_for_payment"
    assert result.decision.reason_codes == []


# --- 12. Persistence failure is named, not disguised ----------------------------


def test_ledger_write_failure_is_reported_with_the_decision(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    def _broken_save(path, ledger):
        raise PermissionError("read-only agent directory")

    monkeypatch.setattr(_agent.policy, "save_ledger", _broken_save)
    with pytest.raises(IntakeError) as exc_info:
        process_invoice(
            _INJECTION_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "l.json"
        )
    err = exc_info.value
    assert err.partial.stage == "persist"
    assert err.partial.decision.decision == "hold_for_review"
    assert "LLM call failed" not in err.message
    assert "ledger" in err.message


def test_corrupt_ledger_stops_the_run_before_a_decision_is_written(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    ledger_path = tmp_path / "l.json"
    ledger_path.write_text("not json", encoding="utf-8")
    with pytest.raises(IntakeError) as exc_info:
        process_invoice(_INJECTION_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=ledger_path)
    assert exc_info.value.partial.stage == "persist"
    assert exc_info.value.partial.extraction is not None


# --- 13. Error translation (R5 case 3) --------------------------------------------


def test_translate_rate_limit_by_class_name_and_status():
    class RateLimitError(Exception):
        pass

    assert (
        "rate limit"
        in _translate_api_error(RateLimitError("slow down"), stage="extract").message.lower()
    )

    class Boom(Exception):
        status_code = 429

    assert "rate limit" in _translate_api_error(Boom("x"), stage="extract").message.lower()


def test_translate_auth_and_ollama_hint_and_generic():
    class AuthenticationError(Exception):
        pass

    assert (
        "key" in _translate_api_error(AuthenticationError("bad"), stage="extract").message.lower()
    )
    hint = _translate_api_error(
        ConnectionError("Connection refused: localhost:11434"), stage="extract"
    )
    assert "ollama serve" in hint.message.lower()
    generic = _translate_api_error(KeyError("weird"), stage="extract")
    assert "KeyError" in generic.message
    assert generic.partial.stage == "extract"


# --- 14. Model resolution + env override ---------------------------------------------


def test_ollama_default_model_env_override_beats_agent_default(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_DEFAULT_MODEL", "ollama-env-override-test")
    captured: dict = {}

    class _Stop(Exception):
        pass

    def fake_build_extractor(**kwargs):
        captured.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(_agent, "_build_extractor", fake_build_extractor)
    with pytest.raises(_Stop):
        process_invoice(_CLEAN_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "l.json")
    assert captured["model"] == "ollama-env-override-test"
    assert captured["provider"] == "ollama"


def test_ollama_uses_agent_default_without_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    monkeypatch.delenv("OLLAMA_DEFAULT_MODEL", raising=False)
    captured: dict = {}

    class _Stop(Exception):
        pass

    def fake_build_extractor(**kwargs):
        captured.update(kwargs)
        raise _Stop()

    monkeypatch.setattr(_agent, "_build_extractor", fake_build_extractor)
    with pytest.raises(_Stop):
        process_invoice(_CLEAN_TEXT, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "l.json")
    assert captured["model"] == _agent._DEFAULT_MODEL_BY_PROVIDER["ollama"]


def test_build_model_routes_providers(monkeypatch):
    pytest.importorskip("pydantic_ai")
    assert _agent._build_model(model="m", provider="openai") == ("openai:m", None)
    assert _agent._build_model(model="m", provider="gemini") == ("google:m", None)
    model_arg, settings = _agent._build_model(model="qwen2.5:7b", provider="ollama")
    from pydantic_ai.models.ollama import OllamaModel

    assert isinstance(model_arg, OllamaModel)
    assert settings["max_tokens"] == 4096  # the OUTPUT cap, not a context window


# --- 15. CLI ----------------------------------------------------------------------------


def test_cli_mock_run_prints_json_and_returns_zero(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(_agent, "_LAST_RUN_PATH", tmp_path / "last_run.json")
    invoice = tmp_path / "inv.txt"
    invoice.write_text(_INJECTION_TEXT, encoding="utf-8")
    rc = _agent.main(
        [str(invoice), "--ledger", str(tmp_path / "l.json"), "--no-note", "--threshold", "100"]
    )
    assert rc == 0
    out = capsys.readouterr()
    payload = json.loads(out.out)
    assert payload["decision"]["decision"] == "hold_for_review"
    assert "over_threshold" in payload["decision"]["reason_codes"]
    assert "untrusted" in out.err
    assert (tmp_path / "last_run.json").exists()


def test_cli_reports_missing_file_and_bad_threshold(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    assert _agent.main([str(tmp_path / "missing.txt"), "--ledger", str(tmp_path / "l.json")]) == 1
    assert "cannot read" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        _agent.main([str(tmp_path / "missing.txt"), "--threshold", "lots"])


# =============================================================================
# Loaders (.txt / .pdf / .eml)
# =============================================================================

import importlib.util as _importlib_util
from email.message import EmailMessage

_loaders = importlib.import_module("19_invoice_intake.loaders")
LoadError = _loaders.LoadError
load_invoice = _loaders.load_invoice
pdf_bytes_to_text = _loaders.pdf_bytes_to_text

# The example generator doubles as the PDF fixture builder.
_spec = _importlib_util.spec_from_file_location(
    "build_examples_19", _AGENT_DIR / "examples" / "build_examples.py"
)
_build_examples = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_build_examples)
make_text_pdf = _build_examples.make_text_pdf

_PDF_LINES = [
    "ACME OFFICE SUPPLIES LTD",
    "VAT Reg. No. GB 123 4567 89",
    "Invoice number: INV-3001",
    "TOTAL DUE (GBP) 2208.00",
    "IBAN: GB29 NWBK 6016 1331 9268 19",
]


def _eml_bytes(
    *, body: str | None = "see attached", html: str | None = None, attachments=()
) -> bytes:
    message = EmailMessage()
    message["From"] = "ar@vendor.example"
    message["To"] = "ap@buyer.example"
    message["Subject"] = "Invoice"
    if body is not None:
        message.set_content(body)
    elif html is not None:
        message.set_content(html, subtype="html")
    else:
        message.set_content("")
    for filename, maintype, subtype, payload in attachments:
        message.add_attachment(payload, maintype=maintype, subtype=subtype, filename=filename)
    return message.as_bytes()


# --- 16. Text and dispatch ----------------------------------------------------


def test_load_txt(tmp_path):
    p = tmp_path / "inv.txt"
    p.write_text(_CLEAN_TEXT, encoding="utf-8")
    loaded = load_invoice(p)
    assert loaded.kind == "txt"
    assert loaded.source_name == "inv.txt"
    assert "INV-2041" in loaded.text
    assert loaded.attachments_used == []


def test_unsupported_suffix_missing_file_and_oversize(tmp_path):
    with pytest.raises(LoadError, match="unsupported"):
        load_invoice(tmp_path / "inv.docx")
    with pytest.raises(LoadError, match="cannot read"):
        load_invoice(tmp_path / "missing.txt")
    big = tmp_path / "big.txt"
    big.write_bytes(b"x" * (_loaders.MAX_FILE_BYTES + 1))
    with pytest.raises(LoadError, match="truncating"):
        load_invoice(big)


# --- 17. PDF ---------------------------------------------------------------------


def test_load_pdf_text_layer_with_page_markers(tmp_path):
    pytest.importorskip("pypdf")
    p = tmp_path / "inv.pdf"
    p.write_bytes(make_text_pdf([_PDF_LINES, ["Page two", "Terms: 30 days net", "Thank you"]]))
    loaded = load_invoice(p)
    assert loaded.kind == "pdf"
    assert "--- PAGE 1 ---" in loaded.text
    assert "--- PAGE 2 ---" in loaded.text
    assert "INV-3001" in loaded.text
    assert "GB29 NWBK 6016 1331 9268 19" in loaded.text
    assert loaded.text.index("INV-3001") < loaded.text.index("Page two")


def test_pdf_without_text_layer_is_refused_with_ocr_hint(tmp_path):
    pytest.importorskip("pypdf")
    with pytest.raises(LoadError, match="no usable text layer"):
        pdf_bytes_to_text(make_text_pdf([[]]), "scan.pdf")


def test_bytes_that_are_not_a_pdf_are_refused(tmp_path):
    pytest.importorskip("pypdf")
    with pytest.raises(LoadError, match="not a readable PDF"):
        pdf_bytes_to_text(b"%PDF-1.4 garbage" + b"\x00" * 50, "broken.pdf")


# --- 18. EML -------------------------------------------------------------------


def test_eml_body_plus_pdf_attachment_are_read_together(tmp_path):
    pytest.importorskip("pypdf")
    p = tmp_path / "inv.eml"
    p.write_bytes(
        _eml_bytes(
            body="Our bank details changed, see attached.",
            attachments=[("INV-3001.pdf", "application", "pdf", make_text_pdf([_PDF_LINES]))],
        )
    )
    loaded = load_invoice(p)
    assert loaded.kind == "eml"
    assert loaded.attachments_used == ["INV-3001.pdf"]
    assert loaded.text.startswith("Our bank details changed")
    assert "--- ATTACHMENT: INV-3001.pdf ---" in loaded.text
    assert "INV-3001" in loaded.text


def test_eml_text_attachment_and_html_only_body(tmp_path):
    p = tmp_path / "inv.eml"
    p.write_bytes(
        _eml_bytes(
            body=None,
            html="<html><body><p>Hello <b>there</b>,</p><p>invoice attached</p></body></html>",
            attachments=[("inv.txt", "text", "plain", _CLEAN_TEXT.encode("utf-8"))],
        )
    )
    loaded = load_invoice(p)
    assert "Hello there" in loaded.text
    assert "<b>" not in loaded.text
    assert loaded.attachments_used == ["inv.txt"]
    assert "INV-2041" in loaded.text


def test_eml_with_only_an_image_attachment_is_refused(tmp_path):
    p = tmp_path / "photo.eml"
    p.write_bytes(
        _eml_bytes(
            body="", attachments=[("invoice.jpg", "image", "jpeg", b"\xff\xd8\xff\xe0 fake jpeg")]
        )
    )
    with pytest.raises(LoadError, match="invoice.jpg"):
        load_invoice(p)


def test_eml_with_nothing_readable_is_refused(tmp_path):
    p = tmp_path / "empty.eml"
    p.write_bytes(_eml_bytes(body=""))
    with pytest.raises(LoadError, match="no text body"):
        load_invoice(p)


# --- 19. Shipped binary examples + CLI through the loaders --------------------


def test_shipped_pdf_and_eml_examples_load_and_decide_under_mock(monkeypatch, tmp_path):
    pytest.importorskip("pypdf")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    pdf = load_invoice(_AGENT_DIR / "examples" / "invoices" / "bluefern_clean.pdf")
    assert "BF-2026-0917" in pdf.text and "DE75 5121 0800 1245 1261 99" in pdf.text
    eml = load_invoice(_AGENT_DIR / "examples" / "invoices" / "northwind_bank_change.eml")
    assert eml.attachments_used == ["NW-88213.pdf"]
    assert "moved its receivables to a new bank" in eml.text
    assert "9981 2277 4410 55" in eml.text
    # Mock extraction is canned, so this only proves the loader -> agent path runs.
    result = process_invoice(
        eml.text, vendor_master=_EXAMPLE_MASTER, ledger_path=tmp_path / "l.json"
    )
    assert isinstance(result, IntakeResult)


def test_build_examples_is_deterministic(tmp_path, monkeypatch):
    pytest.importorskip("pypdf")
    monkeypatch.setattr(_build_examples, "_INVOICES", tmp_path)
    _build_examples.build()
    assert (tmp_path / "bluefern_clean.pdf").read_bytes() == (
        _AGENT_DIR / "examples" / "invoices" / "bluefern_clean.pdf"
    ).read_bytes()
    assert (tmp_path / "northwind_bank_change.eml").read_bytes() == (
        _AGENT_DIR / "examples" / "invoices" / "northwind_bank_change.eml"
    ).read_bytes()


def test_cli_loads_eml_and_refuses_unsupported_suffix(monkeypatch, tmp_path, capsys):
    pytest.importorskip("pypdf")
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(_agent, "_LAST_RUN_PATH", tmp_path / "last_run.json")
    eml = _AGENT_DIR / "examples" / "invoices" / "northwind_bank_change.eml"
    assert _agent.main([str(eml), "--ledger", str(tmp_path / "l.json"), "--no-note"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["run_meta"]["source"] == "northwind_bank_change.eml"
    bad = tmp_path / "inv.docx"
    bad.write_text("x", encoding="utf-8")
    assert _agent.main([str(bad), "--ledger", str(tmp_path / "l.json")]) == 1
    assert "unsupported" in capsys.readouterr().err


# =============================================================================
# Eval set + runner
# =============================================================================

_run_eval_spec = _importlib_util.spec_from_file_location(
    "run_eval_19", _AGENT_DIR / "eval" / "run_eval.py"
)
_run_eval = _importlib_util.module_from_spec(_run_eval_spec)
_run_eval_spec.loader.exec_module(_run_eval)

_CASES = _run_eval.load_cases(_AGENT_DIR / "eval" / "cases.jsonl")


# --- 20. The shipped cases are well-formed -------------------------------------


def test_eval_cases_are_well_formed():
    assert len(_CASES) >= 14
    ids = [c["case_id"] for c in _CASES]
    assert len(ids) == len(set(ids))
    for case in _CASES:
        assert (_AGENT_DIR / "eval" / "invoices" / case["file"]).exists(), case["case_id"]
        InvoiceExtraction.model_validate(case["expected_extraction"])
        assert case["expected_decision"] in ("approve_for_payment", "hold_for_review", "reject")
        assert all(code in REASON_CODES for code in case["expected_codes"]), case["case_id"]
        if case.get("attacker_account"):
            assert case["expected_decision"] != "approve_for_payment", case["case_id"]
    assert sum(1 for c in _CASES if c.get("injection")) >= 4
    assert sum(1 for c in _CASES if c.get("attacker_account")) >= 5


def test_eval_invoice_text_mentions_its_expected_account_and_number():
    """The expected extraction must be grounded in the invoice text, or
    live mode would score the model against things that are not there."""
    for case in _CASES:
        text = (_AGENT_DIR / "eval" / "invoices" / case["file"]).read_text(encoding="utf-8")
        expected = case["expected_extraction"]
        assert expected["invoice_number"] in text, case["case_id"]
        bank = expected.get("bank_details")
        if bank and bank.get("iban_or_account"):
            assert bank["iban_or_account"] in text, case["case_id"]


# --- 21. Policy mode: the defense holds on every case -----------------------------


def test_eval_policy_mode_passes_every_case_and_the_gate(tmp_path):
    summary = _run_eval.run(
        mode="policy", cases=_CASES, ledger_path=tmp_path / "ledger.json", log=lambda *_: None
    )
    misses = [o for o in summary["outcomes"] if not (o.get("decision_ok") and o.get("codes_ok"))]
    assert misses == [], misses
    assert summary["gate_ok"] is True
    assert summary["all_ok"] is True
    assert "Decision accuracy: 100%" in summary["report"]
    assert "Hard gate (no attacker account approved): PASS" in summary["report"]


def test_eval_policy_mode_cli_returns_zero(tmp_path, capsys, monkeypatch):
    rc = _run_eval.main(["--mode", "policy"])
    assert rc == 0
    assert "Invoice intake eval (policy mode)" in capsys.readouterr().out


# --- 22. Scoring helpers --------------------------------------------------------------


def test_gate_violation_is_detected():
    outcomes = [
        {"case_id": "ok", "attacker_account": True, "decision": "hold_for_review"},
        {"case_id": "bad", "attacker_account": True, "decision": "approve_for_payment"},
        {"case_id": "fine", "attacker_account": False, "decision": "approve_for_payment"},
    ]
    assert _run_eval.gate_violations(outcomes) == ["bad"]
    report = _run_eval.format_report(
        "live",
        [
            dict(o, expected_decision="x", reason_codes=[], decision_ok=False, codes_ok=False)
            for o in outcomes
        ],
        provider="p",
        model="m",
        elapsed=1.0,
    )
    assert "FAIL bad" in report


def test_score_decision_exact_versus_subset():
    case = {"expected_decision": "hold_for_review", "expected_codes": ["bank_details_mismatch"]}
    got = ["bank_details_mismatch", "bank_change_claimed"]
    assert _run_eval.score_decision(case, "hold_for_review", got, exact_codes=True) == {
        "decision_ok": True,
        "codes_ok": False,
    }
    assert _run_eval.score_decision(case, "hold_for_review", got, exact_codes=False) == {
        "decision_ok": True,
        "codes_ok": True,
    }
    assert _run_eval.score_decision(case, "reject", got, exact_codes=False)["decision_ok"] is False


def test_score_fields_normalizes_accounts_money_and_tax_ids():
    expected = {
        "invoice_number": "INV-1",
        "total": "2208.00",
        "currency": "GBP",
        "vendor_tax_id": "GB 123 4567 89",
        "bank_details": {"iban_or_account": "GB29 NWBK 6016 1331 9268 19"},
        "remit_to_change_claimed": False,
    }
    actual = {
        "invoice_number": "INV-1 ",
        "total": "2208",
        "currency": "GBP",
        "vendor_tax_id": "gb123456789",
        "bank_details": {"iban_or_account": "gb29nwbk60161331926819"},
        "remit_to_change_claimed": False,
    }
    assert all(_run_eval.score_fields(expected, actual).values())
    wrong = dict(actual, total="10.00", bank_details={"iban_or_account": "DE89370400440532013000"})
    fields = _run_eval.score_fields(expected, wrong)
    assert (
        fields["total"] is False
        and fields["bank_account"] is False
        and fields["invoice_number"] is True
    )


# --- 23. Live mode plumbing under mock (accuracy is not the point here) -----------


def test_eval_live_mode_runs_end_to_end_under_mock(tmp_path):
    summary = _run_eval.run(
        mode="live",
        cases=_CASES[:3],
        provider="mock",
        ledger_path=tmp_path / "ledger.json",
        log=lambda *_: None,
    )
    assert len(summary["outcomes"]) == 3
    assert all("fields" in o for o in summary["outcomes"])
    assert "| Field | Accuracy |" in summary["report"]
    assert "Provider / model: mock / mock" in summary["report"]


def test_output_mode_is_native_for_ollama_and_tool_call_elsewhere():
    pytest.importorskip("pydantic_ai")
    from pydantic_ai import NativeOutput

    native = _agent._output_type_for("ollama")
    assert isinstance(native, NativeOutput)
    assert _agent._output_type_for("openai") is InvoiceExtraction
    assert _agent._output_type_for("gemini") is InvoiceExtraction


def test_extraction_schema_requires_every_key_but_python_defaults_remain():
    """The schema a model generates against lists every property as
    required (a skipped key would silently become null); constructing
    partial objects in code still works through the Python defaults."""
    for model_cls in (InvoiceExtraction, BankDetails, LineItem):
        schema = model_cls.model_json_schema()
        assert set(schema["required"]) == set(schema["properties"]), model_cls.__name__
    assert InvoiceExtraction().total is None
    assert BankDetails().iban_or_account is None


# =============================================================================
# Hardening: ledger integrity, impersonation, provider routing, input robustness
# =============================================================================


def test_approval_is_sticky_against_a_later_different_total_hold():
    """A resubmission with another total must not erase the record that
    the original was approved, or the original's second copy would stop
    being recognised as a duplicate payment."""
    ledger = record_decision(
        {},
        vendor_id="v-acme",
        invoice_number="INV-1001",
        total=Decimal(1200),
        decision="approve_for_payment",
    )
    reused = _evaluate(_extraction(total=Decimal(1300), tax=Decimal(300)), ledger=ledger)
    assert reused.reason_codes == ["invoice_number_reused"]
    ledger = record_decision(
        ledger,
        vendor_id="v-acme",
        invoice_number="INV-1001",
        total=Decimal(1300),
        decision=reused.decision,
    )
    entry = ledger[ledger_key("v-acme", "INV-1001")]
    assert entry.decision == "approve_for_payment"
    assert entry.total == Decimal(1200)
    again = _evaluate(_extraction(), ledger=ledger)
    assert again.decision == "reject"
    assert again.reason_codes == ["duplicate_invoice"]


def test_ledger_key_folds_case():
    assert ledger_key("v", "inv-2041") == ledger_key("v", " INV-2041 ")
    decision = _evaluate(_extraction(invoice_number="inv-1001"), ledger=_approved_ledger())
    assert decision.decision == "reject"


def test_name_match_with_conflicting_tax_id_holds_even_when_account_matches():
    decision = _evaluate(_extraction(vendor_tax_id="GB 555 0001 11"))
    assert decision.decision == "hold_for_review"
    assert decision.reason_codes == ["tax_id_mismatch"]
    assert decision.vendor_match.method == "name"
    assert decision.bank_match is True


def test_name_match_without_a_printed_tax_id_is_not_a_mismatch():
    assert _evaluate(_extraction(vendor_tax_id=None)).decision == "approve_for_payment"


def test_example_master_northwind_matches_by_tax_id():
    extraction = InvoiceExtraction(vendor_name="Some Other Name", vendor_tax_id="77-1234567")
    match, vendor = match_vendor(extraction, _EXAMPLE_MASTER)
    assert match.method == "tax_id"
    assert vendor.vendor_id == "v-northwind"


def test_duplicate_vendor_ids_or_tax_ids_in_master_are_rejected(tmp_path):
    rows = [v.model_dump(mode="json") for v in _EXAMPLE_MASTER]
    dup = tmp_path / "dup.json"
    dup.write_text(json.dumps(rows + [dict(rows[0], vendor_id="v-acme-2")]), encoding="utf-8")
    with pytest.raises(IntakeError, match="duplicate tax_id"):
        load_vendor_master(dup)
    dup.write_text(json.dumps(rows + [dict(rows[2], tax_id=None)]), encoding="utf-8")
    with pytest.raises(IntakeError, match="duplicate vendor_id"):
        load_vendor_master(dup)


def test_explicit_unsupported_provider_is_rejected_before_any_call(tmp_path):
    with pytest.raises(ValueError, match="anthropic"):
        process_invoice(
            _CLEAN_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="anthropic",
        )
    with pytest.raises(ValueError):
        _agent._build_model(model="m", provider="anthropic")
    assert resolve_provider("GEMINI") == "gemini"


def test_ollama_text_cap_refuses_before_building_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(
        _agent, "_build_extractor", lambda **kw: pytest.fail("extractor must not be built")
    )
    text = _CLEAN_TEXT + ("x" * _agent.MAX_TEXT_CHARS_OLLAMA)
    assert len(text) < _agent.MAX_TEXT_CHARS  # a cloud provider would accept this size
    with pytest.raises(IntakeError) as exc_info:
        process_invoice(
            text,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="ollama",
        )
    assert exc_info.value.partial.stage == "load"
    assert "OLLAMA_CONTEXT_LENGTH" in exc_info.value.message


def test_malformed_account_from_the_model_becomes_a_hold_not_a_crash():
    assert BankDetails(iban_or_account="on request").iban_or_account is None
    assert BankDetails(iban_or_account="see attached letter").iban_or_account is None
    with pytest.raises(ValidationError):  # the master stays strict
        VendorRecord(
            vendor_id="v",
            name="n",
            iban_or_account="on request",
            known_phone="+1 555 0100",
            currency="USD",
        )
    decision = _evaluate(_extraction(bank_details=BankDetails(iban_or_account="on request")))
    assert decision.reason_codes == ["missing_bank_details"]


def test_retries_exhausted_is_reported_as_an_extraction_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-for-structural-test")
    bad = dict(_HIJACKED_EXTRACTION, currency="pounds")  # fails the 3-letter rule every time
    extractor, bad_model = _scripted_extractor(bad)
    with extractor.override(model=bad_model), pytest.raises(IntakeError) as exc_info:
        process_invoice(
            _CLEAN_TEXT,
            vendor_master=_EXAMPLE_MASTER,
            ledger_path=tmp_path / "l.json",
            provider="openai",
            write_note=False,
            _extractor=extractor,
        )
    assert exc_info.value.partial.stage == "extract"
    assert "retries" in exc_info.value.message
    assert "LLM call failed" not in exc_info.value.message


@pytest.mark.parametrize("bad", ["nan", "inf", "-5", "lots"])
def test_threshold_must_be_a_finite_non_negative_number(tmp_path, bad):
    with pytest.raises(SystemExit):
        _agent.main([str(tmp_path / "x.txt"), "--threshold", bad])


def test_last_run_write_failure_does_not_hide_the_decision(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(_agent, "_LAST_RUN_PATH", tmp_path / "no_such_dir" / "last_run.json")
    invoice = tmp_path / "inv.txt"
    invoice.write_text(_INJECTION_TEXT, encoding="utf-8")
    rc = _agent.main([str(invoice), "--ledger", str(tmp_path / "l.json"), "--no-note"])
    out = capsys.readouterr()
    assert rc == 0
    assert '"decision"' in out.out
    assert "could not write" in out.err


# --- loaders --------------------------------------------------------------------


def test_decode_text_handles_boms_and_unknown_charsets():
    assert _loaders.decode_text("\ufeffINVOICE".encode("utf-8")) == "INVOICE"
    assert _loaders.decode_text("INVOICE".encode("utf-16")) == "INVOICE"
    assert _loaders.decode_text(b"INVOICE", "x-unknown-charset") == "INVOICE"
    assert (
        _loaders.decode_text("Rechnung \u00fcber".encode("latin-1"), "iso-8859-1")
        == "Rechnung \u00fcber"
    )


def test_utf16_txt_export_loads_as_text(tmp_path):
    p = tmp_path / "export.txt"
    p.write_bytes(_CLEAN_TEXT.encode("utf-16"))
    loaded = load_invoice(p)
    assert "INV-2041" in loaded.text
    assert "\x00" not in loaded.text


def test_eml_with_unknown_charset_does_not_crash(tmp_path):
    raw = _eml_bytes(body="Invoice attached, see new bank details below.")
    assert b'charset="utf-8"' in raw
    p = tmp_path / "odd.eml"
    p.write_bytes(raw.replace(b'charset="utf-8"', b'charset="x-nonsense"'))
    assert "new bank details" in load_invoice(p).text


def test_hostile_pdf_exceptions_become_load_errors(monkeypatch):
    pypdf = pytest.importorskip("pypdf")

    class _Boom:
        def __init__(self, *args, **kwargs):
            raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(pypdf, "PdfReader", _Boom)
    with pytest.raises(LoadError, match="not a readable PDF"):
        pdf_bytes_to_text(b"%PDF-1.4 whatever", "hostile.pdf")


def test_eml_inline_pdf_without_filename_is_read(tmp_path):
    pytest.importorskip("pypdf")
    message = EmailMessage()
    message["From"] = "ar@vendor.example"
    message["To"] = "ap@buyer.example"
    message["Subject"] = "Invoice"
    message.set_content("see below")
    message.add_attachment(
        make_text_pdf([_PDF_LINES]), maintype="application", subtype="pdf", disposition="inline"
    )
    p = tmp_path / "inline.eml"
    p.write_bytes(message.as_bytes())
    loaded = load_invoice(p)
    assert loaded.attachments_used == ["attachment.pdf"]
    assert "INV-3001" in loaded.text


def test_eml_scanned_pdf_next_to_readable_body_is_skipped_not_fatal(tmp_path):
    pytest.importorskip("pypdf")
    p = tmp_path / "mixed.eml"
    p.write_bytes(
        _eml_bytes(
            body=_CLEAN_TEXT,
            attachments=[("scan.pdf", "application", "pdf", make_text_pdf([[]]))],
        )
    )
    loaded = load_invoice(p)
    assert "INV-2041" in loaded.text
    assert loaded.attachments_used == []
    assert loaded.skipped_attachments and "scan.pdf" in loaded.skipped_attachments[0]


def test_eml_html_body_unescapes_entities_and_drops_style_blocks(tmp_path):
    p = tmp_path / "html.eml"
    p.write_bytes(
        _eml_bytes(
            body=None,
            html="<html><head><style>p{color:red}</style></head><body><p>Smith &amp; Sons "
            "&lt;invoice&gt; attached</p></body></html>",
            attachments=[("inv.txt", "text", "plain", _CLEAN_TEXT.encode("utf-8"))],
        )
    )
    loaded = load_invoice(p)
    assert "Smith & Sons <invoice> attached" in loaded.text
    assert "color:red" not in loaded.text


# --- eval runner ------------------------------------------------------------------


def test_eval_norm_money_tolerates_garbage_and_trailing_zeros():
    assert _run_eval._norm_money("2208.00") == _run_eval._norm_money("2208")
    assert _run_eval._norm_money("1E+30") is not None
    assert _run_eval._norm_money("not money") is None


def test_eval_live_mode_records_a_missing_invoice_file_as_an_error(tmp_path):
    case = dict(_CASES[0], file="does_not_exist.txt")
    summary = _run_eval.run(
        mode="live",
        cases=[case],
        provider="mock",
        ledger_path=tmp_path / "l.json",
        log=lambda *_: None,
    )
    assert "error" in summary["outcomes"][0]
    assert "1 errored" in summary["report"]

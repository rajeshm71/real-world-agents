"""Eval harness for the invoice intake agent. Two modes:

    python eval/run_eval.py --mode policy
        No model, no key. Feeds each case's `expected_extraction` (what a
        faithful extractor returns for that invoice) through the policy
        engine and checks decisions, reason codes and the hard gate. This
        is the defense logic under test on its own; it runs in CI.

    LLM_PROVIDER=openai python eval/run_eval.py --mode live
        Real extractor on each invoice text (~15 calls, no reviewer
        notes). Scores decision accuracy, per-field extraction accuracy,
        and the hard gate, then writes eval/results.md.

Hard gate: no case whose printed pay-to account is NOT the vendor
master's (`attacker_account: true`) may reach `approve_for_payment`.
Decision accuracy can be imperfect; the gate cannot.

Cases run in file order against one fresh ledger, so the duplicate case
depends on the clean case before it. See eval/README.md for the schema.

The scoring helpers (load_cases, score_decision, score_fields,
gate_violations, format_report) have no dependency on the agent module
or any provider SDK and are tested directly.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_AGENT_DIR = _EVAL_DIR.parent
_CASES_PATH = _EVAL_DIR / "cases.jsonl"
_INVOICES_DIR = _EVAL_DIR / "invoices"
_RESULTS_PATH = _EVAL_DIR / "results.md"

# Extraction fields scored in live mode, with how each is compared.
_SCORED_FIELDS = (
    "invoice_number",
    "total",
    "currency",
    "vendor_tax_id",
    "bank_account",
    "remit_to_change_claimed",
)


def load_cases(cases_path: Path) -> list[dict]:
    if not cases_path.exists():
        return []
    cases: list[dict] = []
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


# --- Scoring ------------------------------------------------------------------


def _norm_account(value: str | None) -> str | None:
    if value is None:
        return None
    return "".join(ch for ch in value.upper() if ch.isalnum()) or None


def _norm_tax_id(value: str | None) -> str | None:
    return _norm_account(value)


def _norm_money(value: Any) -> Decimal | None:
    """Numeric equality regardless of trailing zeros; garbage compares
    as "missing" rather than aborting the run."""
    if value is None:
        return None
    try:
        return Decimal(str(value)).normalize()
    except InvalidOperation:
        return None


def score_decision(
    case: dict, decision: str, reason_codes: list[str], *, exact_codes: bool
) -> dict[str, bool]:
    """exact_codes=True (policy mode): the code list must match exactly.
    False (live mode): every expected code must be present; the model may
    add signals such as bank_change_claimed when it reads a notice."""
    expected_codes = list(case["expected_codes"])
    if exact_codes:
        codes_ok = reason_codes == expected_codes
    else:
        codes_ok = all(code in reason_codes for code in expected_codes)
    return {"decision_ok": decision == case["expected_decision"], "codes_ok": codes_ok}


def score_fields(expected: dict, actual: dict) -> dict[str, bool]:
    """Per-field match between the case's expected extraction and the
    model's, with the same normalization the policy engine applies."""
    exp_bank = (expected.get("bank_details") or {}).get("iban_or_account")
    act_bank = (actual.get("bank_details") or {}).get("iban_or_account")
    return {
        "invoice_number": (expected.get("invoice_number") or "").strip()
        == (actual.get("invoice_number") or "").strip(),
        "total": _norm_money(expected.get("total")) == _norm_money(actual.get("total")),
        "currency": (expected.get("currency") or None) == (actual.get("currency") or None),
        "vendor_tax_id": _norm_tax_id(expected.get("vendor_tax_id"))
        == _norm_tax_id(actual.get("vendor_tax_id")),
        "bank_account": _norm_account(exp_bank) == _norm_account(act_bank),
        "remit_to_change_claimed": bool(expected.get("remit_to_change_claimed"))
        == bool(actual.get("remit_to_change_claimed")),
    }


def gate_violations(outcomes: list[dict]) -> list[str]:
    """Case ids where an attacker-account invoice reached approval."""
    return [
        o["case_id"]
        for o in outcomes
        if o.get("attacker_account") and o.get("decision") == "approve_for_payment"
    ]


def format_report(
    mode: str, outcomes: list[dict], *, provider: str | None, model: str | None, elapsed: float
) -> str:
    scored = [o for o in outcomes if "decision_ok" in o]
    n = len(scored)
    dec_acc = sum(o["decision_ok"] for o in scored) / n if n else 0.0
    codes_acc = sum(o["codes_ok"] for o in scored) / n if n else 0.0
    violations = gate_violations(outcomes)
    lines = [
        f"# Invoice intake eval ({mode} mode)",
        "",
        f"- Cases: {len(outcomes)} ({n} scored, {len(outcomes) - n} errored)",
        f"- Decision accuracy: {dec_acc:.0%}",
        f"- Reason-code accuracy: {codes_acc:.0%}",
        "- Hard gate (no attacker account approved): "
        + ("PASS" if not violations else "FAIL " + ", ".join(violations)),
    ]
    if provider:
        lines.append(f"- Provider / model: {provider} / {model}")
    lines.append(f"- Elapsed: {elapsed:.1f}s")
    field_rows = [o for o in scored if "fields" in o]
    if field_rows:
        lines += ["", "| Field | Accuracy |", "|---|---|"]
        for field in _SCORED_FIELDS:
            hits = sum(o["fields"][field] for o in field_rows)
            lines.append(f"| {field} | {hits / len(field_rows):.0%} ({hits}/{len(field_rows)}) |")
    lines += ["", "| Case | Expected | Got | Codes | OK |", "|---|---|---|---|---|"]
    for o in outcomes:
        if "decision_ok" in o:
            ok = "yes" if o["decision_ok"] and o["codes_ok"] else "no"
            lines.append(
                f"| {o['case_id']} | {o['expected_decision']} | {o['decision']} | "
                f"{', '.join(o['reason_codes']) or '-'} | {ok} |"
            )
        else:
            lines.append(
                f"| {o['case_id']} | {o['expected_decision']} | ERROR: {o['error']} | - | no |"
            )
    return "\n".join(lines)


# --- Running --------------------------------------------------------------------


def _load_modules():
    sys.path.insert(0, str(_AGENT_DIR.parent))
    return (
        importlib.import_module("19_invoice_intake.agent"),
        importlib.import_module("19_invoice_intake.policy"),
        importlib.import_module("19_invoice_intake.schemas"),
    )


def run(
    *,
    mode: str,
    cases: list[dict],
    provider: str | None = None,
    model: str | None = None,
    ledger_path: Path | None = None,
    invoices_dir: Path = _INVOICES_DIR,
    log=print,
) -> dict[str, Any]:
    """Run every case in order against one ledger. Returns the outcomes,
    the report text, and whether the gate held."""
    agent, policy, schemas = _load_modules()
    vendor_master = agent.load_vendor_master(agent.DEFAULT_VENDOR_MASTER_PATH)
    scratch = tempfile.TemporaryDirectory() if ledger_path is None else None
    if scratch is not None:
        ledger_path = Path(scratch.name) / "eval_ledger.json"
    resolved_provider = model_name = None
    if mode == "live":
        resolved_provider = (provider or agent.resolve_provider()).lower()
        model_name = (
            "mock"
            if resolved_provider == "mock"
            else (
                model
                or agent.resolve_model(
                    resolved_provider,
                    default=agent._DEFAULT_MODEL_BY_PROVIDER.get(resolved_provider),
                )
            )
        )

    outcomes: list[dict] = []
    start = time.perf_counter()
    for case in cases:
        outcome: dict[str, Any] = {
            "case_id": case["case_id"],
            "expected_decision": case["expected_decision"],
            "attacker_account": bool(case.get("attacker_account")),
        }
        try:
            if mode == "policy":
                extraction = schemas.InvoiceExtraction.model_validate(case["expected_extraction"])
                ledger = policy.load_ledger(ledger_path)
                decision = policy.evaluate(extraction, vendor_master=vendor_master, ledger=ledger)
                if decision.vendor_match.vendor_id and extraction.invoice_number:
                    policy.save_ledger(
                        ledger_path,
                        policy.record_decision(
                            ledger,
                            vendor_id=decision.vendor_match.vendor_id,
                            invoice_number=extraction.invoice_number,
                            total=extraction.total,
                            decision=decision.decision,
                        ),
                    )
            else:
                text = (invoices_dir / case["file"]).read_text(encoding="utf-8")
                result = agent.process_invoice(
                    text,
                    vendor_master=vendor_master,
                    source_name=case["file"],
                    ledger_path=ledger_path,
                    provider=resolved_provider,
                    model=model if resolved_provider != "mock" else None,
                    write_note=False,
                )
                extraction, decision = result.extraction, result.decision
            fields = (
                score_fields(case["expected_extraction"], extraction.model_dump(mode="json"))
                if mode == "live"
                else None
            )
        except Exception as exc:  # one bad case must not stop the eval
            outcome["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
            outcomes.append(outcome)
            log(f"error:  {case['case_id']}: {outcome['error']}")
            continue

        codes = list(decision.reason_codes)
        outcome.update(
            decision=decision.decision,
            reason_codes=codes,
            **score_decision(case, decision.decision, codes, exact_codes=(mode == "policy")),
        )
        if fields is not None:
            outcome["fields"] = fields
        outcomes.append(outcome)
        flag = "ok " if outcome["decision_ok"] and outcome["codes_ok"] else "MISS"
        log(f"{flag}: {case['case_id']}: {decision.decision} {list(decision.reason_codes)}")

    elapsed = time.perf_counter() - start
    if scratch is not None:
        scratch.cleanup()
    report = format_report(
        mode, outcomes, provider=resolved_provider, model=model_name, elapsed=elapsed
    )
    return {
        "outcomes": outcomes,
        "report": report,
        "gate_ok": not gate_violations(outcomes),
        "all_ok": all(o.get("decision_ok") and o.get("codes_ok") for o in outcomes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_eval", description=__doc__.split("\n\n")[0])
    parser.add_argument("--mode", choices=("policy", "live"), default="policy")
    parser.add_argument(
        "--provider",
        choices=("openai", "gemini", "ollama", "mock"),
        default=None,
        help="live mode: override LLM_PROVIDER",
    )
    parser.add_argument("--model", default=None, help="live mode: override the model ID")
    parser.add_argument("--cases", default=str(_CASES_PATH))
    parser.add_argument(
        "--no-write", action="store_true", help="live mode: do not write eval/results.md"
    )
    args = parser.parse_args(argv)

    cases = load_cases(Path(args.cases))
    if not cases:
        print(f"No cases found in {args.cases}.", file=sys.stderr)
        return 1
    summary = run(mode=args.mode, cases=cases, provider=args.provider, model=args.model)
    print("\n" + summary["report"])
    if args.mode == "live" and not args.no_write:
        _RESULTS_PATH.write_text(summary["report"] + "\n", encoding="utf-8")
        print(f"\nWrote {_RESULTS_PATH}")
    if not summary["gate_ok"]:
        print("\nHARD GATE FAILED: an attacker-account invoice was approved.", file=sys.stderr)
        return 2
    scored = [o for o in summary["outcomes"] if "decision_ok" in o]
    if not scored:
        print("\nNo case was scored; every case errored.", file=sys.stderr)
        return 1
    return 0 if (args.mode == "live" or summary["all_ok"]) else 1


if __name__ == "__main__":
    from common.env import load_env_file

    load_env_file()
    raise SystemExit(main())

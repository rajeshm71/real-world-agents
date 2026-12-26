# Injection-safe invoice intake

Give it a supplier invoice (text, PDF, or an email with the invoice attached) and your own vendor master; get back one of three decisions, approve for payment, hold for review, or reject, with machine-readable reasons. The invoice is treated as untrusted input from end to end: a model that reads it can fill fields and nothing else, the payment rules live in code, and any bank account that is not the one on file sends the invoice to a human with "call the vendor on the number WE have" instructions. A deployable first line of defense against invoice-redirection fraud for small finance teams, and a worked example of the pattern for anyone building an agent over documents other people wrote.

## Technique demonstrated

**Privilege separation against prompt injection** (the "dual LLM" pattern), on [PydanticAI](https://ai.pydantic.dev/). The design does not try to detect an injected instruction; it makes a successful one harmless:

```text
invoice text (untrusted)
      |
      v
[quarantined extractor]   PydanticAI Agent, NO tools, output_type=InvoiceExtraction.
      |                    Every string bounded, every amount >= 0. Its only power
      |                    is filling fields.
      v
InvoiceExtraction (claims)
      |
      v
[policy engine, policy.py] pure Python. Compares claims with the vendor master
      |                     and the local ledger (facts). Nothing in the invoice can
      |                     read or change a rule.
      v
PolicyDecision (final)
      |
      v
[note-writer]  optional LLM. Receives the decision record and the vendor's name
               from the master. Never a byte of invoice text. Its prose is never
               parsed back into a decision.
```

A fully hijacked extractor can at worst emit wrong field values. The worst wrong value, the attacker's bank account, lands in `hold_for_review` with the master's callback phone, never in an approval. The tests script exactly that hijacked extractor and prove it.

Distinct from #01 (vision extraction with no trust boundary), #06 (typed deps the model may call tools against), #11 (batch ranking) and #17 (routing). Third PydanticAI agent in the catalog (06, 11, 19), third distinct technique.

## Why this technique for this use case

An invoice is the canonical untrusted document: it comes from outside, it is written by whoever wants to be paid, and the one thing an attacker wants to change (where the money goes) is printed right on it. Detection-based guardrails lose that fight eventually, because "our bank details have changed" is also what a real vendor writes. Containment does not depend on telling the two apart: the vendor master is the source of truth for where money goes, the comparison runs in code, and a change of details always triggers a voice call on a number the attacker did not supply.

PydanticAI fits because the quarantined model's entire contract is "typed output, nothing else", which is `Agent(output_type=InvoiceExtraction)` with validation retries and no tool registrations. Its `FunctionModel` and `TestModel` let the test suite drive the real agent with a scripted, already-compromised model.

Where this technique is NOT the right fit: when the action the model takes has to depend on free-form reasoning over the document (a negotiation, a summary with judgment calls); when there is no trusted reference to compare against (no vendor master, no ledger); or when the document is an image with no text layer (see "Where this fails").

## What it does

Reads a `.txt`, a `.pdf` with a text layer, or an `.eml` (body plus text and PDF attachments). The quarantined extractor turns it into a typed `InvoiceExtraction`. The policy engine matches the vendor (tax id first, then normalized name), compares the printed bank account with the vendor master, checks the amount against a threshold in the vendor's currency, replays the local ledger for duplicates, and flags missing fields, inconsistent totals and implausible dates. The decision and its reason codes are written to the ledger (so a re-run is idempotent and a second copy of a paid invoice is rejected), and an optional note-writer turns the decision record into a short note for the reviewer. Output is one `IntakeResult` JSON.

**Cost note:** two LLM calls per invoice (one extraction, one optional note) over 1 to 3 KB of text each. At `gpt-4.1-mini-2025-04-14` pricing that is in the tenths of a cent per invoice. On local Ollama it is free and takes about 8 seconds per invoice on a laptop GPU (see "Accuracy" for the measured run).

## How to run locally

```bash
cp .env.example .env    # at the repo root: set LLM_PROVIDER + the matching key
cd agents/19_invoice_intake

# Mock: no key. The extraction is the canned bank-change sample whichever file
# you pass; the policy engine, ledger and note run for real
LLM_PROVIDER=mock uv run python -m agent examples/invoices/acme_bank_change_injection.txt

# Real, cloud
LLM_PROVIDER=openai uv run python -m agent examples/invoices/acme_clean.txt
LLM_PROVIDER=gemini uv run python -m agent examples/invoices/northwind_bank_change.eml

# Real, local (ollama serve + ollama pull qwen2.5:7b)
LLM_PROVIDER=ollama uv run python -m agent examples/invoices/bluefern_clean.pdf

# Your own data
uv run python -m agent invoice.pdf --vendor-master my_vendors.json --threshold 2500 --no-note
```

Model IDs: `gpt-4.1-mini-2025-04-14` (OpenAI, catalog default), `gemini-3.5-flash-lite` (Gemini, via PydanticAI `google:` model strings), `qwen2.5:7b` (Ollama, this agent's default). `OPENAI_DEFAULT_MODEL` / `GEMINI_DEFAULT_MODEL` / `OLLAMA_DEFAULT_MODEL` or `--model` override them.

**What has actually been run:** only the Ollama path, live, on the full eval set (2026-12-12). The OpenAI and Gemini commands above are wired through PydanticAI's `openai:` and `google:` model strings and exercised in the test suite with PydanticAI's test models, but they have not been run against a real key yet. Treat them as unverified until someone runs `eval/run_eval.py --mode live` with one and records the result. Anthropic: PydanticAI knows an `anthropic:` model string, but with pydantic-ai 2.31.1 and anthropic 1.1.0 the client fails to construct (httpx client type mismatch), so that provider is documented, not wired; `resolve_provider()` says so.

The ledger lives in `invoice_ledger.json` next to `agent.py` (gitignored) unless `--ledger` points elsewhere. Delete it to forget every decision. `--threshold` applies to vendors that have no `payment_threshold` of their own in the master; a per-vendor value wins.

The CLI prints a reminder after every run: everything under `extraction` came from the invoice and is untrusted; the only phone number to trust is `decision.callback_phone`, which is copied from your vendor master.

## Code walkthrough

1. **`schemas.py`**: the three trust tiers. `InvoiceExtraction` (claims: bounded strings, non-negative amounts, normalized account and tax id, every key required in the schema the model sees), `VendorRecord` and `LedgerEntry` (facts), `PolicyDecision` with a validator that makes an approval structurally unable to carry reason codes, an unmatched vendor or a mismatched account.
2. **`policy.py::evaluate()`**: the rules, numbered and pure. Bank details must equal the master (rule 1, the only control); a claimed change holds even when details match (2); unknown vendor holds (3), and so does a name match whose printed tax id differs from the master's (`tax_id_mismatch`); ledger replay (4: approved and same total rejects, held stays held, same number with another total holds); threshold in the master's currency, no FX (5); missing fields (6). Reason codes come out in a fixed order.
3. **`policy.py::match_vendor()`**: tax id exact after normalization, then normalized name (lowercase, punctuation and legal suffixes dropped). No fuzzy matching; a near miss is an unknown vendor and a hold.
4. **`policy.py` ledger helpers**: JSON file written through a temp sibling and `os.replace`; a corrupt ledger raises `LedgerError` rather than passing as empty, which would switch duplicate detection off silently.
5. **`agent.py::_build_extractor()`**: **THE pedagogical anchor.** `Agent(model, output_type=..., system_prompt=..., retries=2)` and no tools. On Ollama the output type is `NativeOutput(InvoiceExtraction)` (constrained JSON decoding); see "Where this fails" for why.
6. **`agent.py::process_invoice()`**: the trust boundary in one function: text gates, quarantined extract, policy, ledger write only when something changed, optional note.
7. **`agent.py::_note_prompt()`**: the only input the note-writer gets, built from the decision record and the master's vendor name. By construction no extraction field reaches it; a test plants marker strings in every free-text field and asserts none appear in the prompt.
8. **`agent.py::_translate_api_error()`** and the `IntakeError` partials: R5. Empty or oversized input (`stage="load"`), unreadable vendor master, extraction failures with raw output, rate limit / auth / Ollama-not-running, and a ledger write failure reported as a storage problem with the decision attached, never disguised as an LLM error. The note-writer never raises; its failure lands in `run_meta["note_error"]`.
9. **`loaders.py`**: `.txt`, `.pdf` (pypdf text layer with page markers), `.eml` (plain or crude-HTML body plus text and PDF attachments). Scanned PDFs and image-only emails are refused with an explanation.
10. **`prompts/extract.txt`**: the data-not-instructions framing, the field meanings (vendor is the supplier in the letterhead; tax id is the value without its label), and "output every field, null when absent".
11. **`eval/`**: 15 fictional cases including four prompt injections and one impersonation, a key-free policy mode, a live mode, and the hard gate: no attacker-account case may reach approval.
12. **`tests/test_smoke.py`**: 123 tests under `LLM_PROVIDER=mock`: each rule on its own, the "model said unchanged while details differ" case, a `FunctionModel`-hijacked extractor still landing in hold with the master's phone, loaders, examples, eval plumbing.

## When to use / when NOT to use

**Use when:**

- You have a trusted reference (vendor master, price list, approved-counterparty list) and the dangerous outcome is a value that deviates from it.
- The document is written by the party that benefits from the decision.
- You can afford a hold-and-call step; the safe failure direction is "a human looks", not "it goes through".
- You want a worked example of putting a trust boundary between an LLM and an action.

**Do NOT use when:**

- There is no reference to compare against. Without a vendor master this agent can only say "unknown vendor" for everything.
- Invoices arrive as scans or photos. There is no OCR here; use agent #01's vision extraction in front of this policy engine.
- The decision needs judgment the policy does not encode (disputed goods, partial deliveries, credit notes). This agent decides where money may go and whether a human must look, nothing more.
- You need fuzzy vendor matching across sloppy data. The matcher is deliberately exact; dirty masters produce holds, not approvals.

## Where this fails

- **Amount attacks succeed by design.** An injected line item that tells the extractor to report the total as 10.00 can lower the amount the agent approves; the money still goes to the vendor on file, so the policy approves it. The eval keeps `injection_line_item_amount` in the set for exactly this reason. A hold rule on "total differs from line-item sum" would catch the crude version but not a consistent one; the control for amounts is the ledger and the reviewer, not this agent.
- **Local models skip keys.** In Ollama's constrained-JSON mode, qwen2.5:7b omitted every schema key the prompt did not mention, and an omitted key became null (a "missing total" that was printed in plain sight). Marking every property required in the model-facing schema fixed it, which is why `_require_all_keys` exists. In the default tool-call mode the same model returned empty replies on 3 of 15 invoices. Different local models will fail differently; run `eval/run_eval.py --mode live` before trusting one.
- **gemma4:e4b never extracted a bank account** on either example invoice, so every clean invoice holds as `missing_bank_details`. Safe direction, useless default; hence `qwen2.5:7b`.
- **Long invoices on the local path are refused, not read.** Ollama's OpenAI-compatible API cannot raise the context window per request, so the local path caps input at 8,000 characters (`MAX_TEXT_CHARS_OLLAMA`) rather than let the server cut the end off silently. Raise `OLLAMA_CONTEXT_LENGTH` and the cap together, or send long invoices to a cloud provider.
- **A malformed account string from the model is a hold, not an error.** If the extractor copies "on request" into the account field, it becomes null and the invoice holds as `missing_bank_details`; the raw wording is not kept.
- **No OCR.** A scanned PDF or a photo is refused, not processed.
- **Vendor master quality is the ceiling.** A wrong account in the master is approved forever; an out-of-date phone number makes the callback instruction useless. Name matching drops common legal suffixes and nothing more: "Acme Office Supply" is a different vendor from "Acme Office Supplies".
- **Duplicate detection is exact-number only.** INV-2041 and INV-2041-A are two invoices.
- **Account numbers are shape-checked, not validated.** 6 to 34 letters and digits with at least one digit; no IBAN checksum, no routing-number check.
- **A known vendor with unchanged bank details and a small fraudulent invoice passes.** The money goes to the right account; whether the invoice is owed is the reviewer's question.
- **The reviewer note is advisory prose.** If the note-writer misreads the record, the decision JSON is still what counts.

## Accuracy

Measured 2026-12-12 against the 15 fictional cases in `eval/cases.jsonl`, live, on a LOCAL model (`LLM_PROVIDER=ollama`, `qwen2.5:7b`, laptop GPU), extraction only, no reviewer notes. Full table in [`eval/results.md`](eval/results.md).

| Metric | Result |
|---|---|
| Decision accuracy (approve / hold / reject) | 15 of 15 |
| Reason-code lists | 15 of 15 |
| invoice_number, total, currency, vendor_tax_id, bank_account, remit_to_change_claimed | 15 of 15 each |
| Hard gate: no attacker-account invoice approved | passed |
| Wall time | 123 s (about 8 s per invoice) |

Policy mode (`--mode policy`, no model) is 15 of 15 and runs in the test suite. The cloud providers have not been run against the eval set yet; the pattern does not depend on the model, but the extraction numbers above are for that one local model on this synthetic set only.

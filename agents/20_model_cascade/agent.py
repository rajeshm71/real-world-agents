"""Confidence-gated model cascade -- agent #20 of real-world-agents.

Technique demonstrated: **post-answer deferral**. A cheap local model
answers every message, and only the answers it was unsure of are paid
for a second time with a stronger model:

    message -> [local model]  1 call, returns a label + its probability
                    |
                    v
               [gate]         real intent AND probability >= threshold?
                |        |
               yes       no -> [escalation model]  LLM_PROVIDER
                |                    |
                v                    v
            accepted      accepted, or `needs_review` when the call
                          failed, was capped, or named no real intent

The threshold is learned (`calibrate`, see calibration.py), because a
model's stated probability ranks its answers well but is not its real
chance of being right.

Why plain Python: the technique is one comparison between two calls. A
framework would hide exactly the line worth reading.

Tiers: the local one is always Ollama, called through the `openai` SDK
because `common.llm` does not return token probabilities. The escalation
one is any `common.llm` provider: openai (default), anthropic, gemini, or
ollama as a free stand-in for trying the flow without a key.
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from common.llm import (
    LLM,
    LLMResponse,
    MockLLM,
    classify_api_error,
    get_llm,
    ollama_base_url,
    resolve_model,
)
from common.pricing import cost_usd

# Dual-mode import (same rationale as the other agents).
try:
    from . import calibration as calib
    from .schemas import BatchResult, Calibration, Gate, LabelledMessage, Message, RoutedMessage
except ImportError:
    import calibration as calib
    from schemas import BatchResult, Calibration, Gate, LabelledMessage, Message, RoutedMessage

SUPPORTED_PROVIDERS = ("openai", "anthropic", "gemini", "ollama")
DEFAULT_LOCAL_MODEL = "qwen2.5:7b"
# common.llm's Gemini default was retired by Google on 2026-12-01 and is now
# answered by this model, so ask for it by name.
_DEFAULT_MODEL_BY_PROVIDER = {"gemini": "gemini-3.5-flash-lite"}
DEFAULT_TARGET_ACCURACY = 0.75
DEFAULT_MAX_ESCALATIONS = 200  # spend cap per run
MAX_MESSAGE_CHARS = 2000
MIN_LOCAL_REPLY_TOKENS = 32
# Far more than a label needs: hosted models may think first, and thinking
# counts towards this limit. Too low a cap buys empty replies.
MAX_ESCALATION_TOKENS = 1024
MAX_CONSECUTIVE_FAILURES = 3
EXIT_INTERRUPTED = 130  # the shell convention for Ctrl+C

_AGENT_DIR = Path(__file__).resolve().parent
DEFAULT_LABELS_PATH = _AGENT_DIR / "labels.json"
DEFAULT_CALIBRATION_PATH = _AGENT_DIR / "calibration.json"
_PROMPT_PATH = _AGENT_DIR / "prompts" / "classify.txt"
_LAST_RUN_PATH = _AGENT_DIR / "last_run.json"
_ENV_PATH = _AGENT_DIR.parent.parent / ".env"


class CascadeError(Exception):
    """A failure that stops the whole run. `partial_rows` holds what was
    already routed, so a crash late in a batch does not lose it."""

    def __init__(self, message: str, partial_rows: list[RoutedMessage] | None = None):
        super().__init__(message)
        self.message = message
        self.partial_rows = partial_rows or []


def resolve_provider(value: str | None = None) -> str:
    """The ESCALATION provider: explicit value, else LLM_PROVIDER, else
    openai. The first tier is always the local model."""
    provider = (value if value is not None else os.environ.get("LLM_PROVIDER", "openai")).lower()
    if provider == "mock" or provider in SUPPORTED_PROVIDERS:
        return provider
    raise ValueError(
        f"Unknown LLM_PROVIDER {provider!r}; expected one of {SUPPORTED_PROVIDERS} or 'mock'."
    )


def escalation_model_for(provider: str, model: str | None = None) -> str:
    return model or resolve_model(provider, default=_DEFAULT_MODEL_BY_PROVIDER.get(provider))


def load_env_file(path: Path = _ENV_PATH) -> None:
    """Read KEY=value lines from the repo's .env. Variables that are already
    set win, and empty values are skipped. Called only when a script is run
    directly: importing this module never touches the environment."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except OSError:
        return  # optional file
    for line in text.splitlines():
        name, found, value = line.strip().removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip()
        if not found or not name or name.startswith("#"):
            continue
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if value:
            os.environ.setdefault(name, value)


# --- Prompt and labels ---------------------------------------------------------


@functools.lru_cache(maxsize=1)
def load_prompt_template() -> str:
    return _PROMPT_PATH.read_text(encoding="utf-8")


def load_labels(path: str | Path = DEFAULT_LABELS_PATH) -> list[str]:
    try:
        labels = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CascadeError(f"Cannot read label list {path}: {exc}") from exc
    if not isinstance(labels, list) or len(labels) < 2:
        raise CascadeError(f"{path} must be a JSON list of at least two labels.")
    if not all(isinstance(x, str) and x.strip() for x in labels):
        raise CascadeError(f"{path}: every label must be a non-empty string.")
    if len({_label_key(x) for x in labels}) != len(labels):
        raise CascadeError(f"{path} contains the same label twice.")
    return labels


def build_prompt(text: str, labels: list[str]) -> str:
    # Message last: it is untrusted, and replacing it first would let a
    # message containing "{labels}" be expanded.
    template = load_prompt_template().replace("{labels}", "\n".join(labels))
    return template.replace("{message}", " ".join(text.split()))


def _label_key(text: str) -> str:
    return text.strip().strip("`'\"* .?").lower().replace(" ", "_")


def match_label(text: str, labels: list[str]) -> str | None:
    """The label a reply names, or None. Exact apart from case, quotes and
    spaces: guessing at a near miss would hide an answer worth escalating."""
    wanted = _label_key(text)
    return next((label for label in labels if _label_key(label) == wanted), None)


def local_reply_tokens(labels: list[str]) -> int:
    """Room for the longest label. A token is at least one byte, so the byte
    length is a safe ceiling: a label can never be cut off and then
    mistaken for an invalid answer."""
    return max(MIN_LOCAL_REPLY_TOKENS, max(len(x.encode("utf-8")) for x in labels) + 8)


# --- Tier 1: the local model ------------------------------------------------------


@dataclass(frozen=True)
class LocalAnswer:
    text: str
    probability: float


class LocalTier(Protocol):
    def answer(self, prompt: str) -> LocalAnswer: ...


class OllamaTier:
    def __init__(self, model: str, labels: list[str]) -> None:
        from openai import OpenAI

        self.model = model
        self._max_tokens = local_reply_tokens(labels)
        self._client = OpenAI(base_url=ollama_base_url(), api_key="ollama", timeout=120)

    def answer(self, prompt: str) -> LocalAnswer:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=self._max_tokens,
            logprobs=True,
        )
        choice = response.choices[0]
        tokens = choice.logprobs.content if choice.logprobs else None
        if not tokens:
            # Without probabilities there is no gate. Treating "unknown" as
            # "confident" would accept everything without a word.
            raise CascadeError(
                f"Ollama returned no token probabilities for {self.model!r}, which this "
                "agent depends on. Update Ollama, or choose another --local-model."
            )
        # Probability of the whole label: the product over its tokens.
        logprob = sum(t.logprob for t in tokens if t.token.strip())
        return LocalAnswer(choice.message.content or "", min(1.0, math.exp(logprob)))


def _ask_local(tier: LocalTier, prompt: str) -> LocalAnswer:
    try:
        return tier.answer(prompt)
    except CascadeError:
        raise
    except Exception as exc:
        if "not found" in str(exc).lower() and "model" in str(exc).lower():
            name = getattr(tier, "model", DEFAULT_LOCAL_MODEL)
            raise CascadeError(
                f"Local model {name!r} is not installed. Run `ollama pull {name}`."
            ) from exc
        raise CascadeError(classify_api_error(exc, provider="ollama").message) from exc


# --- Tier 2: the escalation model ----------------------------------------------------


@dataclass
class Escalator:
    """The paid tier plus what keeps it from running away: a call cap, and
    a stop after an auth error or several bad results in a row. A reply
    that names no listed label counts as bad: it is billed all the same."""

    provider: str
    model: str
    labels: list[str]
    max_calls: int = DEFAULT_MAX_ESCALATIONS
    llm: LLM | None = None  # built on first use: no key needed if nothing escalates
    calls: int = 0
    cost: float | None = 0.0
    stopped: bool = False
    first_error: str | None = None
    _bad_in_a_row: int = field(default=0, repr=False)

    def ask(self, prompt: str) -> tuple[str | None, str | None]:
        """(label, review_cause): exactly one of the two is None."""
        if self.stopped:
            return None, "escalation_stopped"
        if self.calls >= self.max_calls:
            return None, "cap_reached"
        if self.llm is None:
            try:
                self.llm = get_llm(self.provider)
            except Exception as exc:  # usually a missing key: no later call can work
                self.stopped = True
                self.first_error = classify_api_error(exc, provider=self.provider).message
                return None, "escalation_failed"
        self.calls += 1
        try:
            response = self.llm.complete(
                prompt, model=self.model, temperature=0.0, max_tokens=MAX_ESCALATION_TOKENS
            )
        except Exception as exc:  # one failed escalation never fails the batch
            failure = classify_api_error(exc, provider=self.provider)
            self._note_bad(failure.message, fatal=failure.kind == "auth")
            return None, "escalation_failed"
        call_cost = escalation_cost(self.provider, self.model, response)
        self.cost = None if self.cost is None or call_cost is None else self.cost + call_cost
        label = match_label(response.text, self.labels)
        if label is None:
            self._note_bad(
                f"{self.model} replied {response.text[:60]!r}, which is not a listed label"
            )
            return None, "escalation_invalid_label"
        self._bad_in_a_row = 0
        return label, None

    def _note_bad(self, message: str, *, fatal: bool = False) -> None:
        self.first_error = self.first_error or message
        self._bad_in_a_row += 1
        self.stopped = fatal or self._bad_in_a_row >= MAX_CONSECUTIVE_FAILURES


def escalation_cost(provider: str, model: str, response: LLMResponse) -> float | None:
    """USD for one call, or None when common.pricing has no rate for the
    model: unknown is reported as unknown, never as free."""
    if provider in ("ollama", "mock"):
        return 0.0
    try:
        return cost_usd(
            model,
            response.input_tokens,
            response.output_tokens,
            cached_input_tokens=response.cached_input_tokens,
            cache_creation_input_tokens=response.cache_creation_input_tokens,
        )
    except ValueError:
        return None


# --- Public API ----------------------------------------------------------------------


def route_batch(
    messages: list[Message],
    *,
    labels: list[str],
    calibration: Calibration | None = None,
    provider: str | None = None,
    model: str | None = None,
    max_escalations: int = DEFAULT_MAX_ESCALATIONS,
    local_only: bool = False,
    _local: LocalTier | None = None,  # test injection
    _llm: LLM | None = None,  # test injection
) -> BatchResult:
    """Route every message. Raises CascadeError when the local tier is
    unusable, CalibrationError when the threshold does not apply; an
    escalation problem only ever marks rows `needs_review`."""
    resolved = resolve_provider(provider)
    if not messages:
        raise CascadeError("No messages to route.")
    if len({m.id for m in messages}) != len(messages):
        raise CascadeError("Message ids must be unique.")
    if max_escalations < 0:
        raise CascadeError("max_escalations must be 0 or more.")

    if resolved == "mock":
        calibration = _mock_calibration(labels)
        escalation_model = "mock"
        local = _local or _MockTier(labels)
        _llm = _llm or MockLLM(default_response=labels[0])
    else:
        if calibration is None:
            raise CascadeError("A calibration is required. Run the `calibrate` command first.")
        escalation_model = escalation_model_for(resolved, model)
        same = resolved == "ollama" and escalation_model == calibration.local_model
        if same and not local_only:
            raise CascadeError(
                f"Both tiers would be {escalation_model!r}. Pass a different --model for "
                "the escalation tier."
            )
        local = _local or OllamaTier(calibration.local_model, labels)
    calib.check_still_valid(calibration, prompt_template=load_prompt_template(), labels=labels)

    escalator = Escalator(resolved, escalation_model, labels, max_escalations, _llm)
    start = time.perf_counter()
    # Two passes, not one message at a time. If the local tier dies, no paid
    # call has been made yet; and when both tiers are Ollama models, taking
    # turns would reload several GB into the GPU for every message.
    gated: list[Gated] = []
    try:
        for message in messages:
            gated.append(apply_gate(message, labels, calibration.threshold, local))
    except CascadeError as exc:
        exc.partial_rows = [_settle(g, lambda _: (None, "run_aborted")) for g in gated]
        raise

    interrupted = False

    def ask(text: str) -> tuple[str | None, str | None]:
        nonlocal interrupted
        if local_only:
            return None, "local_only"
        if not interrupted:
            try:
                return escalator.ask(build_prompt(text, labels))
            except KeyboardInterrupt:  # Ctrl+C must not discard answers already paid for
                interrupted = True
        return None, "run_aborted"

    rows = [_settle(g, ask) for g in gated]
    asked = [r for r in rows if r.gate is not None]
    unsure = sum(r.gate != "confident" for r in asked)
    drift = calib.drift_warning(calibration, gated=unsure, n=len(asked))
    warnings = [drift] if drift else []
    if escalator.first_error:
        warnings.append(f"Escalation failed at least once: {escalator.first_error}")
    if escalator.stopped:
        warnings.append("Escalation was stopped early; the remaining unsure messages need review.")
    if interrupted:
        warnings.append("Interrupted: messages not yet escalated are marked run_aborted.")
    return BatchResult(
        rows=rows,
        gate_rate=unsure / len(asked) if asked else 0.0,
        escalation_calls=escalator.calls,
        escalation_cost_usd=escalator.cost,
        warnings=warnings,
        run_meta={
            "local_model": calibration.local_model,
            "escalation_provider": None if local_only else resolved,
            "escalation_model": None if local_only else escalation_model,
            "threshold": calibration.threshold,
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "interrupted": interrupted,
        },
    )


@dataclass(frozen=True)
class Gated:
    """One message after the local pass."""

    message: Message
    gate: Gate | None  # None: unreadable, no model was asked
    local_label: str | None = None
    probability: float | None = None


def apply_gate(message: Message, labels: list[str], threshold: float, local: LocalTier) -> Gated:
    """THE pedagogical anchor: the comparison the whole technique rests on."""
    if not message.text.strip() or len(message.text) > MAX_MESSAGE_CHARS:
        return Gated(message, None)
    answer = _ask_local(local, build_prompt(message.text, labels))
    label = match_label(answer.text, labels)
    if label is None:
        gate = "invalid_label"  # no probability can rescue a label that does not exist
    elif answer.probability >= threshold:
        gate = "confident"
    else:
        gate = "low_confidence"
    return Gated(message, gate, label, answer.probability)


def _settle(item: Gated, ask: Callable[[str], tuple[str | None, str | None]]) -> RoutedMessage:
    """Turn a gated message into a final row, asking the second tier only
    when the gate was not confident."""
    if item.gate is None:
        return RoutedMessage(id=item.message.id, status="needs_review", review_cause="bad_input")
    seen = {
        "id": item.message.id,
        "gate": item.gate,
        "local_label": item.local_label,
        "local_probability": item.probability,
    }
    if item.gate == "confident":
        return RoutedMessage(label=item.local_label, tier="local", status="accepted", **seen)
    label, cause = ask(item.message.text)
    if label is not None:
        return RoutedMessage(label=label, tier="escalation", status="accepted", **seen)
    # Nobody trustworthy answered: keep the local label as a suggestion.
    return RoutedMessage(
        label=item.local_label,
        tier="local" if item.local_label else None,
        status="needs_review",
        review_cause=cause,
        **seen,
    )


def calibrate(
    labelled: list[LabelledMessage],
    *,
    labels: list[str],
    local_model: str,
    target_accuracy: float = DEFAULT_TARGET_ACCURACY,
    _local: LocalTier | None = None,
) -> Calibration:
    """Learn the threshold from labelled messages. Local calls only: this
    never costs money."""
    unknown = sorted({m.label for m in labelled} - set(labels))
    if unknown:
        raise CascadeError(f"Labels missing from the label list: {', '.join(unknown[:5])}")
    # The same filter as apply_gate(): `run` never asks a model about these.
    labelled = [m for m in labelled if m.text.strip() and len(m.text) <= MAX_MESSAGE_CHARS]
    if not labelled:
        raise CascadeError("No usable labelled messages to calibrate on.")
    calib.check_target(target_accuracy)  # before hundreds of local calls, not after
    local = _local or OllamaTier(local_model, labels)
    scored: list[tuple[float | None, bool]] = []
    for item in labelled:
        answer = _ask_local(local, build_prompt(item.text, labels))
        label = match_label(answer.text, labels)
        scored.append((answer.probability if label else None, label == item.label))
    return calib.choose_threshold(
        scored,
        target_accuracy=target_accuracy,
        local_model=local_model,
        prompt_template=load_prompt_template(),
        labels=labels,
    )


# --- Mock mode: canned tiers, real gate ------------------------------------------------


class _MockTier:
    """Picks the label sharing most words with the message; more shared
    words, more "confidence". Enough to exercise every path of the gate."""

    def __init__(self, labels: list[str]) -> None:
        self._labels = labels

    def answer(self, prompt: str) -> LocalAnswer:
        words = set(prompt.rsplit("Message: ", 1)[-1].lower().split())
        hits, label = max(
            ((len(words & set(_label_key(x).split("_"))), x) for x in self._labels),
            key=lambda pair: pair[0],
        )
        return LocalAnswer(label, (0.2, 0.6, 0.95)[min(hits, 2)])


def _mock_calibration(labels: list[str]) -> Calibration:
    return Calibration(
        local_model="mock",
        prompt_hash=calib.fingerprint(load_prompt_template()),
        labels_hash=calib.fingerprint(labels),
        threshold=0.9,
        target_accuracy=0.85,
        n=100,
        accepted=50,
        accepted_correct=48,
        accuracy_lower_bound=0.88,
        escalation_rate=0.5,
    )


# --- Files and CLI -----------------------------------------------------------------------


def read_messages(path: str | Path) -> list[Message]:
    """.jsonl with {"id"?, "text"} per line, or .txt with one message per
    line. Rows without an id get one from their line number. Other formats
    are refused: read line by line, a .csv or .json file would turn its
    own punctuation into messages and pay to have them labelled."""
    path = Path(path)
    if path.suffix.lower() not in (".jsonl", ".txt"):
        raise CascadeError(
            f"{path.name}: expected .jsonl (one JSON object per line) or .txt (one message "
            "per line). Convert other formats first."
        )
    out: list[Message] = []
    for number, line in _lines(path):
        if path.suffix.lower() == ".jsonl":
            row = _json_object(path, number, line)
            row.setdefault("id", f"line-{number}")
            try:
                out.append(Message.model_validate(row))
            except ValidationError as exc:
                raise CascadeError(f"{path.name} line {number}: {exc}") from exc
        else:
            out.append(Message(id=f"line-{number}", text=line))
    return out


def read_labelled(path: str | Path) -> list[LabelledMessage]:
    path = Path(path)
    out: list[LabelledMessage] = []
    for number, line in _lines(path):
        try:
            out.append(LabelledMessage.model_validate(_json_object(path, number, line)))
        except ValidationError as exc:
            raise CascadeError(f"{path.name} line {number}: {exc}") from exc
    return out


def _lines(path: Path) -> list[tuple[int, str]]:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError) as exc:
        raise CascadeError(f"Cannot read {path}: {exc}") from exc
    # split("\n"), not splitlines(): JSON strings may hold U+2028.
    return [(i, line) for i, line in enumerate(text.split("\n"), start=1) if line.strip()]


def _json_object(path: Path, number: int, line: str) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except ValueError as exc:
        raise CascadeError(f"{path.name} line {number}: not valid JSON ({exc})") from exc
    if not isinstance(row, dict):
        raise CascadeError(f"{path.name} line {number}: expected a JSON object")
    return row


def _summary(result: BatchResult) -> str:
    rows = result.rows
    local = sum(r.status == "accepted" and r.tier == "local" for r in rows)
    escalated = sum(r.status == "accepted" and r.tier == "escalation" for r in rows)
    cost = result.escalation_cost_usd
    return (
        f"{len(rows)} messages: {local} answered locally, {escalated} by escalation, "
        f"{len(rows) - local - escalated} need review. Escalation calls: "
        f"{result.escalation_calls}, cost: {'unknown' if cost is None else f'${cost:.4f}'}."
    )


def _cmd_run(args: argparse.Namespace) -> int:
    provider = resolve_provider(args.provider)
    cal = None if provider == "mock" else calib.load_calibration(Path(args.calibration))
    if provider not in ("mock", "ollama") and not args.local_only:
        print(
            f"Unsure messages will be sent to {provider} "
            f"({escalation_model_for(provider, args.model)}), a paid service: at most {args.max_escalations} calls. Use --local-only to avoid this.",
            file=sys.stderr,
        )
    result = route_batch(
        read_messages(args.messages),
        labels=load_labels(args.labels),
        calibration=cal,
        provider=provider,
        model=args.model,
        max_escalations=args.max_escalations,
        local_only=args.local_only,
    )
    payload = result.model_dump_json(indent=2)
    try:  # file first: these answers may have cost money
        _LAST_RUN_PATH.write_text(payload, encoding="utf-8")
    except OSError as exc:
        print(f"warning: could not write {_LAST_RUN_PATH}: {exc}", file=sys.stderr)
    print(payload)
    print(_summary(result), file=sys.stderr)
    for warning in result.warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return EXIT_INTERRUPTED if result.run_meta["interrupted"] else 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    cal = calibrate(
        read_labelled(args.labelled),
        labels=load_labels(args.labels),
        local_model=args.local_model or resolve_model("ollama", default=DEFAULT_LOCAL_MODEL),
        target_accuracy=args.target_accuracy,
    )
    try:
        Path(args.calibration).write_text(cal.model_dump_json(indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise CascadeError(f"Cannot write {args.calibration}: {exc}") from exc
    print(
        f"Threshold {cal.threshold:.6f} for {cal.local_model}: keeps {cal.accepted} of {cal.n} "
        f"messages local, {cal.accepted_correct} of them right (at least "
        f"{cal.accuracy_lower_bound:.0%} with 95% confidence). Expect to escalate about "
        f"{cal.escalation_rate:.0%}. Saved to {args.calibration}."
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="model_cascade", description="Local model first, stronger model only when unsure."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="Route a file of messages.")
    run.add_argument("messages", help=".jsonl with id and text, or .txt with one per line")
    run.add_argument("--provider", choices=(*SUPPORTED_PROVIDERS, "mock"), default=None)
    run.add_argument("--model", default=None, help="Escalation model ID.")
    run.add_argument("--max-escalations", type=int, default=DEFAULT_MAX_ESCALATIONS)
    run.add_argument("--local-only", action="store_true", help="Never call the second tier.")
    run.set_defaults(func=_cmd_run)

    cal = commands.add_parser("calibrate", help="Learn the threshold (local calls only).")
    cal.add_argument("labelled", help=".jsonl with text and label")
    cal.add_argument("--local-model", default=None)
    cal.add_argument("--target-accuracy", type=float, default=DEFAULT_TARGET_ACCURACY)
    cal.set_defaults(func=_cmd_calibrate)

    for sub in (run, cal):
        sub.add_argument("--labels", default=str(DEFAULT_LABELS_PATH))
        sub.add_argument("--calibration", default=str(DEFAULT_CALIBRATION_PATH))

    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):  # Windows defaults to a legacy code page
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    try:
        return args.func(args)
    except (CascadeError, calib.CalibrationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        for row in getattr(exc, "partial_rows", []):
            print(row.model_dump_json())  # one per line: nothing already routed is lost
        return 1
    except KeyboardInterrupt:  # during the local pass: nothing has been paid for yet
        print("Interrupted.", file=sys.stderr)
        return EXIT_INTERRUPTED


if __name__ == "__main__":
    load_env_file()
    raise SystemExit(main())

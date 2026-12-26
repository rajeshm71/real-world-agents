"""Four-way evaluation of the cascade on held-out Banking77 messages.

    python eval/run_eval.py                      # free: Ollama stand-in
    python eval/run_eval.py --provider openai    # PAID: 300 calls

A paid provider is only ever used when named on the command line;
LLM_PROVIDER is ignored here on purpose.

Compared on the same messages:
  local only        every local answer accepted
  escalation only   every message sent to the second model
  random escalation same share escalated, chosen blindly (exact average)
  cascade           the real route_batch() with the learned threshold

Random escalation is the baseline that matters. Sending ANY messages to a
better model raises accuracy; the gate earns its place only by beating
blind choice at the same price.

Every model answer is cached under eval/cache/, so a re-run costs nothing
and an interrupted run resumes.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

_EVAL_DIR = Path(__file__).resolve().parent
_AGENT_DIR = _EVAL_DIR.parent
for _p in (str(_AGENT_DIR.parent.parent), str(_AGENT_DIR.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common.llm import LLMResponse, classify_api_error, get_llm, resolve_model

agent = importlib.import_module("20_model_cascade.agent")
calib = importlib.import_module("20_model_cascade.calibration")

CACHE_DIR = _EVAL_DIR / "cache"
RESULTS_PATH = _EVAL_DIR / "results.md"
TARGETS = (0.70, 0.75, 0.80, 0.85, 0.90)
PAID = ("openai", "anthropic", "gemini")
MAX_UNUSABLE_SHARE = 0.1


class Cache:
    """One JSON line per answered prompt, appended as it arrives. The file
    name carries a hash of the exact model name and token limit, so answers
    given under other settings are never reused."""

    def __init__(self, tier: str, model: str, max_tokens: int) -> None:
        safe = "".join(c if c.isalnum() or c in "-." else "_" for c in f"{tier}-{model}")
        settings = calib.fingerprint([tier, model, str(max_tokens)])[:8]
        self.path = CACHE_DIR / f"{safe}-{settings}.jsonl"
        self.rows: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in filter(None, self.path.read_text(encoding="utf-8").split("\n")):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue  # cut off by an interrupted run; asked again below
                self.rows[row["key"]] = row

    def get(self, prompt: str, compute) -> dict[str, Any]:
        key = calib.fingerprint(prompt)
        if key not in self.rows:
            row = {"key": key, **compute()}
            if row["text"].strip():  # an empty reply is a fault worth retrying
                CACHE_DIR.mkdir(exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write("\n" + json.dumps(row))
            self.rows[key] = row
        return self.rows[key]


class CachedLocal:
    def __init__(self, model: str, labels: list[str]) -> None:
        self.model, self._labels, self._tier = model, labels, None
        self._cache = Cache("local", model, agent.local_reply_tokens(labels))

    def answer(self, prompt: str):
        def compute():
            self._tier = self._tier or agent.OllamaTier(self.model, self._labels)
            got = self._tier.answer(prompt)
            return {"text": got.text, "probability": got.probability}

        row = self._cache.get(prompt, compute)
        return agent.LocalAnswer(row["text"], row["probability"])


class CachedLLM:
    def __init__(self, provider: str, model: str) -> None:
        self.provider, self._llm = provider, None
        self._cache = Cache(provider, model, agent.MAX_ESCALATION_TOKENS)

    def complete(self, prompt: str, model: str, **kw: Any) -> LLMResponse:
        def compute():
            self._llm = self._llm or get_llm(self.provider)
            r = self._llm.complete(prompt, model=model, **kw)
            return {
                "text": r.text,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
            }

        row = self._cache.get(prompt, compute)
        return LLMResponse(row["text"], row["input_tokens"], row["output_tokens"])


# --- Arithmetic (tested without any model) -------------------------------------------


def interval(correct: int, n: int) -> tuple[float, float]:
    """Two-sided 95% Wilson interval."""
    return (
        calib.wilson_lower_bound(correct, n, 1.96),
        1 - calib.wilson_lower_bound(n - correct, n, 1.96),
    )


def random_escalation(local_ok: list[bool], strong_ok: list[bool], rate: float) -> float:
    """Exact expected accuracy when `rate` of messages is escalated blindly."""
    n = len(local_ok)
    return (sum(local_ok) * (1 - rate) + sum(strong_ok) * rate) / n


def gain_interval(
    local_ok: list[bool], strong_ok: list[bool], escalated: list[bool], *, rounds: int = 4000
) -> tuple[float, float]:
    """95% bootstrap interval for cascade minus random escalation,
    resampling whole messages so the systems stay paired."""
    rng, n, gains = random.Random(20), len(local_ok), []
    for _ in range(rounds):
        idx = [rng.randrange(n) for _ in range(n)]
        cascade = sum(strong_ok[i] if escalated[i] else local_ok[i] for i in idx) / n
        rate = sum(escalated[i] for i in idx) / n
        gains.append(
            cascade
            - random_escalation([local_ok[i] for i in idx], [strong_ok[i] for i in idx], rate)
        )
    gains.sort()
    return gains[int(rounds * 0.025)], gains[math.ceil(rounds * 0.975) - 1]


def tradeoff(scored: list[tuple[float | None, bool]], labels: list[str], model: str) -> list[str]:
    lines = ["| Target | Threshold | Kept local | Right among kept |", "|---|---|---|---|"]
    for target in TARGETS:
        try:
            cal = calib.choose_threshold(
                scored,
                target_accuracy=target,
                local_model=model,
                prompt_template=agent.load_prompt_template(),
                labels=labels,
            )
        except calib.CalibrationError:
            lines.append(f"| {target:.0%} | not reachable | - | - |")
            continue
        lines.append(
            f"| {target:.0%} | {cal.threshold:.4f} | {cal.accepted / cal.n:.0%} | "
            f"{cal.accepted_correct}/{cal.accepted} |"
        )
    return lines


# --- Running -------------------------------------------------------------------------


def score_local(rows, labels: list[str], model: str) -> list[tuple[float | None, bool]]:
    tier, out = CachedLocal(model, labels), []
    for row in rows:
        got = tier.answer(agent.build_prompt(row.text, labels))
        label = agent.match_label(got.text, labels)
        out.append((got.probability if label else None, label == row.label))
    return out


def evaluate(provider: str, model: str, limit: int | None = None) -> str:
    labels = agent.load_labels()
    cal = calib.load_calibration(agent.DEFAULT_CALIBRATION_PATH)
    test = agent.read_labelled(_EVAL_DIR / "test.jsonl")[:limit]
    n = len(test)

    llm = CachedLLM(provider, model)
    result = agent.route_batch(
        [agent.Message(id=str(i), text=row.text) for i, row in enumerate(test)],
        labels=labels,
        calibration=cal,
        provider=provider,
        model=model,
        max_escalations=n,
        _local=CachedLocal(cal.local_model, labels),
        _llm=llm,
    )
    if result.run_meta["interrupted"]:
        raise KeyboardInterrupt  # route_batch() keeps partial work; here, stop spending
    failed = [
        r for r in result.rows if r.review_cause in ("escalation_failed", "escalation_stopped")
    ]
    if failed:  # a table with holes would look like low accuracy
        raise agent.CascadeError(
            f"{len(failed)} escalations failed, so no table was written. "
            + " ".join(result.warnings)
        )

    # The escalation-only column needs the second model's answer to EVERY message.
    strong_ok, unusable, tokens_in, tokens_out = [], 0, 0, 0
    for row in test:
        try:
            got = llm.complete(
                agent.build_prompt(row.text, labels),
                model=model,
                temperature=0.0,
                max_tokens=agent.MAX_ESCALATION_TOKENS,
            )
        except Exception as exc:
            raise agent.CascadeError(
                f"No table was written: {classify_api_error(exc, provider=provider).message}"
            ) from exc
        label = agent.match_label(got.text, labels)
        unusable += label is None
        strong_ok.append(label == row.label)
        tokens_in, tokens_out = tokens_in + got.input_tokens, tokens_out + got.output_tokens
    if unusable > n * MAX_UNUSABLE_SHARE:
        raise agent.CascadeError(
            f"{unusable} of {n} replies from {model} named no listed label, so no table was "
            "written: that is a setup problem, not an accuracy result."
        )
    local_ok = [r.local_label == t.label for r, t in zip(result.rows, test, strict=True)]
    escalated = [r.gate != "confident" for r in result.rows]
    # A row nobody could label counts as wrong: it was not routed.
    cascade_ok = [
        r.status == "accepted" and r.label == t.label
        for r, t in zip(result.rows, test, strict=True)
    ]
    rate = sum(escalated) / n
    low, high = gain_interval(local_ok, strong_ok, escalated)
    average = LLMResponse("", round(tokens_in / n), round(tokens_out / n))

    def per_thousand(priced_provider: str, priced_model: str) -> float | None:
        one = agent.escalation_cost(priced_provider, priced_model, average)
        return None if one is None else one * 1000

    price = per_thousand(provider, model)

    def line(name: str, ok: list[bool], share: float) -> str:
        a, b = interval(sum(ok), n)
        cost = "unknown" if price is None else f"${price * share:.3f}"
        return f"| {name} | {sum(ok)}/{n} ({sum(ok) / n:.1%}) | {a:.0%} to {b:.0%} | {share:.0%} | {cost} |"

    blind = random_escalation(local_ok, strong_ok, rate)
    blind_cost = "unknown" if price is None else f"${price * rate:.3f}"
    kept = [i for i in range(n) if not escalated[i]]
    kept_ok = sum(local_ok[i] for i in kept)
    out = ["# Cascade evaluation", ""]
    if provider == "ollama":
        reference = resolve_model("openai")
        paid = per_thousand("openai", reference)
        out += [
            (
                f"**The second tier here is a free local stand-in (`{model}`), not a paid model.** "
                "These numbers show that the machinery works and how well the gate picks "
                "messages. They do not show what the cascade achieves with a paid model."
            ),
            "",
        ]
        if paid is not None:
            out += [
                (
                    f"Price guide only: at the `{reference}` rate in `common/pricing.py`, prompts "
                    f"of this length would cost about ${paid:.2f} per 1,000 escalated messages, so "
                    f"about ${paid * rate:.2f} per 1,000 messages at this escalation rate. Token "
                    "counts come from the stand-in's tokenizer."
                ),
                "",
            ]
    out += [
        f"- Messages: {n} held-out Banking77 test messages, 77 intents",
        f"- Local model: `{cal.local_model}`; second model: `{model}` ({provider})",
        (
            f"- Threshold: {cal.threshold:.4f}, learned on {cal.n} separate messages "
            f"(target {cal.target_accuracy:.0%})"
        ),
        "",
        "| System | Right | 95% interval | Sent to second model | Cost per 1,000 |",
        "|---|---|---|---|---|",
        line("Local only", local_ok, 0.0),
        line("Second model only", strong_ok, 1.0),
        f"| Random escalation, same rate | {blind:.1%} on average | - | {rate:.0%} | {blind_cost} |",
        line("**Cascade**", cascade_ok, rate),
        "",
        (
            f"Cascade minus random escalation: {(sum(cascade_ok) / n - blind) * 100:+.1f} points "
            f"(95% interval {low * 100:+.1f} to {high * 100:+.1f})."
        ),
        "",
        f"Kept local: {len(kept)} messages, {kept_ok} right"
        + (f" ({kept_ok / len(kept):.0%})." if kept else "."),
        "",
        "## What a stricter target costs (calibration messages)",
        "",
        *tradeoff(
            score_local(
                agent.read_labelled(_EVAL_DIR / "calibration.jsonl"), labels, cal.local_model
            ),
            labels,
            cal.local_model,
        ),
    ]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="run_eval")
    parser.add_argument("--provider", choices=(*PAID, "ollama"), default="ollama")
    parser.add_argument("--model", default=None)
    parser.add_argument("--limit", type=int, default=None, help="first N messages, no file written")
    args = parser.parse_args(argv)
    model = agent.escalation_model_for(args.provider, args.model)
    if args.provider in PAID:
        print(f"PAID run: up to 300 calls to {model}. Cached answers are free.", file=sys.stderr)
    try:
        report = evaluate(args.provider, model, args.limit)
    except (agent.CascadeError, calib.CalibrationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted: no table written. Answers so far are saved.", file=sys.stderr)
        return agent.EXIT_INTERRUPTED
    print(report)
    if args.limit is None:
        path = (
            RESULTS_PATH if args.provider == "ollama" else _EVAL_DIR / f"results-{args.provider}.md"
        )
        path.write_text(report, encoding="utf-8")
    return 0


if __name__ == "__main__":
    from common.env import load_env_file

    load_env_file()
    raise SystemExit(main())

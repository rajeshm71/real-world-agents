"""Learning the threshold -- agent #20. Pure arithmetic, no model calls.

A language model's probability for its own answer ranks answers well but
is badly scaled: a model can be wrong most of the time it says 0.95. So
the cut-off is never guessed. It is the lowest one at which the accepted
answers, on labelled messages, were right often enough.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from pydantic import ValidationError

# Dual-mode import (same rationale as the other agents).
try:
    from .schemas import Calibration
except ImportError:
    from schemas import Calibration

Z_95_ONE_SIDED = 1.645
MIN_ROWS_FOR_DRIFT = 30


class CalibrationError(Exception):
    """No usable threshold: target unreachable, file unreadable, or the
    file was learned for a different prompt or label list."""


def wilson_lower_bound(correct: int, n: int, z: float = Z_95_ONE_SIDED) -> float:
    """Lowest true accuracy still compatible with `correct` out of `n`
    (one-sided 95%). 9 of 9 right is not evidence of 100%."""
    if n == 0:
        return 0.0
    p = correct / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z * z / n))


def fingerprint(value: str | list[str]) -> str:
    raw = value if isinstance(value, str) else json.dumps(value)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def check_target(target_accuracy: float) -> None:
    if not 0 < target_accuracy < 1:
        raise CalibrationError("target accuracy must be between 0 and 1, for example 0.8")


def choose_threshold(
    scored: list[tuple[float | None, bool]],
    *,
    target_accuracy: float,
    local_model: str,
    prompt_template: str,
    labels: list[str],
) -> Calibration:
    """`scored` is (probability, was it right) per labelled message, with
    None for an answer that was not a real intent (always escalated).

    Returns the LOWEST threshold that meets the target, because that keeps
    the most messages local. The target applies to the lower bound, not
    to the observed accuracy. Picking the lowest of many candidates makes
    that bound a little optimistic, so treat 95% as approximate."""
    check_target(target_accuracy)
    ranked = sorted(((p, ok) for p, ok in scored if p), key=lambda row: -row[0])
    best: tuple[float, int, int, float] | None = None
    highest_bound = 0.0
    correct = 0
    for i, (p, ok) in enumerate(ranked, start=1):
        correct += ok
        if i < len(ranked) and ranked[i][0] == p:
            continue  # equal probabilities are accepted or escalated together
        bound = wilson_lower_bound(correct, i)
        highest_bound = max(highest_bound, bound)
        if bound >= target_accuracy:
            best = (p, i, correct, bound)
    if best is None:
        raise CalibrationError(
            f"No threshold reaches {target_accuracy:.0%} on these {len(scored)} labelled "
            f"messages; the best that can be claimed is {highest_bound:.0%}. Lower "
            "--target-accuracy, add labelled messages, or use a stronger local model."
        )
    threshold, accepted, accepted_correct, bound = best
    return Calibration(
        local_model=local_model,
        prompt_hash=fingerprint(prompt_template),
        labels_hash=fingerprint(labels),
        threshold=threshold,
        target_accuracy=target_accuracy,
        n=len(scored),
        accepted=accepted,
        accepted_correct=accepted_correct,
        accuracy_lower_bound=bound,
        escalation_rate=1 - accepted / len(scored),
    )


def check_still_valid(cal: Calibration, *, prompt_template: str, labels: list[str]) -> None:
    changed = [
        name
        for name, stored, now in (
            ("prompt", cal.prompt_hash, fingerprint(prompt_template)),
            ("label list", cal.labels_hash, fingerprint(labels)),
        )
        if stored != now
    ]
    if changed:
        raise CalibrationError(
            f"The {' and '.join(changed)} changed since this threshold was learned, so it "
            "no longer means anything. Run the `calibrate` command again."
        )


def drift_warning(cal: Calibration, *, gated: int, n: int) -> str | None:
    """Traffic that looks different from the calibration messages shows up
    first as an odd escalation rate. Silent below 30 messages."""
    if n < MIN_ROWS_FOR_DRIFT:
        return None
    # The calibration rate is itself an estimate, hence both variances.
    p = min(max(cal.escalation_rate, 1 / cal.n), 1 - 1 / cal.n)
    spread = math.sqrt(p * (1 - p) * (1 / n + 1 / cal.n))
    if abs(gated / n - cal.escalation_rate) <= 3 * spread:
        return None
    return (
        f"{gated / n:.0%} of messages were not trusted to the local model, against "
        f"{cal.escalation_rate:.0%} at calibration. The messages may have changed: "
        "label a fresh sample and recalibrate."
    )


def load_calibration(path: Path) -> Calibration:
    try:
        return Calibration.model_validate_json(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CalibrationError(
            f"No calibration file at {path}. Run the `calibrate` command first."
        ) from exc
    except (OSError, UnicodeDecodeError, ValidationError) as exc:
        raise CalibrationError(f"Cannot use calibration file {path}: {exc}") from exc

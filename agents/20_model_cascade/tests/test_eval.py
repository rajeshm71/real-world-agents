"""Tests for eval/run_eval.py: the comparison arithmetic, the cache, the
paid-provider guard, and the shipped data. No model is ever called."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

_EVAL = Path(__file__).resolve().parent.parent / "eval"
_spec = importlib.util.spec_from_file_location("cascade_run_eval", _EVAL / "run_eval.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def _load(name):
    return [json.loads(x) for x in (_EVAL / name).read_text(encoding="utf-8").splitlines()]


def _normal(text):
    return "".join(c if c.isalnum() else " " for c in text.lower()).split()


def test_random_escalation_is_the_exact_blend():
    local, strong = [True, False, False, False], [True, True, True, False]
    assert ev.random_escalation(local, strong, 0.0) == 0.25
    assert ev.random_escalation(local, strong, 1.0) == 0.75
    assert ev.random_escalation(local, strong, 0.5) == 0.5


def test_gain_interval_tells_a_useful_gate_from_a_blind_one():
    local, strong = [True] * 100 + [False] * 100, [True] * 200
    low, high = ev.gain_interval(local, strong, [not ok for ok in local], rounds=400)
    assert low > 0.15 and high < 0.35  # perfect gate: 100% against 75%
    blind = [i % 2 == 0 for i in range(200)]
    low, high = ev.gain_interval(local, strong, blind, rounds=400)
    assert low < 0 < high


def test_interval_contains_the_observed_share_and_stays_in_range():
    for correct, n in ((0, 20), (10, 20), (20, 20)):
        low, high = ev.interval(correct, n)
        assert 0 <= low <= correct / n <= high <= 1


def test_tradeoff_marks_unreachable_targets():
    lines = ev.tradeoff([(0.9, True)] * 20 + [(0.5, False)] * 20, ["a", "b"], "m")
    assert "not reachable" in lines[-1]
    assert len(lines) == 2 + len(ev.TARGETS)


def test_cache_answers_once_per_prompt_and_survives_a_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "CACHE_DIR", tmp_path / "cache")
    calls = []

    def answer(text):
        def compute():
            calls.append(text)
            return {"text": text}

        return compute

    first = ev.Cache("local", "m", 32)
    assert first.get("prompt one", answer("a"))["text"] == "a"
    assert first.get("prompt two", answer("b"))["text"] == "b"
    again = ev.Cache("local", "m", 32)
    assert again.get("prompt one", answer("c"))["text"] == "a"
    assert calls == ["a", "b"]


def test_cache_never_mixes_models_or_settings():
    paths = {
        ev.Cache(*args).path
        for args in (("local", "a/b:c", 32), ("local", "a_b_c", 32), ("local", "a/b:c", 64))
    }
    assert len(paths) == 3


def test_cache_drops_empty_replies_and_survives_a_cut_off_line(monkeypatch, tmp_path):
    monkeypatch.setattr(ev, "CACHE_DIR", tmp_path)
    cache = ev.Cache("local", "m", 32)
    cache.get("good", lambda: {"text": "a"})
    cache.get("empty", lambda: {"text": " "})
    with cache.path.open("a", encoding="utf-8") as fh:
        fh.write('\n{"key": "abc", "te')
    reread = ev.Cache("local", "m", 32)
    assert len(reread.rows) == 1
    reread.get("next", lambda: {"text": "b"})
    assert len(ev.Cache("local", "m", 32).rows) == 2


def test_paid_provider_is_never_picked_up_from_the_environment(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setattr(ev, "RESULTS_PATH", tmp_path / "results.md")
    monkeypatch.setattr(ev, "evaluate", lambda p, m, n: seen.update(p=p) or "report")
    assert ev.main([]) == 0
    assert seen["p"] == "ollama"


def _fake_tiers(monkeypatch, labels, answers, strong):
    class Local:
        def __init__(self, model, labels):
            self.items = iter(answers)

        def answer(self, prompt):
            return ev.agent.LocalAnswer(*next(self.items))

    class Strong:
        def __init__(self, provider, model):
            pass

        def complete(self, prompt, model, **kw):
            if isinstance(strong, Exception):
                raise strong
            return ev.LLMResponse(strong, 700, 8)

    monkeypatch.setattr(ev, "CachedLocal", Local)
    monkeypatch.setattr(ev, "CachedLLM", Strong)
    monkeypatch.setattr(ev, "score_local", lambda rows, labels, model: [(0.9, True)] * 50)


def test_report_labels_the_stand_in_and_counts_every_system(monkeypatch):
    labels = ev.agent.load_labels()
    test = ev.agent.read_labelled(_EVAL / "test.jsonl")[:2]
    wrong = next(x for x in labels if x not in {t.label for t in test})
    _fake_tiers(monkeypatch, labels, [(test[0].label, 1.0), (wrong, 0.1)], test[1].label)
    report = ev.evaluate("ollama", "gemma4:e4b", limit=2)
    assert "free local stand-in" in report
    assert "| Local only | 1/2" in report
    assert "| **Cascade** | 2/2" in report
    assert "| Second model only | 1/2" in report
    assert "Kept local: 1 messages, 1 right" in report
    assert "| 50% | $0.000 |" in report
    paid = ev.PAID[0]
    _fake_tiers(monkeypatch, labels, [(test[0].label, 1.0), (wrong, 0.1)], test[1].label)
    assert "stand-in" not in ev.evaluate(paid, "gpt-4.1-mini-2025-04-14", limit=2)


@pytest.mark.parametrize("error", ["503 upstream", "bad api key"])
def test_failed_escalations_write_no_table_and_name_the_cause(monkeypatch, error):
    labels = ev.agent.load_labels()
    _fake_tiers(monkeypatch, labels, [(labels[0], 0.1)] * 2, RuntimeError(error))
    cause = "authentication failed" if "key" in error else "503 upstream"
    with pytest.raises(ev.agent.CascadeError, match=f"no table was written.*{cause}"):
        ev.evaluate("ollama", "gemma4:e4b", limit=2)


def test_ctrl_c_stops_spending_at_once_and_writes_nothing(monkeypatch, tmp_path, capsys):
    labels = ev.agent.load_labels()
    _fake_tiers(monkeypatch, labels, [(labels[0], 0.1)] * 300, "")
    calls = []

    def complete(self, prompt, model, **kw):
        calls.append(prompt)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return ev.LLMResponse(labels[1], 700, 8)

    monkeypatch.setattr(ev.CachedLLM, "complete", complete)
    monkeypatch.setattr(ev, "_EVAL_DIR", _EVAL)
    monkeypatch.setattr(ev, "RESULTS_PATH", tmp_path / "results.md")
    assert ev.main(["--provider", "ollama"]) == 130
    assert len(calls) == 5
    assert not (tmp_path / "results.md").exists()
    assert "Interrupted" in capsys.readouterr().err


def test_no_table_is_written_when_replies_are_unusable(monkeypatch):
    labels = ev.agent.load_labels()
    _fake_tiers(monkeypatch, labels, [(labels[0], 1.0)] * 2, "")
    with pytest.raises(ev.agent.CascadeError, match="setup problem"):
        ev.evaluate("ollama", "gemma4:e4b", limit=2)


def test_shipped_data_is_labelled_distinct_and_not_shared_between_splits():
    labels = set(ev.agent.load_labels())
    calibration, test = _load("calibration.jsonl"), _load("test.jsonl")
    assert len(calibration) == len(test) == 300
    assert {r["label"] for r in calibration + test} <= labels
    keys = [" ".join(_normal(r["text"])) for r in calibration + test]
    assert len(set(keys)) == 600

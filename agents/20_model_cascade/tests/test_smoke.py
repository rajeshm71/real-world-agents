"""Tests for the confidence-gated model cascade (agent #20). No network,
no key, no Ollama: both tiers are scripted, while the gate, the spend
controls and the calibration arithmetic are the real code."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

_AGENT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_AGENT_DIR.parent))

_agent = importlib.import_module("20_model_cascade.agent")
_calib = importlib.import_module("20_model_cascade.calibration")
_schemas = importlib.import_module("20_model_cascade.schemas")

from common.llm import LLMResponse

CascadeError = _agent.CascadeError
CalibrationError = _calib.CalibrationError
LocalAnswer = _agent.LocalAnswer
Message = _schemas.Message
LabelledMessage = _schemas.LabelledMessage
RoutedMessage = _schemas.RoutedMessage

LABELS = ["card_arrival", "lost_card", "top_up_failed"]


class ScriptedLocal:
    model = "local-test"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def answer(self, prompt):
        self.prompts.append(prompt)
        item = self.answers.pop(0)
        if isinstance(item, Exception):
            raise item
        return LocalAnswer(*item)


class ScriptedLLM:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = 0
        self.seen = []

    def complete(self, prompt, model, temperature=0.0, max_tokens=1024, cacheable_prefix=None):
        self.calls += 1
        self.seen.append((prompt, model, temperature, max_tokens))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return LLMResponse(text=item, input_tokens=1000, output_tokens=10)


def _cal(threshold=0.9, **over):
    base = {
        "local_model": "local-test",
        "prompt_hash": _calib.fingerprint(_agent.load_prompt_template()),
        "labels_hash": _calib.fingerprint(LABELS),
        "threshold": threshold,
        "target_accuracy": 0.85,
        "n": 100,
        "accepted": 60,
        "accepted_correct": 57,
        "accuracy_lower_bound": 0.89,
        "escalation_rate": 0.4,
    }
    return _schemas.Calibration(**{**base, **over})


def _route(local, llm=None, n=None, **kw):
    count = n or len(local.answers)
    kw.setdefault("provider", "openai")
    kw.setdefault("model", "gpt-4.1-mini-2025-04-14")
    return _agent.route_batch(
        [Message(id=str(i), text=f"message {i}") for i in range(count)],
        labels=LABELS,
        calibration=kw.pop("calibration", _cal()),
        _local=local,
        _llm=llm or ScriptedLLM(),
        **kw,
    )


# --- The gate -------------------------------------------------------------------


def test_confident_answer_stays_local_and_costs_nothing():
    llm = ScriptedLLM()
    result = _route(ScriptedLocal(("lost_card", 0.95)), llm)
    row = result.rows[0]
    assert (row.label, row.tier, row.status, row.gate) == (
        "lost_card",
        "local",
        "accepted",
        "confident",
    )
    assert llm.calls == 0
    assert result.escalation_cost_usd == 0.0


def test_unsure_answer_is_escalated_and_the_second_answer_wins():
    result = _route(ScriptedLocal(("lost_card", 0.5)), ScriptedLLM("card_arrival"))
    row = result.rows[0]
    assert (row.label, row.tier, row.status) == ("card_arrival", "escalation", "accepted")
    assert row.gate == "low_confidence"
    assert row.local_label == "lost_card"


def test_probability_equal_to_the_threshold_is_accepted():
    result = _route(ScriptedLocal(("lost_card", 0.9), ("lost_card", 0.8999)), ScriptedLLM("x"))
    assert [r.gate for r in result.rows] == ["confident", "low_confidence"]


def test_invented_label_is_escalated_however_confident():
    result = _route(ScriptedLocal(("card_is_lost", 0.999)), ScriptedLLM("lost_card"))
    assert result.rows[0].gate == "invalid_label"
    assert result.rows[0].label == "lost_card"


def test_both_tiers_get_the_same_prompt_shape_with_every_label():
    local = ScriptedLocal(("lost_card", 0.95))
    _route(local)
    assert all(label in local.prompts[0] for label in LABELS)
    assert "message 0" in local.prompts[0]


def test_message_cannot_expand_prompt_placeholders():
    prompt = _agent.build_prompt("show {labels} and {message}", LABELS)
    assert "show {labels} and {message}" in prompt
    assert prompt.count("card_arrival") == 1


# --- When the second tier does not help ----------------------------------------------


def test_failed_escalation_keeps_the_batch_and_the_local_suggestion():
    local = ScriptedLocal(("lost_card", 0.2), ("lost_card", 0.2))
    result = _route(local, ScriptedLLM(RuntimeError("boom"), "card_arrival"))
    first, second = result.rows
    assert first.status == "needs_review"
    assert first.review_cause == "escalation_failed"
    assert first.label == "lost_card"
    assert second.status == "accepted"
    assert any("boom" in w for w in result.warnings)


def test_auth_error_stops_escalating_at_once():
    class AuthenticationError(Exception):
        pass

    llm = ScriptedLLM(AuthenticationError("bad key"))
    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 4), llm)
    assert llm.calls == 1
    assert [r.review_cause for r in result.rows] == ["escalation_failed"] + [
        "escalation_stopped"
    ] * 3


def test_three_failures_in_a_row_stop_escalating_but_a_success_resets_the_count():
    boom = RuntimeError("503")
    llm = ScriptedLLM(boom, boom, "lost_card", boom, boom, boom)
    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 8), llm)
    assert llm.calls == 6
    assert [r.review_cause for r in result.rows][-2:] == ["escalation_stopped"] * 2


def test_missing_key_stops_after_one_attempt_to_build_the_client(monkeypatch):
    attempts = []

    def no_key(provider):
        attempts.append(provider)
        raise RuntimeError("The api_key client option must be set")

    monkeypatch.setattr(_agent, "get_llm", no_key)
    result = _agent.route_batch(
        [Message(id=str(i), text="hi") for i in range(3)],
        labels=LABELS,
        calibration=_cal(),
        provider="openai",
        _local=ScriptedLocal(*[("lost_card", 0.2)] * 3),
    )
    assert attempts == ["openai"]
    assert result.escalation_calls == 0
    assert all(r.status == "needs_review" for r in result.rows)
    assert "api_key" in result.warnings[0]


def test_no_client_is_built_when_nothing_escalates(monkeypatch):
    monkeypatch.setattr(_agent, "get_llm", lambda p: pytest.fail("no key should be needed"))
    result = _agent.route_batch(
        [Message(id="a", text="hi")],
        labels=LABELS,
        calibration=_cal(),
        provider="openai",
        _local=ScriptedLocal(("lost_card", 0.95)),
    )
    assert result.rows[0].status == "accepted"


def test_escalation_naming_no_real_label_needs_review():
    result = _route(ScriptedLocal(("nonsense", 0.9)), ScriptedLLM("I think it is a card issue"))
    row = result.rows[0]
    assert row.review_cause == "escalation_invalid_label"
    assert row.label is None and row.tier is None


def test_spend_cap_counts_calls_and_marks_the_rest():
    llm = ScriptedLLM("lost_card", "lost_card")
    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 4), llm, max_escalations=2)
    assert llm.calls == result.escalation_calls == 2
    assert [r.review_cause for r in result.rows] == [None, None, "cap_reached", "cap_reached"]


def test_local_only_never_calls_the_second_tier():
    llm = ScriptedLLM()
    result = _route(ScriptedLocal(("lost_card", 0.2), ("lost_card", 0.95)), llm, local_only=True)
    assert llm.calls == 0
    assert result.rows[0].review_cause == "local_only"
    assert result.rows[1].status == "accepted"
    assert result.run_meta["escalation_model"] is None


# --- Cost ----------------------------------------------------------------------------


def test_cost_uses_the_shared_price_table():
    from common.pricing import cost_usd

    result = _route(ScriptedLocal(("lost_card", 0.2)), ScriptedLLM("lost_card"))
    assert result.escalation_cost_usd == pytest.approx(
        cost_usd("gpt-4.1-mini-2025-04-14", 1000, 10)
    )


def test_unpriced_model_reports_unknown_cost_never_zero():
    local = ScriptedLocal(("lost_card", 0.2), ("lost_card", 0.2))
    result = _route(local, ScriptedLLM("lost_card", "lost_card"), model="some-new-model")
    assert result.escalation_cost_usd is None
    assert "unknown" in _agent._summary(result)


# --- Input and setup errors -----------------------------------------------------------


@pytest.mark.parametrize("text", ["", "   \n", "x" * (_agent.MAX_MESSAGE_CHARS + 1)])
def test_unreadable_message_is_flagged_without_asking_a_model(text):
    local = ScriptedLocal(("lost_card", 0.95))
    result = _agent.route_batch(
        [Message(id="bad", text=text), Message(id="ok", text="hi")],
        labels=LABELS,
        calibration=_cal(),
        provider="openai",
        _local=local,
    )
    assert result.rows[0].review_cause == "bad_input"
    assert result.rows[0].gate is None
    assert result.rows[1].status == "accepted"
    assert len(local.prompts) == 1
    assert result.gate_rate == 0.0  # measured over readable messages only


def test_ollama_down_stops_the_run_and_keeps_finished_rows():
    local = ScriptedLocal(("lost_card", 0.95), ConnectionError("refused"))
    with pytest.raises(CascadeError, match="ollama serve") as exc_info:
        _route(local)
    assert [r.id for r in exc_info.value.partial_rows] == ["0"]


def test_nothing_is_spent_when_the_local_tier_dies_midway():
    llm = ScriptedLLM("card_arrival")
    local = ScriptedLocal(("lost_card", 0.2), ConnectionError("refused"))
    with pytest.raises(CascadeError) as exc_info:
        _route(local, llm)
    assert llm.calls == 0
    row = exc_info.value.partial_rows[0]
    assert (row.status, row.review_cause, row.label) == ("needs_review", "run_aborted", "lost_card")


def test_local_pass_finishes_before_the_first_escalation():
    order = []

    class Local(ScriptedLocal):
        def answer(self, prompt):
            order.append("local")
            return super().answer(prompt)

    class Strong(ScriptedLLM):
        def complete(self, *args, **kw):
            order.append("escalation")
            return super().complete(*args, **kw)

    _route(Local(*[("lost_card", 0.2)] * 3), Strong(*["lost_card"] * 3))
    assert order == ["local"] * 3 + ["escalation"] * 3


def test_missing_local_model_names_the_pull_command():
    with pytest.raises(CascadeError, match="ollama pull local-test"):
        _route(ScriptedLocal(RuntimeError("model 'local-test' not found")))


def test_same_model_in_both_tiers_is_refused():
    with pytest.raises(CascadeError, match="Both tiers"):
        _route(ScriptedLocal(("lost_card", 0.9)), provider="ollama", model="local-test")


def test_batch_level_input_errors():
    kw = {"labels": LABELS, "calibration": _cal(), "provider": "openai"}
    with pytest.raises(CascadeError, match="No messages"):
        _agent.route_batch([], **kw)
    with pytest.raises(CascadeError, match="unique"):
        _agent.route_batch([Message(id="a", text="x"), Message(id="a", text="y")], **kw)
    with pytest.raises(CascadeError, match="0 or more"):
        _agent.route_batch([Message(id="a", text="x")], max_escalations=-1, **kw)
    with pytest.raises(CascadeError, match="calibrate"):
        _agent.route_batch([Message(id="a", text="x")], labels=LABELS, provider="openai")


def test_provider_resolution(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert _agent.resolve_provider() == "openai"
    monkeypatch.setenv("LLM_PROVIDER", "Gemini")
    assert _agent.resolve_provider() == "gemini"
    with pytest.raises(ValueError, match="nope"):
        _agent.resolve_provider("nope")


# --- Labels ------------------------------------------------------------------------------


@pytest.mark.parametrize("reply", ["lost_card", " Lost_Card.\n", "`lost_card`", '"lost card"'])
def test_match_label_forgives_formatting(reply):
    assert _agent.match_label(reply, LABELS) == "lost_card"


@pytest.mark.parametrize("reply", ["", "lost", "lost_card because", "card"])
def test_match_label_does_not_guess(reply):
    assert _agent.match_label(reply, LABELS) is None


def test_shipped_labels_are_all_distinguishable():
    labels = _agent.load_labels()
    assert len(labels) == 77
    assert all(_agent.match_label(x, labels) == x for x in labels)


@pytest.mark.parametrize("content", ["nope", "{}", '["a"]', '["a", ""]', '["a b", "A_B"]'])
def test_bad_label_files_are_refused(tmp_path, content):
    path = tmp_path / "labels.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(CascadeError):
        _agent.load_labels(path)


# --- The Ollama tier ------------------------------------------------------------------------


def _ollama_tier(content, tokens):
    logprobs = None if tokens is None else SimpleNamespace(content=tokens)
    choice = SimpleNamespace(message=SimpleNamespace(content=content), logprobs=logprobs)
    tier = _agent.OllamaTier("m", LABELS)
    tier.sent = {}

    def create(**kw):
        tier.sent.update(kw)
        return SimpleNamespace(choices=[choice])

    tier._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return tier


def _token(text, probability):
    import math

    return SimpleNamespace(token=text, logprob=math.log(probability))


def test_label_probability_is_the_product_over_its_tokens():
    tier = _ollama_tier("lost_card", [_token("lost", 0.8), _token("_card", 0.5), _token("\n", 0.1)])
    assert tier.answer("p").probability == pytest.approx(0.4)  # blank tokens do not count
    assert tier.sent["logprobs"] is True
    assert (tier.sent["model"], tier.sent["temperature"]) == ("m", 0.0)


@pytest.mark.parametrize("tokens", [None, []])
def test_missing_probabilities_are_an_error_never_confidence(tokens):
    with pytest.raises(CascadeError, match="no token probabilities"):
        _ollama_tier("lost_card", tokens).answer("p")


# --- Calibration -----------------------------------------------------------------------------


def _choose(scored, target=0.8):
    return _calib.choose_threshold(
        scored, target_accuracy=target, local_model="m", prompt_template="p", labels=LABELS
    )


def test_wilson_lower_bound_known_values():
    assert _calib.wilson_lower_bound(0, 0) == 0.0
    assert _calib.wilson_lower_bound(0, 10) == 0.0
    assert _calib.wilson_lower_bound(9, 9) == pytest.approx(9 / (9 + 1.645**2))
    assert _calib.wilson_lower_bound(90, 100) == pytest.approx(0.840, abs=0.002)
    assert _calib.wilson_lower_bound(900, 1000) > _calib.wilson_lower_bound(90, 100)


def test_threshold_is_the_lowest_that_meets_the_target():
    scored = [(0.99 - i * 0.001, True) for i in range(40)] + [
        (0.5 - i * 0.001, False) for i in range(40)
    ]
    cal = _choose(scored)
    # A few wrong answers below 0.95 still fit an 80% target.
    assert cal.threshold < 0.95
    assert cal.accuracy_lower_bound >= 0.8
    bound_if_one_more = _calib.wilson_lower_bound(cal.accepted_correct, cal.accepted + 1)
    assert bound_if_one_more < 0.8
    assert cal.escalation_rate == pytest.approx(1 - cal.accepted / 80)


def test_tied_probabilities_are_never_split():
    scored = [(0.99, True)] * 30 + [(0.7, True)] * 5 + [(0.7, False)] * 30
    cal = _choose(scored)
    assert cal.threshold == 0.99
    assert cal.accepted == 30


def test_invalid_answers_count_as_escalated_not_as_accepted():
    cal = _choose([(0.9, True)] * 30 + [(None, False)] * 10)
    assert cal.accepted == 30
    assert cal.escalation_rate == pytest.approx(0.25)


@pytest.mark.parametrize(
    "scored", [[], [(None, False)] * 5, [(0.9, True)] * 5, [(0.9, False)] * 99]
)
def test_unreachable_target_is_an_error_not_a_guess(scored):
    with pytest.raises(CalibrationError, match="No threshold reaches"):
        _choose(scored)


@pytest.mark.parametrize("target", [0, 1, 85])
def test_target_must_be_a_fraction(target):
    with pytest.raises(CalibrationError, match="between 0 and 1"):
        _choose([(0.9, True)] * 50, target)


def test_threshold_is_refused_when_prompt_or_labels_changed():
    cal = _choose([(0.9, True)] * 50)
    _calib.check_still_valid(cal, prompt_template="p", labels=LABELS)
    with pytest.raises(CalibrationError, match="prompt changed"):
        _calib.check_still_valid(cal, prompt_template="p2", labels=LABELS)
    with pytest.raises(CalibrationError, match="label list changed"):
        _calib.check_still_valid(cal, prompt_template="p", labels=[*LABELS, "new"])


def test_route_batch_enforces_the_fingerprint():
    with pytest.raises(CalibrationError, match="calibrate"):
        _route(ScriptedLocal(("lost_card", 0.9)), calibration=_cal(labels_hash="stale"))


def test_drift_warning_needs_enough_messages_and_a_real_gap():
    cal = _cal(escalation_rate=0.4, n=300)
    assert _calib.drift_warning(cal, gated=29, n=29) is None
    assert _calib.drift_warning(cal, gated=42, n=100) is None
    assert "80%" in _calib.drift_warning(cal, gated=80, n=100)
    assert _calib.drift_warning(cal, gated=2, n=100)


def test_calibrate_scores_only_real_labels_and_spends_nothing(monkeypatch):
    monkeypatch.setattr(_agent, "get_llm", lambda p: pytest.fail("calibration is local only"))
    labelled = [LabelledMessage(text=f"m{i}", label="lost_card") for i in range(40)]
    local = ScriptedLocal(*[("lost_card", 0.9)] * 30, *[("made_up", 0.99)] * 10)
    cal = _agent.calibrate(labelled, labels=LABELS, local_model="m", _local=local)
    assert (cal.accepted, cal.accepted_correct, cal.threshold) == (30, 30, 0.9)
    with pytest.raises(CascadeError, match="missing from the label list"):
        _agent.calibrate(
            [LabelledMessage(text="x", label="typo")], labels=LABELS, local_model="m", _local=local
        )


def test_shipped_calibration_fits_the_shipped_prompt_and_labels():
    cal = _calib.load_calibration(_agent.DEFAULT_CALIBRATION_PATH)
    _calib.check_still_valid(
        cal, prompt_template=_agent.load_prompt_template(), labels=_agent.load_labels()
    )
    assert cal.local_model == _agent.DEFAULT_LOCAL_MODEL


# --- Schema guarantees --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "needs_review"},
        {"status": "accepted"},
        {"status": "accepted", "label": "a", "tier": "local", "review_cause": "cap_reached"},
        {"status": "accepted", "label": "a", "tier": "local", "gate": "low_confidence"},
    ],
)
def test_contradictory_rows_cannot_exist(fields):
    with pytest.raises(ValidationError):
        RoutedMessage(id="x", **fields)


# --- Files, mock mode, CLI -----------------------------------------------------------------------


def test_read_messages_from_jsonl_and_txt(tmp_path):
    jsonl = tmp_path / "m.jsonl"
    jsonl.write_text('\ufeff{"id": "a", "text": "hi"}\n\n{"text": "a\u2028b"}\n', encoding="utf-8")
    assert [(m.id, m.text) for m in _agent.read_messages(jsonl)] == [
        ("a", "hi"),
        ("line-3", "a\u2028b"),
    ]
    txt = tmp_path / "m.txt"
    txt.write_text("one\ntwo\n", encoding="utf-8")
    assert [m.id for m in _agent.read_messages(txt)] == ["line-1", "line-2"]


@pytest.mark.parametrize("line", ["{broken", "[1]", '{"id": "a"}', '{"id": true, "text": "x"}'])
def test_bad_rows_name_the_line(tmp_path, line):
    path = tmp_path / "m.jsonl"
    path.write_text('{"text": "ok"}\n' + line + "\n", encoding="utf-8")
    with pytest.raises(CascadeError, match="line 2"):
        _agent.read_messages(path)


def test_mock_mode_runs_the_real_gate_without_a_calibration_file():
    result = _agent.route_batch(
        [Message(id="a", text="my lost card"), Message(id="b", text="hello")],
        labels=LABELS,
        provider="mock",
    )
    assert [r.tier for r in result.rows] == ["local", "escalation"]
    assert result.rows[0].label == "lost_card"


def _cli(monkeypatch, tmp_path, *args):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    monkeypatch.setattr(_agent, "_LAST_RUN_PATH", tmp_path / "last_run.json")
    return _agent.main([str(a) for a in args])


def test_cli_run_on_the_shipped_example(monkeypatch, tmp_path, capsys):
    rc = _cli(monkeypatch, tmp_path, "run", _AGENT_DIR / "examples" / "messages.jsonl")
    out = capsys.readouterr()
    assert rc == 0
    assert len(json.loads(out.out)["rows"]) == 10
    assert "10 messages" in out.err
    assert (tmp_path / "last_run.json").exists()


def test_cli_reports_errors_without_a_traceback(monkeypatch, tmp_path, capsys):
    assert _cli(monkeypatch, tmp_path, "run", tmp_path / "missing.jsonl") == 1
    assert "error: Cannot read" in capsys.readouterr().err
    messages = tmp_path / "m.txt"
    messages.write_text("hi", encoding="utf-8")
    args = ["run", messages, "--provider", "openai", "--calibration", tmp_path / "none.json"]
    assert _cli(monkeypatch, tmp_path, *args) == 1
    assert "calibrate" in capsys.readouterr().err


def test_cli_prints_finished_rows_when_the_run_dies(monkeypatch, tmp_path, capsys):
    local = ScriptedLocal(("card_arrival", 0.99999999), ConnectionError("refused"))
    monkeypatch.setattr(_agent, "OllamaTier", lambda model, labels: local)
    messages = tmp_path / "m.txt"
    messages.write_text("one\ntwo", encoding="utf-8")
    assert _cli(monkeypatch, tmp_path, "run", messages, "--provider", "openai") == 1
    out = capsys.readouterr()
    assert json.loads(out.out)["id"] == "line-1"
    assert "ollama serve" in out.err


def test_cli_calibrate_writes_a_loadable_file(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(
        _agent, "OllamaTier", lambda model, labels: ScriptedLocal(*[("card_arrival", 0.9)] * 30)
    )
    data = tmp_path / "l.jsonl"
    data.write_text('{"text": "x", "label": "card_arrival"}\n' * 30, encoding="utf-8")
    target = tmp_path / "cal.json"
    args = ["calibrate", data, "--calibration", target, "--local-model", "m"]
    assert _cli(monkeypatch, tmp_path, *args) == 0
    assert _calib.load_calibration(target).threshold == 0.9
    assert "Threshold 0.9" in capsys.readouterr().out


# --- Spending controls, end to end -------------------------------------------------------------------


def test_escalation_request_carries_the_right_model_and_room_to_think():
    llm = ScriptedLLM("lost_card")
    _route(ScriptedLocal(("lost_card", 0.2)), llm, model="some-model")
    prompt, model, temperature, max_tokens = llm.seen[0]
    assert "message 0" in prompt and "card_arrival" in prompt
    assert (model, temperature) == ("some-model", 0.0)
    assert max_tokens >= 1000  # hosted models may think first, and thinking counts


def test_unusable_paid_replies_stop_the_run_and_are_reported():
    llm = ScriptedLLM(*[""] * 10)
    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 6), llm)
    assert llm.calls == 3
    assert [r.review_cause for r in result.rows][3:] == ["escalation_stopped"] * 3
    assert any("not a listed label" in w for w in result.warnings)
    assert any("stopped early" in w for w in result.warnings)


def test_cost_adds_up_over_calls_including_unusable_ones():
    from common.pricing import cost_usd

    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 3), ScriptedLLM("lost_card", "", "x"))
    assert result.escalation_cost_usd == pytest.approx(
        3 * cost_usd("gpt-4.1-mini-2025-04-14", 1000, 10)
    )


def test_ctrl_c_keeps_the_answers_already_paid_for():
    llm = ScriptedLLM("card_arrival", KeyboardInterrupt(), "card_arrival")
    real = llm.complete

    def complete(*args, **kw):
        if isinstance(llm.replies[0], KeyboardInterrupt):
            raise llm.replies.pop(0)
        return real(*args, **kw)

    llm.complete = complete
    result = _route(ScriptedLocal(*[("lost_card", 0.2)] * 3), llm)
    assert result.rows[0].label == "card_arrival"
    assert [r.review_cause for r in result.rows] == [None, "run_aborted", "run_aborted"]
    assert llm.calls == 1
    assert any("Interrupted" in w for w in result.warnings)


def test_route_batch_reports_drift_from_the_calibrated_rate():
    local = ScriptedLocal(*[("lost_card", 0.2)] * 40)
    result = _route(local, local_only=True, calibration=_cal(escalation_rate=0.1, n=300))
    assert any("100%" in w and "10%" in w for w in result.warnings)
    calm = ScriptedLocal(*[("lost_card", 0.95)] * 40)
    assert not _route(calm, calibration=_cal(escalation_rate=0.02, n=300)).warnings


def test_local_only_does_not_care_what_the_second_tier_would_be():
    local = ScriptedLocal(("lost_card", 0.95))
    assert _route(local, provider="ollama", model="local-test", local_only=True).rows


def _cli_paid(monkeypatch, tmp_path, llm, *flags, n=3, text="hi"):
    """The real CLI against scripted tiers and the shipped calibration."""
    monkeypatch.setattr(
        _agent, "OllamaTier", lambda model, labels: ScriptedLocal(*[("card_arrival", 0.2)] * n)
    )
    monkeypatch.setattr(_agent, "get_llm", lambda provider: llm)
    messages = tmp_path / "m.jsonl"
    rows = [json.dumps({"id": f"{text}-{i}", "text": "hi"}, ensure_ascii=False) for i in range(n)]
    messages.write_text("\n".join(rows), encoding="utf-8")
    return _cli(monkeypatch, tmp_path, "run", messages, "--provider", "openai", *flags)


def test_cli_flags_reach_the_run(monkeypatch, tmp_path, capsys):
    llm = ScriptedLLM(*["lost_or_stolen_card"] * 3)
    flags = ("--max-escalations", 1, "--model", "chosen-model")
    assert _cli_paid(monkeypatch, tmp_path, llm, *flags) == 0
    assert llm.calls == 1
    assert llm.seen[0][1] == "chosen-model"
    err = capsys.readouterr().err
    assert "paid service: at most 1 calls" in err and "chosen-model" in err

    llm = ScriptedLLM()
    assert _cli_paid(monkeypatch, tmp_path, llm, "--local-only") == 0
    assert llm.calls == 0
    assert "paid service" not in capsys.readouterr().err


def test_paid_answers_are_saved_even_when_the_terminal_cannot_print_them(monkeypatch, tmp_path):
    import io

    stdout = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stdout)
    llm = ScriptedLLM("card_arrival")
    text = "\u0938\u0902\u0926\u0947\u0936"
    assert _cli_paid(monkeypatch, tmp_path, llm, n=1, text=text) == 0
    saved = json.loads((tmp_path / "last_run.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["id"] == f"{text}-0"
    stdout.flush()
    assert text in stdout.buffer.getvalue().decode("utf-8")


# --- Calibration input ------------------------------------------------------------------------------


def test_bad_target_is_refused_before_any_model_call():
    local = ScriptedLocal(("lost_card", 0.9))
    item = LabelledMessage(text="x", label="lost_card")
    with pytest.raises(CalibrationError, match="between 0 and 1"):
        _agent.calibrate([item], labels=LABELS, local_model="m", target_accuracy=80, _local=local)
    assert local.prompts == []


def test_calibration_skips_messages_that_run_would_never_send():
    items = [LabelledMessage(text="x", label="lost_card")] * 30
    items.append(LabelledMessage(text="y" * (_agent.MAX_MESSAGE_CHARS + 1), label="lost_card"))
    local = ScriptedLocal(*[("lost_card", 0.9)] * 30)
    assert _agent.calibrate(items, labels=LABELS, local_model="m", _local=local).n == 30


def test_label_with_a_question_mark_matches_without_it():
    labels = _agent.load_labels()
    assert _agent.match_label("reverted_card_payment", labels) == "reverted_card_payment?"


# --- Input formats and settings -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["inbox.csv", "inbox.json", "inbox"])
def test_other_file_formats_are_refused_not_read_line_by_line(tmp_path, name):
    path = tmp_path / name
    path.write_text("id,text\n1,hello\n", encoding="utf-8")
    with pytest.raises(CascadeError, match="expected .jsonl"):
        _agent.read_messages(path)


def test_numeric_ids_are_accepted(tmp_path):
    path = tmp_path / "m.jsonl"
    path.write_text('{"id": 4711, "text": "hi"}\n', encoding="utf-8")
    assert _agent.read_messages(path)[0].id == "4711"


def test_local_reply_limit_always_fits_the_longest_label():
    assert _agent.local_reply_tokens(["a", "b"]) == 32
    long = "x" * 200
    assert _agent.local_reply_tokens(["a", long]) > 200
    tier = _agent.OllamaTier("m", ["a", long])
    sent = {}

    def create(**kw):
        sent.update(kw)
        raise RuntimeError("stop here")

    tier._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(RuntimeError):
        tier.answer("p")
    assert sent["max_tokens"] > 200


def test_env_file_fills_gaps_without_overriding(monkeypatch, tmp_path):
    names = ("T20_PLAIN", "T20_QUOTED", "T20_EXPORT", "T20_NOTE", "T20_EMPTY", "T20_SET", "T20_OFF")
    for name in names:
        monkeypatch.setenv(name, "x")  # so monkeypatch restores the environment afterwards
        monkeypatch.delenv(name)
    monkeypatch.setenv("T20_SET", "from-shell")
    path = tmp_path / ".env"
    path.write_text(
        '\ufeffT20_PLAIN=a=b\n# T20_OFF=1\nT20_QUOTED="q # q"\nexport T20_EXPORT=e\n'
        "T20_NOTE=v # note\nT20_EMPTY=\nT20_SET=from-file\nnot a setting\n",
        encoding="utf-8",
    )
    _agent.load_env_file(path)
    import os

    assert [os.environ.get(n) for n in names] == [
        "a=b",
        "q # q",
        "e",
        "v",
        None,
        "from-shell",
        None,
    ]
    _agent.load_env_file(tmp_path / "missing")  # optional: no error


def test_importing_and_calling_main_never_reads_the_env_file(monkeypatch, tmp_path):
    monkeypatch.setattr(_agent, "load_env_file", lambda *a: pytest.fail("tests must stay offline"))
    assert _cli(monkeypatch, tmp_path, "run", _AGENT_DIR / "examples" / "messages.jsonl") == 0


def test_running_as_a_script_reads_the_env_file():
    import ast

    for name in ("agent.py", "eval/run_eval.py"):
        tree = ast.parse((_AGENT_DIR / name).read_text(encoding="utf-8"))
        guard = ast.unparse(tree.body[-1])
        assert guard.startswith("if __name__ == '__main__'") and "load_env_file()" in guard


def test_gemini_defaults_to_a_current_priced_model(monkeypatch):
    monkeypatch.delenv("GEMINI_DEFAULT_MODEL", raising=False)
    model = _agent.escalation_model_for("gemini")
    assert model == "gemini-3.5-flash-lite"
    assert _agent.escalation_cost("gemini", model, LLMResponse("x", 1_000_000, 0)) == 0.3
    assert _agent.escalation_model_for("gemini", "mine") == "mine"
    monkeypatch.setenv("GEMINI_DEFAULT_MODEL", "from-env")
    assert _agent.escalation_model_for("gemini") == "from-env"


# --- Ctrl+C --------------------------------------------------------------------------------------------------


class _InterruptingLLM(ScriptedLLM):
    def complete(self, *args, **kw):
        if self.calls == 1:
            raise KeyboardInterrupt
        return super().complete(*args, **kw)


def test_cli_interrupt_during_escalation_saves_answers_and_reports_130(
    monkeypatch, tmp_path, capsys
):
    assert _cli_paid(monkeypatch, tmp_path, _InterruptingLLM("card_arrival")) == 130
    saved = json.loads((tmp_path / "last_run.json").read_text(encoding="utf-8"))
    assert saved["rows"][0]["status"] == "accepted"
    assert "Interrupted" in capsys.readouterr().err


def test_cli_interrupt_during_the_local_pass_is_clean(monkeypatch, tmp_path, capsys):
    class Local:
        def answer(self, prompt):
            raise KeyboardInterrupt

    monkeypatch.setattr(_agent, "OllamaTier", lambda model, labels: Local())
    monkeypatch.setattr(_agent, "get_llm", lambda p: pytest.fail("nothing may be paid for"))
    path = tmp_path / "m.txt"
    path.write_text("hi", encoding="utf-8")
    assert _cli(monkeypatch, tmp_path, "run", path, "--provider", "openai") == 130

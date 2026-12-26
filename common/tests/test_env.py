"""Tests for common/env.py. Every file is a temporary one: the repo's real
`.env` is never read here."""

from __future__ import annotations

import os

import pytest

from common.env import load_env_file

NAMES = ("T_PLAIN", "T_QUOTED", "T_EXPORT", "T_NOTE", "T_EMPTY", "T_SET", "T_BLANK", "T_OFF")


@pytest.fixture(autouse=True)
def _restore_environment(monkeypatch):
    for name in (*NAMES, "LLM_PROVIDER"):
        monkeypatch.setenv(name, "x")  # registers the variable for restoring afterwards
        monkeypatch.delenv(name)


def _file(tmp_path, text):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_reads_common_env_file_shapes_and_never_overrides_the_shell(monkeypatch, tmp_path):
    monkeypatch.setenv("T_SET", "from-shell")
    monkeypatch.setenv("T_BLANK", "")  # set to nothing on purpose is still set
    load_env_file(
        _file(
            tmp_path,
            '\ufeffT_PLAIN=a=b\n# T_OFF=1\nT_QUOTED="q # q"\nexport T_EXPORT=e\n'
            "T_NOTE=v # note\nT_EMPTY=\nT_SET=from-file\nT_BLANK=from-file\nnot a setting\n",
        )
    )
    assert {n: os.environ.get(n) for n in NAMES} == {
        "T_PLAIN": "a=b",
        "T_QUOTED": "q # q",
        "T_EXPORT": "e",
        "T_NOTE": "v",
        "T_EMPTY": None,
        "T_SET": "from-shell",
        "T_BLANK": "",
        "T_OFF": None,
    }


def test_missing_file_is_fine(tmp_path):
    load_env_file(tmp_path / "nope")


def test_single_provider_agent_skips_a_setting_meant_for_others(tmp_path, capsys):
    path = _file(tmp_path, "LLM_PROVIDER=openai\nT_PLAIN=still-read\n")
    load_env_file(path, only_provider="anthropic")
    assert "LLM_PROVIDER" not in os.environ
    assert os.environ["T_PLAIN"] == "still-read"
    assert "only supports anthropic" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["anthropic", "Anthropic", "mock"])
def test_single_provider_agent_accepts_its_own_provider_and_mock(tmp_path, capsys, value):
    load_env_file(_file(tmp_path, f"LLM_PROVIDER={value}\n"), only_provider="anthropic")
    assert os.environ["LLM_PROVIDER"] == value
    assert capsys.readouterr().err == ""


def test_multi_provider_agent_takes_the_setting_as_written(tmp_path):
    load_env_file(_file(tmp_path, "LLM_PROVIDER=gemini\n"))
    assert os.environ["LLM_PROVIDER"] == "gemini"

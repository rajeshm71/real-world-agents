"""Builds every agent's Gradio UI against the installed Gradio. Nothing is
launched and no model is called: this catches a UI that cannot even open,
for example after Gradio removes an argument."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

gradio = pytest.importorskip("gradio")

_AGENTS = Path(__file__).resolve().parent.parent / "agents"
sys.path.insert(0, str(_AGENTS))
_UIS = sorted(p.parent.name for p in _AGENTS.glob("*/ui.py"))


def test_the_uis_are_found():
    assert len(_UIS) >= 12


@pytest.mark.parametrize("agent", _UIS)
def test_ui_builds(agent, monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "mock")
    app = importlib.import_module(f"{agent}.ui").build_ui()
    assert isinstance(app, gradio.Blocks)
    config = app.get_config_file()  # what the browser is sent on page load
    assert config["components"]
    assert config["dependencies"], "no button is connected to anything"

"""Builds every agent's Gradio UI against the installed Gradio. Nothing is
launched and no model is called: this catches a UI that cannot even open,
for example after Gradio removes an argument."""

from __future__ import annotations

import ast
import importlib
import sys
import warnings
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
    ui = importlib.import_module(f"{agent}.ui")
    with warnings.catch_warnings():
        # Gradio warns here before it removes an argument.
        warnings.filterwarnings("error", message=".*Gradio.*")
        app = ui.build_ui()
    assert isinstance(app, gradio.Blocks)
    config = app.get_config_file()  # what the browser is sent on page load
    assert config["components"]
    assert config["dependencies"], "no button is connected to anything"


@pytest.mark.parametrize("script", ["agent.py", "ui.py"])
@pytest.mark.parametrize("agent", _UIS)
def test_every_launch_sets_the_theme(agent, script):
    """The UI opens from two places, `agent.py --ui` and `ui.py`, and
    Gradio takes the theme in launch(), so each call has to pass it."""
    tree = ast.parse((_AGENTS / agent / script).read_text(encoding="utf-8"))
    launches = [
        {k.arg: ast.literal_eval(k.value) for k in node.keywords}
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "launch"
    ]
    assert launches == [{"theme": "soft"}]

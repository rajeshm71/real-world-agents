"""Every script a user can start reads the repo's `.env`, and nothing reads
it on import. Checked on the source, so a new agent cannot forget it."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_AGENTS = Path(__file__).resolve().parent.parent / "agents"
_SCRIPTS = sorted(
    p for pattern in ("*/agent.py", "*/ui.py", "*/eval/run_eval.py") for p in _AGENTS.glob(pattern)
)


def _calls(node):
    return [
        c
        for c in ast.walk(node)
        if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "load_env_file"
    ]


def _single_provider(agent_dir):
    """The agent's only provider, or None when it supports several."""
    for node in ast.parse((agent_dir / "agent.py").read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "SUPPORTED_PROVIDERS":
            providers = ast.literal_eval(node.value)
            return providers[0] if len(providers) == 1 else None
    raise AssertionError(f"{agent_dir.name} has no SUPPORTED_PROVIDERS")


def test_every_agent_is_covered():
    assert {p.parent.name for p in _SCRIPTS if p.name == "agent.py"} == {
        p.name for p in _AGENTS.iterdir() if (p / "README.md").exists()
    }


@pytest.mark.parametrize("script", _SCRIPTS, ids=lambda p: "/".join(p.parts[-2:]))
def test_script_loads_the_env_file_first_and_only_when_run(script):
    tree = ast.parse(script.read_text(encoding="utf-8"))
    *body, main_block = tree.body
    assert ast.unparse(main_block).startswith("if __name__ == '__main__':")
    assert not any(_calls(node) for node in body), "must not run on import"
    imported, loaded = main_block.body[:2]
    assert ast.unparse(imported) == "from common.env import load_env_file"
    assert len(_calls(loaded)) == 1, "must run before anything else"

    agent_dir = next(p for p in script.parents if p.parent == _AGENTS)
    given = {k.arg: ast.literal_eval(k.value) for k in _calls(loaded)[0].keywords}
    only = _single_provider(agent_dir)
    assert given == ({"only_provider": only} if only else {})

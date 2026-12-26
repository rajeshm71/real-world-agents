"""Reads the repo's `.env`, so a key saved there reaches the agents.

Call it only from an `if __name__ == "__main__":` block. Importing an agent,
as every test does, must never pick up a real key.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def load_env_file(path: Path | None = None, *, only_provider: str | None = None) -> None:
    """Set variables from KEY=value lines. Whatever is already set in the
    shell wins, empty values are skipped, and a missing file is fine.

    `only_provider` is for agents that support a single provider. The file
    is shared by all agents, so an LLM_PROVIDER meant for the others is
    skipped with a note instead of stopping this one. Typed in the shell,
    the same setting is a deliberate choice and still raises."""
    try:
        text = (path or ENV_PATH).read_text(encoding="utf-8-sig")
    except OSError:
        return
    for line in text.splitlines():
        name, found, value = line.strip().removeprefix("export ").partition("=")
        name, value = name.strip(), value.strip()
        if not found or not name or name.startswith("#"):
            continue
        if len(value) > 1 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        else:
            value = value.split(" #", 1)[0].strip()
        if not value or name in os.environ:
            continue
        if (
            name == "LLM_PROVIDER"
            and only_provider
            and value.lower() not in (only_provider, "mock")
        ):
            print(
                f"note: ignoring LLM_PROVIDER={value} from .env; this agent only "
                f"supports {only_provider}.",
                file=sys.stderr,
            )
            continue
        os.environ[name] = value

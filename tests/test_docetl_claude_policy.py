"""Exercise the claude lifecycle through the ordinary adapter path."""

import pytest
from agent_memory import ClaudeMemory
from policy_test_support import run_claude_lifecycle


def test_claude_add_restore_append_and_query(monkeypatch: pytest.MonkeyPatch) -> None:
    run_claude_lifecycle(monkeypatch, create_memory=ClaudeMemory)

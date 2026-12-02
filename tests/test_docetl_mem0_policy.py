"""Exercise the mem0 lifecycle through the ordinary adapter path."""

from pathlib import Path
from agent_memory import Mem0Memory
from policy_test_support import run_mem0_lifecycle


def test_mem0_add_restore_append_and_query(tmp_path: Path) -> None:
    run_mem0_lifecycle(tmp_path, create_memory=Mem0Memory)

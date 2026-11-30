"""Exercise the zep lifecycle through the ordinary adapter path."""

from agent_memory import ZepMemory
from policy_test_support import run_zep_lifecycle


def test_zep_entity_endpoints_duplicate_and_invalidation() -> None:
    run_zep_lifecycle(create_memory=ZepMemory)

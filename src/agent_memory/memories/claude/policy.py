"""Declarative Claude-style memory policy."""

from agent_memory.api import Log, Memory
from agent_memory.policy.logical import UserQuery

from .prompts import (
    _CATALOG_HOOK_INSTRUCTION,
    _CONSOLIDATE_INSTRUCTION,
    _EXTRACT_INSTRUCTION,
    _GROUP_INSTRUCTION,
)


class ClaudeMemory(Memory):
    """Durable topics with independent multiple-membership grouping."""

    log = Log(
        {
            "message": "Raw user, assistant, or tool memory event text.",
            "role": "Message role such as user, assistant, system, or tool.",
            "timestamp": "Event timestamp.",
            "session_id": "Conversation or session identifier.",
            "metadata": "Optional structured metadata for the memory event.",
        }
    )

    topics = (
        log
        .sem_flat_map(
            input_cols=["role", "message", "timestamp", "session_id"],
            output_cols={
                "name": "Candidate Claude memory name.",
                "description": "One-line description used to decide relevance.",
                "type": "Claude memory type: user, feedback, project, or reference.",
                "body": "Candidate markdown memory body.",
            },
            instruction=_EXTRACT_INSTRUCTION,
        )
        .select(
            [
                "name",
                "description",
                "type",
                "body",
                "message",
                "role",
                "timestamp",
                "session_id",
            ]
        )
        .sem_groupby(
            membership="multiple",
            # To use legacy grouping, replace the line above with:
            # membership=None,
            input_cols=["name", "description", "type"],
            instruction=_GROUP_INSTRUCTION,
        )
        .sem_agg(
            input_cols=[
                "name",
                "description",
                "type",
                "body",
                "message",
                "role",
                "timestamp",
                "session_id",
            ],
            output_cols={
                "name": "Canonical Claude memory name.",
                "description": "One-line relevance description.",
                "type": "Claude memory type: user, feedback, project, or reference.",
                "body": "Consolidated markdown memory body.",
            },
            instruction=_CONSOLIDATE_INSTRUCTION,
        )
        .select(["name", "description", "type", "body"])
    )

    # One canonical topic produces exactly one catalog entry.
    catalog = (
        topics.sem_map(
            input_cols=["name", "description", "type", "body"],
            output_cols={"hook": "One-line relevance hook."},
            instruction=_CATALOG_HOOK_INSTRUCTION,
        )
        .assign(catalog_title=topics.col("name"))
        .select(["catalog_title", "name", "hook"])
    )

    retrieval_query = (
        topics.select(["name", "description", "type"])
        .sem_topk(UserQuery(), 5)
        .join(topics, on=["name", "description", "type"])
        .select(["name", "description", "type", "body"])
    )

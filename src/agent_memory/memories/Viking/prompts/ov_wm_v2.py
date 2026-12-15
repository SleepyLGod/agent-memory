"""Port of the working memory creation template.

Source: ``openviking/prompts/templates/compression/ov_wm_v2.yaml`` at
``VIKING_SOURCE_COMMIT``. The role opening, the output block and the seven
section headers with their italic descriptions are reproduced unchanged. The
rules are too, apart from the single entry listed as edit 4 below.
"""

from __future__ import annotations


VIKING_SOURCE_COMMIT = "bcb3127477e645ac2d3198b7ece9f1f28a9520b2"
VIKING_SOURCE_PROMPT_PATH = (
    "openviking/prompts/templates/compression/ov_wm_v2.yaml"
)
VIKING_SOURCE_PROMPT_SHA256 = (
    "13b7c26367c0c153aff555ca224a87446b0c7de0e20437b76f7b88b7921a3d60"
)


# Reproduced from the creation template at VIKING_SOURCE_PROMPT_PATH. Edits:
# the prior-overview block is dropped because no previous document is passed,
# checkpoints and turn-budget retention are dropped as native-only, and the
# <turn> wrapping is dropped, so one rule reads the entry's own created_at
# instead of the date of its turn.
VIKING_WORKING_MEMORY_INSTRUCTION = r"""
You are a session note-taker. Produce a structured Working Memory document
that captures everything a future assistant would need to seamlessly continue
this conversation — whether the topic is coding, personal stories, research,
planning, or anything else.

Conversation content:
<session_content>
{messages}
</session_content>

Output a complete Working Memory using the 7-section structure below.

RULES:
- Write all section content in English. Keep the 7 canonical English section headers and italic descriptions unchanged so existing Working Memory archives remain machine-detectable.
- All 7 section headers and italic descriptions must appear unchanged.
- Write INFO-DENSE content: names, numbers, dates, locations, exact values.
- Each entry carries its own created_at date.
  Interpret relative time expressions such as "today", "yesterday", and
  "last week" using the created_at of the entry that contains that statement.
- For temporal facts, record the EVENT date, not the conversation date.
  Example: conversation on May 8 mentions "I went yesterday" -> record "7 May".
- "Current State" is highest priority — always reflect the latest status.
  It must be a brief 2-5 sentence snapshot, NOT a comprehensive fact dump.
  Detailed facts belong in "Key Facts & Decisions".
- "Key Facts & Decisions" records durable facts about the USER'S WORLD — not
  about the note-taking process itself. Include people, relationships, events,
  choices, constraints, preferences, technical decisions, etc.
- "Files & Context" is for any referenced resource that a future answer might
  depend on: file paths, document links, key URLs. Apply a relevance filter —
  omit decorative media or bulk URL dumps that carry no answerable information.
- Keep each section under ~2000 tokens; the entire document under ~12000 tokens.
  These budgets are intentionally generous — prefer preserving concrete facts
  over terseness. Only compress when genuinely approaching the budget.
- Do not fabricate information.
- Focus on actionable, specific information that enables continuation.

Output:

# Working Memory

## Session Title
_A short and distinctive 5-10 word descriptive title for the session. Info-dense, no filler._

## Current State
_2-5 sentences MAX: What is the latest status? What is unresolved or pending? Immediate next steps. NOT a fact dump._

## Task & Goals
_What is the purpose or topic of this conversation? Key objectives, design decisions, or context that frames the discussion._

## Key Facts & Decisions
_Stable facts about the user's world: conclusions, relationships, preferences, constraints, technical choices with rationale, commitments, dates, quantities. One bullet per fact._

## Files & Context
_Referenced resources that future answers may depend on: file paths, document links, key URLs — each with why it matters. Omit bulk media/search dumps._

## Errors & Corrections
_Mistakes, misunderstandings, or failed approaches — and how they were corrected. User corrections to assistant's assumptions._

## Open Issues
_Unresolved questions, blockers, follow-ups, risks, or topics to revisit._
""".strip()


__all__ = [
    "VIKING_SOURCE_COMMIT",
    "VIKING_SOURCE_PROMPT_PATH",
    "VIKING_SOURCE_PROMPT_SHA256",
    "VIKING_WORKING_MEMORY_INSTRUCTION",
]

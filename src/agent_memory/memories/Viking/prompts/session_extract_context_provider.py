"""Extraction prompt for long term memory.

Native source: ``SessionExtractContextProvider.instruction()``. The four memory
type rules come from the sibling modules.

Differences from native:
- No tools. Native lists, reads and searches stored memories before deciding
  what to write. This prompt works from the conversation alone.
- No pre-fetched memories. Nothing already stored is passed in, so there is no
  profile to normalize and no existing memory to merge into.
- Rows instead of SDK calls. Native's output contract defines per-type methods
  with identity fields and merge modifiers. This one asks for flat memory rows
  and flat link rows with scalar fields only.
- Conversation inline, no separate session time message. Native sends the
  conversation as a separate user message headed by ``**Session Time:**``.
  Message rows still carry created_at, so the policy resolves emitted ranges to
  messages and copies the first message time as native event filenames do.
- No directory, URI, peer or merge-policy sections. Those blocks act on storage
  layout and peer spaces, none of which this port models. Memory to memory
  links are modeled with identity fields instead of URIs.
"""

from __future__ import annotations

from .events import VIKING_EVENTS_RULES
from .profile import VIKING_PROFILE_RULES
from .short_templates import VIKING_ENTITIES_RULES, VIKING_PREFERENCES_RULES

VIKING_SOURCE_COMMIT = "bcb3127477e645ac2d3198b7ece9f1f28a9520b2"
VIKING_SOURCE_PROMPT_PATH = (
    "openviking/session/memory/session_extract_context_provider.py"
)
VIKING_SOURCE_PROMPT_SHA256 = (
    "90d9fec24d5a66c40575d0c159607f625a826804dcfb2e144b96f6bc8cb79125"
)
VIKING_SOURCE_SCHEMA_PATHS = (
    "openviking/system_assets/memory/memory_templates/builtin/profile.yaml",
    "openviking/system_assets/memory/memory_templates/builtin/preferences.yaml",
    "openviking/system_assets/memory/memory_templates/builtin/entities.yaml",
    "openviking/system_assets/memory/memory_templates/builtin/events.yaml",
)


'''
Prompt trace note (documentation only)

1. _FRAMING
   Local path: src/agent_memory/memories/Viking/prompts/session_extract_context_provider.py
   Native source:
     path: openviking/session/memory/session_extract_context_provider.py
     symbol: instruction
     lines: 288:300, 311:313, 360:360
   Status: modified
   Adaptation: Drops tools, prefetched memory, URI, peer and merge policy branches.
     Fixes output language to English. Adds a small talk exclusion.
   Assembly position: position 1

2. _CONVERSATION
   Local path: src/agent_memory/memories/Viking/prompts/session_extract_context_provider.py
   Native source:
     path: openviking/session/memory/session_extract_context_provider.py
     symbol: _build_conversation_message
     lines: 352:360
   Status: modified
   Adaptation: Inlines {messages} and removes the separate user message, Session Time
     header and relative time anchor.
   Assembly position: position 2

3. _OUTPUT
   Local path: src/agent_memory/memories/Viking/prompts/session_extract_context_provider.py
   Native sources:
     1. path: openviking/session/memory/extraction_output_protocol/python_protocol.py
        symbol: PythonExtractionOutputProtocol.render_contract
        lines: 181:229
     2. path: openviking/session/memory/extraction_output_protocol/prompt_fragments.py
        symbol: PYTHON_ADD_ONLY_REFERENCE_RULES, PYTHON_UPSERT_REFERENCE_RULES
        lines: 152:168
     3. path: openviking/system_assets/memory/memory_templates/builtin/events.yaml
        symbol: ranges field
        lines: 146:157
     4. path: openviking/system_assets/memory/memory_templates/builtin/events.yaml
        symbol: filename_template
        lines: 89:90
     5. path: openviking/session/memory/memory_updater.py
        symbol: get_year, get_month and get_day
        lines: 456:490
   Status: replaced
   Adaptation: Replaces per type SDK calls and merge modifiers with flat memory
     rows and flat link rows. Event ranges are structured segment objects. The
     policy derives event_date from the lowest selected message position.
   Assembly position: position 3

4. VIKING_PROFILE_RULES
   Local path: src/agent_memory/memories/Viking/prompts/profile.py
   Native source:
     path: openviking/system_assets/memory/memory_templates/builtin/profile.yaml
     symbol: description
     lines: 2:85 with exclusions at 9 and 47:72
   Status: modified
   Adaptation: Drops the user language rule and the section that normalizes an
     existing profile. Keeps the remaining rules verbatim.
   Assembly position: positions 4 to 5

5. VIKING_PREFERENCES_RULES
   Local path: src/agent_memory/memories/Viking/prompts/short_templates.py
   Native source:
     path: openviking/system_assets/memory/memory_templates/builtin/preferences.yaml
     symbol: description
     lines: 2:7
   Status: verbatim
   Adaptation: None.
   Assembly position: positions 6 to 7

6. VIKING_ENTITIES_RULES
   Local path: src/agent_memory/memories/Viking/prompts/short_templates.py
   Native source:
     path: openviking/system_assets/memory/memory_templates/builtin/entities.yaml
     symbol: description
     lines: 2:9
   Status: verbatim
   Adaptation: None.
   Assembly position: positions 8 to 9

7. _EVENTS_NAME_NOTE
   Local path: src/agent_memory/memories/Viking/prompts/session_extract_context_provider.py
   Native sources:
     1. path: openviking/system_assets/memory/memory_templates/builtin/events.yaml
        symbol: event_name field
        lines: 120:133
     2. path: openviking/session/memory/session_extract_context_provider.py
        symbol: Target Output Language
        lines: 299:300
   Status: modified
   Adaptation: Renames event_name and summary to name and content. Forces English
     lowercase snake_case names because examples keep Chinese placeholders.
   Assembly position: position 11

8. VIKING_EVENTS_RULES
   Local path: src/agent_memory/memories/Viking/prompts/events.py
   Native source:
     path: openviking/system_assets/memory/memory_templates/builtin/events.yaml
     symbol: description
     lines: 2:88
   Status: modified
   Adaptation: Renames event_name and summary to name and content. Nothing else changes.
   Assembly position: position 12

9. MEMORY_MERGE_POLICY
   Local path: src/agent_memory/memories/Viking/prompts/merge_policy.py
   Native source:
     path: openviking/session/memory/merge_policy.py
     symbol: MEMORY_MERGE_POLICY
     lines: 5:20
   Status: removed
   Adaptation: Not assembled. Requires an existing memory collection and a merge stage.
   Assembly position: not assembled

10. VIKING_MEMORY_EXTRACTION_INSTRUCTION
    Local path: src/agent_memory/memories/Viking/prompts/session_extract_context_provider.py
    Native sources:
      1. path: openviking/session/memory/session_extract_context_provider.py
         symbol: instruction
         lines: 288:321
      2. path: openviking/session/memory/session_extract_context_provider.py
         symbol: _build_conversation_message
         lines: 352:360
      3. path: openviking/session/memory/extraction_output_protocol/python_protocol.py
         symbol: PythonExtractionOutputProtocol.render_contract
         lines: 121:146
    Status: assembled
    Adaptation: Static join of local constants and type headers. Native assembles
      instruction, prefetch messages and output protocol at runtime.
    Assembly position: positions 1 to 12
'''

# Native source: openviking/session/memory/session_extract_context_provider.py:288:300,
# 311:313 and 360:360. Modified by dropping tools, prefetched memory, URI, peer and
# merge policy branches, and by fixing output language to English.
_FRAMING = """You are a memory extraction and maintenance agent. Analyze the conversation and
produce a single atomic plan of memory operations.

## Workflow
1. Analyze the conversation.
2. When you have enough information, output every operation together. Do not
   output them one at a time.

## Critical
- Do not call tools. There is no pre-fetched memory and no way to read existing
  memories, so extract from the conversation alone.
- Extract nothing from greetings or small talk.
- Message role is authoritative for newly extracted facts. Attribute each fact
  to the speaker whose message states it. Do not infer ownership from
  neighboring messages.
- All memory content must be written in English."""

# Native source: openviking/session/memory/session_extract_context_provider.py:352:360.
# Modified by inlining the conversation through {messages} and removing the
# separate Session Time message.
_CONVERSATION = """## Conversation
{messages}"""

# Native sources:
#   extraction_output_protocol/python_protocol.py:181:229 [memory operation output contract]
#   extraction_output_protocol/python_protocol.py:1078:1101 [raw link append compiler]
#   extraction_output_protocol/prompt_fragments.py:120:147 [native link rules]
#   extraction_output_protocol/prompt_fragments.py:152:168 [reference rules]
#   system_assets/memory/memory_templates/builtin/events.yaml:146:157 [event ranges]
#   system_assets/memory/memory_templates/builtin/events.yaml:89:90 [event date path]
#   memory_updater.py:456:490 [date helpers from ranges]
# The policy expands structured ranges and copies created_at from the first selected message.
# Replaced by flat memory rows and flat link rows.
# Preserved: explicit relationship only, target identity match, link_type enum,
# default weight, match_text and description. Link field details live in policy.py
# output_cols descriptions. Global link behavior stays in this _OUTPUT block.
# Not preserved: obj.link() SDK syntax, object assignment before linking and
# markdown anchor rendering.
_OUTPUT = """## Output
Emit one row per durable memory and one row per explicit relationship. Use the
structured field descriptions appended below for the meaning of each field.

Only emit a link row when the relationship is explicit in the conversation.
Use tmp_memory_ref to reference emitted memory rows. A link row's source and
target identity fields must also match the referenced memory rows. Use an empty
string for fields that do not apply to a row kind.

Message entries carry an append position in _add_seq and a created_at value.
Output types:
- ranges: a JSON string, not an array. Example string value:
  "[{\"start\":0,\"end\":3},{\"start\":7,\"end\":7}]". The start and end
  fields must be JSON integers, not quoted strings. Use _add_seq values.
  Emit an empty string for non-event rows.
- tmp_memory_ref: a JSON integer for memory rows, for example 0 or 1. Give each
  memory row a unique tmp_memory_ref. It is temporary, used only to resolve links
  in this output, and is not stored. Emit an empty string for link rows.
- from_memory_ref: a JSON integer for link rows. It is the tmp_memory_ref of the
  source memory row. Emit an empty string for memory rows.
- to_memory_ref: a JSON integer for link rows. It is the tmp_memory_ref of the
  target memory row. Emit an empty string for memory rows.
Do not emit dates."""

# Native source: openviking/system_assets/memory/memory_templates/builtin/events.yaml:120:133
# and openviking/session/memory/session_extract_context_provider.py:299:300. Added to rename
# event_name and summary and to force English lowercase snake_case names.
_EVENTS_NAME_NOTE = (
    "Example names below are Chinese placeholders. "
    "Emit English lowercase snake_case names for every row."
)

# Native assembly: instruction() at 288:321 plus the separate conversation message
# at 352:360 and the output protocol at python_protocol.py:121:146. This port joins
# its blocks once at import time.
VIKING_MEMORY_EXTRACTION_INSTRUCTION = "\n\n".join(
    (
        _FRAMING,
        _CONVERSATION,
        _OUTPUT,
        "Memory type rules: profile",
        VIKING_PROFILE_RULES.strip(),
        "Memory type rules: preferences",
        VIKING_PREFERENCES_RULES.strip(),
        "Memory type rules: entities",
        VIKING_ENTITIES_RULES.strip(),
        "Memory type rules: events",
        _EVENTS_NAME_NOTE,
        VIKING_EVENTS_RULES.strip(),
    )
)


__all__ = [
    "VIKING_SOURCE_COMMIT",
    "VIKING_SOURCE_PROMPT_PATH",
    "VIKING_SOURCE_PROMPT_SHA256",
    "VIKING_SOURCE_SCHEMA_PATHS",
    "VIKING_MEMORY_EXTRACTION_INSTRUCTION",
]

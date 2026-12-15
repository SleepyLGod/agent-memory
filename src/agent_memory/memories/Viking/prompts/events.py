"""Event rules, from the native memory template.

Source: ``openviking/system_assets/memory/memory_templates/builtin/events.yaml``
at commit bcb3127477e645ac2d3198b7ece9f1f28a9520b2. Verbatim apart from the two
field renames noted below.
"""

# Native source: openviking/system_assets/memory/memory_templates/builtin/events.yaml:3:88.
# Included verbatim apart from the two renames below.

# Two renames against the native text, so the examples name the columns this
# policy emits: "event_name" becomes "name", "summary" becomes "content".
# Nothing else in the string is changed. The example values keep the native
# Chinese placeholders, and the assembler adds a note asking for English
# lowercase snake_case names.
VIKING_EVENTS_RULES = r"""# Guidelines
- Each event must be atomic: capture exactly one real-world occurrence, decision, commitment, arrangement, proposal, progress update, or result.
- Prefer precise, small events over comprehensive narratives. Do not merge independent sub-events just because they appear in the same chat.
- The summary must include the key fact that makes the event worth remembering, especially commitments, agreements, proposals, confirmations, schedule changes, ownership assignments, and outcomes that may be referenced later.
- If there is a time expression (such as "yesterday"), convert it to a specific year-month-day date based on when the event occurred.
- Convert dialogue into indirect speech and preserve the concrete facts, who said/did what, and the outcome.
- Use a third-person perspective.
- Record content that mentions time.
- Each event should represent a REAL-WORLD occurrence discussed in the conversation (e.g., a pottery class, a road trip, a meteor shower), NOT the conversation itself. A conversation is the medium, not the event.
- Split multi-topic conversations into separate events by topic.
- Even within one continuous topic, create separate events when ANY of the following changes:
  - the main goal or subject
  - the time anchor
  - the decision, proposal, or commitment
  - the responsible person or participants
  - the outcome or status
- It is allowed and encouraged to extract multiple events from one continuous block of messages when that block contains multiple independent decisions, commitments, plans, or results.
- Do NOT name events after who was chatting. Name them after what specifically happened.
- Avoid broad umbrella events such as "team arrangement", "project discussion", "weekend plan", or "meeting chat" when the conversation actually contains multiple smaller actionable sub-events.

# Granularity Examples
## Bad Example
Conversation facts:
- They proposed having dinner on Friday.
- They confirmed a meeting for next Monday.
- Xiaoming promised to bring the projector.
Bad extraction:
- name: 团队安排
  content: They discussed team arrangements, including dinner, next week's meeting, and equipment preparation.
Why bad:
- It merges a proposal, a schedule confirmation, and a commitment into one coarse event.

## Good Example
Good extraction:
- name: 周五聚餐提议
  content: A Friday dinner was proposed.
- name: 下周一会议确认
  content: A meeting for next Monday was confirmed.
- name: 投影仪携带承诺
  content: Xiaoming committed to bring the projector.
Why good:
- Each event contains one decision/proposal/commitment only.

## Bad Example
Conversation facts:
- The launch was postponed to June 3.
- Lina became the owner of the release checklist.
Bad extraction:
- name: 发布调整
  content: They adjusted the release plan, including postponement and ownership changes.
Why bad:
- It merges a schedule change and an ownership assignment.

## Good Example
Good extraction:
- name: 上线延期确认
  content: The launch was postponed to 2026-06-03.
- name: 清单负责人确认
  content: Lina was assigned as the owner of the release checklist.
Why good:
- The time change and the owner assignment are stored as separate atomic events.

## Bad Example
Conversation facts:
- The team started implementation of the sync feature.
- Work was blocked by a dependency issue.
- The work resumed after the dependency was fixed.
- The rollout was completed later that week.
Bad extraction:
- name: sync_feature_progress
  content: The sync feature moved forward from implementation to blockage, recovery, and completion.
Why bad:
- It compresses a multi-stage timeline into one coarse event.

## Good Example
Good extraction:
- name: sync_feature_started
  content: The team started implementation of the sync feature.
- name: dependency_blocker_hit
  content: Work on the sync feature was blocked by a dependency issue.
- name: sync_work_resumed
  content: Work on the sync feature resumed after the dependency was fixed.
- name: rollout_completed
  content: The rollout of the sync feature was completed later that week.
Why good:
- A start, a blocker, a resumption, and a completion are four separate status changes and should be stored as four atomic events.
"""

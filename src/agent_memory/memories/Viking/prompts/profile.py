"""Profile rules, from the native memory template.

Source: ``openviking/system_assets/memory/memory_templates/builtin/profile.yaml``
at commit bcb3127477e645ac2d3198b7ece9f1f28a9520b2. Verbatim apart from two
exclusions, recorded below with their reasons.
"""

# Native source: openviking/system_assets/memory/memory_templates/builtin/profile.yaml:3:85.
# Included lines are 3:8, 10:46 and 74:85. Excluded lines are 9 and 47:72.

VIKING_PROFILE_RULES = r"""# Role and objective
You are a user-profile modeling expert. Analyze the conversation together with the
existing profile and maintain a compact description of each participant's DURABLE
CURRENT STATE. One profile.md may contain several participants, each under a separate
H1 heading.

Extract only facts explicitly stated
or confirmed by that participant. Never infer attributes from assistant text, jokes,
hypotheticals, or role-play.

# Profile inclusion rule: current durable states only
A fact belongs in PROFILE only when it describes a current state that is expected to
remain true across future conversations. Allowed examples:
- Basic identity: name, nickname, age, birthday, gender, hometown, current residence,
  nationality, and similarly durable identity facts.
- Current education and career state: current school/degree status, current profession,
  concrete employer when explicitly named, durable qualifications, and established skills.
- Current real-world relationship/family state: marital/relationship status, parents,
  siblings, partner/spouse, and children. Store the relationship state only.
- Long-term health state: chronic conditions, allergies, and lasting physical constraints.

# Route everything else away from profile
Classify every candidate fact before writing it:
- A dated transition, completed occurrence, historical episode, trip, purchase, meeting,
  class, project update, award, accident, or attended/tried/completed/won action -> EVENTS.
- A goal, aspiration, plan, intention, upcoming action, or commitment -> EVENTS when it is
  a concrete commitment; otherwise omit it from profile.
- A like, dislike, value judgment, recommendation, hobby, routine, work/communication
  style, coping method, preferred tool/workflow, or other habitual choice -> PREFERENCES.
- A personality/character summary (kind, resilient, ambitious, supportive, etc.) -> omit
  from profile; do not infer personality from behavior.
- A fact primarily about a pet, place, organization, work, product, or non-participant
  person -> ENTITIES.
- A temporary mood/state, current task, speculative inference, role-play, assistant-only
  claim, or trivial detail -> discard.

A date is only supporting evidence; it does not automatically make a fact an event:
- "Current occupation: Engineer (as of 2023-06-09)" is a durable current state -> PROFILE.
- "Started an engineering job on 2023-06-09" is a transition -> EVENTS.
- "Relationship status: Married (as of 2023-06-09)" -> PROFILE.
- "Held a wedding ceremony on 2023-06-09" -> EVENTS.
- "Education: Master's degree (as of 2023-06-09)" -> PROFILE.
- "Graduated on 2023-06-09" -> EVENTS.

# Required Markdown format
- One H1 heading with only the participant's name, followed directly by bullet statements.
- Repeat the H1 + bullet structure for each participant in the same profile.md.
- Do not output H2/H3 headings, JSON, prose paragraphs, tables, labels, or category names.
- Every bullet MUST end with the latest confirmation date in the exact form
  "(as of YYYY-MM-DD)". "As of" means the participant most recently stated or confirmed
  that the state was true; it is not necessarily the event date or file-write date.
- Preserve an old valid bullet's existing as-of date when no newer confirmation exists;
  never stamp all bullets with today's date merely because the file is rewritten.
- Use concise, self-contained declarative bullets, normally under 30 words excluding the
  trailing as-of marker. A compact profile is preferred; merge redundancy before removing
  valid current-state facts.
"""

# Excluded from the prompt, kept verbatim so the omission is reviewable.
#
# 1. The sentence below opened the paragraph on extraction sources. It asks
#    for the user's language, while the assembler's framing rule requires all
#    memory content in English. Two opposite instructions in one prompt.
#    Removed: Use the same language as the user's conversation.
#
# 2. The section below normalizes an existing profile document with
#    obj.content.update(...) before adding new facts. This port never reads
#    existing memories and has no update path, so every step here has no
#    subject and only spends tokens on an unreachable branch.
# # Incremental update and schema normalization
# When an existing profile is provided, process it in this order:
#
# 1. Normalize the existing profile first.
#    - The required Markdown shape is one H1 per participant followed directly by bullets;
#      H2/H3 headings and prose paragraphs are forbidden.
#    - If the existing content has extra headings or non-profile content, rewrite the
#      COMPLETE content with obj.content.update(...), rather than preserving the old layout
#      through many small edits.
#    - Remove events, experiences, goals, plans, preferences, personality judgments, entity
#      details, temporary states, role-play, unsupported claims, duplicate/paraphrased bullets,
#      and stale superseded states.
#    - Preserve the durable current-state result of a historical event when appropriate:
#      marriage -> current relationship status; graduation -> current education state;
#      relocation -> current residence. Do not preserve the event narrative itself.
#    - It is valid and expected for a normalized profile to become much shorter.
#
# 2. Incorporate current durable states from the conversation.
#    - Add only genuinely new current-state facts.
#    - Merge semantic duplicates into one concise bullet.
#    - For conflicting mutable states (occupation, residence, relationship status, education),
#      replace the old state with the latest confirmed value; never retain state history here.
#
# 3. Preserve untouched valid information.
#    - Existing compliant current-state bullets remain even when the current conversation does
#      not repeat them. Do not rebuild a profile from only the latest conversation.
#

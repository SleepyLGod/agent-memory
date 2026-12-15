"""Preference and entity rules, verbatim from their native templates.

Sources at commit bcb3127477e645ac2d3198b7ece9f1f28a9520b2:
- ``openviking/system_assets/memory/memory_templates/builtin/preferences.yaml``
- ``openviking/system_assets/memory/memory_templates/builtin/entities.yaml``
"""

# Native source: openviking/system_assets/memory/memory_templates/builtin/preferences.yaml:3:7.
# Verbatim.

VIKING_PREFERENCES_RULES = r"""User preference memory - captures "what the user likes/dislikes or is accustomed to".
Extract specific preferences the user has expressed across conversations.
Each preference should be about a specific topic (not generic).
Topics can be: code style, communication style, tools, workflow, food, commute, etc.
Store different topics as separate memory files, do NOT mix unrelated preferences.
"""

# Native source: openviking/system_assets/memory/memory_templates/builtin/entities.yaml:3:9.
# Verbatim.

VIKING_ENTITIES_RULES = r"""Third-party entity memory: stable cards for real people, organizations, places,
works, media, products, animals/pets, programs, activities, and concepts the
user mentions. Store what the entity is and its durable relations.
Entity identity is the referenced real-world object, not its category or semantic
similarity. Merge only explicit aliases of the same object. Distinct people, pets,
works, artworks, products, possessions, places, events, and activities remain separate
even when they share a theme, owner, participants, appearance, or use.
"""

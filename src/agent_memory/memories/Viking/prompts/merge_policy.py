"""Native memory reorganization rules, commented out below."""

# Native source: openviking/session/memory/merge_policy.py:5:20.
# Kept verbatim but commented out.

# Not used by any prompt. These rules only apply when a candidate row can be
# compared against a stored memory that may be merged, replaced or deleted, and
# this port never reads existing memories.
#
# Where native uses it:
# - defined at openviking/session/memory/merge_policy.py:5
# - injected into the extraction prompt at session_extract_context_provider.py:318,
#   inside SessionExtractContextProvider.instruction(), which starts at line 240
# - also injected at consolidation_context_provider.py:134 and
#   patch_merge_context_provider.py:185
#
# The merge itself runs in code afterwards: memory_updater.py:39 imports
# MergeOpFactory and applies each field's merge_op to the stored collection.
#
# The directory selection and inspection rules are not ported either, this port
# has no directory tree to list or read.
#
# To restore: strip the "# " prefix and pass the text to the step that compares
# two candidate memories.
#
# ## Memory Reorganization Safety
# - Search similarity, a shared category, or an overlapping topic only identifies candidates for
#   review. It is never sufficient evidence that two memories have the same identity.
# - Merge memories only when they have the same identity under the active memory schema. For
#   real-world entities or events, require the same object or occurrence, or an explicit alias. For
#   preferences, both the owner and the behavioral choice dimension must match.
# - Keep distinct people, pets, works, artworks, products, possessions, places, events, and
#   preferences separate even when they share attributes, participants, categories, or themes.
# - Before deleting or replacing a source memory, account for every substantive atomic fact in it.
#   Preserve each non-duplicate fact exactly once in a surviving destination. If identity is uncertain
#   or any fact lacks one clear destination, keep the source separate.
# - When a memory is too large or mixes multiple identities or choice dimensions, split it. Compact
#   only duplicate wording; never satisfy a size target by dropping, weakening, or generalizing a
#   concrete fact. Suggested length limits are readability targets, not permission to lose facts.
# """

"""Viking"""

"""
Reference:
Paper:
VikingMem: A Memory Base Management System for Stateful LLM based Applications
arXiv:2605.29640v3, §3.1 Memory Extract, §3.2 Memory Management
/OpenViking pinned at v0.5.9, commit bcb3127477e645ac2d3198b7ece9f1f28a9520b2


As OpenViking open-sources a subset VikingMem, so those no opensourced is not implemented here
Paper features not in OpenViking (paper only):

§3.1 Intelligent Memory Segmentation:
- Misisng first phase of two phase process: semantic saliency filtering, identifies and isolates only the most meaningful segments from the raw dialogue.
The paper uses it to identify and isolate the most meaningful segments from the raw dialogue before event-centric partitioning.

§3.2 Memory Management:
- Entity memory management by novel operators is absent: native has no event-to-entity aggregation or SUM, COUNT, MAX, AVG, LLM_MERGE, TIME_COMPRESS operator.

Assumption:
Auto commit only, no manual commit
One session only
"""

from agent_memory.api import Memory
from agent_memory.policy.aggregates import array_agg, min as min_aggregate
from agent_memory.policy.expressions import (
    ColumnExpr,
    case_when,
    least,
    try_cast,
)
from agent_memory.policy.relation import Log

from .prompts.ov_wm_v2 import VIKING_WORKING_MEMORY_INSTRUCTION
from .prompts.session_extract_context_provider import (
    VIKING_MEMORY_EXTRACTION_INSTRUCTION,
)

_BATCH_SIZE = 100
# Native commits when message_count > threshold, so one window holds threshold + 1 messages.
_BATCH_WINDOW = _BATCH_SIZE + 1
# Retained message length as live message (L0). Native auto-commit defaults to 0 (archive the whole window) 
_KEEP_RECENT = 20

# Under auto commit, this stands in for the session default event tags.
_EVENT_SEARCH_TAGS = ""

_STORED_MEMORY_COLUMNS = (
    "memory_type",
    "name",
    "category",
    "event_date",
    "content",
    "ranges",
    "search_tags",
    "_write_mode",
)

_LINK_COLUMNS = (
    "from_memory_type",
    "from_name",
    "from_category",
    "from_event_date",
    "to_memory_type",
    "to_name",
    "to_category",
    "to_event_date",
    "link_type",
    "weight",
    "match_text",
    "description",
)

_LINK_ROW_COLUMNS = (
    "memory_type",
    "name",
    "category",
    "event_date",
    "to_memory_type",
    "to_name",
    "to_category",
    "to_event_date",
    "link_type",
    "weight",
    "match_text",
    "description",
)

_LINK_TYPE_DEFAULT = "related_to"
_WEIGHT_DEFAULT = 0.5
_LINK_TYPES = (
    "related_to",
    "belongs_to",
    "derived_from",
    "caused_by",
    "contradicts",
    "evolved_from",
)
# Native dedup key is from_uri, to_uri and match_text.
_LINK_MERGE_KEYS = (
    "memory_type",
    "name",
    "category",
    "event_date",
    "to_memory_type",
    "to_name",
    "to_category",
    "to_event_date",
    "match_text",
)


class Viking(Memory):
    # Section: session messages
    #
    # Viking add_message support 2 modes: 1. simple text mode 2. part mode (to accomodate image, tools, context), here adopt simple text mode 
    # Dropped peer_id, turn_id, message_kind, source_message_ids, interrupted
    log = Log(
        {
            "role": "Message role: 'user' or 'assistant'",
            "content": "Message text content", # also know as "TextPart" 
            "created_at": (
                ""
            ),
        },
        system_columns=True,
    )

    # Paper §3.1: short term memory is the recent active session tail. (L0)
    # Native path:
    #   add_message
    #   -> add_messages
    #   -> /session/session.py::add_messages_async [core]
    #   -> /session/session.py::_append_messages_authoritatively
    # Below: live message tail retained after commit.
    # /session/session.py::commit_async keeps messages[-keep_recent_count:] live and rewrites the live file from it
    live_message = log.over(rows=(-_KEEP_RECENT, -1)).array_agg(
        columns=["role", "content", "created_at"],
        output_col="messages",
    )

    # Section: session commit
    #
    # Paper §3.1: extraction runs over accumulated session batches.
    # Native commit path:
    #   /service/session_service.py::maybe_schedule_auto_commit
    #   -> run_auto_commit
    #   -> /session/session.py::commit_async [Phase 1: archive and enqueue]
    #   -> QueueFS SESSION_COMMIT consumer
    #   -> /session/session.py::resume_queued_commit
    #   -> /session/session.py::_run_memory_extraction [Phase 2]
    #
    # There are 2 possible commit paths:
    #   1. Automatic via /service/session_service.py::maybe_schedule_auto_commit
    #   2. Manual via routers/sessions.py::commit_session
    # Only auto-commit with reason_hint="message_write" is implemented here.
    # /service/session_service.py::maybe_schedule_auto_commit -> _should_run_auto_commit:
    #   implemented branch: message_count > message threshold
    #   not implemented branches: pending_tokens > token threshold, last_auto_commit_at throttle
    _committed_batches = log.count_window(
        size=_BATCH_WINDOW,
        slide=_BATCH_WINDOW,
    ).process_window(
        lambda window: window.assign(_batch_key=0)
        .group_by("_batch_key")
        .agg(
            array_agg(
                columns=["role", "content", "created_at", "_add_seq"],
                output_col="messages",
            ),
            min_aggregate(column="_add_seq", output_col="_archive_start_seq"),
        )
        .select(["messages", "_archive_start_seq"])
    )

    # Section: working memory (L1)
    #
    # Native path:
    #   /session/session.py::_run_memory_extraction [Phase 2]
    #   -> /session/session.py::_run_archive_summary [Working Memory L1]
    #   -> /session/session.py::_generate_archive_summary_async
    #
    # Native Working Memory uses memory_policy.working_memory.enabled,
    # overridable per commit with enable_working_memory, default false, while here assume enabled.
    #
    # Native builds a summary in one of two ways:
    # 1. First commit reads only the current batch, prompt compression/ov_wm_v2.yaml
    # 2. Later commits read the current batch plus the last overview document, so earlier facts
    #    survive, prompt compression/ov_wm_v2_update.yaml
    # This policy implements only 1.
    archive_summary = _committed_batches.sem_map(
        input_cols=["messages"],
        output_cols={
            "abstract": (
                "The Session Title text of the document, without markdown markers."
            ),
            "overview": (
                "The structured summary document, using the format specified above."
            ),
        },
        instruction=VIKING_WORKING_MEMORY_INSTRUCTION,
    )

    # Section: long-term memory extraction
    #
    # Paper §3.1 phase 2: one pass extraction over event and entity schemas. 
    # Phase 1 semantic saliency filtering is not in native code
    # Native path:
    #   /session/session.py::_run_memory_extraction [Phase 2]
    #   -> extract_long_term_memories
    #   -> /session/compressor_v3.py::_extract_user_memories [Long Term Memory L2]
    # Below: one extraction call per archive over messages and overview.
    # Both inputs sit on the same archive row, so no carried state is needed.


    # Not implemented:
    #   Part of native memory types:
    #     Cases. Needs evaluable task input and rubric plus the training flow.
    #     Trajectories. Needs an agent execution trace and evaluation against a case rubric.
    #     Experiences. Needs trajectory evidence and policy training over stored cards.
    #     Skills. Needs skill extraction and skill usage records.
    #     Tools. Needs tool call history and tool use patterns.
    #     Session skills. Needs the separate skill processor and executable skill extraction.
    #   Source folder: /OpenViking/openviking/system_assets/memory/memory_templates/builtin
    #   Session skill source: /OpenViking/openviking/session/skill/session_skill_context_provider.py
    #
    #   Native capabilities:
    #     Prefetch. Native searches memory files and reads top matches before extraction.
    #     Source: /session/memory/session_extract_context_provider.py::SessionExtractContextProvider.prefetch
    #     Tool calls. Native extraction can read, search and list stored memories.
    #     Source: /session/memory/extract_loop.py::ExtractLoop.run
    #
    # Example rows:
    # {"row_kind": "memory", "tmp_memory_ref": 0, "memory_type": "entities", "name": "alice"}
    # {"row_kind": "memory", "tmp_memory_ref": 1, "memory_type": "events", "name": "deploy_failure"}
    # {"row_kind": "link", "tmp_memory_ref": "", "from_memory_ref": 1, "to_memory_ref": 0, "link_type": "related_to"}
    _extracted_operations = archive_summary.sem_flat_map(
        input_cols=["messages", "overview"],
        output_cols={
            # Flat row fields local to this policy.
            "row_kind": "memory for a memory operation, link for a memory link.", # memory row or link row
            "tmp_memory_ref": (
                "For memory rows, a unique integer reference used only by link rows "
                "in this output. It is temporary and not stored. Emit an empty "
                "string for link rows."
            ), # temporary page_id

            # Memory fields modified from native memory schemas to flat rows.
            # Source: /OpenViking/openviking/system_assets/memory/memory_templates/builtin
            "memory_type": (
                "Memory type for memory rows, source memory type for link rows."
            ), # memory_type schema
            "name": "Memory identity for memory rows, source name for link rows.", # event_name or name field
            "category": (
                "Entity category for entity rows and links to or from entity rows. "
                "Emit an empty string for other memory types."
            ), # entities.yaml category field
            "content": "Memory body for memory rows, empty for link rows.", # summary or content field
            "ranges": (
                "Emit a JSON string, not an array. Example string value: "
                "'[{\"start\":0,\"end\":3},{\"start\":7,\"end\":7}]'. "
                "The start and end fields must be JSON integers, not quoted strings. "
                "Use _add_seq values from the messages. "
                "Emit an empty string for non-event rows."
            ), # events.yaml ranges, changed to JSON segments

            # Link target identity fields, local replacement for native URI resolution.
            "to_memory_type": "Target memory type for link rows, empty for memory rows.", # target memory type
            "to_name": "Target name for link rows, empty for memory rows.", # target name
            "to_category": "Target category for link rows, empty for memory rows.", # target category

            # Link fields modified from native WikiLink to flat rows.
            # Source: /session/memory/dataclass.py::WikiLink
            "from_memory_ref": (
                "For link rows, the tmp_memory_ref of the source memory row. "
                "Emit an empty string for memory rows."
            ), # WikiLink.f
            "to_memory_ref": (
                "For link rows, the tmp_memory_ref of the target memory row. "
                "Emit an empty string for memory rows."
            ), # WikiLink.t
            "link_type": (
                "For link rows, one of related_to, belongs_to, derived_from, caused_by, "
                "contradicts or evolved_from. Empty for memory rows."
            ), # WikiLink.link_type
            "weight": (
                "For link rows, a number between 0 and 1. Use 0.5 when unspecified. "
                "Empty for memory rows."
            ), # WikiLink.weight
            "match_text": (
                "For link rows, a single exact word from the conversation or an empty "
                "string. Empty for memory rows."
            ), # WikiLink.match_text
            "description": "Link explanation for link rows, empty for memory rows.", # WikiLink.description
        },
        instruction=VIKING_MEMORY_EXTRACTION_INSTRUCTION,
        ordinal_col="_memory_ordinal",
    )

    # Section: resolve operation dates
    #
    # Date fields. Memory rows take event_date from their ranges. Link rows take
    # event_date from the source row ranges and to_event_date from the target row ranges.
    # Both copy created_at from the first selected message.
    # Native source:
    #   /system_assets/memory/memory_templates/builtin/events.yaml::filename_template
    #   /session/memory/memory_updater.py::MemoryUpdater.read_message_ranges
    #   /session/memory/memory_updater.py::MemoryUpdater.get_year, get_month, get_day
    #   /session/memory/memory_updater.py::MessageRange._first_message_time
    _archive_message_rows = (
        archive_summary.explode(column="messages", output_col="_archive_message")
        .unnest(
            column="_archive_message",
            fields={
                "created_at": "message_created_at",
                "_add_seq": "message_add_seq",
            },
        )
        .select(["_archive_start_seq", "message_add_seq", "message_created_at"])
    )

    _source_message_dates = _archive_message_rows.assign(
        _source_message_seq=_archive_message_rows.col("message_add_seq"),
        source_created_at=_archive_message_rows.col("message_created_at"),
    ).select(["_archive_start_seq", "_source_message_seq", "source_created_at"])

    _target_message_dates = _archive_message_rows.assign(
        _target_message_seq=_archive_message_rows.col("message_add_seq"),
        target_created_at=_archive_message_rows.col("message_created_at"),
    ).select(["_archive_start_seq", "_target_message_seq", "target_created_at"])

    # Native resolves LLM ranges to message objects before reading the first message time.
    _first_message_seq_by_operation = (
        _extracted_operations.filter(
            _extracted_operations.col("row_kind") == "memory"
        )
        .assign(
            _ranges_json=case_when(
                _extracted_operations.col("ranges") == "",
                '[{"start":-1,"end":-1}]',
                _extracted_operations.col("ranges"),
            )
        )
        .explode(column="_ranges_json", output_col="_range_segment")
        .unnest(
            column="_range_segment",
            fields={"start": "_range_start", "end": "_range_end"},
        )
        .group_by(["_archive_start_seq", "tmp_memory_ref"])
        .min(column="_range_start", output_col="_first_message_seq")
    )

    _first_message_seq_by_from_ref = _first_message_seq_by_operation.assign(
        from_memory_ref=_first_message_seq_by_operation.col("tmp_memory_ref"),
        _source_message_seq=_first_message_seq_by_operation.col("_first_message_seq"),
    ).select(["_archive_start_seq", "from_memory_ref", "_source_message_seq"])

    _first_message_seq_by_to_ref = _first_message_seq_by_operation.assign(
        to_memory_ref=_first_message_seq_by_operation.col("tmp_memory_ref"),
        _target_message_seq=_first_message_seq_by_operation.col("_first_message_seq"),
    ).select(["_archive_start_seq", "to_memory_ref", "_target_message_seq"])

    _operations_with_dates = (
        _extracted_operations.assign(
            from_memory_ref=case_when(
                _extracted_operations.col("row_kind") == "link",
                _extracted_operations.col("from_memory_ref"),
                _extracted_operations.col("tmp_memory_ref"),
            )
        )
        .join(
            _first_message_seq_by_from_ref,
            on=["_archive_start_seq", "from_memory_ref"],
            how="left",
        )
        .join(
            _first_message_seq_by_to_ref,
            on=["_archive_start_seq", "to_memory_ref"],
            how="left",
        )
        .assign(
            _target_message_seq=case_when(
                ColumnExpr("_target_message_seq").is_null(),
                -1,
                ColumnExpr("_target_message_seq"),
            )
        )
        .join(
            _source_message_dates,
            on=["_archive_start_seq", "_source_message_seq"],
            how="left",
        )
        .join(
            _target_message_dates,
            on=["_archive_start_seq", "_target_message_seq"],
            how="left",
        )
        .assign(
            event_date=case_when(
                ColumnExpr("source_created_at").is_null(),
                "",
                ColumnExpr("source_created_at"),
            ),
            to_event_date=case_when(
                ColumnExpr("target_created_at").is_null(),
                "",
                ColumnExpr("target_created_at"),
            ),
        )
    )

    # Section: apply memory operations
    #
    # Paper §3.2: managed memories are exposed as the final stored state. (L2)
    _extracted_long_term_rows = _operations_with_dates.filter(
        _operations_with_dates.col("row_kind") == "memory"
    ).select(["memory_type", "name", "category", "event_date", "content", "ranges"])

    # Attach custom scalar tags to event-memory operations in place.
    # Under auto commit, only the session default tags are passed, per commit tags only available in manual commit.
    # /session/compressor_v3.py::_apply_event_search_tags applies them to event upserts only.
    # _EVENT_SEARCH_TAGS represent session default tags.
    _tagged_long_term_operations = _extracted_long_term_rows.assign(
        search_tags=case_when(
            _extracted_long_term_rows.col("memory_type") == "events",
            _EVENT_SEARCH_TAGS,
            "",
        ),
    ).select(
        [
            "memory_type",
            "name",
            "category",
            "event_date",
            "content",
            "ranges",
            "search_tags",
            "_archive_start_seq",
            "_memory_ordinal",
        ]
    )

    # Paper §3.2 write routing plus the §3.1 EUA entity update path.
    # Write routing uses memory_type here because this flat policy has no schema registry.
    # Native selects append by schema.operation_mode, where events and trajectories are add_only.
    # Native sources:
    #   /session/memory/streaming_memory_updater.py  [append execution]
    #   /session/memory/memory_updater.py [merge execution]
    # All native merge behavior is simplified to latest row replacement.
    # Native EUA applies field-level SEARCH/REPLACE patches without a second LLM
    #   (merge_op/patch_handler.py). This policy has no patch field, so it keeps the newest row.
    _ranked_operations = _tagged_long_term_operations.assign(
        _write_mode=case_when(
            _tagged_long_term_operations.col("memory_type") == "events",
            "append",
            "replace",
        ),
        _inverse_archive_seq=0 - _tagged_long_term_operations.col("_archive_start_seq"),
        _inverse_memory_ordinal=0 - _tagged_long_term_operations.col("_memory_ordinal"),
    )

    _append_stored_rows = _ranked_operations.filter(
        _ranked_operations.col("_write_mode") == "append"
    ).select(list(_STORED_MEMORY_COLUMNS))

    # Order columns stay on the replace branch until the winner is known. The final
    # stored projection happens at _replace_stored_rows.
    _replace_candidates = _ranked_operations.filter(
        _ranked_operations.col("_write_mode") == "replace"
    )

    _latest_per_archive_keys = _replace_candidates.group_by(
        ["_archive_start_seq", "memory_type", "name", "category", "event_date"]
    ).min(
        column="_inverse_memory_ordinal",
        output_col="_inverse_memory_ordinal",
    )

    _latest_per_archive_rows = _replace_candidates.join(
        _latest_per_archive_keys,
        on=[
            "_archive_start_seq",
            "memory_type",
            "name",
            "category",
            "event_date",
            "_inverse_memory_ordinal",
        ],
    ).select(
        [
            "memory_type",
            "name",
            "category",
            "event_date",
            "content",
            "ranges",
            "search_tags",
            "_archive_start_seq",
            "_inverse_archive_seq",
            "_write_mode",
        ]
    )

    _latest_per_identity_keys = _latest_per_archive_rows.group_by(
        ["memory_type", "name", "category", "event_date"]
    ).min(
        column="_inverse_archive_seq",
        output_col="_inverse_archive_seq",
    )

    _replace_stored_rows = _latest_per_archive_rows.join(
        _latest_per_identity_keys,
        on=["memory_type", "name", "category", "event_date", "_inverse_archive_seq"],
    ).select(list(_STORED_MEMORY_COLUMNS))

    long_term_memories = _append_stored_rows.concat(_replace_stored_rows)

    # Section: link resolution and merge
    #
    # Native link handling. This policy appends link rows as relation views.
    # Our policy has no rename, delete or split memory operations, so link migration is not needed.
    # Both endpoints must exist in final memory state.
    # Native sources:
    #   /session/memory/extraction_output_protocol/prompt_fragments.py:120:147 [link rules]
    #   /session/memory/extraction_output_protocol/python_protocol.py:1078:1101 [raw link append]
    #   /session/memory/memory_updater.py::MemoryUpdater.apply_operations [write and validation]
    #   /session/memory/utils/link_resolver.py::pair_link_uris [self link filtering]
    #   /session/memory/dataclass.py::WikiLink.normalize_link_fields [link type and weight]
    #   /session/memory/merge_op/link_merge.py::merge_links [merge]
    _memory_nodes = long_term_memories.select(
        ["memory_type", "name", "category", "event_date"]
    ).drop_duplicates()

    _link_rows = (
        _operations_with_dates.filter(
            _operations_with_dates.col("row_kind") == "link"
        )
        .assign(
            # Exact-match link_type against the six extraction labels, fallback to related_to.
            # Source: /session/memory/dataclass.py::WikiLink.normalize_link_fields
            link_type=case_when(
                _operations_with_dates.col("link_type").isin(list(_LINK_TYPES)),
                _operations_with_dates.col("link_type"),
                _LINK_TYPE_DEFAULT,
            ),
            _parsed_weight=try_cast(_operations_with_dates.col("weight"), to="float"),
        )
        .assign(
            # Parse weight as float, fallback to 0.5 on parse failure, clamp to 0 to 1.
            # Source: /session/memory/dataclass.py::WikiLink.normalize_link_fields
            weight=case_when(
                ColumnExpr("_parsed_weight").is_null(),
                _WEIGHT_DEFAULT,
                least(
                    1.0,
                    case_when(
                        ColumnExpr("_parsed_weight") < 0.0,
                        0.0,
                        ColumnExpr("_parsed_weight"),
                    ),
                ),
            ),
        )
        .filter(
            # Drop self-link rows.
            # Source: /session/memory/utils/link_resolver.py::pair_link_uris
            (
                _operations_with_dates.col("memory_type")
                != _operations_with_dates.col("to_memory_type")
            )
            | (
                _operations_with_dates.col("name")
                != _operations_with_dates.col("to_name")
            )
            | (
                _operations_with_dates.col("category")
                != _operations_with_dates.col("to_category")
            )
            | (
                _operations_with_dates.col("event_date")
                != _operations_with_dates.col("to_event_date")
            )
        )
        .select([*_LINK_ROW_COLUMNS, "_archive_start_seq", "_memory_ordinal"])
    )

    _target_memory_nodes = _memory_nodes.assign(
        to_memory_type=_memory_nodes.col("memory_type"),
        to_name=_memory_nodes.col("name"),
        to_category=_memory_nodes.col("category"),
        to_event_date=_memory_nodes.col("event_date"),
    ).select(["to_memory_type", "to_name", "to_category", "to_event_date"])

    _valid_link_rows = _link_rows.join(
        _memory_nodes,
        on=["memory_type", "name", "category", "event_date"],
    ).join(
        _target_memory_nodes,
        on=["to_memory_type", "to_name", "to_category", "to_event_date"],
    )

    # Dedup by (source identity, target identity, match_text): on a repeated
    # key keep the newer link_type and description and take max weight.
    # Source: /session/memory/merge_op/link_merge.py::merge_links
    _ranked_link_rows = _valid_link_rows.assign(
        _neg_archive_seq=0 - _valid_link_rows.col("_archive_start_seq"),
        _neg_archive_ordinal=0 - _valid_link_rows.col("_memory_ordinal"),
        _neg_weight=0 - _valid_link_rows.col("weight"),
    )

    _latest_link_ordinal_by_archive = _ranked_link_rows.group_by(
        ("_archive_start_seq", *_LINK_MERGE_KEYS)
    ).min(
        column="_neg_archive_ordinal",
        output_col="_neg_archive_ordinal",
    )

    _latest_link_row_by_archive = _ranked_link_rows.join(
        _latest_link_ordinal_by_archive,
        on=(
            "_archive_start_seq",
            *_LINK_MERGE_KEYS,
            "_neg_archive_ordinal",
        ),
    )

    _latest_link_archive_by_key = _latest_link_row_by_archive.group_by(
        _LINK_MERGE_KEYS
    ).min(
        column="_neg_archive_seq",
        output_col="_neg_archive_seq",
    )

    _latest_link_row_by_key = _latest_link_row_by_archive.join(
        _latest_link_archive_by_key,
        on=(*_LINK_MERGE_KEYS, "_neg_archive_seq"),
    )

    _max_link_weight_by_key = _ranked_link_rows.group_by(_LINK_MERGE_KEYS).min(
        column="_neg_weight",
        output_col="_min_neg_weight",
    )

    _merged_link_rows = (
        _latest_link_row_by_key.join(
            _max_link_weight_by_key,
            on=_LINK_MERGE_KEYS,
        )
        .assign(
            weight=0 - _latest_link_row_by_key.col("_min_neg_weight"),
        )
        .select(list(_LINK_ROW_COLUMNS))
    )

    # Native identity is the endpoint URI: viking://user/<user_space>/memories/<memory type directory>/<filename>.md (e.g. entities: viking://user/default/memories/entities/project/alpha.md, events: viking://user/default/memories/events/2024/01/03/deploy_failure.md)
    # Here identity is the tuple: (memory_type, name, category, event_date). (e.g. ("entities", "alpha", "project", ""), ("events", "deploy_failure", "", "2024-01-03"))
    memory_links = _merged_link_rows.assign(
        from_memory_type=_merged_link_rows.col("memory_type"),
        from_name=_merged_link_rows.col("name"),
        from_category=_merged_link_rows.col("category"),
        from_event_date=_merged_link_rows.col("event_date"),
    ).select(list(_LINK_COLUMNS))

    memory_backlinks = _merged_link_rows.assign(
        from_memory_type=_merged_link_rows.col("to_memory_type"),
        from_name=_merged_link_rows.col("to_name"),
        from_category=_merged_link_rows.col("to_category"),
        from_event_date=_merged_link_rows.col("to_event_date"),
        to_memory_type=_merged_link_rows.col("memory_type"),
        to_name=_merged_link_rows.col("name"),
        to_category=_merged_link_rows.col("category"),
        to_event_date=_merged_link_rows.col("event_date"),
    ).select(list(_LINK_COLUMNS))

    # Not implemented: memory diff. Native builds it from merge op write results.
    #   This policy simplifies merge ops to latest row replacement and exposes final stored rows only.
    #   Source: /session/compressor_v3.py::SessionCompressorV3._build_memory_diff

    # TODO check whether these can be implemented from MemoryUpdater.apply_operations():
    #   Delete operations, URI rename, directory replacement and N-way split handling.
    #   Link migration after delete, rename or split, plus dangling link checks.
    #   Resource reference sync, vectorization, directory refresh and system metadata
    #   such as source_extraction_id, last_update_trace_id and version.
    # Source: /session/memory/memory_updater.py::MemoryUpdater.apply_operations
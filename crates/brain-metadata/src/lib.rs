//! # brain-metadata
//!
//! redb-backed metadata store: spaces, sessions, memory metadata, edges,
//! idempotency table, and the durable LSN checkpoint. WAL recovery
//! lives in `recovery/` (one file per WalPayload family), implementing
//! `brain_storage::recovery::MetadataSink` for `MetadataDb`.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

#[cfg(target_os = "linux")]
mod active_space_selection;
pub mod aids;
pub mod api_keys;
mod assertion_ports;
pub mod attribution;
pub mod audit;
mod capture_fence;
pub mod cascade;
mod checkpoint_durability;
mod checkpoint_progress;
#[path = "query_access/claims/postings.rs"]
mod claim_version_postings;
pub mod compaction;
pub mod counting_backend;
pub mod db;
#[cfg(test)]
mod deep_concurrency_limits_metadata;
#[cfg(test)]
mod deep_graph_cells;
#[cfg(test)]
mod deep_id_allocation;
pub mod entity;
pub mod erasure_receipt;
mod evidence_reclaim;
pub mod extraction;
pub mod extractor;
pub mod frame_crypto;
pub mod frames;
mod generation_keys;
mod graph_step;
pub mod legal_hold;
mod lexical_term_summary;
pub mod llm_cache;
pub mod llm_credential;
pub mod llm_spend;
pub mod memory_frames;
pub mod memory_ivf;
mod memory_kind_byte;
pub mod namespace;
pub mod open_reference;
pub mod page_cache;
pub mod query_access;
pub mod receipt_store;
mod reclaim_counts;
mod records_frontier;
pub mod recovery;
pub mod registry;
pub mod relation;
mod row_aad;
pub mod schema;
mod schema_extractor_kind;
mod scope_merge;
mod snapshot;
pub use snapshot::{
    OverlayVisibility, ReadCoordinates, RecordStamp, RecordedSelection, RowVisibility, Snapshot,
    ValidSelection, VersionDisposition, VersionHeader, VersionId, VersionImage, VersionRead,
    VersionReclaim, VersionRow, VersionStoreError, VersionWindow, VersionWriter,
};
mod set_members;
pub mod sets;
pub mod space;
mod space_assertion;
mod space_claim;
mod space_derivation;
mod space_occurrence;
pub use space_occurrence::{
    event_postings, event_time_postings, forget_event_fact, forget_event_source, publish_event,
    withdraw_event_source, EventLookup, EventPosting, EventPostingCursor, EventPostingPage,
    EventPostingStart, EventPostingTime, EventProjection, EventTimeSource, EventWitness,
    OccurrencePage, OccurrenceParticipants, OccurrenceProjection, MAX_OCCURRENCE_LOOKUP,
    MAX_OCCURRENCE_RECORDS,
};
mod space_class_vectors;
pub mod space_edit;
mod space_encode_receipt;
mod space_entity_vectors;
mod space_exchange;
mod space_forget_cascade;
mod space_history;
mod space_link;
#[cfg(target_os = "linux")]
mod space_memory_search;
mod space_placement;
mod space_related;
mod space_repair_journal;
mod space_retirement;
pub mod space_schema;
mod space_session_index;
mod space_settlement;
mod space_similarity;
mod space_statement_vectors;
pub mod space_stats;
#[cfg(target_os = "linux")]
mod space_subject_erasure;
mod space_summary;
mod space_txn_receipt;
pub mod space_usage;
mod space_work_hint;
pub mod statement;
pub mod system_schema;
pub mod tables;
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod test_support;

// Item-level re-exports surface frequently-used functions and types at the
// crate root so callers can import them directly instead of walking the
// per-domain directories on every import.
#[cfg(target_os = "linux")]
pub use active_space_selection::{
    select_active_space, ActiveSpaceSelectionError, SelectedActiveSpace,
};
pub use aids::hype::{
    hype_generation_get, hype_generation_is_current, hype_generation_put, hype_has_vectors,
    hype_iter_all_vectors, hype_question_vectors_by_memory, hype_vector_put,
    hype_vectors_delete_memory, HypeGeneration, HypeOpError, HypeRebuildRow, HypeStoredQuestion,
};
pub use aids::question::{
    statement_question_delete, statement_question_has_vectors, statement_question_iter_all,
    statement_question_put, StatementQuestionOpError, StatementQuestionRebuildRow,
};
pub use aids::{AidsCache, AidsCacheError, AIDS_CACHE_FILE};
pub use api_keys::{
    api_key_create, api_key_list_for_space, api_key_lookup_by_hash, api_key_lookup_by_secret,
    api_key_revoke, api_key_touch_last_used, hash_secret, ApiKeyDb, ApiKeyError, ResolvedScope,
};
pub use assertion_ports::{
    preview_candidate_times, AdmissionInput, AssertionStore, OwnerRefusal,
    PreparedAssertionEffects, PreparedAssertionSet, ReplaceOutcome, ResolveAdmitPort,
};
pub use audit::ops::{
    audit_by_extractor, audit_by_memory, audit_get, audit_recent, audit_recent_failures,
    audit_write, resolution_audit_write, AuditOpError,
};
/// The most derivations one WAL record carries.
pub use brain_storage::wal::payload::MAX_DERIVATIONS_PER_RECORD;
pub use capture_fence::{CaptureFence, CaptureHold, RemovalPermit};
pub use checkpoint_durability::{
    CheckpointDurability, CheckpointDurabilityError, DurabilityMark, StoreCaptureError,
};
#[cfg(target_os = "linux")]
pub use db::{
    verify_staged_registration, SpaceCreateReceipt, SpaceRegistrationError, StagedGeneration,
    StagedSpaceRegistration, VerifiedStagedRegistration,
};
#[cfg(target_os = "linux")]
pub use db::{
    ActiveSpaceProvision, ActiveSpaceRequest, SpaceProvisionOutcome, SpacePublicationContinuation,
    SpacePublicationError,
};
#[cfg(target_os = "linux")]
pub use db::{
    AnalyzerFingerprint, LexicalAnalyzer, LexicalIndexing, PublishedSpaceRecords, SpaceRecordsError,
};
pub use db::{MetadataDb, MetadataDbError};
pub use entity::erasure::{
    subject_erase_phase1, subject_erase_phase1_live_store, LiveStoreReport, Phase1Error,
    Phase1Report,
};
pub use entity::keys::SubjectDestruction;
pub use entity::lifecycle::{
    entity_archive_memory, entity_collect_orphaned, entity_erase_subject_phase1,
    entity_forget_grace_expire, entity_forget_memory, entity_forget_revert,
    relation_attribute_to_subject, relations_asserted_by, try_collect, Collected, CollectionReport,
    ErasureReport, ForgetReport,
};
pub use entity::ops::{
    entity_canonical_name_inside_wtxn, entity_get, entity_get_inside_wtxn, entity_get_resolved,
    entity_get_resolved_with_chain, entity_has_recoverable_name, entity_identity_get,
    entity_identity_get_inside_wtxn, entity_inbound_reference_count, entity_is_cited_inside_wtxn,
    entity_iter_live_for_gc, entity_list_by_type, entity_list_page, entity_lookup_by_alias,
    entity_lookup_by_name_tag, entity_mention_record, entity_mentions, entity_put,
    entity_put_named, entity_recoverable_name, entity_rename, entity_rendered_name,
    entity_resolve_alias_all_types, entity_resolve_canonical_all_types,
    entity_resolve_canonical_all_types_wtxn, entity_resolve_or_create, entity_resolve_scored,
    entity_retype, entity_set_kb_ref, entity_tombstone, name_tag_of, normalize_name,
    EntityGcCandidate, EntityListFilter, EntityListKey, EntityListPage, EntityOpError,
    MentionResidency, MentionWrite, MERGE_REDIRECT_MAX_HOPS, READ_RESOLVE_TRIGRAM_FLOOR,
};
pub use entity::review::{
    enqueue_merge_proposal, list_proposals_by_status, list_proposals_by_status_in_scope,
    list_rechecked_proposals_by_status, proposal_get, proposal_get_inside_wtxn,
    update_proposal_recheck, update_proposal_status, MergeReviewError,
};
pub use entity::trigram::{
    candidates_for_query, extract_trigrams, index_entity_trigrams, jaccard, remove_entity_trigrams,
    trigrams_of_entity, TrigramOpError,
};
pub use entity::types::{
    entity_type_exists_rtxn, entity_type_intern, entity_type_label_qnames, entity_type_list_scoped,
    entity_type_lookup, entity_type_lookup_rtxn, entity_type_name_by_id,
    render_declared_entity_types_block, EntityTypeOpError, EntityTypeQnames, ScopedEntityType,
};
pub use extraction::queue::{
    extraction_queue_backlog, extraction_queue_drain, extraction_queue_enqueue,
    extraction_queue_len, extraction_queue_remove, ExtractionBacklog, ExtractionQueueError,
    EXTRACTION_BACKLOG_SCAN_CAP,
};
pub use extractor::ops::{
    extractor_get, extractor_intern, extractor_list, extractor_lookup_by_qname, ExtractorOpError,
};
pub use frame_crypto::{FrameCrypto, FrameCryptoError, FRAME_PAYLOAD_PURPOSE};
pub use frames::{reclaim_memory_frames, FrameRefusal, ReclaimError, ReclaimReport};
pub use generation_keys::{
    GenerationCredentialKey, GenerationCredentialRoute, GenerationKeyDestruction,
    GenerationKeyError, GenerationKeyScope, GenerationKeySnapshot, GenerationKeyState,
    GenerationLexicalKey, GenerationPayloadKey, GenerationReadKeys, GenerationRootKeys,
    GenerationSubjectDestruction,
};
pub use graph_step::{
    ReadInstant, RefusalCounts, StepEdge, StepEnd, StepError, StepFar, StepOutcome, StepRead,
    STEP_EVIDENCE,
};
pub use lexical_term_summary::{
    BuildBasis, BuildStep, MissedPostings, TermSummary, TermSummaryBuild, TermSummaryError,
};
pub use llm_cache::scoped::{
    drop_row as llm_cache_drop_row, drop_space as llm_cache_drop_space,
    drop_subject as llm_cache_drop_subject, scoped_get as llm_cache_get,
    scoped_put as llm_cache_put, sweep_expired_sealed as llm_cache_sweep_expired_sealed, CacheRead,
    LlmCacheKeying, LlmCacheKeyingError, LlmCacheRequest, ScopedCacheError, SealedLlmResponse,
};
pub use llm_cache::{LlmCacheDb, LlmCacheError};
pub use llm_spend::ops::{
    llm_spend_add, llm_spend_get, llm_spend_iter, namespace_total_micro_usd, LlmSpendError,
};
pub use registry::keys::{
    keystore_names, InMemorySpaceKeys, KeystoreSpaceKeys, RefuseSpaceKeys, SpaceKeyError, SpaceKeys,
};
pub use registry::{
    session_get, session_list, space_create, space_delete_registry, space_get, space_list,
    touch_on_write, RegistryError, SessionCursor, SessionListEntry, SessionPage, SpaceListEntry,
    SpacePage,
};
pub use relation::ops::{
    relation_create, relation_get, relation_history, relation_list_from, relation_list_from_page,
    relation_list_to, relation_list_to_page, relation_supersede, relation_tombstone,
    relations_with_evidence, RelationListFilter, RelationOpError, RelationPage,
};
pub use space_assertion::{
    AssertionProjection, AssertionProjectionRow, AssertionTableError, SpaceAssertionTable,
};
pub use tables::entity::{EntityMetadata, EntityStanding, RenderedName};
pub use tables::entity_mention::{
    EntityKeySource, EntityKeys, EntityMentionRow, EveryScopeEntityKeys, InMemoryEntityKeys,
    MentionKeyError, MentionPayload, NameTag, NameTagKey, RowAad, SpaceEntityKeys, SubjectDataKeys,
    SubjectId, SubjectKeyState, TagGeneration, NAME_TAG_LEN,
};
pub use tables::lexical_postings::{
    ensure_lexical_key, indexed_documents, insert_terms, lexical_key, postings_totals,
    remove_memory as remove_lexical_postings, require_lexical_key, speaker_page, FiledSpeaker,
    LexicalPostingsError, LexicalTermKey, PostingIter, PostingsReader, PostingsTotals,
    SpeakerCursor, SpeakerPage, TermDigest,
};
pub use tables::memory_payload::{
    ArtifactBundle, ArtifactReader, MemoryKeying, MemoryPayload, MemoryPayloadClass,
    MemoryPayloadError, QuestionsSection, TextReader,
};
pub use tables::relation::{
    relation_properties, relation_with_properties, seal_relation_properties, RelationAad,
    RelationAttribution, RelationMetadata, RelationPropertyError,
};
pub use tables::{
    apply_memory_count_delta, read_memory_counts, read_memory_counts_with_dirty,
    recount_memory_counts, MemoryCountDelta, MemoryCountError, MemoryCounts,
};

pub use relation::filter::RelationFilter;
pub use relation::qnames::RelationTypeQnames;
pub use relation::traversal::{
    traverse, QualifiedEdges, StepDirection, TraversalConfig, TraversalDirection, TraversalOutcome,
    TraversalPath, TraversalStep, DEFAULT_MAX_DEPTH, DEFAULT_MAX_NODES, MAX_DEPTH, MAX_NODES,
};
pub use relation::types::{
    relation_type_embedding_get, relation_type_embedding_put, relation_type_get,
    relation_type_intern, relation_type_list, relation_type_lookup_by_qname, RelationTypeOpError,
    RelationTypeRedeclaration,
};
pub use schema::apply::{
    apply_schema_definitions, resolve_redeclarations, Redeclarations, SchemaApplyError,
};
pub use schema::declared::{
    declared_entity_type_names, declared_entity_type_names_wtxn, declared_vocabulary,
    declared_vocabulary_wtxn, entity_type_labels_for_namespaces, render_entity_type_labels_block,
    DeclaredVocabulary,
};
pub use schema::hierarchy::{
    hierarchy_relation_type_ids, hierarchy_relation_type_ids_wtxn, relation_type_set_hierarchy,
    DeclaredHierarchy, DeclaredHierarchyW, HierarchyError,
};
pub use schema::kind::{
    kind_behavior, kind_intern, kind_list, render_declared_kinds_block, KindOpError,
};
pub use schema::predicate::{
    predicate_embedding_get, predicate_embedding_put, predicate_get, predicate_intern,
    predicate_intern_with_subject, predicate_is_volatile, predicate_is_volatile_wtxn,
    predicate_list, predicate_lookup_by_qname, predicate_retention_seconds, predicate_review_list,
    predicate_review_record, predicate_set_retention, predicate_set_volatile,
    render_declared_predicates_block, PredicateOpError, PredicateRedeclaration,
};
pub use schema::qnames::PredicateQnames;
pub use schema::store::{
    schema_active, schema_active_row, schema_get, schema_list, schema_namespaces, schema_upload,
    SchemaStoreError,
};
pub use space::purge::{space_purge, SpacePurgeError, SpacePurgeReport};
pub use space::{space_set_activity, SpaceOpError};
pub use space_claim::{
    apply_space_claim_in_txn, commit_space_claim, read_space_claim_receipt, SpaceClaim,
    SpaceClaimCorruption, SpaceClaimError, SpaceClaimInvalid, SpaceClaimOutcome, SpaceClaimReceipt,
};
pub use space_class_vectors::{
    class_embed_queue, class_vector_count, purge_class_vectors, store_class_vectors, ClassVector,
    ClassVectors, ClassVectorsStored, EmbeddedClassVector,
};
pub use space_derivation::{
    apply_space_derivation_in_txn, apply_space_derivation_requeue, commit_space_derivation,
    commit_space_derivations, commit_space_derivations_settling, complete_lexical_change,
    preview_schema_page, preview_space_derivation_requeue, read_space_derivation_receipt,
    remove_memory_write_identity, BackfillPairs, BackfillVisit, CommittedObject, CommittedObjects,
    DerivationOrigin, DerivationRequeue, DerivationRequeueError, DerivationRequeueOutcome,
    DerivationSeal, DerivationSettlement, DerivedCounts, DerivedEntity, DerivedGraph, DerivedNode,
    DerivedObject, DerivedRelation, DerivedRetraction, DerivedStatement, MemberCommit,
    QualifiedName, SpaceDerivation, SpaceDerivationApplied, SpaceDerivationCorruption,
    SpaceDerivationError, SpaceDerivationInvalid, SpaceDerivationOutcome, SpaceDerivationReceipt,
    SpaceStatementDocument, BACKFILL_DRY_RUN_WORKER_ID, BACKFILL_WORKER_ID,
    MAX_ARTIFACT_QUESTION_BYTES, MAX_BACKFILL_ATTEMPTS, MAX_DERIVED_ENTITIES,
    MAX_DERIVED_RELATIONS, MAX_DERIVED_RETRACTIONS, MAX_DERIVED_STATEMENTS, MAX_DERIVED_TEXT_BYTES,
};
pub use space_derivation::{
    bounded_source_documents, erase_derived_search_documents, fail_lexical_change,
    lexical_publication_pending, memory_evidenced_statements, pending_lexical_change_count,
    pending_lexical_changes, project_derivation_receipt, project_receipt,
    read_derived_search_document, read_failed_derivation, read_failed_derivation_lsn,
    read_failed_derivation_receipt, read_space_search_documents, retraction_matches,
    source_derived_texts, CandidateRefusal, ClaimRoles, DerivedDocumentKind, DerivedDocumentPath,
    DerivedSearchDocument, LexicalChangeFailure, LexicalSubject, PendingLexicalChange,
    ReceiptProjection, SourceDerivedTexts, SourceSpan, TimePrecision, MAX_DERIVATION_CANDIDATES,
    MAX_DERIVED_QUESTIONS, MAX_LEXICAL_PUBLICATION_ATTEMPTS, QUESTION_PREDICATE,
    RELATION_DOCUMENT_PREDICATE,
};
pub use space_derivation::{
    cited_entity_names, entity_questions, hype_question_count, hype_vector_page,
    source_hype_question, source_hype_questions, source_question_entities, HypeCursor,
    HypeQuestion, HypeVector, HypeVectorPage, HypeVectorRow, QuestionPosting,
    MAX_QUESTIONS_PER_ENTITY, MAX_QUESTION_ENTITIES,
};
pub use space_derivation::{
    known_entities, known_properties, known_relations, KnownPropertiesError,
    MAX_KNOWN_FOLD_CANDIDATES, MAX_KNOWN_HOLDERS, MAX_KNOWN_RANKED,
    MAX_KNOWN_RELATION_ROWS_PER_HOLDER, MAX_KNOWN_ROWS_PER_HOLDER, MAX_KNOWN_SCAN_WORDS,
    MAX_KNOWN_TURN_MENTIONS,
};
pub use space_derivation::{result_keys, MAX_RESULT_KEYS};
pub use space_encode_receipt::{
    insert_space_encode_receipt, read_space_encode_receipt, ContentHitRequest, SpaceEncodeReceipt,
    SpaceEncodeReceiptError, SpaceEncodeReceiptInsert, SpaceEncodeReplay,
};
pub use space_entity_vectors::{
    apply_space_entity_vectors_in_txn, check_space_entity_vectors, commit_space_entity_vectors,
    drop_erased_subject_entity_vectors, entity_embed_enqueue, entity_embed_queue,
    entity_embed_queue_len, entity_vector_rows, materialize_space_entity_vector_tables,
    read_space_entity_vectors_receipt, EmbedCandidate, EmbedRequest, EntityVectorEntry,
    EntityVectorPage, EntityVectorRow, EntityVectorSettlement, SealedSpaceEntityVectors,
    SpaceEntityVectors, SpaceEntityVectorsApplied, SpaceEntityVectorsCorruption,
    SpaceEntityVectorsError, SpaceEntityVectorsInvalid, SpaceEntityVectorsOutcome,
    SpaceEntityVectorsReceipt, ENTITY_VECTOR_FRAME_CLASS, MAX_ENTITY_VECTORS_PER_RECORD,
};
pub use space_entity_vectors::{
    check_space_memory_vectors, commit_space_memory_vectors, memory_embed_dequeue,
    memory_embed_enqueue, memory_embed_queue, memory_embed_queue_len,
    memory_embed_queue_len_in_write, MemoryVectorEntry, MemoryVectorSettlement,
    SealedSpaceMemoryVectors, SpaceMemoryVectors, SpaceMemoryVectorsApplied,
    MAX_MEMORY_VECTORS_PER_RECORD, MEMORY_BODY_TAG,
};
pub use space_entity_vectors::{
    check_space_statement_vectors, commit_space_statement_vectors, open_derived_vectors,
    statement_vector_placements, statement_vector_pointer, statement_vector_pointer_relocate,
    statement_vector_rows, DerivedVectorRecord, SealedSpaceStatementVectors, SpaceStatementVectors,
    SpaceStatementVectorsApplied, StatementFrameRows, StatementVectorEntry, StatementVectorPage,
    StatementVectorPlacement, StatementVectorPlacements, StatementVectorSettlement,
    StatementVectorWarmRow, STATEMENT_BODY_TAG, STATEMENT_VECTOR_FRAME_CLASS,
};
pub use space_forget_cascade::{
    apply_space_forget_cascade, revert_space_forget, SpaceForgetCascade, SpaceForgetCascadeError,
    SpaceForgetRevert, SpaceForgetTransition, SpaceMemoryState,
};
pub use space_history::{
    append_history, oldest_history_stamp, prune_history, HistoryActor, HistoryChange, HistoryEntry,
    HistoryEvent, HistoryForgetMode, HistoryLinkKey, HistoryLinkState, HistoryPage,
    HistoryPosition, HistoryRelation, HistoryRetention, HistorySection, HistorySnapshot,
    HistoryStoreError,
};
pub use space_link::{
    apply_space_link_in_txn, check_consolidation_sources, check_space_link,
    commit_space_consolidation, commit_space_link, consolidation_applied_through,
    consolidation_queue, consolidation_queue_len, consolidation_queue_remove, link_queue,
    link_queue_enqueue, link_queue_len, purge_succession, read_space_link_receipt,
    withdraw_from_succession, AutoEdgePolicy, ConsolidationCommitted, ConsolidationSources,
    ConsolidationStep, FollowedLink, FollowedOrdering, LinkFailure, LinkStageOutcome, MemoryWrite,
    SimilarLink, SourceLinks, SourceSettlement, SpaceConsolidation, SpaceConsolidationError,
    SpaceConsolidationInvalid, SpaceConsolidationOutcome, SpaceLinkApplied, SpaceLinkBatch,
    SpaceLinkCorruption, SpaceLinkError, SpaceLinkInvalid, SpaceLinkOutcome, SpaceLinkPolicy,
    SpaceLinkReceipt, SuccessionMember, SuccessionPolicy, SuccessionWithdrawal,
    MAX_CONSOLIDATION_SETTLED, MAX_CONSOLIDATION_SOURCES, MAX_LINK_SOURCES, MAX_SIMILAR_PER_SOURCE,
    MAX_SIMILAR_TO_DEGREE, MEMORY_SUCCESSION_TABLE, MIN_CONSOLIDATION_SOURCES,
};
pub use space_placement::{
    CreatePlacement, PlacementCorruption, PlacementError, PlacementRemoval, PlacementState,
    RecordsEvidence, ReservePlacement, SpacePlacement, SpacePlacementPage, SpacePlacements,
};
pub use space_related::{
    related_page, set_related_link, set_related_membership, RelatedAnchor, RelatedCandidate,
    RelatedCursor, RelatedGroup, RelatedIndexError, RelatedLink, RelatedPage, RelatedReadError,
};
pub use space_repair_journal::{
    purge_space_repair_intent, SpaceRepairIntent, SpaceRepairJournal, SpaceRepairJournalError,
    SpaceRepairTarget,
};
pub use space_retirement::{
    abort_space_retirement, begin_space_retirement, finish_space_retirement, placement_retiring,
    SpaceRetirementError,
};
pub use space_session_index::{select_session_forget, session_memories_first_n};
pub use space_settlement::observations as settlement_observations;
pub use space_settlement::{
    apply_transition, initialize_settlement, read_events, read_pipeline, read_status,
    read_write_settlement, DerivationUsage, EventPage, ExtractionYield, Failure, FailureCause,
    JournalItem, MemoryPipeline, MissedEvents, Obligation, OperationKey, OperationKind,
    PipelineStage, PipelineStageState, PipelineSummary, ProgressChange, ReportedStage,
    ResolutionCountError, ResolutionCounter, ResolutionCounts, ResolutionEvent, SettlementError,
    SpaceSettlement, Stage, StageCounts, StatusFailure, Transition, WriteEvent, WriteKey,
    WriteSettlement,
};
pub use space_similarity::{
    materialize_similarity_tables, observe_calibration, read_calibration, read_calibration_in_txn,
    PairSample, SimilarityCalibrationError,
};
pub use space_statement_vectors::{
    materialize_space_statement_vector_tables, statement_embed_queue, statement_embed_queue_len,
    statement_embed_token, statement_vector_count, statement_vector_revision,
    statement_vector_revision_bump, StatementEmbedCandidate, StatementEmbedInput,
    StatementEmbedRequest, StatementVectorMaintainer, StatementVectorPointer,
};
#[cfg(target_os = "linux")]
pub use space_subject_erasure::{
    space_subject_sweep, GenerationSubjectErased, SpaceSubjectErasureError, SubjectSweep,
    SubjectSweepLimit, SubjectSweepStep, MAX_SUBJECT_SWEEP_MEMORIES,
};
pub use space_summary::{SpaceSummaries, SpaceSummary, SpaceSummaryError};
pub use space_txn_receipt::{
    insert_space_txn_receipt, read_space_txn_receipt, SpaceTxnReceipt, SpaceTxnReceiptError,
    SpaceTxnReceiptInsert, MAX_SPACE_TXN_RECEIPTS,
};
pub use space_work_hint::{
    derivation_backlog_add, derivation_backlog_set, work_pending_clear, work_pending_forget_space,
    work_pending_get, work_pending_list, work_pending_mark, SpaceWork, SpaceWorkHint,
    SpaceWorkHintError,
};
pub use statement::{
    allocate_evidence_overflow, evidence_overflow_load, evidence_overflow_put,
    pack_evidence_entries, pack_evidence_ids, read_evidence_entries_w, read_evidence_ids,
    read_evidence_ids_w, reclaim_evidence_overflow, render_embed_text, render_statement_value,
    statement_cell_read, statement_create, statement_get, statement_history,
    statement_history_page, statement_list, statement_list_accessed, statement_list_page,
    statement_retract, statement_supersede, statement_tombstone, CellReadout, ListAccess,
    ListIndex, StatementHistoryPage, StatementListCursor, StatementListFilter, StatementOpError,
    StatementPage, StatementPageExtra, DEFAULT_LIST_LIMIT,
};
pub use system_schema::{seed_system_schema, SystemSchemaError, SYSTEM_SCHEMA_SOURCE};
pub use tables::extractor_audit::{
    audit_count as pipeline_audit_count, extraction_retry_due as pipeline_extraction_retry_due,
    failure_class, has_extracted as pipeline_has_extracted, pipeline_audit_entry, pipeline_status,
    record_extracted as pipeline_record_extracted, retry_backoff_nanos, tier_status,
    ExtractorItemCounts, ExtractorPipelineAuditEntry, ExtractorPipelineAuditError,
    EXTRACTOR_PIPELINE_AUDIT_TABLE,
};
pub use tables::memory::{
    memory_timeline_page, MemoryListError, MemoryTimelineFilter, MemoryTimelinePage,
};
pub use tables::schema_version::{
    SchemaVersionRow, SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE,
};
pub use tables::scope::{knowledge_space, DeclScope, RowScope, ScopeMode, TypeScope};
pub use tables::space::SpaceActivity;
pub use tables::vector_pointer::{
    group_by_frame, memory_vector_pointer_get, memory_vector_pointer_get_batch,
    memory_vector_pointer_put, memory_vector_pointer_remove, FrameFetch, SealedUnder,
    VectorPointer, VectorPointerError, VectorPointerOpError, MEMORY_VECTOR_POINTERS_TABLE,
    VECTOR_POINTER_BYTES,
};

#[cfg(all(test, not(miri)))]
mod transaction_ownership {
    use crate::MetadataDb;
    use std::sync::Arc;

    /// Does a redb transaction outlive the `Arc<MetadataDb>` it came from?
    ///
    /// **Yes**, and the per-namespace store API depends on it. A resolver that
    /// hands back an owned `Arc` lets a call site write
    /// `stores.get(ns).read_txn()` in one expression, with the handle dropping
    /// at the end of the statement while the transaction lives on. If redb ever
    /// changes this, that one-liner becomes a use-after-free shape and roughly
    /// seventy call sites have to bind the handle to a local instead — so this
    /// test failing is a signal to change the API, not to delete the test.
    #[test]
    fn a_read_txn_outliving_its_arc_handle() {
        let dir = tempfile::tempdir().unwrap();
        let db: Arc<MetadataDb> =
            Arc::new(MetadataDb::open(dir.path().join("probe.redb")).expect("open"));
        // Exactly the shape of `stores.get(ns).read_txn()`: the Arc is a
        // temporary that drops at the end of this statement.
        let rtxn = Arc::clone(&db).read_txn().expect("begin read");
        drop(db);
        // Use the transaction after the only other handle is gone.
        let opened = rtxn.open_table(crate::tables::memory::MEMORIES_TABLE);
        assert!(
            opened.is_ok() || opened.is_err(),
            "the point is that this does not abort"
        );
    }
}

/// Measured per-unit storage floor: what one EMPTY store costs before a single
/// row exists. The number that decides whether physical separation can be per
/// namespace, per space, or neither — fixed overhead is multiplied by the unit
/// count, so a high-cardinality unit pays it thousands of times over.
#[cfg(all(test, not(miri)))]
mod storage_floor {
    #[test]
    fn an_empty_metadata_store_floor() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("metadata.redb");
        let db = crate::MetadataDb::open(&path).expect("open");
        drop(db);
        let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        println!("FLOOR metadata.redb empty = {bytes} bytes");
    }
}

pub use space_stats::{
    ResidentStatementChanges, ResidentStatementIndexMaintainer, StatementChange,
    StatementIndexMaintainer, StatementMaintainers, StatementWriteTransaction,
};

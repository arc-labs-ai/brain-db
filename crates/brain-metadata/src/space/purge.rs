//! Physical erasure of one space.
//!
//! A space erase removes every row the `(namespace, space)` scope owns: the
//! memories and their text, vectors, artifacts, history and audit trail; the entities,
//! statements and relations of the typed graph with every index that addresses
//! them; the space's own declarations; and the registry rows that record the
//! space exists.
//!
//! Data tables are reached either by a range over the scope's own leading key
//! prefix or by a point delete of an id such a range yielded, so the work is
//! proportional to the space's own data. Declaration cleanup matches the exact
//! space even when its namespace name is unavailable in the local registry.
//!
//! ## What a caller may rely on
//!
//! - A space with no registry row still has its declarations erased. Its key
//!   and data rows are left untouched; a purge never provisions a space.
//! - No index entry outlives the row it addresses: an id is collected from the
//!   union of every scoped index that can name it, so a row reachable from any
//!   one index is erased along with all of them.
//! - A row with no evidence link is erased like any other. Membership in the
//!   space, not derivation from a memory, is what makes a row the space's.
//! - A forgotten memory is erased like any other. The membership index names
//!   every memory the space holds until its row is deleted, so neither a soft
//!   nor a hard forget can leave a memory's metadata or its plaintext behind.
//! - A declaration the space itself made is erased with it, while the
//!   namespace-wide base declarations stay.
//! - Metadata erasure is one transaction. Space credentials are erased in
//!   their own file before metadata rows are released. Namespace credentials
//!   and sibling-space credentials remain. Re-running an erase removes
//!   nothing more.
//! - Removing vector pointers does not reclaim frame bytes. Each frame retains
//!   its rows' sealed vectors until compaction rewrites it. Erasure relies on
//!   destroying the sealing key, not overwriting the frame.
//! - The space's resident charge is released with it. The namespace's budget
//!   stops counting the erased space's bytes and stops holding its slot in the
//!   same transaction that removes its rows, so a purge cannot leave a
//!   namespace paying for space it no longer holds.
//!
//! The vector and lexical indexes are built from these rows rather than
//! holding the truth, so the erase retires them by removing what they are
//! built from: a rebuild yields an index with no trace of the space. A live
//! process's in-memory index keeps the space's nodes until its next rebuild,
//! and a read drops a node whose row is gone.

use crate::entity::subject_names::{SUBJECT_NAMES_BY_ENTITY_TABLE, SUBJECT_NAMES_TABLE};
use crate::space_stats::GraphRowTable;
use crate::StatementWriteTransaction;
use std::collections::BTreeSet;

use brain_core::{EntityId, MemoryId, NamespaceId, NodeRef, StatementId};
use redb::{ReadableTable, WriteTransaction};

use crate::aids::hype::hype_vectors_delete_memory;
use crate::aids::question::statement_question_delete;
use crate::aids::AidsCache;
use crate::llm_credential::{LlmCredentialDb, LlmCredentialError};
use crate::namespace::namespace_name_wtxn;
use crate::tables::audit::{
    ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
    EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
};
use crate::tables::contradiction::STATEMENT_CONTRADICTION_AUDIT_TABLE;
use crate::tables::edge::{self, EDGES_REVERSE_TABLE, EDGES_TABLE};
use crate::tables::entity::{
    ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
    ENTITY_MERGED_FROM_TABLE, ENTITY_TRIGRAMS_TABLE, ENTITY_VECTORS_TABLE,
};
use crate::tables::entity_class::{CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE};
use crate::tables::entity_mention::{
    purge_entity_facets, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_BY_SUBJECT_TABLE,
    ENTITY_MENTIONS_TABLE, ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE,
    ENTITY_MENTION_CITATIONS_TABLE, RELATIONS_BY_SUBJECT_TABLE, SUBJECTS_BY_RELATION_TABLE,
};
use crate::tables::entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
use crate::tables::extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE};
use crate::tables::extractor_audit::EXTRACTOR_PIPELINE_AUDIT_TABLE;
use crate::tables::fingerprint::{DEDUP_MAC_KEYS_TABLE, FINGERPRINTS_TABLE};
use crate::tables::forget_undo::FORGET_UNDO_LOG_TABLE;
use crate::tables::id_cursor::ENTITY_TYPE_ID_CURSOR_TABLE;
use crate::tables::llm_credential::LLM_CREDENTIALS_TABLE;
use crate::tables::memory::{
    space_timeline_memory_id, space_timeline_prefix_space, SaidAtKey, MEMORIES_BY_SCOPE_TABLE,
    MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE, SPACE_TIMELINE_KEY_LEN,
};
use crate::tables::memory_payload::remove_artifacts;
use crate::tables::memory_source::purge_memory_source;
use crate::tables::merge::{
    ACTIVE_MERGE_BY_ENTITY_TABLE, ENTITY_MERGE_AUDIT_OVERFLOW, MERGE_LOG_TABLE,
};
use crate::tables::merge_review_queue::{
    proposal_status, MERGE_REVIEW_BY_STATUS_TABLE, MERGE_REVIEW_QUEUE_TABLE,
};
use crate::tables::predicate::{
    PredicateSurfaceKind, PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE, PREDICATE_EMBEDDINGS_TABLE,
    PREDICATE_REVIEW_QUEUE_TABLE, PREDICATE_SURFACES_TABLE,
};
use crate::tables::relation::{
    RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE,
    RELATION_TYPE_EMBEDDINGS_TABLE,
};
use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
use crate::tables::residency::{
    budget_get_in_write, budget_write, residency_get_in_write, residency_remove, ResidencyError,
};
use crate::tables::schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE};
use crate::tables::scope::DeclScope;
use crate::tables::session::{
    session_range_bounds, session_scope_range_bounds, SESSIONS_TABLE, SESSION_BY_SCOPE_TABLE,
};
use crate::tables::space::{space_key, SPACES_TABLE};
use crate::tables::statement::{
    OpenStatementRows, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
    STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_OCCURRED_TABLE,
    STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE, STATEMENTS_BY_SESSION_TABLE,
    STATEMENTS_BY_STATED_BY_TABLE, STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
    STATEMENT_CHAIN_TABLE,
};
use crate::tables::text::TEXTS_TABLE;
use crate::tables::vector_pointer::memory_vector_pointer_remove;

/// What one space erase removed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpacePurgeReport {
    /// Whether the space had a registry row. Declarations can be erased even
    /// when this is `false`.
    pub existed: bool,
    /// Whether this purge reached the namespace's credential store. `false`
    /// means the space's provider overrides are still readable and a caller
    /// holding that store must erase them.
    pub credentials_purged: bool,
    /// Memories erased.
    pub memories: u64,
    /// Entities erased.
    pub entities: u64,
    /// `(entity, class)` tags erased, each removed from both class indexes.
    pub entity_classes: u64,
    /// Statements erased.
    pub statements: u64,
    /// Relations erased.
    pub relations: u64,
    /// Session registry rows erased.
    pub sessions: u64,
    /// Declarations erased: vocabulary entries, coined-predicate reviews,
    /// schema versions, and active-version pointers. Secondary indexes are
    /// not counted separately.
    pub declarations: u64,
    /// Retrieval-aid rows dropped from `aids.cache`. Zero when no cache is
    /// attached, which is a cold cache and not a residue.
    pub aids: u64,
}

/// Why a space erase could not complete. The caller abandons the metadata
/// transaction; credential erasure already committed in its own file remains.
#[derive(thiserror::Error, Debug)]
pub enum SpacePurgeError {
    #[error("provider credentials: {0}")]
    Credentials(#[from] LlmCredentialError),
    /// The resident charge could not be released, so the purge is refused
    /// rather than committed with the namespace still paying for a space that
    /// is gone.
    #[error("resident budget: {0}")]
    Residency(#[from] ResidencyError),
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("space stats: {0}")]
    Stats(#[from] crate::space_stats::SpaceStatsError),
    #[error("memory vector pointer: {0}")]
    VectorPointer(#[from] crate::tables::vector_pointer::VectorPointerOpError),
    #[error("hype vectors: {0}")]
    Hype(#[from] crate::aids::hype::HypeOpError),
    #[error("statement question vectors: {0}")]
    StatementQuestion(#[from] crate::aids::question::StatementQuestionOpError),
    /// The retrieval aids could not be dropped, so the purge is refused
    /// rather than reported with plaintext vectors still on disk: an aid
    /// vector is plaintext and §14's physics is that a stored embedding
    /// reconstructs an approximation of its source text, so a purge that
    /// destroyed the space key and left the aids behind would leave readable
    /// content under a destroyed key.
    #[error("retrieval aids: {0}")]
    Aids(#[from] crate::aids::AidsCacheError),
    #[error("namespace registry: {0}")]
    Namespace(#[from] crate::namespace::NamespaceOpError),
    /// The space key could not be destroyed, so nothing was released. A
    /// purge that unlinked rows without destroying the key first would
    /// leave every backup of them decryptable.
    #[error("space key: {0}")]
    SpaceKey(#[from] crate::registry::keys::SpaceKeyError),
    #[error("merge proposals: {0}")]
    MergeProposal(#[from] crate::entity::duplicates::MergeProposalError),
    /// The space declares entity types but the store holds no entity-type id
    /// mark, so it lost the record of which ids it issued; erasing the
    /// declarations would let those ids be issued again.
    #[error("the entity-type id mark is missing from a store that has issued entity-type ids")]
    EntityTypeIdMarkLost,
    #[cfg(target_os = "linux")]
    #[error("source derivation: {0}")]
    SourceDerivation(#[from] brain_storage::recovery::MetadataSinkError),
}

/// Erases every row the `(namespace, space)` scope owns, in the caller's write
/// transaction, and reports what went.
///
/// `credentials` must be the credential store belonging to `scope.namespace()`,
/// and `namespace_id` must name that namespace. Space overrides are erased
/// from that store; namespace-wide credentials and other spaces' overrides
/// remain. Credential erasure commits before metadata rows are released. A
/// later metadata failure can leave the space registered without its own
/// credentials; a retry completes the metadata erase.
///
/// **The space key is destroyed first**, before a single row is released.
/// A purge that only unlinked would leave every backup and every
/// snapshot of those rows decryptable — strictly weaker on backups than
/// the key destruction a purge is offered as an alternative to. After
/// this step no name tag in the space is computable and no subject data
/// key in it unwraps, so nothing that survives the release anywhere is
/// readable or findable. The destruction is here, in the one function
/// every purge goes through, rather than in each caller: an ordering a
/// caller could get wrong is an ordering that will be.
///
/// A destruction that cannot be recorded and replicated **refuses the
/// purge**, and nothing is released: a purge the engine cannot prove is
/// one it must not perform, and the space stands so a retry can still
/// make the guarantee.
///
/// A space with no registry row still has its declarations erased, reported
/// in `declarations` with `existed = false`. No key destruction is attempted:
/// a purged key stays destroyed, and a never-provisioned key stays absent.
/// Data rows and credentials are untouched on this path.
///
/// # Errors
/// Returns the redb or sub-operation failure that stopped the erase. The caller
/// must abandon the metadata transaction on error; committed credential
/// erasure is not rolled back with it.
pub fn space_purge(
    wtxn: &StatementWriteTransaction,
    aids: Option<&AidsCache>,
    space_keys: &dyn crate::registry::keys::SpaceKeys,
    credentials: Option<&mut LlmCredentialDb>,
    namespace_id: u32,
    scope: DeclScope<'_>,
    now_unix_ms: u64,
) -> Result<SpacePurgeReport, SpacePurgeError> {
    let space_id = scope.space_id();
    let absent = {
        let spaces = wtxn.open_table(SPACES_TABLE)?;
        let row = spaces.get(&space_key(namespace_id, space_id))?;
        row.is_none()
    };
    if absent {
        return Ok(SpacePurgeReport {
            declarations: purge_declarations(wtxn, namespace_id, space_id)?,
            ..SpacePurgeReport::default()
        });
    }

    #[cfg(target_os = "linux")]
    let records_identity =
        crate::PublishedSpaceRecords::read_records_owner(wtxn).map_err(|error| match error {
            crate::SpaceRecordsError::Metadata(crate::MetadataDbError::Table(error)) => {
                error.into()
            }
            crate::SpaceRecordsError::Metadata(crate::MetadataDbError::Storage(error)) => {
                error.into()
            }
            other => purge_storage_error(other),
        })?;
    #[cfg(target_os = "linux")]
    if records_identity
        .is_some_and(|identity| identity.space() != brain_core::SpaceId::from(space_id))
    {
        return Err(purge_storage_error(
            crate::tables::edge::ScopedEdgeError::WrongSpace,
        ));
    }

    crate::tables::entity_mention::open_relation_attribution_indexes(wtxn)?;

    // First, before anything is released.
    {
        let (namespace, space) = crate::registry::keys::keystore_names(
            crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
        );
        space_keys.destroy_space_key(&namespace, &space, now_unix_ms)?;
    }

    // A caller that cannot reach the namespace's credential store erases no
    // provider override here. The report says so, so a space whose
    // credentials outlive its rows is a reported state and not a silent one.
    let credentials_purged = match credentials {
        Some(store) => {
            purge_credentials(store, scope)?;
            true
        }
        None => false,
    };

    let mut report = SpacePurgeReport {
        existed: true,
        credentials_purged,
        ..SpacePurgeReport::default()
    };

    let (memory_ids, timeline_keys) = collect_memories(wtxn, namespace_id, space_id)?;
    let entity_ids = collect_entities(wtxn, namespace_id, space_id)?;
    let statement_ids = collect_statements(wtxn, namespace_id, space_id)?;
    let relation_ids = collect_relations(wtxn, namespace_id, space_id)?;

    // The aids go FIRST, and in their own file's own transaction (§2's
    // `aids.cache`, `crate::aids`). First because they are plaintext under a
    // key that was just destroyed: an ordering that dropped them last would
    // leave a window, and a failure here refuses the purge rather than
    // reporting one that left readable vectors behind. Their own transaction
    // because the cache is a different file — so if the caller's row-store
    // transaction later aborts, some aid rows are gone for a space that still
    // exists, which is a cache miss and the only direction this ordering can
    // fail in.
    report.aids = purge_aids(aids, &memory_ids, &statement_ids)?;

    #[cfg(target_os = "linux")]
    if let Some(identity) = records_identity {
        crate::MemoryCounts::purge_memory_counts(
            wtxn,
            crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
            identity,
        )
        .map_err(purge_storage_error)?;
    }

    edge::purge_inspect_links(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
    )
    .map_err(purge_storage_error)?;

    report.memories = purge_memories(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
        &memory_ids,
        &timeline_keys,
        now_unix_ms.saturating_mul(1_000_000),
    )?;
    report.statements = purge_statements(wtxn, space_id, &statement_ids)?;
    report.relations = purge_relations(wtxn, space_id, &relation_ids)?;
    report.entities = purge_entities(wtxn, space_id, &entity_ids)?;
    report.entity_classes = purge_entity_classes(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
    )?;
    crate::set_members::purge_sets(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
    )?;
    crate::space_class_vectors::purge_class_vectors(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
    )?;

    purge_scoped_indexes(wtxn, namespace_id, space_id)?;
    crate::space_stats::purge_space_stats(
        wtxn,
        crate::tables::scope::RowScope::from_bytes(namespace_id, space_id),
    )?;
    purge_audit_trail(wtxn, namespace_id, space_id)?;
    purge_fingerprints(wtxn, space_id)?;
    report.declarations = purge_declarations(wtxn, namespace_id, space_id)?;
    release_residency(wtxn, namespace_id, space_id)?;
    report.sessions = purge_registry(wtxn, namespace_id, space_id)?;

    Ok(report)
}

/// Erase every purpose registered at exactly this space in its credential
/// file. Namespace-wide credentials and other spaces' overrides remain.
fn purge_credentials(
    credentials: &mut LlmCredentialDb,
    scope: DeclScope<'_>,
) -> Result<(), SpacePurgeError> {
    let wtxn = credentials.write_txn()?;
    let mut purposes = Vec::new();
    {
        let table = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
        for entry in table.range(
            (scope.namespace(), scope.space_id(), 0u8)
                ..=(scope.namespace(), scope.space_id(), u8::MAX),
        )? {
            let (key, _) = entry?;
            purposes.push(key.value().2);
        }
    }
    {
        let mut table = wtxn.open_table(LLM_CREDENTIALS_TABLE)?;
        for purpose in purposes {
            table.remove(&(scope.namespace(), scope.space_id(), purpose))?;
        }
    }
    wtxn.commit().map_err(LlmCredentialError::from)?;
    Ok(())
}

/// Drop every retrieval aid the purged space owned, in the aid cache's own
/// transaction, and commit it.
///
/// `None` is a cold cache: there is no file, so there is nothing plaintext to
/// reach and the purge proceeds. A cache that is attached and will not write
/// fails the purge.
///
/// The per-memory and per-statement deletes are by id rather than a whole-file
/// [`AidsCache::clear`], because this build's cache is per NAMESPACE while a
/// purge is per space: clearing the file would drop a sibling space's aids
/// too. That would cost only ranking, but it would be a bigger hammer than
/// the purge is allowed to be.
fn purge_aids(
    aids: Option<&AidsCache>,
    memory_ids: &IdSet,
    statement_ids: &IdSet,
) -> Result<u64, SpacePurgeError> {
    let Some(aids) = aids else {
        return Ok(0);
    };
    let wtxn = aids.write_txn()?;
    let mut dropped = 0u64;
    // A memory's question vectors and the generation record that gates them go
    // together, and the count covers both.
    for id in memory_ids {
        dropped += hype_vectors_delete_memory(&wtxn, MemoryId::from_be_bytes(*id))? as u64;
    }
    for id in statement_ids {
        dropped += statement_question_delete(&wtxn, StatementId::from_bytes(*id))? as u64;
    }
    wtxn.commit()?;
    Ok(dropped)
}

// ---------------------------------------------------------------------------
// Id collection.
//
// Every collector unions the ids named by EVERY scoped index that can carry
// them, so an id reachable from one index is erased along with all of them.
// Each scan starts at the scope's low key and stops at the first row whose
// leading `(namespace, space)` columns leave the scope: the whole scope, and
// nothing outside it.
// ---------------------------------------------------------------------------

type IdSet = BTreeSet<[u8; 16]>;

/// Collect every memory id the space holds, forgotten or not, together with
/// the timeline keys the space's un-forgotten memories occupy. The membership
/// index names a memory until its row is deleted, so a forgotten memory is
/// erased with the space like any other.
fn collect_memories(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(IdSet, Vec<[u8; SPACE_TIMELINE_KEY_LEN]>), SpacePurgeError> {
    let mut ids = IdSet::new();
    let mut keys = Vec::new();
    {
        let table = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.2);
        }
    }
    let prefix = space_timeline_prefix_space(namespace_id, space_id);
    let table = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    for entry in table.range(prefix.as_slice()..)? {
        let (key, _) = entry?;
        let key = key.value();
        if !key.starts_with(&prefix) {
            break;
        }
        let mut whole = [0u8; SPACE_TIMELINE_KEY_LEN];
        whole.copy_from_slice(key);
        ids.insert(space_timeline_memory_id(&whole));
        keys.push(whole);
    }
    Ok((ids, keys))
}

fn collect_entities(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<IdSet, SpacePurgeError> {
    let mut ids = IdSet::new();
    {
        let table = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, [0u8; 32])..)? {
            let (key, value) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(value.value());
        }
    }
    {
        let table = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, [0u8; 32], [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.4);
        }
    }
    {
        let table = wtxn.open_table(SUBJECT_NAMES_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0; 32], [0; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, [0u8; 3], [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.4);
        }
    }
    Ok(ids)
}

fn collect_statements(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<IdSet, SpacePurgeError> {
    let mut ids = IdSet::new();
    {
        let table = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        let low = (namespace_id, space_id, [0u8; 16], 0u8, 0u32, 0u8, [0u8; 16]);
        for entry in table.range(low..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.6);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16], [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, 0u8, 0u8, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.5);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u32, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16], 0u32, 0u8, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.5);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u64, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16], [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(STATEMENTS_BY_SESSION_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u64, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16], 0u32)..)? {
            let (key, value) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(value.value());
        }
    }
    Ok(ids)
}

fn collect_relations(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<IdSet, SpacePurgeError> {
    let mut ids = IdSet::new();
    {
        let table = wtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
        for entry in table.range((namespace_id, space_id, 0u64, [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    {
        let table = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        for entry in table.range((namespace_id, space_id, [0u8; 16], [0u8; 16])..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != namespace_id || key.1 != space_id {
                break;
            }
            ids.insert(key.3);
        }
    }
    Ok(ids)
}

// ---------------------------------------------------------------------------
// Primary-row erasure.
// ---------------------------------------------------------------------------

/// Erase every row addressed by a memory id: the memory, its plaintext, its
/// vector, its artifact sections, its queue and audit rows, its HyPE vectors,
/// its question publication and write lookup, its event-time succession rows,
/// and every edge at it. The erase only removes memories owned by the
/// requested space.
///
/// Removes each memory's vector pointer; an absent pointer is a no-op. This does
/// not reclaim frame bytes: the frame retains the row's sealed vector until
/// compaction rewrites it. Erasure relies on destroying the sealing key, not
/// overwriting the frame.
fn purge_memories(
    wtxn: &StatementWriteTransaction,
    scope: crate::tables::scope::RowScope,
    ids: &IdSet,
    timeline_keys: &[[u8; SPACE_TIMELINE_KEY_LEN]],
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] at_unix_nanos: u64,
) -> Result<u64, SpacePurgeError> {
    let mut erased = 0u64;
    for id in ids {
        let row = {
            let table = wtxn.open_table(MEMORIES_TABLE)?;
            let row = table.get(id)?.map(|row| row.value());
            row.filter(|row| {
                row.namespace_id == scope.namespace_id && row.space_id_bytes == scope.space_id_bytes
            })
        };
        let Some(row) = row else {
            continue;
        };
        let memory = MemoryId::from_be_bytes(*id);
        #[cfg(target_os = "linux")]
        crate::recovery::purge_source_derivation(wtxn, &row, at_unix_nanos)?;
        crate::space_derivation::remove_memory_write_identity(wtxn, memory)
            .map_err(purge_storage_error)?;
        memory_vector_pointer_remove(wtxn, memory)?;
        purge_memory_source(wtxn, memory).map_err(purge_storage_error)?;
        crate::space_session_index::remove_session_memory(wtxn, &row)
            .map_err(purge_storage_error)?;
        wtxn.open_table(MEMORIES_TABLE)?.remove(id)?;
        if let Some(said_at) = SaidAtKey::of(&row) {
            said_at.remove(wtxn).map_err(purge_storage_error)?;
        }
        wtxn.open_table(TEXTS_TABLE)?.remove(id)?;
        remove_artifacts(wtxn, memory).map_err(purge_storage_error)?;
        wtxn.open_table(EXTRACTION_QUEUE_TABLE)?.remove(id)?;
        wtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?
            .remove(id)?;
        purge_extraction_audit(wtxn, *id)?;
        purge_node_edges(wtxn, NodeRef::Memory(memory))?;
        erased += 1;
    }
    let mut timeline = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    for key in timeline_keys {
        timeline.remove(key.as_slice())?;
    }
    drop(timeline);
    crate::space_link::purge_succession(wtxn, scope).map_err(purge_storage_error)?;
    Ok(erased)
}

/// Erase every row addressed by a statement id. The derived embed-queue and
/// question-vector rows go for every collected id, so a statement whose primary
/// row is already gone leaves none of them behind.
fn purge_statements(
    wtxn: &StatementWriteTransaction,
    space_id: [u8; 16],
    ids: &IdSet,
) -> Result<u64, SpacePurgeError> {
    let mut erased = 0u64;
    for id in ids {
        let row = {
            let table = wtxn.open_statement_rows()?;
            let hit = table.get(id)?;
            let row = hit.map(|guard| guard.value());
            row
        };
        let Some(row) = row else {
            continue;
        };
        if row.space_id_bytes != space_id {
            continue;
        }
        wtxn.open_statement_rows_mut()?.remove_graph_row(id)?;
        erased += 1;
    }
    Ok(erased)
}

/// Erase each relation's sidecar. A relation's edge rows are anchored at its
/// endpoint entities and go with them.
fn purge_relations(
    wtxn: &WriteTransaction,
    space_id: [u8; 16],
    ids: &IdSet,
) -> Result<u64, SpacePurgeError> {
    let mut erased = 0u64;
    for id in ids {
        let owned = {
            let table = wtxn.open_table(RELATION_METADATA_TABLE)?;
            let hit = table.get(id)?;
            let owned = hit
                .map(|row| row.value().space_id_bytes == space_id)
                .unwrap_or(false);
            owned
        };
        if !owned {
            continue;
        }
        wtxn.open_table(RELATION_METADATA_TABLE)?
            .remove_graph_row(wtxn, id)?;
        erased += 1;
    }
    Ok(erased)
}

/// Erase each entity's primary row, its stored vector, every edge at it, and
/// every merge proposal naming it on either side.
fn purge_entities(
    wtxn: &WriteTransaction,
    space_id: [u8; 16],
    ids: &IdSet,
) -> Result<u64, SpacePurgeError> {
    let mut erased = 0u64;
    for id in ids {
        let owned = {
            let table = wtxn.open_table(ENTITIES_TABLE)?;
            let hit = table.get(id)?;
            let owned = hit
                .map(|row| row.value().space_id_bytes == space_id)
                .unwrap_or(false);
            owned
        };
        if !owned {
            continue;
        }
        wtxn.open_table(ENTITIES_TABLE)?
            .remove_graph_row(wtxn, id)?;
        wtxn.open_table(ENTITY_VECTORS_TABLE)?.remove(id)?;
        let entity = EntityId::from_bytes(*id);
        purge_node_edges(wtxn, NodeRef::Entity(entity))?;
        crate::entity::duplicates::merge_proposals_remove_entity(wtxn, entity)?;
        erased += 1;
    }
    Ok(erased)
}

/// Erase every class tag the space holds from both class indexes, and the
/// class tags its soft-forgotten memories journaled, and return the number of
/// `(entity, class)` pairs erased.
fn purge_entity_classes(
    wtxn: &WriteTransaction,
    scope: crate::tables::scope::RowScope,
) -> Result<u64, SpacePurgeError> {
    let (ns, sp) = (scope.namespace_id, scope.space_id_bytes);
    let mut erased = 0u64;
    for entry in wtxn.open_table(CLASSES_BY_ENTITY_TABLE)?.extract_if(
        (ns, sp, [0u8; 16], 0u32)..=(ns, sp, [0xffu8; 16], u32::MAX),
        |_, _| true,
    )? {
        entry?;
        erased += 1;
    }
    for entry in wtxn.open_table(ENTITIES_BY_CLASS_TABLE)?.extract_if(
        (ns, sp, 0u32, [0u8; 16])..=(ns, sp, u32::MAX, [0xffu8; 16]),
        |_, _| true,
    )? {
        entry?;
    }
    let (low, high) = crate::space_forget_cascade::forgotten_class_tags_scope_bounds(scope);
    for entry in wtxn
        .open_table(crate::space_forget_cascade::FORGOTTEN_CLASS_TAGS_TABLE)?
        .extract_if(low..=high, |_, _| true)?
    {
        entry?;
    }
    Ok(erased)
}

// ---------------------------------------------------------------------------
// Per-id satellite ranges.
// ---------------------------------------------------------------------------

fn purge_storage_error(error: impl std::error::Error + Send + Sync + 'static) -> SpacePurgeError {
    redb::StorageError::Io(std::io::Error::new(std::io::ErrorKind::InvalidData, error)).into()
}

/// Remove the forward and reverse index rows keyed by this node.
fn purge_node_edges(wtxn: &WriteTransaction, node: NodeRef) -> Result<(), SpacePurgeError> {
    let (low, high) = edge::range_bounds(node, None);
    for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
        let mut table = wtxn.open_table(definition)?;
        for entry in table.extract_if(low.as_slice()..=high.as_slice(), |_, _| true)? {
            entry?;
        }
    }
    Ok(())
}

/// Remove the memory's extraction-audit rows together with all three audit
/// indexes, so no index row addresses a removed audit.
fn purge_extraction_audit(
    wtxn: &WriteTransaction,
    memory_id: [u8; 16],
) -> Result<(), SpacePurgeError> {
    let mut audit_ids = Vec::new();
    {
        let table = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)?;
        for entry in table.range((memory_id, [0u8; 16])..=(memory_id, [0xFFu8; 16]))? {
            audit_ids.push(entry?.0.value().1);
        }
    }
    for audit_id in audit_ids {
        let row = {
            let table = wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?;
            let hit = table.get(&audit_id)?;
            let row = hit.map(|guard| guard.value());
            row
        };
        if let Some(row) = row {
            wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)?
                .remove(&(row.extractor_id, audit_id))?;
            wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE)?
                .remove(&(row.started_at_unix_nanos, audit_id))?;
            wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?.remove(&audit_id)?;
        }
        wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)?
            .remove(&(memory_id, audit_id))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Scope-prefix ranges.
// ---------------------------------------------------------------------------

/// Removes every row of a table whose key lies in the inclusive range.
macro_rules! purge_range {
    ($wtxn:expr, $definition:expr, $low:expr, $high:expr) => {{
        let mut keys = Vec::new();
        {
            let table = $wtxn.open_table($definition)?;
            for entry in table.range($low..=$high)? {
                keys.push(entry?.0.value());
            }
        }
        let mut table = $wtxn.open_table($definition)?;
        for key in keys {
            table.remove(&key)?;
        }
    }};
}

/// Remove every scoped index row the space owns. Runs after the primary rows
/// are gone, so no state exists in which an index addresses a removed row.
/// An identity-index fault of a purge as the storage fault it is.
fn purge_entity_error(error: crate::entity::ops::EntityOpError) -> SpacePurgeError {
    use crate::entity::ops::EntityOpError;
    match error {
        EntityOpError::Table(error) => SpacePurgeError::Table(error),
        EntityOpError::Storage(error) => SpacePurgeError::Storage(error),
        other => SpacePurgeError::Storage(crate::snapshot::version_storage_error(other)),
    }
}

fn purge_scoped_indexes(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), SpacePurgeError> {
    crate::tables::entity_mention::open_relation_attribution_indexes(wtxn)?;
    let ns = namespace_id;
    let sp = space_id;
    let scope = crate::tables::scope::RowScope::from_bytes(ns, sp);
    crate::tables::vector_pointer::remove_reclaim_watch(wtxn, scope)?;
    let (lo, hi) = crate::tables::forget_undo::forget_undo_scope_bounds(scope);
    purge_range!(wtxn, FORGET_UNDO_LOG_TABLE, lo, hi);
    let (lo, hi) = crate::tables::statement::evidence_overflow_scope_bounds(scope);
    purge_range!(wtxn, EVIDENCE_OVERFLOW_TABLE, lo, hi);
    crate::space_stats::purge_lifecycle(wtxn, scope)?;
    crate::relation::ops::purge_current_relations_by_memory(wtxn, scope)?;
    crate::space_related::purge_related(wtxn, scope)?;
    crate::space_history::purge_history(wtxn, scope)?;
    StatementWriteTransaction::purge_record_frontier(wtxn, scope)?;
    crate::snapshot::purge_versions(wtxn, scope).map_err(purge_storage_error)?;
    crate::space_stats::purge_index_counts(wtxn, scope).map_err(purge_storage_error)?;
    crate::tables::session::purge_session_ordinals(wtxn, scope)?;

    // The contest index. Ranged by scope rather than walked per entity: a
    // contest row names a subject id and a predicate id, so a row the
    // entity lifecycle had already collected the subject of would otherwise
    // outlive the space that produced it.
    {
        let (lo, hi) = crate::tables::contradiction::contest_index_scope_bounds(
            crate::tables::scope::RowScope::from_bytes(ns, sp),
        );
        purge_range!(wtxn, STATEMENT_CONTRADICTION_AUDIT_TABLE, lo, hi);
    }

    {
        let (lo, hi) = crate::statement::cell_log_scope_bounds(scope);
        purge_range!(wtxn, crate::statement::CELL_LOG_TABLE, lo, hi);
    }

    {
        let (lo, hi) = crate::relation::edge_log_scope_bounds(scope);
        purge_range!(wtxn, crate::relation::EDGE_LOG_TABLE, lo, hi);
    }

    {
        let (lo, hi) = crate::statement::cell_by_origin_scope_bounds(scope);
        purge_range!(wtxn, crate::statement::CELL_LOG_BY_ORIGIN_TABLE, lo, hi);
        let (lo, hi) = crate::relation::edge_by_origin_scope_bounds(scope);
        purge_range!(wtxn, crate::relation::EDGE_LOG_BY_ORIGIN_TABLE, lo, hi);
        let (lo, hi) = crate::tables::entity::kind_votes_scope_bounds(scope);
        purge_range!(wtxn, crate::tables::entity::ENTITY_KIND_VOTES_TABLE, lo, hi);
    }

    purge_range!(
        wtxn,
        crate::tables::statement::STATEMENTS_BY_CELL_TABLE,
        (ns, sp, [0u8; 16], 0u32, 0u8, [0u8; 16]),
        (ns, sp, [0xFFu8; 16], u32::MAX, u8::MAX, [0xFFu8; 16])
    );

    purge_range!(
        wtxn,
        STATEMENTS_BY_SUBJECT_TABLE,
        (ns, sp, [0u8; 16], 0u8, 0u32, 0u8, [0u8; 16]),
        (
            ns,
            sp,
            [0xFFu8; 16],
            u8::MAX,
            u32::MAX,
            u8::MAX,
            [0xFFu8; 16]
        )
    );
    purge_range!(
        wtxn,
        MEMORIES_BY_SCOPE_TABLE,
        (ns, sp, [0u8; 16]),
        (ns, sp, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_SUBJECT_ID_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_STATED_BY_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_PREDICATE_TABLE,
        (ns, sp, 0u32, 0u8, 0u8, [0u8; 16]),
        (ns, sp, u32::MAX, u8::MAX, u8::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_PREDICATE_ID_TABLE,
        (ns, sp, 0u32, [0u8; 16]),
        (ns, sp, u32::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_OBJECT_ENTITY_TABLE,
        (ns, sp, [0u8; 16], 0u32, 0u8, [0u8; 16]),
        (ns, sp, [0xFFu8; 16], u32::MAX, u8::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_OCCURRED_TABLE,
        (ns, sp, 0u64, [0u8; 16]),
        (ns, sp, u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_EVIDENCE_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENTS_BY_SESSION_TABLE,
        (ns, sp, 0u64, [0u8; 16]),
        (ns, sp, u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        STATEMENT_CHAIN_TABLE,
        (ns, sp, [0u8; 16], 0u32),
        (ns, sp, [0xFFu8; 16], u32::MAX)
    );
    purge_range!(
        wtxn,
        ENTITY_BY_TYPE_TABLE,
        (ns, sp, 0u32, [0u8; 16]),
        (ns, sp, u32::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_MERGED_FROM_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_TRIGRAMS_TABLE,
        (ns, sp, 0u32, [0u8; 3], [0u8; 16]),
        (ns, sp, u32::MAX, [0xFFu8; 3], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        RELATIONS_BY_SESSION_TABLE,
        (ns, sp, 0u64, [0u8; 16]),
        (ns, sp, u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        RELATION_BY_EVIDENCE_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );

    // The two tag-keyed entity indexes carry fixed-width keys, so the
    // range bounds delete them directly.
    purge_range!(
        wtxn,
        ENTITY_BY_NAME_TAG_TABLE,
        (ns, sp, 0u32, [0u8; 32]),
        (ns, sp, u32::MAX, [0xFFu8; 32])
    );
    purge_range!(
        wtxn,
        ENTITY_ALIAS_TAGS_TABLE,
        (ns, sp, 0u32, [0u8; 32], [0u8; 16]),
        (ns, sp, u32::MAX, [0xFFu8; 32], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        SUBJECT_NAMES_TABLE,
        (ns, sp, [0u8; 32], [0u8; 16]),
        (ns, sp, [0xFFu8; 32], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        SUBJECT_NAMES_BY_ENTITY_TABLE,
        (ns, sp, [0u8; 16], [0u8; 32]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 32])
    );
    purge_range!(
        wtxn,
        crate::entity::duplicates::REFERENCE_SURFACES_TABLE,
        (ns, sp, [0u8; 32], [0u8; 16]),
        (ns, sp, [0xFFu8; 32], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        crate::tables::entity::ENTITY_STATED_ALIASES_TABLE,
        (ns, sp, [0u8; 32], [0u8; 16]),
        (ns, sp, [0xFFu8; 32], [0xFFu8; 16])
    );
    // Description keys and the open-reference index carry the same exact
    // `(namespace, space)` prefix in both directions.
    let scope = crate::tables::scope::RowScope::from_bytes(ns, sp);
    crate::entity::descriptions::purge_scope(wtxn, scope).map_err(purge_entity_error)?;
    crate::open_reference::purge_scope(wtxn, scope)
        .map_err(crate::entity::ops::EntityOpError::from)
        .map_err(purge_entity_error)?;
    crate::entity::distinct::purge_scope(wtxn, scope).map_err(purge_entity_error)?;
    crate::entity::key_words::purge_scope(wtxn, scope).map_err(purge_entity_error)?;
    crate::space_settlement::memory_resolution::purge_scope(wtxn, scope)
        .map_err(|error| SpacePurgeError::Storage(crate::snapshot::version_storage_error(error)))?;
    // Stable spellings, independent citations, and all three mention
    // enumeration indexes carry an exact `(namespace, space)` prefix.
    // Remove every tier of that scoped data together so no stale citation
    // can keep a sibling spelling renderable after the owning space is gone.
    purge_range!(
        wtxn,
        ENTITY_MENTIONS_TABLE,
        (ns, sp, [0u8; 16], 0u64, [0u8; 16]),
        (ns, sp, [0xFFu8; 16], u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_MENTION_CITATIONS_TABLE,
        (ns, sp, [0u8; 16], 0u64, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], u64::MAX, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_MENTIONS_BY_SUBJECT_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16], 0u64, [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16], u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE,
        (ns, sp, 0u64, [0u8; 16], 0u64, [0u8; 16], [0u8; 16]),
        (
            ns,
            sp,
            u64::MAX,
            [0xFFu8; 16],
            u64::MAX,
            [0xFFu8; 16],
            [0xFFu8; 16]
        )
    );
    purge_range!(
        wtxn,
        ENTITY_MENTIONS_BY_MEMORY_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16], 0u64, [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16], u64::MAX, [0xFFu8; 16])
    );
    purge_entity_facets(wtxn, scope)?;
    purge_range!(
        wtxn,
        RELATIONS_BY_SUBJECT_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        SUBJECTS_BY_RELATION_TABLE,
        (ns, sp, [0u8; 16], [0u8; 16]),
        (ns, sp, [0xFFu8; 16], [0xFFu8; 16])
    );
    Ok(())
}

/// Remove the space's audit and review trail: the resolver's record of the
/// surface forms it was asked to resolve, the entity-merge history and its
/// overflow, and the merge proposals parked for review. Every row names rows
/// inside the space, so none of it outlives the space.
/// Remove the space's audit and review trail: the resolver's record of the
/// surface forms it was asked to resolve, the entity-merge history with its
/// overflow chunks and active-merge index, and the merge proposals parked for review.
///
/// Every row here names rows inside the space — a surface form, a merged
/// entity, a proposal's pair — so none of it outlives the space. The
/// by-status index is ranged for every status a proposal can hold, so the
/// index is cleared without depending on what the primary rows carry.
fn purge_audit_trail(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), SpacePurgeError> {
    purge_range!(
        wtxn,
        ENTITY_RESOLUTION_AUDIT_TABLE,
        (namespace_id, space_id, [0u8; 16]),
        (namespace_id, space_id, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        MERGE_LOG_TABLE,
        (namespace_id, space_id, 0u64, [0u8; 16]),
        (namespace_id, space_id, u64::MAX, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ACTIVE_MERGE_BY_ENTITY_TABLE,
        (namespace_id, space_id, [0u8; 16]),
        (namespace_id, space_id, [0xFFu8; 16])
    );
    purge_range!(
        wtxn,
        ENTITY_MERGE_AUDIT_OVERFLOW,
        (namespace_id, space_id, [0u8; 16], 0u32),
        (namespace_id, space_id, [0xFFu8; 16], u32::MAX)
    );
    purge_range!(
        wtxn,
        MERGE_REVIEW_QUEUE_TABLE,
        (namespace_id, space_id, [0u8; 16]),
        (namespace_id, space_id, [0xFFu8; 16])
    );
    for status in [
        proposal_status::PENDING,
        proposal_status::AUTO_APPLIED,
        proposal_status::APPROVED,
        proposal_status::REJECTED,
        proposal_status::EXPIRED,
        proposal_status::DISMISSED,
    ] {
        purge_range!(
            wtxn,
            MERGE_REVIEW_BY_STATUS_TABLE,
            (status, namespace_id, space_id, [0u8; 16]),
            (status, namespace_id, space_id, [0xFFu8; 16])
        );
    }
    Ok(())
}

/// The dedup index and the MAC keys its digests are computed under are both
/// keyed by the space first: a space id folds its namespace, so one space's
/// rows are a contiguous keyspace in each.
///
/// The keys go with the entries. A purge that kept them would leave material
/// able to recompute a probe for the content the purge was meant to remove.
fn purge_fingerprints(wtxn: &WriteTransaction, space_id: [u8; 16]) -> Result<(), SpacePurgeError> {
    let mut low = [0u8; 64];
    low[..16].copy_from_slice(&space_id);
    let mut high = [0xFFu8; 64];
    high[..16].copy_from_slice(&space_id);
    purge_range!(wtxn, FINGERPRINTS_TABLE, low, high);

    let mut key_low = [0u8; 32];
    key_low[..16].copy_from_slice(&space_id);
    let mut key_high = [0xFFu8; 32];
    key_high[..16].copy_from_slice(&space_id);
    purge_range!(wtxn, DEDUP_MAC_KEYS_TABLE, key_low, key_high);
    Ok(())
}

/// Remove the vocabulary and schema documents the space itself declared. The
/// namespace-wide base declarations every space in the tenant resolves are a
/// different scope and stay.
fn purge_declarations(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<u64, SpacePurgeError> {
    let namespace = namespace_name_wtxn(wtxn, NamespaceId::from(namespace_id))?;
    let mut types: Vec<(u32, String, u32)> = Vec::new();
    {
        let table = wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
        if namespace.is_some() {
            for entry in table.range((namespace_id, space_id, "")..)? {
                let (key, value) = entry?;
                let key = key.value();
                if key.0 != namespace_id || key.1 != space_id {
                    break;
                }
                types.push((key.0, key.2.to_owned(), value.value()));
            }
        } else {
            // A tenant store can intern declaration names under local ids.
            // The namespace-folded space id still identifies its declarations.
            for entry in table.iter()? {
                let (key, value) = entry?;
                let key = key.value();
                if key.1 == space_id {
                    types.push((key.0, key.2.to_owned(), value.value()));
                }
            }
        }
    }
    if !types.is_empty() {
        // The entity-type id mark keeps every id this store issues above every
        // id it has issued, including the ones erased here. A store holding
        // entity types without a mark lost it; erasing them would leave no
        // witness of the ids issued, so the erase is refused.
        if wtxn
            .open_table(ENTITY_TYPE_ID_CURSOR_TABLE)?
            .get(&())?
            .is_none()
        {
            return Err(SpacePurgeError::EntityTypeIdMarkLost);
        }
        for (type_namespace, name, type_id) in &types {
            wtxn.open_table(ENTITY_TYPES_TABLE)?.remove(type_id)?;
            wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?.remove(&(
                *type_namespace,
                space_id,
                name.as_str(),
            ))?;
        }
    }

    // The review queue records which coined predicate names a space keeps
    // inventing. A sighting the space made is the space's; the namespace-wide
    // base rows every space in the tenant resolves are a different scope and
    // stay.
    let mut coined: Vec<String> = Vec::new();
    {
        let table = wtxn.open_table(PREDICATE_REVIEW_QUEUE_TABLE)?;
        for entry in table.range((space_id, "")..)? {
            let (key, _) = entry?;
            let key = key.value();
            if key.0 != space_id {
                break;
            }
            coined.push(key.1.to_owned());
        }
    }
    {
        let mut review = wtxn.open_table(PREDICATE_REVIEW_QUEUE_TABLE)?;
        for qname in &coined {
            review.remove(&(space_id, qname.as_str()))?;
        }
    }

    // The predicate, relation-type and extractor declarations the space made
    // for itself. Each names text the space's own schema document wrote, and
    // only that space resolves it, so the declaration and the registry row it
    // points at both go. The namespace-wide base declarations every space in
    // the tenant resolves are a different scope and stay: sibling spaces'
    // statements and edges still name them.
    let mut predicates: Vec<(String, u32)> = Vec::new();
    {
        let table = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
        for entry in table.range((space_id, "")..)? {
            let (key, value) = entry?;
            let key = key.value();
            if key.0 != space_id {
                break;
            }
            predicates.push((key.1.to_owned(), value.value()));
        }
    }
    for (qname, id) in &predicates {
        wtxn.open_table(PREDICATES_TABLE)?.remove(id)?;
        wtxn.open_table(PREDICATE_EMBEDDINGS_TABLE)?.remove(id)?;
        wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?
            .remove(&(space_id, qname.as_str()))?;
    }
    {
        let mut table = wtxn.open_table(PREDICATE_SURFACES_TABLE)?;
        let mut spellings = Vec::new();
        for entry in table.range((space_id, "", PredicateSurfaceKind::Exact as u8, 0)..)? {
            let (key, _) = entry?;
            let (space, spelling, kind, id) = key.value();
            if space != space_id {
                break;
            }
            spellings.push((spelling.to_owned(), kind, id));
        }
        for (spelling, kind, id) in &spellings {
            table.remove(&(space_id, spelling.as_str(), *kind, *id))?;
        }
    }

    let mut relation_types: Vec<(String, u32)> = Vec::new();
    {
        let table = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
        for entry in table.range((space_id, "")..)? {
            let (key, value) = entry?;
            let key = key.value();
            if key.0 != space_id {
                break;
            }
            relation_types.push((key.1.to_owned(), value.value()));
        }
    }
    for (qname, id) in &relation_types {
        wtxn.open_table(RELATION_TYPES_TABLE)?.remove(id)?;
        wtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?
            .remove(id)?;
        wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?
            .remove(&(space_id, qname.as_str()))?;
    }

    let mut extractors: Vec<(String, u32)> = Vec::new();
    {
        let table = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)?;
        for entry in table.range((space_id, "")..)? {
            let (key, value) = entry?;
            let key = key.value();
            if key.0 != space_id {
                break;
            }
            extractors.push((key.1.to_owned(), value.value()));
        }
    }
    for (qname, id) in &extractors {
        wtxn.open_table(EXTRACTORS_TABLE)?.remove(id)?;
        wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)?
            .remove(&(space_id, qname.as_str()))?;
    }

    let mut versions: Vec<(String, u32)> = Vec::new();
    {
        let table = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
        if let Some(name) = namespace.as_deref() {
            for entry in table.range((name, space_id, 0u32)..=(name, space_id, u32::MAX))? {
                let (key, _) = entry?;
                versions.push((name.to_owned(), key.value().2));
            }
        } else {
            for entry in table.iter()? {
                let (key, _) = entry?;
                let key = key.value();
                if key.1 == space_id {
                    versions.push((key.0.to_owned(), key.2));
                }
            }
        }
    }
    let mut active_names = Vec::new();
    {
        let table = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
        if let Some(name) = namespace.as_deref() {
            if table.get(&(name, space_id))?.is_some() {
                active_names.push(name.to_owned());
            }
        } else {
            for entry in table.iter()? {
                let (key, _) = entry?;
                let key = key.value();
                if key.1 == space_id {
                    active_names.push(key.0.to_owned());
                }
            }
        }
    }
    let declarations = (types.len()
        + coined.len()
        + predicates.len()
        + relation_types.len()
        + extractors.len()
        + versions.len()
        + active_names.len()) as u64;
    {
        let mut table = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
        for (name, version) in versions {
            table.remove(&(name.as_str(), space_id, version))?;
        }
    }
    {
        let mut table = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
        for name in active_names {
            table.remove(&(name.as_str(), space_id))?;
        }
    }
    Ok(declarations)
}

/// Release the space's resident charge and drop its accounting row.
///
/// A namespace's budget carries `charged_bytes` as the sum, and
/// `charged_spaces` as the count, of what its Active spaces hold. Removing a
/// space's rows without releasing its charge leaves the namespace paying for
/// a space that no longer exists, and nothing recomputes the budget on its
/// own: it drifts up until the namespace refuses activations for space it does
/// not hold.
///
/// The release and the row removal are in the purge's own transaction, so they
/// commit together or not at all. A release committed separately can be lost
/// while the rows are already gone, which is the same drift in the other
/// direction.
///
/// A space with no residency row has no charge to release, and a namespace
/// with no budget row has nothing to release against. Neither refuses the
/// purge: a space that was never made resident is erased like any other. A
/// charge of zero bytes releases nothing and gives up no slot, which is the
/// state an eviction already left the space in.
fn release_residency(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<(), SpacePurgeError> {
    let charged =
        residency_get_in_write(wtxn, namespace_id, space_id)?.map_or(0, |row| row.charged_bytes);
    if charged > 0 {
        if let Some(mut budget) = budget_get_in_write(wtxn, namespace_id)?.provisioned() {
            budget.charged_bytes = budget.charged_bytes.saturating_sub(charged);
            budget.charged_spaces = budget.charged_spaces.saturating_sub(1);
            budget_write(wtxn, namespace_id, &budget)?;
        }
    }
    residency_remove(wtxn, namespace_id, space_id)?;
    Ok(())
}

/// Remove the space's session rows, its activity index and its own registry
/// row. The registry row goes last: while it is present the erase is resumable,
/// and once it is gone the space is erased.
fn purge_registry(
    wtxn: &WriteTransaction,
    namespace_id: u32,
    space_id: [u8; 16],
) -> Result<u64, SpacePurgeError> {
    let (low, high) = session_range_bounds(namespace_id, space_id);
    let mut keys = Vec::new();
    {
        let table = wtxn.open_table(SESSIONS_TABLE)?;
        for entry in table.range(low..=high)? {
            keys.push(entry?.0.value());
        }
    }
    let sessions = keys.len() as u64;
    {
        let mut table = wtxn.open_table(SESSIONS_TABLE)?;
        for key in keys {
            table.remove(&key)?;
        }
    }
    let (scope_low, scope_high) = session_scope_range_bounds(namespace_id, space_id);
    purge_range!(wtxn, SESSION_BY_SCOPE_TABLE, scope_low, scope_high);
    wtxn.open_table(SPACES_TABLE)?
        .remove(&space_key(namespace_id, space_id))?;
    Ok(sessions)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::aids::hype::{hype_generation_put, hype_vector_put, HypeGeneration};
    use crate::aids::question::statement_question_put;
    use crate::audit::ops::resolution_audit_write;
    use crate::entity::ops::{entity_put_named, entity_vector_put, normalize_name};
    use crate::entity::review::{enqueue_merge_proposal, update_proposal_status};
    use crate::entity::types::entity_type_intern;
    use crate::extractor::ops::extractor_intern;
    use crate::namespace::namespace_intern_or_get;
    use crate::registry::{create_generation_session, space_create};
    use crate::relation::types::relation_type_intern;
    use crate::schema::predicate::{predicate_intern, predicate_review_record};
    use crate::statement::crud::statement_create;
    use crate::tables::audit::resolution_outcome;
    use crate::tables::edge::{self, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE};
    use crate::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;
    use crate::tables::extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE};
    use crate::tables::fingerprint::fingerprint_key;
    use crate::tables::memory::{
        memory_scope_index_put, space_timeline_key, MemoryMetadata, MEMORIES_BY_SCOPE_TABLE,
    };
    use crate::tables::memory_artifacts::{ArtifactSection, ARTIFACT_SECTIONS_TABLE};
    use crate::tables::merge::{actor_kind, MergeAuditOverflow, MergeRecord};
    use crate::tables::merge_review_queue::proposal_tier;
    use crate::tables::predicate::{PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE};
    use crate::tables::relation::{RelationAttribution, CURRENT_RELATIONS_BY_MEMORY};
    use crate::tables::relation_type::{RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE};
    use crate::tables::residency::{
        budget_get, budget_provision, residency_get, residency_write, BudgetRead, ResidencyRow,
    };
    use crate::tables::schema_version::SchemaVersionRow;
    use crate::tables::scope::{DeclScope, RowScope, TypeScope};
    use crate::tables::vector_pointer::{
        arm_watch, memory_vector_pointer_get, memory_vector_pointer_put, read_watch,
        PlacementReader, SealedUnder, VectorPointer, MEMORY_VECTOR_POINTERS_TABLE,
    };
    use crate::MetadataDb;
    use brain_core::{
        AuditId, Cardinality, EdgeKind, EdgeKindRef, Entity, EntityType, EvidenceEntry,
        EvidenceRef, ExtractorId, MemoryId, MemoryKind, MergeId, NamespaceId, Relation, RelationId,
        RequestId, SessionId, Slot, SpaceId, Statement, StatementKind, StatementObject,
        StatementValue, SubjectRef, VECTOR_DIM,
    };
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{
        EncodePayload, ForgetMode, ForgetPayload, ForgetReason, ReclaimPayload, WalPayload,
    };
    use redb::{ReadableTableMetadata, TableHandle};

    const T0: u64 = 1_700_000_000_000_000_000;

    #[test]
    fn space_purge_removes_only_its_record_frontier() {
        use brain_storage::wal::Lsn;

        let (dir, db) = open_db();
        let path = dir.path().join("m.redb");
        let target_spaces = [
            RowScope::from_bytes(1, [1; 16]),
            RowScope::from_bytes(1, [2; 16]),
            RowScope::from_bytes(1, [3; 16]),
        ];
        let siblings = [
            RowScope::from_bytes(1, [4; 16]),
            RowScope::from_bytes(2, [1; 16]),
        ];
        let observed = |db: &MetadataDb, scope| {
            db.statement_write_txn()
                .unwrap()
                .stage_record_publication(scope, Lsn(3), 0, T0)
                .unwrap()
        };

        for (index, scope) in target_spaces.into_iter().chain(siblings).enumerate() {
            let txn = db.statement_write_txn().unwrap();
            space_create(
                &txn,
                db.space_keys(),
                scope.namespace_id,
                scope.space_id_bytes,
                String::new(),
                T0,
                None,
            )
            .unwrap();
            if index == 1 {
                txn.commit().unwrap();
            } else {
                txn.stage_record_publication(scope, Lsn(1), 0, T0 + 1)
                    .unwrap();
                txn.commit().unwrap();
            }
            if index == 1 || index == 2 {
                db.statement_write_txn()
                    .unwrap()
                    .commit_empty_record_frame(scope, Lsn(2), T0 + 2)
                    .unwrap();
            }
        }

        {
            let txn = db.statement_write_txn().unwrap();
            let scope = target_spaces[2];
            assert!(
                space_purge(
                    &txn,
                    db.aids(),
                    db.space_keys(),
                    None,
                    scope.namespace_id,
                    DeclScope::space("frontier-fixture", scope.space_id_bytes),
                    T0 / 1_000_000,
                )
                .unwrap()
                .existed
            );
        }
        assert_eq!(
            observed(&db, target_spaces[2]),
            T0 + 2,
            "aborted purge retains the clock"
        );

        for scope in target_spaces {
            assert!(purge(&db, scope.namespace_id, scope.space_id_bytes).existed);
            assert!(!purge(&db, scope.namespace_id, scope.space_id_bytes).existed);
        }
        drop(db);

        let reopened = MetadataDb::open(path).unwrap();
        let read = reopened.read_txn().unwrap();
        for scope in target_spaces {
            assert_eq!(
                StatementWriteTransaction::published_record(&read, scope).unwrap(),
                None
            );
            assert_eq!(
                observed(&reopened, scope),
                T0,
                "purged scope has no inherited clock"
            );
        }
        for scope in siblings {
            assert_eq!(
                StatementWriteTransaction::published_record(&read, scope).unwrap(),
                Some((T0 + 1, 1, 0))
            );
            assert_eq!(observed(&reopened, scope), T0 + 1);
        }
    }

    #[test]
    fn scoped_satellites_are_purged_without_their_primary_rows() {
        use crate::tables::forget_undo::{forget_undo_key, outcome, record_kind, ForgetUndoRecord};
        use crate::tables::statement::{evidence_overflow_key, EvidenceOverflow};
        use brain_core::EvidenceOverflowId;

        let (_dir, db) = open_db();
        let doomed = RowScope::from_bytes(7, [8; 16]);
        let sibling = RowScope::from_bytes(7, [9; 16]);
        let stranger = RowScope::from_bytes(8, [8; 16]);
        let boundary = RowScope::from_bytes(u32::MAX, [0xff; 16]);
        let scopes = [doomed, sibling, stranger, boundary];
        let memory = [0xff; 16];
        let dependent = [0xff; 16];
        let undo = ForgetUndoRecord {
            record_kind: record_kind::STATEMENT,
            dropped_memory_id_bytes: memory,
            dropped_source_group_id: 42,
            dropped_confidence_milli: 750,
            dropped_timestamp_unix_nanos: T0,
            dropped_extractor_id: 3,
            prior_confidence: 0.75,
            prior_is_current: 1,
            prior_tombstone_reason: 0,
            prior_overflow_id_bytes: Some(dependent),
            outcome: outcome::EVIDENCE_DROPPED,
            grace_expiry_unix_nanos: T0,
        };
        let entries = vec![EvidenceEntry::from_parts(
            MemoryId::from_be_bytes(memory),
            brain_core::SourceGroup::from_group_id(42),
            0.75,
            T0,
            ExtractorId::from(3),
        )];
        let overflow =
            EvidenceOverflow::from_entries(EvidenceOverflowId::from(dependent), &entries, T0);
        let wtxn = db.write_txn().unwrap();
        let relation = brain_core::RelationId::from([0xfe; 16]);
        let subject = crate::SubjectId::from_bytes(memory);
        for scope in scopes {
            crate::relation_attribute_to_subject(&wtxn, scope, relation, subject).unwrap();
            wtxn.open_table(FORGET_UNDO_LOG_TABLE)
                .unwrap()
                .insert(&forget_undo_key(scope, memory, dependent), &undo)
                .unwrap();
            wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)
                .unwrap()
                .insert(&evidence_overflow_key(scope, dependent), &overflow)
                .unwrap();
        }
        purge_scoped_indexes(&wtxn, doomed.namespace_id, doomed.space_id_bytes).unwrap();
        purge_scoped_indexes(&wtxn, boundary.namespace_id, boundary.space_id_bytes).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let undo_rows = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        let overflow_rows = rtxn.open_table(EVIDENCE_OVERFLOW_TABLE).unwrap();
        for (definition, first, second) in [
            (RELATIONS_BY_SUBJECT_TABLE, memory, relation.to_bytes()),
            (SUBJECTS_BY_RELATION_TABLE, relation.to_bytes(), memory),
        ] {
            let table = rtxn.open_table(definition).unwrap();
            assert_eq!(table.len().unwrap(), 2);
            for scope in scopes {
                assert_eq!(
                    table
                        .get((scope.namespace_id, scope.space_id_bytes, first, second))
                        .unwrap()
                        .is_some(),
                    scope == sibling || scope == stranger,
                );
            }
        }
        assert_eq!(undo_rows.len().unwrap(), 2);
        assert_eq!(overflow_rows.len().unwrap(), 2);
        for scope in [doomed, boundary] {
            assert!(undo_rows
                .get(&forget_undo_key(scope, memory, dependent))
                .unwrap()
                .is_none());
            assert!(overflow_rows
                .get(&evidence_overflow_key(scope, dependent))
                .unwrap()
                .is_none());
        }
        for scope in [sibling, stranger] {
            assert_eq!(
                undo_rows
                    .get(&forget_undo_key(scope, memory, dependent))
                    .unwrap()
                    .unwrap()
                    .value(),
                undo
            );
            assert_eq!(
                overflow_rows
                    .get(&evidence_overflow_key(scope, dependent))
                    .unwrap()
                    .unwrap()
                    .value(),
                overflow
            );
        }
    }

    #[test]
    fn scoped_satellites_are_purged_without_their_primary_rows_refuses_forward_only_store() {
        let (_dir, db) = open_db();
        let txn = db.write_txn().unwrap();
        let sibling = RowScope::from_bytes(7, [9; 16]);
        let key = (
            sibling.namespace_id,
            sibling.space_id_bytes,
            [1; 16],
            [2; 16],
        );
        txn.open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .insert(key, ())
            .unwrap();

        let graph_key = (sibling.namespace_id, [8; 16], [3; 16], [2; 16]);
        txn.open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .insert(graph_key, ())
            .unwrap();
        txn.commit().unwrap();

        let txn = db.write_txn().unwrap();
        assert!(matches!(
            purge_scoped_indexes(&txn, sibling.namespace_id, [8; 16]),
            Err(SpacePurgeError::Table(redb::TableError::TableDoesNotExist(name)))
                if name == SUBJECTS_BY_RELATION_TABLE.name()
        ));
        assert!(txn
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .get(graph_key)
            .unwrap()
            .is_some());
        txn.abort().unwrap();

        let read = db.read_txn().unwrap();
        assert!(matches!(
            read.open_table(SUBJECTS_BY_RELATION_TABLE),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
        assert!(read
            .open_table(RELATIONS_BY_SUBJECT_TABLE)
            .unwrap()
            .get(key)
            .unwrap()
            .is_some());
        assert!(read
            .open_table(RELATION_BY_EVIDENCE_TABLE)
            .unwrap()
            .get(graph_key)
            .unwrap()
            .is_some());
    }

    /// Everything one seeded space owns, so a test can name the rows it
    /// expects to be gone.
    struct Seeded {
        namespace_id: u32,
        space: [u8; 16],
        memories: Vec<[u8; 16]>,
        entities: Vec<[u8; 16]>,
        statements: Vec<[u8; 16]>,
        relations: Vec<[u8; 16]>,
        entity_type: u32,
        predicate: u32,
        relation_type: u32,
        extractor: u32,
        resolution_audit: [u8; 16],
        merge_id: [u8; 16],
        proposal_id: [u8; 16],
        resolved_proposal_id: [u8; 16],
        coined_qname: String,
    }

    /// A fixture store with key material attached.
    ///
    /// Every per-memory payload is sealed, so a store with no key source
    /// writes none — which is the state to be in, and the wrong state for a
    /// purge fixture whose whole subject is rows that exist. The memories
    /// these tests replay name no subject, so their payloads go under the
    /// space-level payload key (§3c).
    fn open_db() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().expect("tempdir");
        let db = MetadataDb::open(dir.path().join("m.redb"))
            .expect("open")
            .with_entity_keys(std::sync::Arc::new(
                crate::tables::entity_mention::fixture_entity_keys(),
            ))
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ))
            // The aid cache is a sibling file, attached by whoever opened the
            // store. A purge must reach it: the aid vectors are plaintext, and
            // a purge destroys the space key before releasing anything, so an
            // aid left behind would be readable content under a destroyed key.
            .with_aids(std::sync::Arc::new(
                crate::AidsCache::open(dir.path().join(crate::AIDS_CACHE_FILE)).expect("aids"),
            ));
        (dir, db)
    }

    /// The aid cache attached to a test store. Every test here opens one.
    fn aids(db: &MetadataDb) -> &crate::AidsCache {
        db.aids().expect("the fixture attaches an aid cache")
    }

    /// One memory's text, opened the way a read opens it.
    fn read_text(db: &MetadataDb, id: MemoryId) -> Option<String> {
        let rtxn = db.read_txn().expect("read txn");
        let row = rtxn
            .open_table(crate::tables::memory::MEMORIES_TABLE)
            .expect("memories")
            .get(&id.to_be_bytes())
            .expect("memory get")?
            .value();
        crate::TextReader::open(
            &rtxn,
            db.subject_keys(RowScope::from_bytes(row.namespace_id, row.space_id_bytes))
                .as_deref()
                .map(|keys| keys as _),
            RowScope::from_bytes(row.namespace_id, row.space_id_bytes),
        )
        .expect("text reader")
        .get_string_of_row(&row)
        .expect("text opens")
    }

    fn vector() -> [f32; VECTOR_DIM] {
        [0.25; VECTOR_DIM]
    }

    /// A request id distinct per `(kind, slot)`, so two replayed records never
    /// collide in the idempotency cache.
    fn request_id(kind: u8, slot: u64) -> RequestId {
        let mut bytes = [0u8; 16];
        bytes[7] = kind;
        bytes[8..16].copy_from_slice(&slot.to_be_bytes());
        RequestId::from(bytes)
    }

    /// Seed an encoded and tombstoned memory in a shared purge fixture.
    /// The encode's registry touch provisions its exact space.
    fn seed_forgotten_memory(
        db: &mut MetadataDb,
        namespace_id: u32,
        space: SpaceId,
        mode: ForgetMode,
        slot: u64,
        text: &str,
    ) -> MemoryId {
        let id = MemoryId::pack(namespace_id, slot, 1);
        // The record carries its text SEALED, because the encode path seals
        // before it appends and the recovery sink copies the ciphertext in
        // rather than re-sealing it. This memory names no subject, so the
        // seal is under the space-level payload key — which is the key a
        // purge destroys, and the reason this fixture is the right shape for
        // a purge test.
        let sealed = crate::recovery::memory::seal_encode_payloads(
            db.subject_keys(crate::tables::scope::RowScope::new(
                NamespaceId::from(namespace_id),
                space,
            ))
            .as_deref()
            .map(|keys| keys as _),
            crate::tables::scope::RowScope::new(NamespaceId::from(namespace_id), space),
            id,
            None,
            text,
            &[],
        )
        .expect("the fixture store holds the space-level payload key");
        let encode = EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id: id,
            request_id: request_id(1, slot),
            space_id: space,
            namespace_id: NamespaceId::from(namespace_id),
            session_id: SessionId(1),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAA; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: [0u8; 32],
            response_payload: Vec::new(),
            content_hash: None,
            created_at_unix_nanos: T0,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
        };
        MetadataSink::apply(db, slot * 2, T0, &WalPayload::Encode(encode)).unwrap();
        let forget = ForgetPayload {
            memory_id: id,
            request_id: request_id(2, slot),
            space_id: space,
            namespace_id: NamespaceId::from(namespace_id),
            mode,
            reason: ForgetReason::ClientRequest,
        };
        let txn = db.write_txn().unwrap();
        db.forget_memory_in_txn(&txn, slot * 2 + 1, T0 + 1, &forget)
            .unwrap();
        txn.commit().unwrap();
        id
    }

    /// Provision one space and fill it with a row in every table a space
    /// erase must reach: memories with their text, vector, artifact, queue
    /// and HyPE rows; entities with aliases and a stored vector; a statement
    /// created directly with NO evidence link; a relation; a memory-anchored
    /// edge; sessions; and a space-scoped declaration.
    fn seed(db: &MetadataDb, namespace: &str, space_string: &str) -> Seeded {
        let wtxn = db.statement_write_txn().expect("write txn");
        let namespace_id = namespace_intern_or_get(&wtxn, namespace, T0)
            .expect("intern namespace")
            .raw();
        let space_id = SpaceId::derive_from_string(namespace, space_string);
        let space: [u8; 16] = space_id.into();
        let scope = RowScope::from_bytes(namespace_id, space);
        let space_keys = db.space_keys();
        space_create(
            &wtxn,
            space_keys,
            namespace_id,
            space,
            space_string.into(),
            T0,
            None,
        )
        .expect("space create");
        create_generation_session(&wtxn, scope, 1, T0, None).expect("session 1");
        create_generation_session(&wtxn, scope, 2, T0 + 1, None).expect("session 2");

        // Memories, with every derived row a memory owns.
        let mut memories = Vec::new();
        // The slot run is derived from the space so two spaces in one
        // namespace never collide on a memory id.
        let slot_base = u64::from(u32::from_be_bytes([space[0], space[1], space[2], space[3]]));
        for (index, text) in [(0u8, "the first memory"), (1u8, "the second memory")] {
            let id = brain_core::MemoryId::pack(namespace_id, slot_base + u64::from(index), 1);
            let bytes = id.to_be_bytes();
            let hash = [index; 32];
            let row = MemoryMetadata::new_active(
                id,
                brain_core::NamespaceId::from(namespace_id),
                space_id,
                SessionId(1),
                slot_base + u64::from(index),
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0xAB; 16],
                0.5,
                text.len() as u32,
                T0,
            )
            .with_content_hash(hash);
            crate::tables::session::ordinal_fixture::insert(
                &wtxn,
                crate::tables::session::session_key(namespace_id, space, 1),
                (u64::from(index) + 1, bytes),
            );
            wtxn.open_table(MEMORIES_TABLE)
                .expect("memories")
                .insert(&bytes, &row)
                .expect("memory row");
            let lifecycle_state = [
                crate::space_stats::MemoryLifecycleState::Superseded,
                crate::space_stats::MemoryLifecycleState::Forgotten,
            ][usize::from(index)];
            crate::space_stats::lifecycle_purge_fixture::insert(
                &wtxn,
                scope,
                lifecycle_state,
                id,
                T0,
            )
            .expect("lifecycle rows");
            wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .expect("timeline")
                .insert(
                    space_timeline_key(namespace_id, space, T0, 1, bytes).as_slice(),
                    &(),
                )
                .expect("timeline row");
            memory_scope_index_put(&wtxn, namespace_id, space, bytes).expect("memory scope row");
            // All three per-memory payloads, sealed against the row just
            // written: the row's subject column is what picks the key.
            {
                use crate::tables::memory_payload as payload;
                let keying = payload::keying_of_row_in_write(&wtxn, MemoryId::from_be_bytes(bytes))
                    .expect("keying");
                let keys = db.subject_keys(scope);
                let keys = keys
                    .as_deref()
                    .map(|keys| keys as &dyn crate::SubjectDataKeys);
                let id = MemoryId::from_be_bytes(bytes);
                payload::put_text_keyed(&wtxn, keys, &keying, id, text.as_bytes())
                    .expect("text row");
                crate::memory_frames::append_memory_frame(db, &wtxn, id, &[0.0; VECTOR_DIM])
                    .expect("vector row");
                payload::put_artifacts_keyed(
                    &wtxn,
                    keys,
                    &keying,
                    id,
                    payload::ArtifactBundle::default(),
                )
                .expect("artifact row");
                crate::tables::memory_source::put_memory_source(
                    &wtxn,
                    keys,
                    scope,
                    id,
                    &brain_protocol::ops::memory::MemorySourceWire {
                        client_request_id: None,
                        key_id: Some([0x47; 16]),
                    },
                )
                .expect("source row");
            }
            wtxn.open_table(EXTRACTION_QUEUE_TABLE)
                .expect("queue")
                .insert(&bytes, &T0)
                .expect("queue row");
            wtxn.open_table(FINGERPRINTS_TABLE)
                .expect("fingerprints")
                .insert(
                    &fingerprint_key(space_id, None, &hash),
                    &crate::tables::fingerprint::FingerprintEntry {
                        memory_id_bytes: bytes,
                        inserted_at_unix_nanos: T0,
                    },
                )
                .expect("fingerprint row");
            {
                let aid_wtxn = aids(db).write_txn().expect("aid write txn");
                hype_vector_put(&aid_wtxn, id, 2, 0, &vector()).expect("hype vector");
                if index == 0 {
                    use crate::aids::tables::{
                        HYPE_QUESTION_KEY_BYTES, HYPE_QUESTION_VECTORS_TABLE, HYPE_VECTOR_BYTES,
                    };

                    let mut older = [0u8; HYPE_QUESTION_KEY_BYTES];
                    older[..16].copy_from_slice(&bytes);
                    older[16..24].copy_from_slice(&1u64.to_be_bytes());
                    aid_wtxn
                        .inner()
                        .open_table(HYPE_QUESTION_VECTORS_TABLE)
                        .expect("hype table")
                        .insert(older.as_slice(), &[0u8; HYPE_VECTOR_BYTES])
                        .expect("older hype vector");
                }
                hype_generation_put(&aid_wtxn, id, HypeGeneration::current([index; 32]))
                    .expect("hype generation");
                aid_wtxn.commit().expect("aid commit");
            }
            memories.push(bytes);
        }

        // A space-scoped entity type declaration.
        let entity_type = entity_type_intern(
            &wtxn,
            TypeScope::space(namespace_id, space),
            "Widget",
            Vec::new(),
            T0,
        )
        .expect("entity type")
        .raw();

        let space_predicate = predicate_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "space_owns",
            Some(StatementKind::Fact),
            0,
            0,
            "",
            false,
            T0,
        )
        .expect("space predicate")
        .raw();
        let space_relation_type = relation_type_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "space_links",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            T0,
        )
        .expect("space relation type")
        .raw();
        let space_extractor = extractor_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "space_reader",
            brain_core::ExtractorKind::Pattern,
            1,
            Vec::new(),
            T0,
        )
        .expect("space extractor")
        .raw();

        // A schema version owned by this space.
        let schema_row = SchemaVersionRow {
            namespace: namespace.into(),
            version: 1,
            uploaded_at_unix_nanos: T0,
            source: b"{}".to_vec(),
            source_text: None,
        };
        wtxn.open_table(SCHEMA_VERSIONS_TABLE)
            .expect("schema versions")
            .insert(&(namespace, space, 1u32), &schema_row)
            .expect("schema version row");
        wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)
            .expect("schema active")
            .insert(&(namespace, space), &1u32)
            .expect("schema active row");

        // Entities, created directly, with an alias so the alias and trigram
        // indexes carry rows too.
        let mut entities = Vec::new();
        for name in ["Ada Lovelace", "Alan Turing"] {
            let id = brain_core::EntityId::new();
            let entity = Entity::new_active(
                id,
                EntityType::PERSON_ID,
                name.to_string(),
                normalize_name(name),
                T0,
            );
            entity_put_named(
                &wtxn,
                &crate::tables::entity_mention::fixture_entity_keys(),
                scope,
                &entity,
                Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
                SessionId(1),
                brain_core::MemoryId::from_raw(1),
                0,
            )
            .expect("entity put");
            // A second mention, spelled differently, so the alias-tag
            // index has a row of the space's own for the purge to remove.
            crate::entity::ops::entity_mention_record(
                &wtxn,
                &crate::tables::entity_mention::fixture_entity_keys(),
                id,
                &crate::entity::ops::MentionWrite::named(
                    crate::tables::entity_mention::FIXTURE_SUBJECT,
                    SessionId(1),
                    brain_core::MemoryId::from_raw(2),
                    1,
                    format!("{name} the pioneer"),
                ),
            )
            .expect("entity alias mention");
            entity_vector_put(&wtxn, id, &vector()).expect("entity vector");
            entities.push(id.to_bytes());
        }
        let subject = brain_core::EntityId::from(entities[0]);
        let object = brain_core::EntityId::from(entities[1]);

        // Two class tags per entity, and one tag a soft FORGET journaled.
        {
            let mut tags =
                crate::tables::entity_class::ClassTagWriter::open(&wtxn).expect("class tag writer");
            for entity in &entities {
                for class in [7u32, 8] {
                    tags.tag(
                        scope,
                        brain_core::EntityId::from(*entity),
                        brain_core::EntityTypeId::from(class),
                    )
                    .expect("class tag");
                }
            }
            drop(tags);
            wtxn.open_table(crate::space_forget_cascade::FORGOTTEN_CLASS_TAGS_TABLE)
                .expect("forgotten class tags")
                .insert(&(namespace_id, space, [0x0F; 16], entities[0], 9), &())
                .expect("forgotten class tag");
        }

        // A statement created directly: no evidence link, so nothing could
        // reach it from a memory.
        let predicate = predicate_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "admires",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            T0,
        )
        .expect("predicate");
        let statement = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("the analytical engine".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        );
        let statement_id =
            statement_create(&wtxn, scope, SessionId(1), &statement, T0).expect("statement create");
        {
            let aid_wtxn = aids(db).write_txn().expect("aid write txn");
            statement_question_put(&aid_wtxn, statement_id, 0, Slot::Object, &vector())
                .expect("statement question");
            aid_wtxn.commit().expect("aid commit");
        }

        // A statement whose object is an entity, so the object-side index
        // carries a row.
        let about_predicate = predicate_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "worked_with",
            Some(StatementKind::Fact),
            1,
            1,
            "",
            false,
            T0,
        )
        .expect("object predicate");
        let entity_object = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            about_predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        );
        let entity_object_id = statement_create(&wtxn, scope, SessionId(1), &entity_object, T0)
            .expect("entity-object statement");

        // A statement extracted from a memory, so the reverse-evidence index
        // carries a row alongside the directly-created ones.
        let extracted_predicate = predicate_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "recalled",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            T0,
        )
        .expect("evidence predicate");
        let mut extracted = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            extracted_predicate,
            StatementObject::Value(StatementValue::Text("the engine notes".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.8,
            EvidenceRef::Inline(Box::new(smallvec::smallvec![EvidenceEntry {
                memory_id: MemoryId::from_be_bytes(memories[0]),
                source_group: brain_core::SourceGroup::from_group_id(1),
                confidence_milli: 900,
                timestamp_unix_nanos: T0,
                extractor_id: ExtractorId::from(0),
            }])),
            ExtractorId::from(0),
            T0,
            1,
        );
        // Stated by its subject, so the stating index carries a row.
        extracted.stated_by = Some(subject);
        let extracted_id = crate::statement::statement_create_ordered(
            &wtxn,
            scope,
            SessionId(1),
            &extracted,
            crate::statement::CellOrder::Origin {
                claim: brain_core::derivation_order::OriginKey::new(1)
                    .expect("origin")
                    .claim(0),
                at_unix_nanos: T0,
                citations: &[],
            },
        )
        .expect("evidence statement")
        .stored_id(extracted.id);

        // An Event statement, so the event-time index carries a row.
        let event_predicate = predicate_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "met",
            Some(StatementKind::Event),
            2,
            1,
            "",
            false,
            T0,
        )
        .expect("event predicate");
        let mut event = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(subject),
            event_predicate,
            StatementObject::Value(StatementValue::Text("at the exhibition".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::from(0),
            T0,
            1,
        );
        event.event_at_unix_nanos = Some(T0);
        event.occurred = i64::try_from(T0)
            .ok()
            .and_then(|at| brain_core::OccurredTime::new(at, None, false));
        let event_id =
            statement_create(&wtxn, scope, SessionId(1), &event, T0).expect("event statement");

        // A relation, which writes the edge rows at both endpoints.
        let relation_type = relation_type_intern(
            &wtxn,
            DeclScope::space(namespace, space),
            "collaborated_with",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            T0,
        )
        .expect("relation type");
        let relation = Relation::new_root(
            RelationId::new(),
            relation_type,
            subject,
            object,
            0.9,
            vec![MemoryId::from_be_bytes(memories[0])],
            ExtractorId::from(0),
            T0,
            false,
        );
        let (relation_id, _) = crate::relation::ops::relation_create_ordered(
            &wtxn,
            scope,
            &RelationAttribution::Unattributed,
            SessionId(1),
            &relation,
            crate::relation::RelationOrder::Origin {
                claim: brain_core::derivation_order::OriginKey::new(1)
                    .expect("origin")
                    .claim(0),
                at_unix_nanos: T0,
            },
        )
        .expect("relation create");

        // A kind the subject's derivation gave it, so the kind votes carry a
        // row.
        crate::entity::ops::entity_record_kind_evidence(
            &wtxn,
            subject,
            &brain_core::EntityKind::new(brain_core::EntityKind::PERSON).expect("kind"),
            Some((
                brain_core::derivation_order::OriginKey::new(1).expect("origin"),
                MemoryId::from_be_bytes(memories[0]),
            )),
        )
        .expect("kind vote");

        // A memory-anchored edge, so the purge must reach edges from a memory
        // node as well as from an entity node.
        {
            let mut edges = wtxn.open_table(EDGES_TABLE).expect("edges");
            let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).expect("edges reverse");
            edge::link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(MemoryId::from_be_bytes(memories[0])),
                EdgeKindRef::Mentions,
                NodeRef::Entity(subject),
                edge::zero_disambiguator(),
                &EdgeData::new(1.0, 0, 0, T0),
            )
            .expect("mention edge");
            edge::link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(MemoryId::from_be_bytes(memories[0])),
                EdgeKindRef::Builtin(EdgeKind::Caused),
                NodeRef::Memory(MemoryId::from_be_bytes(memories[1])),
                edge::zero_disambiguator(),
                &EdgeData::new(1.0, 0, 0, T0),
            )
            .expect("caused edge");
        }

        // Each of the three ids below is the highest its type can hold, so
        // the erase's range over that table is driven to its upper bound: a
        // range that stopped short of it would leave these rows behind.
        let resolution_audit_id = AuditId::from_bytes([0xFFu8; 16]);
        let mut resolution = crate::tables::audit::ResolutionAudit::new(
            resolution_audit_id,
            brain_core::EntityType::PERSON_ID.raw(),
            resolution_outcome::CREATED,
            1.0,
            T0,
        );
        resolution.resolved_entity_bytes = Some(entities[0]);
        resolution_audit_write(&wtxn, scope, &resolution).expect("resolution audit");

        let merge_id = MergeId::from_bytes([0xFFu8; 16]);
        let mut merge = MergeRecord::new(
            merge_id,
            EntityId::from(entities[0]),
            EntityId::from(entities[1]),
            T0,
            T0 + 1,
            0.75,
            format!("{space_string} merge"),
            actor_kind::SYSTEM,
            [0u8; 16],
        );
        merge.reason = format!("{space_string} merge of a duplicate");
        wtxn.open_table(MERGE_LOG_TABLE)
            .expect("merge log")
            .insert(&(namespace_id, space, T0, merge_id.to_bytes()), &merge)
            .expect("merge row");
        wtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE)
            .expect("active merge index")
            .insert(
                &(namespace_id, space, entities[1]),
                &(T0, merge_id.to_bytes()),
            )
            .expect("active merge row");
        wtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW)
            .expect("merge overflow")
            .insert(
                &(namespace_id, space, merge_id.to_bytes(), 0u32),
                &MergeAuditOverflow {
                    rerouted_statement_ids: vec![statement_id.to_bytes()],
                    rerouted_relation_ids: vec![relation_id.to_bytes()],
                },
            )
            .expect("merge overflow row");
        wtxn.open_table(ENTITY_MERGED_FROM_TABLE)
            .expect("merged-from")
            .insert(&(namespace_id, space, entities[0], [0xFFu8; 16]), &T0)
            .expect("merged-from row");

        let proposal_id = MergeId::new();
        enqueue_merge_proposal(
            &wtxn,
            scope,
            proposal_id,
            EntityId::from(entities[0]),
            EntityId::from(entities[1]),
            0.75,
            proposal_tier::EMBEDDING,
            T0,
        )
        .expect("merge proposal");

        // A proposal already resolved, so the by-status index carries this
        // space's rows under a terminal status as well as under Pending.
        let resolved_proposal_id = MergeId::from_bytes([0xFFu8; 16]);
        enqueue_merge_proposal(
            &wtxn,
            scope,
            resolved_proposal_id,
            EntityId::from(entities[1]),
            EntityId::from(entities[0]),
            0.72,
            proposal_tier::EMBEDDING,
            T0,
        )
        .expect("resolved proposal");
        update_proposal_status(
            &wtxn,
            scope,
            resolved_proposal_id,
            proposal_status::REJECTED,
            0.5,
            T0 + 1,
        )
        .expect("resolve proposal");
        let coined_qname = format!("{namespace}:{space_string}_coined");
        predicate_review_record(&wtxn, space, &coined_qname).expect("predicate review");

        wtxn.commit().expect("commit seed");
        Seeded {
            namespace_id,
            space,
            memories,
            entities,
            statements: vec![
                statement_id.to_bytes(),
                entity_object_id.to_bytes(),
                extracted_id.to_bytes(),
                event_id.to_bytes(),
            ],
            relations: vec![relation_id.to_bytes()],
            entity_type,
            predicate: space_predicate,
            relation_type: space_relation_type,
            extractor: space_extractor,
            resolution_audit: resolution_audit_id.to_bytes(),
            merge_id: merge_id.to_bytes(),
            proposal_id: proposal_id.to_bytes(),
            resolved_proposal_id: resolved_proposal_id.to_bytes(),
            coined_qname,
        }
    }

    #[test]
    fn purge_removes_only_the_exact_spaces_stable_mentions_and_citations() {
        use crate::tables::entity_mention::EntityFacetReader;

        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "mentions-doomed");
        let sibling = seed(&db, "acme", "mentions-sibling");

        let members = |seeded: &Seeded| {
            let scope = RowScope::from_bytes(seeded.namespace_id, seeded.space);
            let txn = db.read_txn().expect("read txn");
            let facet =
                EntityFacetReader::open(&txn, scope, EntityId::from(seeded.entities[0])).unwrap();
            let rows = facet
                .members_after(None)
                .unwrap()
                .collect::<Result<Vec<_>, _>>()
                .unwrap();
            assert_eq!(facet.total().unwrap(), rows.len() as u64);
            rows
        };
        let count_scope = |namespace_id: u32, space: [u8; 16]| {
            let rtxn = db.read_txn().expect("read txn");
            let stable = rtxn
                .open_table(ENTITY_MENTIONS_TABLE)
                .expect("stable mentions")
                .range(
                    (namespace_id, space, [0; 16], 0, [0; 16])
                        ..=(namespace_id, space, [0xFF; 16], u64::MAX, [0xFF; 16]),
                )
                .expect("stable mention range")
                .count();
            let citations = rtxn
                .open_table(ENTITY_MENTION_CITATIONS_TABLE)
                .expect("mention citations")
                .range(
                    (namespace_id, space, [0; 16], 0, [0; 16], [0; 16])
                        ..=(
                            namespace_id,
                            space,
                            [0xFF; 16],
                            u64::MAX,
                            [0xFF; 16],
                            [0xFF; 16],
                        ),
                )
                .expect("citation range")
                .count();
            let by_subject = rtxn
                .open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)
                .expect("mention subject index")
                .range(
                    (namespace_id, space, [0; 16], [0; 16], 0, [0; 16])
                        ..=(
                            namespace_id,
                            space,
                            [0xFF; 16],
                            [0xFF; 16],
                            u64::MAX,
                            [0xFF; 16],
                        ),
                )
                .expect("subject mention range")
                .count();
            let by_memory = rtxn
                .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
                .expect("mention memory index")
                .range(
                    (namespace_id, space, [0; 16], [0; 16], 0, [0; 16])
                        ..=(
                            namespace_id,
                            space,
                            [0xFF; 16],
                            [0xFF; 16],
                            u64::MAX,
                            [0xFF; 16],
                        ),
                )
                .expect("memory mention range")
                .count();
            let by_session = rtxn
                .open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)
                .expect("mention session index")
                .range(
                    (namespace_id, space, 0, [0; 16], 0, [0; 16], [0; 16])
                        ..=(
                            namespace_id,
                            space,
                            u64::MAX,
                            [0xFF; 16],
                            u64::MAX,
                            [0xFF; 16],
                            [0xFF; 16],
                        ),
                )
                .expect("session mention range")
                .count();
            [stable, citations, by_subject, by_memory, by_session]
        };

        assert!(count_scope(doomed.namespace_id, doomed.space)
            .iter()
            .all(|count| *count > 0));
        assert!(count_scope(sibling.namespace_id, sibling.space)
            .iter()
            .all(|count| *count > 0));

        assert!(!members(&doomed).is_empty());
        let sibling_members = members(&sibling);
        assert!(!sibling_members.is_empty());
        purge(&db, doomed.namespace_id, doomed.space);

        assert!(members(&doomed).is_empty());
        assert_eq!(members(&sibling), sibling_members);
        assert_eq!(count_scope(doomed.namespace_id, doomed.space), [0; 5]);
        assert!(count_scope(sibling.namespace_id, sibling.space)
            .iter()
            .all(|count| *count > 0));
    }

    fn purge(db: &MetadataDb, namespace_id: u32, space: [u8; 16]) -> SpacePurgeReport {
        let directory = tempfile::tempdir().expect("credential directory");
        let mut credentials = LlmCredentialDb::open(directory.path().join("llm_credentials.redb"))
            .expect("credential store");
        let wtxn = db.statement_write_txn().expect("write txn");
        let report = space_purge(
            &wtxn,
            db.aids(),
            db.space_keys(),
            Some(&mut credentials),
            namespace_id,
            DeclScope::space("purge-fixture", space),
            T0 / 1_000_000,
        )
        .expect("purge");
        wtxn.commit().expect("commit purge");
        report
    }

    #[cfg(target_os = "linux")]
    fn seed_counted_purge(
        db: &MetadataDb,
        doomed: RowScope,
        sibling: RowScope,
        owner: Option<([u8; 16], usize)>,
    ) {
        use crate::db::SPACE_RECORDS_OWNER_TABLE;
        use crate::tables::edge::ScopedEdgeWriter;
        let ns = doomed.namespace_id;
        let memory = |slot| MemoryId::pack(ns, slot, 1);
        let node = |slot| NodeRef::Memory(memory(slot));
        let kind = EdgeKindRef::Builtin(EdgeKind::Caused);
        let data = EdgeData::new(1.0, 0, 0, T0);
        let wtxn = db.write_txn().expect("write txn");
        for (scope, slots) in [(doomed, 1..=5), (sibling, 6..=10)] {
            let space = scope.space_id_bytes;
            space_create(&wtxn, db.space_keys(), ns, space, "s".into(), T0, None)
                .expect("create space");
            for slot in slots {
                let row = MemoryMetadata::new_active(
                    memory(slot),
                    NamespaceId::from(ns),
                    scope.space(),
                    SessionId(4),
                    slot,
                    1,
                    None,
                    brain_core::TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    0,
                    T0,
                );
                wtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(&row.memory_id_bytes, &row)
                    .unwrap();
                memory_scope_index_put(&wtxn, ns, space, row.memory_id_bytes).unwrap();
            }
        }
        {
            let mut owners = wtxn.open_table(SPACE_RECORDS_OWNER_TABLE).unwrap();
            if let Some((owner_space, owner_length)) = owner {
                let mut row = [5; 65];
                row[..16].copy_from_slice(&[3; 16]);
                row[16..32].copy_from_slice(&owner_space);
                row[32..48].copy_from_slice(&[4; 16]);
                owners.insert("generation", &row[..owner_length]).unwrap();
            }
        }

        for (scope, from, to) in [(doomed, 1, 2), (sibling, 6, 7)] {
            ScopedEdgeWriter::new(&wtxn, scope, counted_purge_identity(scope))
                .unwrap()
                .link(
                    node(from),
                    kind,
                    node(to),
                    edge::zero_disambiguator(),
                    &data,
                )
                .expect("counted edge");
        }
        edge::link(
            &mut wtxn.open_table(EDGES_TABLE).unwrap(),
            &mut wtxn.open_table(EDGES_REVERSE_TABLE).unwrap(),
            node(3),
            kind,
            node(4),
            edge::zero_disambiguator(),
            &data,
        )
        .expect("uncounted edge");
        wtxn.commit().expect("commit seed");
    }

    #[cfg(target_os = "linux")]
    fn counted_purge_identity(scope: RowScope) -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([3; 16]),
            scope.space(),
            uuid::Uuid::from_bytes([4; 16]),
        )
        .expect("space identity")
    }

    #[cfg(target_os = "linux")]
    fn counted_purge_counts(db: &MetadataDb, scope: RowScope, slot: u64) -> crate::MemoryCounts {
        let rtxn = db.read_txn().unwrap();
        let identity = counted_purge_identity(scope);
        let memory = MemoryId::pack(scope.namespace_id, slot, 1);
        crate::read_memory_counts(&rtxn, scope, identity, identity, memory).unwrap()
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_space_purge() {
        use crate::MemoryCounts;

        let (_dir, db) = open_db();
        let ns = 10;
        let doomed = RowScope::from_bytes(ns, [1; 16]);
        let sibling = RowScope::from_bytes(ns, [2; 16]);
        seed_counted_purge(&db, doomed, sibling, Some((doomed.space_id_bytes, 64)));

        let counts = |scope, slot| counted_purge_counts(&db, scope, slot);
        assert_eq!(counts(doomed, 1).links_out(), 1);
        assert_eq!(counts(doomed, 2).links_in(), 1);
        assert_eq!(counts(doomed, 3), MemoryCounts::default());
        assert_eq!(counts(doomed, 4), MemoryCounts::default());
        let sibling_before = (counts(sibling, 6), counts(sibling, 7));
        assert_eq!(sibling_before.0.links_out(), 1);
        assert_eq!(sibling_before.1.links_in(), 1);

        assert_eq!(purge(&db, ns, doomed.space_id_bytes).memories, 5);

        for slot in 1..=5 {
            assert_eq!(counts(doomed, slot), MemoryCounts::default());
        }
        assert_eq!((counts(sibling, 6), counts(sibling, 7)), sibling_before);
        let rtxn = db.read_txn().unwrap();
        for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
            assert_eq!(rtxn.open_table(definition).unwrap().len().unwrap(), 1);
        }
    }

    #[cfg(target_os = "linux")]
    fn assert_counted_purge_refuses(owner: Option<([u8; 16], usize)>) {
        let (_dir, db) = open_db();
        let ns = 10;
        let doomed = RowScope::from_bytes(ns, [1; 16]);
        let sibling = RowScope::from_bytes(ns, [2; 16]);
        seed_counted_purge(&db, doomed, sibling, owner);

        let (namespace, space) = crate::registry::keys::keystore_names(doomed);
        assert!(db.space_keys().holds_space_key(&namespace, &space));
        let wtxn = db.statement_write_txn().expect("write txn");
        let result = space_purge(
            &wtxn,
            db.aids(),
            db.space_keys(),
            None,
            ns,
            DeclScope::space("purge-fixture", doomed.space_id_bytes),
            T0 / 1_000_000,
        );
        assert!(result.is_err(), "purge accepted an invalid records owner");
        assert!(
            db.space_keys().holds_space_key(&namespace, &space),
            "refused purge destroyed the space key",
        );

        // The refusal must leave the transaction unchanged.
        wtxn.commit().expect("commit refused purge in fixture");
        let rtxn = db.read_txn().unwrap();
        let spaces = rtxn.open_table(SPACES_TABLE).unwrap();
        assert!(spaces
            .get(&space_key(ns, doomed.space_id_bytes))
            .unwrap()
            .is_some());
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        for slot in 1..=5 {
            let id = MemoryId::pack(ns, slot, 1);
            assert!(memories.get(&id.to_be_bytes()).unwrap().is_some());
        }
        for definition in [EDGES_TABLE, EDGES_REVERSE_TABLE] {
            assert_eq!(rtxn.open_table(definition).unwrap().len().unwrap(), 3);
        }
        assert_eq!(counted_purge_counts(&db, doomed, 1).links_out(), 1);
        assert_eq!(counted_purge_counts(&db, doomed, 2).links_in(), 1);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_space_purge_wrong_owner_refuses() {
        assert_counted_purge_refuses(Some(([2; 16], 64)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_space_purge_bad_owner_refuses() {
        assert_counted_purge_refuses(Some(([1; 16], 65)));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn memories_count_links_space_purge_missing_owner_refuses() {
        assert_counted_purge_refuses(None);
    }

    #[test]
    fn purge_drops_space_stats() {
        use crate::space_stats::{
            record_transition, SpaceStatsHeader, StatsBudget, StatsImage, SPACE_STATS_TABLE,
        };

        let (_dir, db) = open_db();
        let ns = 10;
        let (doomed, sibling) = ([1; 16], [2; 16]);
        let wtxn = db.write_txn().expect("write txn");
        for (slot, space) in [(1, doomed), (2, sibling)] {
            space_create(&wtxn, db.space_keys(), ns, space, "s".into(), T0, None)
                .expect("create space");
            let row = MemoryMetadata::new_active(
                MemoryId::pack(ns, slot, 1),
                NamespaceId::from(ns),
                SpaceId::from(space),
                SessionId(4),
                slot,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                T0,
            );
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&row.memory_id_bytes, &row)
                .unwrap();
            memory_scope_index_put(&wtxn, ns, space, row.memory_id_bytes).unwrap();
            let header_key = (ns, space, 0xff, 0, 0);
            let header = SpaceStatsHeader::ready(Default::default());
            wtxn.open_table(SPACE_STATS_TABLE)
                .unwrap()
                .insert(header_key, header.encode_for(&header_key).as_slice())
                .expect("publish stats header");
            record_transition(
                &wtxn,
                &StatsBudget::PER_SPACE,
                None,
                Some(StatsImage::of(&row)),
            )
            .expect("write stats rows");
        }
        wtxn.commit().expect("commit seed");

        let stats_rows = |space| {
            let rtxn = db.read_txn().expect("read txn");
            let stats = rtxn.open_table(SPACE_STATS_TABLE).unwrap();
            stats
                .range((ns, space, 0, 0, 0)..=(ns, space, u8::MAX, u64::MAX, u32::MAX))
                .unwrap()
                .map(|entry| {
                    let (key, value) = entry.unwrap();
                    (key.value(), value.value().to_vec())
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(stats_rows(doomed).len(), 7, "doomed stats before purge");
        let sibling_before = stats_rows(sibling);
        assert_eq!(sibling_before.len(), 7, "sibling stats before purge");

        purge(&db, ns, doomed);

        assert!(stats_rows(doomed).is_empty(), "doomed stats survived purge");
        assert_eq!(stats_rows(sibling), sibling_before);
    }

    #[test]
    fn a_purge_releases_the_spaces_resident_charge() {
        let (_dir, db) = open_db();
        let ns = 10;
        let space = [1; 16];
        let wtxn = db.write_txn().expect("write txn");
        budget_provision(&wtxn, ns, 16384, 4, 0).expect("provision budget");
        space_create(
            &wtxn,
            db.space_keys(),
            ns,
            space,
            "charged".to_string(),
            T0,
            None,
        )
        .expect("create space");
        residency_write(
            &wtxn,
            ns,
            space,
            &ResidencyRow {
                charged_bytes: 4096,
                ..Default::default()
            },
        )
        .expect("write residency");
        let mut budget = budget_get_in_write(&wtxn, ns)
            .expect("read budget")
            .provisioned()
            .expect("provisioned budget");
        budget.charged_bytes = 4096;
        budget.charged_spaces = 1;
        budget_write(&wtxn, ns, &budget).expect("charge budget");
        wtxn.commit().expect("commit seed");

        let report = purge(&db, ns, space);
        assert!(report.existed);
        let rtxn = db.read_txn().expect("read txn");
        assert!(residency_get(&rtxn, ns, space)
            .expect("read residency")
            .is_none());
        let remaining = budget_get(&rtxn, ns)
            .expect("read budget")
            .provisioned()
            .expect("provisioned budget");
        assert_eq!(remaining.charged_bytes, 0);
        assert_eq!(remaining.charged_spaces, 0);
        assert_eq!(remaining.bytes_limit, budget.bytes_limit);
        assert_eq!(remaining.space_limit, budget.space_limit);
    }

    #[test]
    fn a_purge_of_a_never_resident_space_leaves_the_budget_alone() {
        let (_dir, db) = open_db();
        let ns = 10;
        let space = [2; 16];
        let wtxn = db.write_txn().expect("write txn");
        budget_provision(&wtxn, ns, 16384, 4, 0).expect("provision budget");
        space_create(
            &wtxn,
            db.space_keys(),
            ns,
            space,
            "never-resident".to_string(),
            T0,
            None,
        )
        .expect("create space");
        let mut budget = budget_get_in_write(&wtxn, ns)
            .expect("read budget")
            .provisioned()
            .expect("provisioned budget");
        budget.charged_bytes = 8192;
        budget.charged_spaces = 2;
        budget_write(&wtxn, ns, &budget).expect("charge budget");
        wtxn.commit().expect("commit seed");

        let report = purge(&db, ns, space);
        assert!(report.existed);
        let rtxn = db.read_txn().expect("read txn");
        let remaining = budget_get(&rtxn, ns)
            .expect("read budget")
            .provisioned()
            .expect("provisioned budget");
        assert_eq!(remaining.charged_bytes, budget.charged_bytes);
        assert_eq!(remaining.charged_spaces, budget.charged_spaces);
    }

    #[test]
    fn a_purge_releases_nothing_for_a_namespace_with_no_budget() {
        let (_dir, db) = open_db();
        let ns = 10;
        let space = [3; 16];
        let wtxn = db.write_txn().expect("write txn");
        space_create(
            &wtxn,
            db.space_keys(),
            ns,
            space,
            "no-budget".to_string(),
            T0,
            None,
        )
        .expect("create space");
        residency_write(
            &wtxn,
            ns,
            space,
            &ResidencyRow {
                charged_bytes: 4096,
                ..Default::default()
            },
        )
        .expect("write residency");
        wtxn.commit().expect("commit seed");

        let report = purge(&db, ns, space);
        assert!(report.existed);
        let rtxn = db.read_txn().expect("read txn");
        assert!(residency_get(&rtxn, ns, space)
            .expect("read residency")
            .is_none());
        assert_eq!(
            budget_get(&rtxn, ns).expect("read budget"),
            BudgetRead::Unprovisioned
        );
    }

    /// Opening a store creates every table it owns, so a reader finds the
    /// membership index before anything has written to it.
    #[test]
    fn opening_a_store_creates_the_membership_index() {
        let (_dir, db) = open_db();
        let rtxn = db.read_txn().expect("read txn");
        rtxn.open_table(MEMORIES_BY_SCOPE_TABLE)
            .expect("the membership index is created when the store opens");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn space_erase_removes_vector_pointer_and_accepts_its_absence() {
        for has_pointer in [true, false] {
            let (_dir, mut db) = open_db();
            let space = SpaceId::derive_from_string("acme", "u:1");
            let scope = RowScope::new(NamespaceId::from(10), space);
            let id = seed_forgotten_memory(&mut db, 10, space, ForgetMode::Soft, 101, "secret");
            let pointer =
                has_pointer.then(|| VectorPointer::new(1, 0, 0, SealedUnder::Space).unwrap());
            let wtxn = db.write_txn().unwrap();
            if let Some(pointer) = pointer {
                memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
            }
            arm_watch(&wtxn, scope, [1; 16], 1, 0).unwrap();
            wtxn.commit().unwrap();
            {
                let rtxn = db.read_txn().unwrap();
                assert_eq!(memory_vector_pointer_get(&rtxn, id).unwrap(), pointer);
                assert_eq!(
                    PlacementReader::open(&rtxn, scope)
                        .unwrap()
                        .last_segment()
                        .unwrap(),
                    has_pointer.then_some(1),
                );
                assert!(read_watch(&rtxn, scope).unwrap().is_some());
            }

            let report = purge(&db, 10, space.into());

            assert_eq!(report.memories, 1);
            let rtxn = db.read_txn().unwrap();
            assert!(memory_vector_pointer_get(&rtxn, id).unwrap().is_none());
            assert!(PlacementReader::open(&rtxn, scope)
                .unwrap()
                .last_segment()
                .unwrap()
                .is_none());
            assert!(read_watch(&rtxn, scope).unwrap().is_none());
            assert!(rtxn
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(&id.to_be_bytes())
                .unwrap()
                .is_none());
        }
    }

    /// A soft forget leaves the space holding the memory, so the erase takes
    /// both its metadata row and its plaintext.
    #[test]
    fn a_soft_forgotten_memorys_plaintext_does_not_survive_a_space_erase() {
        let (_dir, mut db) = open_db();
        let space = SpaceId::derive_from_string("acme", "u:1");
        let id = seed_forgotten_memory(&mut db, 10, space, ForgetMode::Soft, 101, "secret-soft");
        let report = purge(&db, 10, space.into());
        assert_eq!(report.memories, 1);
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&(10, <[u8; 16]>::from(space), id.to_be_bytes()))
            .unwrap()
            .is_none());
        // The row is gone from the table, not merely unreachable by id. The
        // scan is over KEYS now rather than over values: a payload is
        // ciphertext, so scanning values for the plaintext would pass on a
        // row that is still there and still openable.
        for entry in rtxn.open_table(TEXTS_TABLE).unwrap().iter().unwrap() {
            let (key, _) = entry.unwrap();
            assert_ne!(
                key.value(),
                id.to_be_bytes(),
                "a purged memory's payload row must not survive under its own key"
            );
        }
    }

    #[test]
    fn memories_artifact_sections_lifecycle_space_purge() {
        use crate::tables::memory_payload::put_artifacts;

        let (_dir, mut db) = open_db();
        let space = SpaceId::derive_from_string("acme", "u:1");
        let scope = RowScope::new(NamespaceId::from(10), space);
        let memories: Vec<_> = (101..111)
            .map(|slot| seed_forgotten_memory(&mut db, 10, space, ForgetMode::Soft, slot, "purge"))
            .collect();
        let wtxn = db.write_txn().unwrap();
        for &id in &memories {
            put_artifacts(
                &wtxn,
                db.subject_keys(scope).as_deref().map(|keys| keys as _),
                scope,
                id,
                crate::ArtifactBundle::default().with_questions(crate::QuestionsSection::Present {
                    revision: Some(1),
                    questions: Vec::new(),
                }),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        {
            let read = db.read_txn().unwrap();
            let sections = read.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
            for &id in &memories {
                for section in ArtifactSection::ALL {
                    assert!(sections.get(section.key(id)).unwrap().is_some());
                }
            }
        }

        assert_eq!(purge(&db, 10, space.into()).memories, 10);
        let read = db.read_txn().unwrap();
        let sections = read.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
        assert_eq!(sections.len().unwrap(), 0);
    }

    /// A hard forget leaves the space holding the memory's metadata row, so
    /// the erase takes it.
    #[test]
    fn a_hard_forgotten_memorys_metadata_does_not_survive_a_space_erase() {
        let (_dir, mut db) = open_db();
        let space = SpaceId::derive_from_string("acme", "u:1");
        let id = seed_forgotten_memory(&mut db, 11, space, ForgetMode::Hard, 102, "secret-hard");
        let report = purge(&db, 11, space.into());
        assert_eq!(report.memories, 1);
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&(11, <[u8; 16]>::from(space), id.to_be_bytes()))
            .unwrap()
            .is_none());
    }

    /// A forgotten memory belongs to the space that holds it: a sibling space
    /// in the same namespace, and a space in another namespace, keep theirs.
    #[test]
    fn a_forgotten_memory_in_another_space_survives_an_erase() {
        let (_dir, mut db) = open_db();
        let a1 = SpaceId::derive_from_string("acme", "u:1");
        let a2 = SpaceId::derive_from_string("acme", "u:2");
        let b1 = SpaceId::derive_from_string("other", "u:1");
        let erased = seed_forgotten_memory(&mut db, 20, a1, ForgetMode::Soft, 201, "erase");
        let sibling = seed_forgotten_memory(&mut db, 20, a2, ForgetMode::Soft, 202, "sibling");
        let stranger = seed_forgotten_memory(&mut db, 21, b1, ForgetMode::Soft, 203, "stranger");
        purge(&db, 20, a1.into());
        let rtxn = db.read_txn().unwrap();
        let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let texts = rtxn.open_table(TEXTS_TABLE).unwrap();
        let scopes = rtxn.open_table(MEMORIES_BY_SCOPE_TABLE).unwrap();
        for (id, space, ns, text) in [(sibling, a2, 20, "sibling"), (stranger, b1, 21, "stranger")]
        {
            assert!(memories.get(&id.to_be_bytes()).unwrap().is_some());
            assert!(texts.get(&id.to_be_bytes()).unwrap().is_some());
            assert_eq!(
                read_text(&db, id).as_deref(),
                Some(text),
                "a memory in another space keeps a payload that still opens"
            );
            assert!(scopes
                .get(&(ns, space.into(), id.to_be_bytes()))
                .unwrap()
                .is_some());
        }
        assert!(memories.get(&erased.to_be_bytes()).unwrap().is_none());
        assert!(texts.get(&erased.to_be_bytes()).unwrap().is_none());
        assert!(scopes
            .get(&(20, a1.into(), erased.to_be_bytes()))
            .unwrap()
            .is_none());
    }

    /// The space names a forgotten memory for as long as its row exists, and
    /// stops naming it the moment reclamation deletes that row.
    #[test]
    fn the_membership_index_names_a_forgotten_memory_until_its_row_is_reclaimed() {
        let (_dir, mut db) = open_db();
        let space = SpaceId::derive_from_string("acme", "u:1");
        let id = seed_forgotten_memory(&mut db, 30, space, ForgetMode::Soft, 301, "reclaim");
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&(30, space.into(), id.to_be_bytes()))
            .unwrap()
            .is_some());
        assert_eq!(
            rtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0
        );
        drop(rtxn);
        MetadataSink::apply(
            &db,
            604,
            T0 + 2,
            &WalPayload::Reclaim(ReclaimPayload {
                memory_id: id,
                slot_id: id.slot(),
                old_version: id.version(),
                new_version: id.version() + 1,
                at_unix_nanos: T0 + 2,
            }),
        )
        .unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&(30, space.into(), id.to_be_bytes()))
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
    }

    /// A memory rebuilt from the WAL and then forgotten is erased with its
    /// space, in a store that did not write it.
    #[test]
    fn a_memory_recovered_from_the_wal_and_then_forgotten_is_erased_with_its_space() {
        let (dir, mut db) = open_db();
        let path = dir.path().join("m.redb");
        let space = SpaceId::derive_from_string("acme", "u:1");
        let id = seed_forgotten_memory(&mut db, 40, space, ForgetMode::Soft, 401, "reopen");
        drop(db);
        let db = MetadataDb::open(path)
            .unwrap()
            .with_space_keys(std::sync::Arc::new(
                crate::registry::keys::InMemorySpaceKeys::new(),
            ));
        purge(&db, 40, space.into());
        let rtxn = db.read_txn().unwrap();
        assert!(rtxn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(TEXTS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none());
        assert!(rtxn
            .open_table(MEMORIES_BY_SCOPE_TABLE)
            .unwrap()
            .get(&(40, space.into(), id.to_be_bytes()))
            .unwrap()
            .is_none());
    }

    /// Row counts of every table a space erase touches, for a whole-database
    /// assertion that nothing the erased space owned is left anywhere.
    fn total_rows(db: &MetadataDb) -> Vec<(&'static str, u64)> {
        let rtxn = db.read_txn().expect("read txn");
        // The three aid tables are counted out of `aids.cache`, not out of the
        // row store, because that is where they live now (§2). Keeping them in
        // this list is what makes "purging a space leaves no row in any table
        // it owns" cover the aid cache too — a purge that destroyed the space
        // key and left a plaintext aid vector behind would be a residue §9a
        // does not allow.
        let aid_rtxn = aids(db).read_txn().expect("aid read txn");
        macro_rules! count_aid {
            ($name:expr, $definition:expr) => {{
                let rows = match aid_rtxn.inner().open_table($definition) {
                    Ok(table) => table.len().expect("len"),
                    Err(redb::TableError::TableDoesNotExist(_)) => 0,
                    Err(error) => panic!("open aid table {}: {error}", $name),
                };
                ($name, rows)
            }};
        }
        macro_rules! count {
            ($name:expr, $definition:expr) => {{
                let rows = match rtxn.open_table($definition) {
                    Ok(table) => table.len().expect("len"),
                    // A table nothing has written yet holds no rows.
                    Err(redb::TableError::TableDoesNotExist(_)) => 0,
                    Err(error) => panic!("open table {}: {error}", $name),
                };
                ($name, rows)
            }};
        }
        let statements = match crate::space_stats::statement_snapshot(&rtxn) {
            Ok(table) => table.len().expect("len"),
            Err(redb::TableError::TableDoesNotExist(_)) => 0,
            Err(error) => panic!("open statements table: {error}"),
        };
        let mut rows = vec![
            count!("memories", MEMORIES_TABLE),
            count!(
                "memories_by_space_timeline",
                MEMORIES_BY_SPACE_TIMELINE_TABLE
            ),
            count!("memories_by_scope", MEMORIES_BY_SCOPE_TABLE),
            count!("texts", TEXTS_TABLE),
            count!("memory_vector_pointers", MEMORY_VECTOR_POINTERS_TABLE),
            count!("memory_artifact_sections", ARTIFACT_SECTIONS_TABLE),
            count!(
                "memory_source",
                crate::tables::memory_source::MEMORY_SOURCE_TABLE
            ),
            count!("extraction_queue", EXTRACTION_QUEUE_TABLE),
            count_aid!(
                "hype_question_vectors",
                crate::aids::tables::HYPE_QUESTION_VECTORS_TABLE
            ),
            count_aid!(
                "hype_generation",
                crate::aids::tables::HYPE_GENERATION_TABLE
            ),
            count!("fingerprints", FINGERPRINTS_TABLE),
            count!("entities", ENTITIES_TABLE),
            count!("entity_vectors", ENTITY_VECTORS_TABLE),
            count!("entity_by_name_tag", ENTITY_BY_NAME_TAG_TABLE),
            count!("entity_alias_tags", ENTITY_ALIAS_TAGS_TABLE),
            count!("subject_names", SUBJECT_NAMES_TABLE),
            count!("subject_names_by_entity", SUBJECT_NAMES_BY_ENTITY_TABLE),
            count!(
                "reference_surfaces",
                crate::entity::duplicates::REFERENCE_SURFACES_TABLE
            ),
            count!(
                "entity_stated_aliases",
                crate::tables::entity::ENTITY_STATED_ALIASES_TABLE
            ),
            count!(
                "entity_description_keys",
                crate::tables::entity::ENTITY_DESCRIPTION_KEYS_TABLE
            ),
            count!(
                "entity_description_keys_by_entity",
                crate::tables::entity::ENTITY_DESCRIPTION_KEYS_BY_ENTITY_TABLE
            ),
            count!(
                "entity_description_anchors",
                crate::tables::entity::ENTITY_DESCRIPTION_ANCHORS_TABLE
            ),
            count!(
                "entity_description_words",
                crate::tables::entity::ENTITY_DESCRIPTION_WORDS_TABLE
            ),
            count!(
                "memory_resolution_counts",
                crate::space_settlement::memory_resolution::MEMORY_RESOLUTION_TABLE
            ),
            count!(
                "open_reference_keys",
                crate::tables::open_reference::OPEN_REFERENCE_KEYS_TABLE
            ),
            count!(
                "open_reference_keys_by_entity",
                crate::tables::open_reference::OPEN_REFERENCE_KEYS_BY_ENTITY_TABLE
            ),
            count!(
                "open_reference_ambiguity",
                crate::tables::open_reference::OPEN_REFERENCE_AMBIGUITY_TABLE
            ),
            count!(
                "entity_distinct",
                crate::entity::distinct::ENTITY_DISTINCT_TABLE
            ),
            count!(
                "entity_key_words",
                crate::tables::entity::ENTITY_KEY_WORDS_TABLE
            ),
            count!("entity_mentions", ENTITY_MENTIONS_TABLE),
            count!("entity_mention_citations", ENTITY_MENTION_CITATIONS_TABLE),
            count!(
                "entity_mention_citations_by_session",
                ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE
            ),
            count!(
                "entity_mentions_by_subject",
                crate::tables::entity_mention::ENTITY_MENTIONS_BY_SUBJECT_TABLE
            ),
            count!(
                "entity_mentions_by_memory",
                crate::tables::entity_mention::ENTITY_MENTIONS_BY_MEMORY_TABLE
            ),
            count!("entity_trigrams", ENTITY_TRIGRAMS_TABLE),
            count!("entity_by_type", ENTITY_BY_TYPE_TABLE),
            count!("entity_merged_from", ENTITY_MERGED_FROM_TABLE),
            count!(
                "entity_kind_votes",
                crate::tables::entity::ENTITY_KIND_VOTES_TABLE
            ),
            count!("entities_by_class", ENTITIES_BY_CLASS_TABLE),
            count!("classes_by_entity", CLASSES_BY_ENTITY_TABLE),
            count!("set_members", crate::tables::set_members::SET_MEMBERS_TABLE),
            count!(
                "set_member_claims",
                crate::tables::set_members::SET_MEMBER_CLAIMS_TABLE
            ),
            count!(
                "forgotten_class_tags",
                crate::space_forget_cascade::FORGOTTEN_CLASS_TAGS_TABLE
            ),
            count!("entity_resolution_audit", ENTITY_RESOLUTION_AUDIT_TABLE),
            count!("merge_log", MERGE_LOG_TABLE),
            count!("active_merge_by_entity", ACTIVE_MERGE_BY_ENTITY_TABLE),
            count!("entity_merge_audit_overflow", ENTITY_MERGE_AUDIT_OVERFLOW),
            count!("merge_review_queue", MERGE_REVIEW_QUEUE_TABLE),
            count!("merge_review_by_status", MERGE_REVIEW_BY_STATUS_TABLE),
            count!("predicate_review_queue", PREDICATE_REVIEW_QUEUE_TABLE),
            count!("predicates", PREDICATES_TABLE),
            count!("predicates_by_scope", PREDICATES_BY_SCOPE_TABLE),
            count!("relation_types", RELATION_TYPES_TABLE),
            count!("relation_types_by_scope", RELATION_TYPES_BY_SCOPE_TABLE),
            count!("extractors", EXTRACTORS_TABLE),
            count!("extractors_by_scope", EXTRACTORS_BY_SCOPE_TABLE),
            ("statements", statements),
            count!("statements_by_subject", STATEMENTS_BY_SUBJECT_TABLE),
            count!(
                "statements_by_cell",
                crate::tables::statement::STATEMENTS_BY_CELL_TABLE
            ),
            count!("statement_cell_log", crate::statement::CELL_LOG_TABLE),
            count!(
                "statement_cell_log_by_origin",
                crate::statement::CELL_LOG_BY_ORIGIN_TABLE
            ),
            count!("statements_by_subject_id", STATEMENTS_BY_SUBJECT_ID_TABLE),
            count!("statements_by_stated_by", STATEMENTS_BY_STATED_BY_TABLE),
            count!("statements_by_predicate", STATEMENTS_BY_PREDICATE_TABLE),
            count!(
                "statements_by_predicate_id",
                STATEMENTS_BY_PREDICATE_ID_TABLE
            ),
            count!(
                "statements_by_object_entity",
                STATEMENTS_BY_OBJECT_ENTITY_TABLE
            ),
            count!("statements_by_space_occurred", STATEMENTS_BY_OCCURRED_TABLE),
            count!("statements_by_evidence", STATEMENTS_BY_EVIDENCE_TABLE),
            count!("statements_by_session", STATEMENTS_BY_SESSION_TABLE),
            count!("statement_chain", STATEMENT_CHAIN_TABLE),
            count_aid!(
                "statement_question_vectors",
                crate::aids::tables::STATEMENT_QUESTION_VECTORS_TABLE
            ),
            count!("relation_metadata", RELATION_METADATA_TABLE),
            count!("relation_edge_log", crate::relation::EDGE_LOG_TABLE),
            count!(
                "relation_edge_log_by_origin",
                crate::relation::EDGE_LOG_BY_ORIGIN_TABLE
            ),
            count!("relations_by_session", RELATIONS_BY_SESSION_TABLE),
            count!("relation_by_evidence", RELATION_BY_EVIDENCE_TABLE),
            count!("current_relations_by_memory", CURRENT_RELATIONS_BY_MEMORY),
            count!("edges", EDGES_TABLE),
            count!("edges_reverse", EDGES_REVERSE_TABLE),
            count!("entity_types_by_scope", ENTITY_TYPES_BY_SCOPE_TABLE),
            count!("schema_versions", SCHEMA_VERSIONS_TABLE),
            count!("schema_active_versions", SCHEMA_ACTIVE_VERSIONS_TABLE),
            count!("sessions", SESSIONS_TABLE),
            count!("session_by_scope", SESSION_BY_SCOPE_TABLE),
            (
                "session_ordinals",
                crate::tables::session::ordinal_fixture::count(&rtxn)
                    .expect("session ordinal row count"),
            ),
            count!("spaces", SPACES_TABLE),
        ];
        rows.extend(crate::space_related::purge_fixture::row_counts(&rtxn));
        rows.extend(crate::space_history::purge_fixture::row_counts(&rtxn));
        rows.extend(
            crate::space_stats::lifecycle_purge_fixture::row_counts(&rtxn)
                .expect("lifecycle row counts"),
        );
        rows
    }

    #[test]
    fn memories_purge_clears_lifecycle_timeline() {
        use crate::space_stats::{
            lifecycle_purge_fixture, read_lifecycle_count, walk_lifecycle_timeline,
            LifecycleTimelineError, MemoryLifecycleState,
        };
        use std::{num::NonZeroUsize, ops::ControlFlow};

        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let doomed_scope = RowScope::from_bytes(doomed.namespace_id, doomed.space);
        let sibling_scope = RowScope::from_bytes(sibling.namespace_id, sibling.space);
        let orphan = MemoryId::pack(doomed.namespace_id, 0, 1);
        let forgotten = MemoryLifecycleState::Forgotten;
        let wtxn = db.write_txn().expect("write txn");
        lifecycle_purge_fixture::insert(&wtxn, doomed_scope, forgotten, orphan, 0)
            .expect("insert orphan lifecycle entry");
        wtxn.commit().expect("commit orphan lifecycle entry");

        let walk = |txn: &redb::ReadTransaction, scope, state| {
            walk_lifecycle_timeline(
                txn,
                scope,
                state,
                false,
                None,
                NonZeroUsize::new(10).unwrap(),
                |_, _| Ok(ControlFlow::Continue(())),
            )
        };
        {
            let rtxn = db.read_txn().expect("read seeded lifecycle");
            assert_eq!(
                read_lifecycle_count(&rtxn, doomed_scope, forgotten).unwrap(),
                2
            );
            assert!(matches!(
                walk(&rtxn, doomed_scope, forgotten),
                Err(LifecycleTimelineError::MissingMemory(id)) if id == orphan
            ));
        }

        assert!(purge(&db, doomed.namespace_id, doomed.space).existed);

        let rtxn = db.read_txn().expect("read purged lifecycle");
        for (state, &sibling_id) in [
            MemoryLifecycleState::Superseded,
            MemoryLifecycleState::Forgotten,
        ]
        .into_iter()
        .zip(&sibling.memories)
        {
            assert_eq!(read_lifecycle_count(&rtxn, doomed_scope, state).unwrap(), 0);
            assert_eq!(walk(&rtxn, doomed_scope, state).unwrap().visited(), 0);
            assert_eq!(
                read_lifecycle_count(&rtxn, sibling_scope, state).unwrap(),
                1
            );
            let surviving = walk(&rtxn, sibling_scope, state).unwrap();
            assert_eq!(surviving.visited(), 1);
            let position = surviving.last_processed().unwrap();
            assert_eq!(position.memory_id().to_be_bytes(), sibling_id);
            assert_eq!(position.created_at(), T0);
        }
        let episodic = brain_core::MemoryKind::Episodic;
        let superseded_kind = |scope| {
            MemoryLifecycleState::read_superseded_kind_count(&rtxn, scope, episodic).unwrap()
        };
        assert_eq!(superseded_kind(doomed_scope), 0);
        assert_eq!(superseded_kind(sibling_scope), 1);
        // The sibling keeps its superseded, forgotten and superseded-episodic count rows.
        assert_eq!(
            lifecycle_purge_fixture::row_counts(&rtxn).unwrap(),
            [
                ("memory_lifecycle_timeline", 2),
                ("memory_lifecycle_counts", 3)
            ]
        );
    }

    #[test]
    fn memories_purge_clears_session_ordinals() {
        use crate::tables::session::{ordinal_fixture, session_key};

        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let doomed_key = session_key(doomed.namespace_id, doomed.space, 1);
        let sibling_key = session_key(sibling.namespace_id, sibling.space, 1);
        let doomed_tail = Some((2, doomed.memories[1]));
        let sibling_tail = Some((2, sibling.memories[1]));
        {
            let rtxn = db.read_txn().expect("read seeded ordinals");
            assert_eq!(ordinal_fixture::get(&rtxn, doomed_key), doomed_tail);
            assert_eq!(ordinal_fixture::get(&rtxn, sibling_key), sibling_tail);
        }

        assert!(purge(&db, doomed.namespace_id, doomed.space).existed);

        let rtxn = db.read_txn().expect("read purged ordinals");
        assert_eq!(ordinal_fixture::get(&rtxn, doomed_key), None);
        assert_eq!(ordinal_fixture::get(&rtxn, sibling_key), sibling_tail);
    }

    /// A stated spelling, a plain and an anchored description key, an
    /// open-reference key, a pending review and a memory's resolution counts
    /// of the seeded space.
    fn seed_identity_keys(wtxn: &WriteTransaction, seeded: &Seeded) {
        let keys = crate::tables::entity_mention::fixture_entity_keys();
        let scope = RowScope::from_bytes(seeded.namespace_id, seeded.space);
        let named = EntityId::from(seeded.entities[0]);
        let described = EntityId::from(seeded.entities[1]);
        // A stated spelling is kept in its own table and writes no mention
        // row.
        assert!(!crate::entity::stated_aliases::record_stated_alias(
            wtxn,
            &keys,
            named,
            &crate::entity::ops::MentionWrite::named(
                crate::tables::entity_mention::FIXTURE_SUBJECT,
                SessionId(1),
                brain_core::MemoryId::from_raw(3),
                2,
                "the Enchantress of Numbers".to_owned(),
            ),
            crate::entity::ops::MentionOrder::Arrival,
        )
        .expect("stated spelling"));
        let description = crate::open_reference::OpenReferenceKey::description(
            &keys,
            crate::TagGeneration::FIRST,
            "codebreaker",
        )
        .expect("description key")
        .expect("description words");
        assert!(crate::entity::descriptions::hold_description(
            wtxn,
            scope,
            described,
            description,
            description.tag()
        )
        .expect("hold description"));
        // "her mentor", a description scoped to the named entity.
        crate::entity::descriptions::describe_entity(
            wtxn,
            &keys,
            scope,
            described,
            "mentor",
            Some(named),
            crate::entity::key_words::StatedBy {
                memory: brain_core::MemoryId::from_raw(3),
                subject: Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            },
        )
        .expect("anchored description")
        .expect("description words");
        let open = crate::open_reference::OpenReferenceKey::name(
            &keys,
            crate::TagGeneration::FIRST,
            "the analyst",
        )
        .expect("name key")
        .expect("name words");
        crate::open_reference::register(wtxn, scope, named, &[open]).expect("open reference");
        crate::open_reference::await_review(wtxn, scope, named, described).expect("ambiguity");
        crate::entity::distinct::judge_distinct(wtxn, scope, named, described)
            .expect("distinct verdict");
        crate::space_settlement::memory_resolution::publish(
            wtxn,
            scope,
            brain_core::MemoryId::from_raw(3),
            crate::space_settlement::memory_resolution::MemoryResolution::new(1, 1),
        )
        .expect("memory resolution");
    }

    #[test]
    fn purging_a_space_removes_its_stated_spellings_description_keys_open_references_and_distinct_verdicts(
    ) {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        // The described entity holds "codebreaker" and "mentor".
        let tables = [
            ("entity_stated_aliases", 1),
            ("entity_description_keys", 2),
            ("entity_description_keys_by_entity", 2),
            ("entity_description_anchors", 1),
            ("entity_description_words", 2),
            ("open_reference_keys", 1),
            ("open_reference_keys_by_entity", 1),
            ("open_reference_ambiguity", 1),
            ("entity_distinct", 2),
            ("memory_resolution_counts", 1),
        ];
        let rows_of = |db: &MetadataDb| -> Vec<u64> {
            let all = total_rows(db);
            tables
                .iter()
                .map(|(name, _)| {
                    all.iter()
                        .find(|(table, _)| table == name)
                        .map(|(_, rows)| *rows)
                        .expect("counted table")
                })
                .collect()
        };
        let before = rows_of(&db);
        {
            let wtxn = db.write_txn().expect("write txn");
            seed_identity_keys(&wtxn, &seeded);
            wtxn.commit().expect("commit identity keys");
        }
        let seeded_rows = rows_of(&db);
        for (((name, seeded), before), after) in tables.iter().zip(&before).zip(&seeded_rows) {
            assert_eq!(after - before, *seeded, "the seeded rows in {name}");
        }
        purge(&db, seeded.namespace_id, seeded.space);
        assert_eq!(
            rows_of(&db),
            before,
            "the purge leaves none of the space's rows"
        );
    }

    fn seed_related(db: &MetadataDb, seeded: &Seeded) -> RowScope {
        use crate::space_related::{
            set_related_link, set_related_membership, RelatedAnchor, RelatedLink,
        };

        let scope = RowScope::from_bytes(seeded.namespace_id, seeded.space);
        let source = MemoryId::from_be_bytes(seeded.memories[0]);
        let target = MemoryId::from_be_bytes(seeded.memories[1]);
        let txn = db.write_txn().expect("seed related rows");
        for memory in [source, target] {
            set_related_membership(&txn, scope, RelatedAnchor::Entity(1), memory, Some(10))
                .expect("seed shared entity membership");
        }
        set_related_link(
            &txn,
            scope,
            RelatedLink::Supersedes,
            source,
            target,
            1,
            Some(20),
        )
        .expect("seed supersession link");
        txn.commit().expect("commit related rows");
        scope
    }

    #[test]
    fn memories_purge_clears_related() {
        let (_dir, db) = open_db();
        let doomed = seed_related(&db, &seed(&db, "acme", "u:1"));
        let sibling = seed_related(&db, &seed(&db, "acme", "u:2"));
        let before = db.read_txn().expect("read seeded related rows");

        assert!(purge(&db, doomed.namespace_id, doomed.space_id_bytes).existed);

        let after = db.read_txn().expect("read purged related rows");
        crate::space_related::purge_fixture::assert_purged(&before, &after, doomed, sibling);
    }

    #[test]
    fn memories_purge_clears_history() {
        use crate::space_history::{
            append_history, initialize_history, purge_fixture, HistoryChange, HistoryEvent,
            HistoryRetention,
        };
        use std::num::{NonZeroU32, NonZeroU64};

        let (_doomed_dir, doomed) = open_db();
        let (_sibling_dir, sibling) = open_db();
        let namespace = 10;
        let doomed_space = [1; 16];
        let sibling_space = [2; 16];
        let retention = HistoryRetention::new(NonZeroU32::MIN, NonZeroU64::MAX);
        let counts = |db: &MetadataDb| purge_fixture::row_counts(&db.read_txn().unwrap());

        for (db, space) in [(&doomed, doomed_space), (&sibling, sibling_space)] {
            let txn = db.write_txn().unwrap();
            space_create(
                &txn,
                db.space_keys(),
                namespace,
                space,
                "s".into(),
                T0,
                None,
            )
            .unwrap();
            #[cfg(target_os = "linux")]
            {
                let mut owner = [3; 64];
                owner[16..32].copy_from_slice(&space);
                txn.open_table(crate::db::SPACE_RECORDS_OWNER_TABLE)
                    .unwrap()
                    .insert("generation", owner.as_slice())
                    .unwrap();
            }
            initialize_history(&txn).unwrap();
            append_history(
                &txn,
                MemoryId::pack(namespace, 1, 1),
                T0,
                1,
                &[HistoryEvent {
                    change: HistoryChange::RelationAdded([3; 16]),
                    by_memory: None,
                    actor: None,
                }],
                retention,
            )
            .unwrap();
            txn.commit().unwrap();
        }
        let before = counts(&sibling);
        let tables: Vec<_> = before.iter().map(|&(name, _)| name).collect();
        assert_eq!(
            tables,
            [
                "__memory_history",
                "__memory_history_by_age",
                "__memory_history_by_section",
                "__memory_history_timeline",
                "__memory_history_retention",
            ]
        );
        assert!(before.iter().all(|(_, count)| *count == 1));
        assert_eq!(counts(&doomed), before);

        assert!(purge(&doomed, namespace, doomed_space).existed);

        let empty: Vec<_> = before.iter().map(|&(name, _)| (name, 0)).collect();
        assert_eq!(counts(&doomed), empty);
        assert_eq!(counts(&sibling), before);
    }

    /// Erase removes every row owned by the target space and preserves sibling postings.
    #[test]
    fn purging_a_space_leaves_no_row_in_any_table_it_owns() {
        let (_dir, db) = open_db();
        let sibling_space = SpaceId::derive_from_string("acme", "u:2").into();
        let sibling_key = {
            let wtxn = db.write_txn().expect("write txn");
            let namespace_id = namespace_intern_or_get(&wtxn, "acme", T0)
                .expect("intern namespace")
                .raw();
            space_create(
                &wtxn,
                db.space_keys(),
                namespace_id,
                sibling_space,
                "u:2".into(),
                T0,
                None,
            )
            .expect("create sibling space");
            let key = (namespace_id, sibling_space, [0; 16], [0; 16]);
            wtxn.open_table(CURRENT_RELATIONS_BY_MEMORY)
                .expect("current relation membership")
                .insert(key, ())
                .expect("insert sibling orphan posting");
            crate::tables::entity_class::ClassTagWriter::open(&wtxn)
                .expect("class tag writer")
                .tag(
                    RowScope::from_bytes(namespace_id, sibling_space),
                    EntityId::from_bytes([0x5B; 16]),
                    brain_core::EntityTypeId::from(7),
                )
                .expect("sibling class tag");
            wtxn.commit().expect("commit sibling space and posting");
            key
        };
        let baseline = total_rows(&db);

        let seeded = seed(&db, "acme", "u:1");
        seed_related(&db, &seeded);
        let orphan_key = (seeded.namespace_id, seeded.space, [0; 16], [0; 16]);
        {
            let wtxn = db.write_txn().expect("write txn");
            wtxn.open_table(CURRENT_RELATIONS_BY_MEMORY)
                .expect("current relation membership")
                .insert(orphan_key, ())
                .expect("insert target orphan posting");
            wtxn.open_table(crate::entity::duplicates::REFERENCE_SURFACES_TABLE)
                .expect("reference surfaces")
                .insert((seeded.namespace_id, seeded.space, [7; 32], [1; 16]), ())
                .expect("insert target reference surface");
            seed_identity_keys(&wtxn, &seeded);
            wtxn.commit().expect("commit target orphan posting");
        }
        for ((name, baseline_rows), (_, seeded_rows)) in baseline.iter().zip(total_rows(&db)) {
            if *name == "hype_question_vectors" {
                assert_eq!(
                    seeded_rows - baseline_rows,
                    seeded.memories.len() as u64 + 1,
                    "one memory owns vectors at both revisions"
                );
            }
            assert!(
                seeded_rows > *baseline_rows,
                "fixture seeded no row of its own in {name}"
            );
        }

        let report = purge(&db, seeded.namespace_id, seeded.space);
        assert!(report.existed);
        assert_eq!(report.memories, seeded.memories.len() as u64);
        assert_eq!(report.entities, seeded.entities.len() as u64);
        assert_eq!(report.entity_classes, 2 * seeded.entities.len() as u64);
        assert_eq!(report.statements, seeded.statements.len() as u64);
        assert_eq!(report.relations, seeded.relations.len() as u64);
        assert_eq!(report.sessions, 2);

        for ((name, want), (_, got)) in baseline.iter().zip(total_rows(&db)) {
            assert_eq!(*want, got, "{name} still holds rows the erased space owned");
        }
        let rtxn = db.read_txn().expect("read txn");
        let members = rtxn
            .open_table(CURRENT_RELATIONS_BY_MEMORY)
            .expect("current relation membership");
        assert!(members
            .get(sibling_key)
            .expect("get sibling orphan posting")
            .is_some());
        let types = rtxn.open_table(ENTITY_TYPES_TABLE).expect("entity types");
        assert!(
            types
                .get(&seeded.entity_type)
                .expect("get entity type")
                .is_none(),
            "the space's own entity type declaration survived"
        );
    }

    /// A predicate, relation type or extractor the space declared for itself
    /// names text the space's own schema document wrote, and only that space
    /// resolves it. An erase leaves neither the declaration nor its registry
    /// row.
    #[test]
    fn a_space_scoped_declaration_does_not_survive_a_space_erase() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        purge(&db, seeded.namespace_id, seeded.space);
        let rtxn = db.read_txn().expect("read transaction");
        assert!(
            rtxn.open_table(PREDICATES_TABLE)
                .expect("predicates")
                .get(&seeded.predicate)
                .expect("predicate row")
                .is_none(),
            "the erased space's predicate registry row survived"
        );
        assert!(
            rtxn.open_table(PREDICATES_BY_SCOPE_TABLE)
                .expect("predicate index")
                .get(&(seeded.space, "acme:space_owns"))
                .expect("predicate index row")
                .is_none(),
            "the erased space's predicate declaration survived"
        );
        assert!(
            rtxn.open_table(RELATION_TYPES_TABLE)
                .expect("relation types")
                .get(&seeded.relation_type)
                .expect("relation type row")
                .is_none(),
            "the erased space's relation-type registry row survived"
        );
        assert!(
            rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)
                .expect("relation type index")
                .get(&(seeded.space, "acme:space_links"))
                .expect("relation type index row")
                .is_none(),
            "the erased space's relation-type declaration survived"
        );
        assert!(
            rtxn.open_table(EXTRACTORS_TABLE)
                .expect("extractors")
                .get(&seeded.extractor)
                .expect("extractor row")
                .is_none(),
            "the erased space's extractor registry row survived"
        );
        assert!(
            rtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)
                .expect("extractor index")
                .get(&(seeded.space, "acme:space_reader"))
                .expect("extractor index row")
                .is_none(),
            "the erased space's extractor declaration survived"
        );
    }

    /// A statement written directly, with no evidence linking it to any
    /// memory, is erased with the space that owns it.
    #[test]
    fn a_statement_with_no_evidence_link_is_erased() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        {
            let rtxn = db.read_txn().expect("read txn");
            let evidence = rtxn
                .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .expect("by evidence");
            let cited = evidence
                .iter()
                .expect("iter")
                .filter_map(|entry| entry.ok())
                .any(|(key, _)| key.value().3 == seeded.statements[0]);
            assert!(
                !cited,
                "the fixture's directly-created statement must carry no evidence link"
            );
        }
        purge(&db, seeded.namespace_id, seeded.space);
        let rtxn = db.read_txn().expect("read txn");
        let statements = rtxn.open_statement_rows().expect("statements");
        assert!(statements
            .get(&seeded.statements[0])
            .expect("get statement")
            .is_none());
    }

    /// The resolver's audit records the surface form it was asked to
    /// resolve, which is text the caller wrote. An erase leaves none of it.
    #[test]
    fn an_erased_space_leaves_no_resolution_audit_text() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE).unwrap();
        for entry in table.iter().unwrap() {
            let (key, _) = entry.unwrap();
            // A row's surface is sealed, never plaintext, so the row itself
            // is what must be gone.
            assert_ne!(
                key.value().1,
                doomed.space,
                "a resolution audit row of the erased space survived"
            );
        }
        assert!(
            table
                .get(&(
                    sibling.namespace_id,
                    sibling.space,
                    sibling.resolution_audit
                ))
                .unwrap()
                .is_some(),
            "a surviving space's resolution audit was erased"
        );
    }

    /// The merge log carries the aliases and operator reason a merge folded
    /// in, and names the entities it merged. An erase leaves neither the
    /// record, its active index entry, its overflow chunks, nor its merged-from rows.
    #[test]
    fn an_erased_space_leaves_no_merge_history() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().unwrap();
        let log = rtxn.open_table(MERGE_LOG_TABLE).unwrap();
        assert!(
            log.get(&(sibling.namespace_id, sibling.space, T0, sibling.merge_id))
                .unwrap()
                .is_some(),
            "a surviving space's merge record was erased"
        );
        for entry in log.iter().unwrap() {
            let (key, value) = entry.unwrap();
            assert_ne!(
                key.value().1,
                doomed.space,
                "a merge record of the erased space survived"
            );
            assert!(
                !value.value().reason.contains("u:1"),
                "the erased space's own string survived in a merge record"
            );
        }
        let active = rtxn.open_table(ACTIVE_MERGE_BY_ENTITY_TABLE).unwrap();
        assert_eq!(
            active
                .get(&(sibling.namespace_id, sibling.space, sibling.entities[1]))
                .unwrap()
                .map(|entry| entry.value()),
            Some((T0, sibling.merge_id)),
            "a surviving space keeps its active merge entry"
        );
        assert!(
            active
                .range(
                    (doomed.namespace_id, doomed.space, [0u8; 16])
                        ..=(doomed.namespace_id, doomed.space, [0xFFu8; 16]),
                )
                .unwrap()
                .next()
                .is_none(),
            "an active merge entry of the erased space survived"
        );
        let merged_from = rtxn.open_table(ENTITY_MERGED_FROM_TABLE).unwrap();
        assert!(
            merged_from
                .get(&(
                    sibling.namespace_id,
                    sibling.space,
                    sibling.entities[0],
                    [0xFFu8; 16]
                ))
                .unwrap()
                .is_some(),
            "a surviving space's merged-from row was erased"
        );
        for entry in merged_from.iter().unwrap() {
            assert_ne!(
                entry.unwrap().0.value().1,
                doomed.space,
                "a merged-from row of the erased space survived"
            );
        }
        let overflow = rtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW).unwrap();
        assert!(
            overflow
                .get(&(sibling.namespace_id, sibling.space, sibling.merge_id, 0u32))
                .unwrap()
                .is_some(),
            "a surviving space's merge overflow chunk was erased"
        );
        for entry in overflow.iter().unwrap() {
            assert_ne!(
                entry.unwrap().0.value().1,
                doomed.space,
                "a merge overflow chunk of the erased space survived"
            );
        }
    }

    /// A merge proposal names the pair of entities it would merge, both of
    /// which the erase deletes. The proposals go with them, under every
    /// status, so nothing is left to dereference a deleted entity.
    /// A duplicate proposal between two of the erased space's entities goes
    /// with them; a sibling space's proposal stays.
    #[test]
    fn an_erased_space_leaves_no_duplicate_proposal() {
        use crate::entity::duplicates::{
            merge_proposal_put, merge_proposals_of, MergeProposal, ProposalRule,
        };
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let pair = |seeded: &Seeded| {
            (
                EntityId::from(seeded.entities[0]),
                EntityId::from(seeded.entities[1]),
            )
        };
        {
            let wtxn = db.write_txn().expect("write txn");
            for (new_entity, candidate) in [pair(&doomed), pair(&sibling)] {
                let proposal = MergeProposal {
                    candidate,
                    score: 700,
                    rule: ProposalRule::Extraction,
                    at_unix_nanos: T0,
                };
                merge_proposal_put(&wtxn, new_entity, proposal).expect("proposal");
            }
            wtxn.commit().expect("commit proposals");
        }
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().expect("read txn");
        assert!(
            merge_proposals_of(&rtxn, pair(&doomed).0)
                .expect("proposals")
                .is_empty(),
            "a duplicate proposal of the erased space survived"
        );
        let kept = merge_proposals_of(&rtxn, pair(&sibling).0).expect("proposals");
        assert_eq!(kept.len(), 1, "the sibling space's proposal was erased");
        assert_eq!(kept[0].candidate, pair(&sibling).1);
    }

    #[test]
    fn an_erased_space_leaves_no_merge_proposal() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().unwrap();
        let primary = rtxn.open_table(MERGE_REVIEW_QUEUE_TABLE).unwrap();
        for entry in primary.iter().unwrap() {
            assert_ne!(
                entry.unwrap().0.value().1,
                doomed.space,
                "a merge proposal of the erased space survived"
            );
        }
        let index = rtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE).unwrap();
        for entry in index.iter().unwrap() {
            assert_ne!(
                entry.unwrap().0.value().2,
                doomed.space,
                "a by-status index row of the erased space survived"
            );
        }
        // Both the erased space's proposals are gone: the pending one and
        // the one already stamped terminal.
        for id in [doomed.proposal_id, doomed.resolved_proposal_id] {
            assert!(
                primary
                    .get(&(doomed.namespace_id, doomed.space, id))
                    .unwrap()
                    .is_none(),
                "an erased space's proposal is still addressable"
            );
        }
        for id in [sibling.proposal_id, sibling.resolved_proposal_id] {
            assert!(
                primary
                    .get(&(sibling.namespace_id, sibling.space, id))
                    .unwrap()
                    .is_some(),
                "a surviving space's proposal was erased"
            );
        }
        let pending =
            crate::entity::review::list_proposals_by_status(&rtxn, proposal_status::PENDING, 10)
                .unwrap();
        assert_eq!(pending.len(), 1);
        assert!(pending.iter().all(|p| p.space_id_bytes == sibling.space));
    }

    /// A coined predicate qname is text an extractor derived from a memory.
    /// The space's own sightings of one go with the space, and a sibling's
    /// sightings of the identical name stay.
    #[test]
    fn an_erased_space_leaves_no_coined_predicate_sighting() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let shared = "acme:shared_coined";
        // A space id is a UUIDv5, whose version nibble keeps it below the
        // all-ones id and above the all-zero base. Recording the same coined
        // name under both bounds pins the erase to its own space whichever
        // side a sibling's id happens to fall on.
        let sorts_after: [u8; 16] = [0xFFu8; 16];
        let wtxn = db.write_txn().unwrap();
        predicate_review_record(&wtxn, doomed.space, shared).unwrap();
        predicate_review_record(&wtxn, sibling.space, shared).unwrap();
        predicate_review_record(&wtxn, crate::tables::scope::SPACE_BASE, shared).unwrap();
        predicate_review_record(&wtxn, sorts_after, shared).unwrap();
        wtxn.commit().unwrap();
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(PREDICATE_REVIEW_QUEUE_TABLE).unwrap();
        assert!(
            table.get(&(doomed.space, shared)).unwrap().is_none(),
            "the erased space's sighting of a coined name survived"
        );
        assert_eq!(
            table
                .get(&(sibling.space, shared))
                .unwrap()
                .unwrap()
                .value(),
            1,
            "a sibling space's sighting of the same coined name was erased"
        );
        assert!(
            table
                .get(&(doomed.space, doomed.coined_qname.as_str()))
                .unwrap()
                .is_none(),
            "the erased space's own coined name survived"
        );
        assert!(
            table
                .get(&(sibling.space, sibling.coined_qname.as_str()))
                .unwrap()
                .is_some(),
            "a sibling space's own coined name was erased"
        );
        assert!(
            table
                .get(&(crate::tables::scope::SPACE_BASE, shared))
                .unwrap()
                .is_some(),
            "the namespace-wide sighting of a coined name was erased with one space"
        );
        assert!(
            table.get(&(sorts_after, shared)).unwrap().is_some(),
            "a sighting under a space id above the erased one was erased"
        );
    }

    #[test]
    fn erasing_a_space_removes_its_exact_and_prefix_predicate_spellings() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let wtxn = db.write_txn().unwrap();
        for seeded in [&doomed, &sibling] {
            let id = brain_core::PredicateId::from(seeded.predicate);
            crate::schema::predicate::predicate_record_surface(
                &wtxn,
                seeded.space,
                id,
                "route through",
                "routes through",
            )
            .unwrap();
            crate::schema::predicate::predicate_record_property_prefixes(
                &wtxn,
                seeded.space,
                id,
                "route through",
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(PREDICATE_SURFACES_TABLE).unwrap();
        for (kind, label) in [
            (PredicateSurfaceKind::Exact, "routes through"),
            (PredicateSurfaceKind::PropertyPrefix, "route"),
        ] {
            let kind = kind as u8;
            assert!(table
                .get((doomed.space, label, kind, doomed.predicate))
                .unwrap()
                .is_none());
            assert!(table
                .get((sibling.space, label, kind, sibling.predicate))
                .unwrap()
                .is_some());
        }
    }

    /// Two spaces may declare the same local name, each getting its own row.
    /// An erase takes exactly the declaration of the space it names, on either
    /// side of that space's key range and in either namespace.
    #[test]
    fn a_sibling_spaces_declarations_survive_another_spaces_erase() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let other = seed(&db, "other", "u:1");
        let (doomed_id, sibling_id, other_id, all_ff_id) = {
            let wtxn = db.write_txn().expect("write transaction");
            let doomed_id = predicate_intern(
                &wtxn,
                DeclScope::space("acme", doomed.space),
                "shared",
                Some(StatementKind::Fact),
                0,
                0,
                "",
                false,
                T0,
            )
            .expect("doomed predicate")
            .raw();
            let sibling_id = predicate_intern(
                &wtxn,
                DeclScope::space("acme", sibling.space),
                "shared",
                Some(StatementKind::Fact),
                0,
                0,
                "",
                false,
                T0,
            )
            .expect("sibling predicate")
            .raw();
            let other_id = predicate_intern(
                &wtxn,
                DeclScope::space("other", other.space),
                "shared",
                Some(StatementKind::Fact),
                0,
                0,
                "",
                false,
                T0,
            )
            .expect("other namespace predicate")
            .raw();
            let all_ff_id = predicate_intern(
                &wtxn,
                DeclScope::space("acme", [0xFF; 16]),
                "shared_ff",
                Some(StatementKind::Fact),
                0,
                0,
                "",
                false,
                T0,
            )
            .expect("all-FF predicate")
            .raw();
            wtxn.commit().expect("commit declarations");
            (doomed_id, sibling_id, other_id, all_ff_id)
        };
        purge(&db, doomed.namespace_id, doomed.space);
        let rtxn = db.read_txn().expect("read transaction");
        let idx = rtxn
            .open_table(PREDICATES_BY_SCOPE_TABLE)
            .expect("predicate index");
        let rows = rtxn.open_table(PREDICATES_TABLE).expect("predicates");
        assert!(
            idx.get(&(doomed.space, "acme:shared"))
                .expect("doomed index")
                .is_none(),
            "the erased space's shared predicate declaration survived"
        );
        assert!(
            rows.get(&doomed_id).expect("doomed row").is_none(),
            "the erased space's shared predicate row survived"
        );
        assert_ne!(
            doomed_id, sibling_id,
            "sibling predicate reused the erased id"
        );
        assert_eq!(
            idx.get(&(sibling.space, "acme:shared"))
                .expect("sibling index")
                .unwrap()
                .value(),
            sibling_id,
            "the sibling space's predicate declaration changed"
        );
        assert!(
            rows.get(&sibling_id).expect("sibling row").is_some(),
            "the sibling space's predicate row was erased"
        );
        assert_eq!(
            idx.get(&(other.space, "other:shared"))
                .expect("other index")
                .unwrap()
                .value(),
            other_id,
            "the other namespace's predicate declaration changed"
        );
        assert!(
            rows.get(&other_id).expect("other row").is_some(),
            "the other namespace's predicate row was erased"
        );
        assert_eq!(
            idx.get(&([0xFF; 16], "acme:shared_ff"))
                .expect("all-FF index")
                .unwrap()
                .value(),
            all_ff_id,
            "the all-FF space's predicate declaration was erased"
        );
        assert!(
            rows.get(&all_ff_id).expect("all-FF row").is_some(),
            "the all-FF space's predicate row was erased"
        );
    }

    /// Erasing one space leaves a sibling space in the same namespace, and a
    /// space in another namespace, whole.
    #[test]
    fn purging_one_space_leaves_every_other_space_whole() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let stranger = seed(&db, "other", "u:1");

        // A store that only ever held the two survivors is what the erase
        // must leave behind, table by table.
        let (_expected_dir, expected_db) = open_db();
        seed(&expected_db, "acme", "u:2");
        seed(&expected_db, "other", "u:1");
        let expected = total_rows(&expected_db);

        purge(&db, doomed.namespace_id, doomed.space);

        for ((name, want), (_, got)) in expected.iter().zip(total_rows(&db)) {
            assert_eq!(
                *want, got,
                "{name} does not match a store without the erased space"
            );
        }
        let rtxn = db.read_txn().expect("read txn");
        let spaces = rtxn.open_table(SPACES_TABLE).expect("spaces");
        assert!(spaces
            .get(&space_key(sibling.namespace_id, sibling.space))
            .expect("get sibling")
            .is_some());
        assert!(spaces
            .get(&space_key(stranger.namespace_id, stranger.space))
            .expect("get stranger")
            .is_some());
        let entities = rtxn.open_table(ENTITIES_TABLE).expect("entities");
        for id in sibling.entities.iter().chain(stranger.entities.iter()) {
            assert!(
                entities.get(id).expect("get entity").is_some(),
                "a surviving space's entity was erased"
            );
        }
        let statements = rtxn.open_statement_rows().expect("statements");
        for id in sibling.statements.iter().chain(stranger.statements.iter()) {
            assert!(
                statements.get(id).expect("get statement").is_some(),
                "a surviving space's statement was erased"
            );
        }
    }

    /// A space that was never provisioned erases nothing, reports that it did
    /// not exist, and destroys no key.
    ///
    /// A selector is a string and every string derives a well-formed space
    /// id, so naming a space that was never provisioned is indistinguishable
    /// from naming a real one until the registry is read. The registry row is
    /// the existence proof, and it is read before anything is destroyed: the
    /// space the caller does hold keeps live key material, and the id that was
    /// named carries no destruction record, so it can still be provisioned.
    #[test]
    fn purging_an_unprovisioned_space_erases_nothing_and_destroys_no_key() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        let before = total_rows(&db);
        let unknown: [u8; 16] = SpaceId::derive_from_string("acme", "never-provisioned").into();
        let (held_ns, held_space) = crate::registry::keys::keystore_names(RowScope::from_bytes(
            seeded.namespace_id,
            seeded.space,
        ));
        let (unknown_ns, unknown_space) = crate::registry::keys::keystore_names(
            RowScope::from_bytes(seeded.namespace_id, unknown),
        );
        assert!(db.space_keys().holds_space_key(&held_ns, &held_space));

        let report = purge(&db, seeded.namespace_id, unknown);

        assert_eq!(report, SpacePurgeReport::default());
        assert!(!report.existed);
        assert_eq!(before, total_rows(&db));
        assert!(
            db.space_keys().holds_space_key(&held_ns, &held_space),
            "naming a space that does not exist destroyed the key of a space that does",
        );
        assert!(
            matches!(
                db.space_keys().mint_space_key(&unknown_ns, &unknown_space),
                Ok(true)
            ),
            "the named id carries a destruction record, so it can never be provisioned",
        );
    }

    /// A purge destroys the key of the space it erases and no other.
    ///
    /// A sibling in the same namespace keeps live key material, so its name
    /// tags stay computable and the subject keys beneath it still unwrap.
    #[test]
    fn a_purge_destroys_only_the_erased_spaces_key() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let sibling = seed(&db, "acme", "u:2");
        let (doomed_ns, doomed_space) = crate::registry::keys::keystore_names(
            RowScope::from_bytes(doomed.namespace_id, doomed.space),
        );
        let (sibling_ns, sibling_space) = crate::registry::keys::keystore_names(
            RowScope::from_bytes(sibling.namespace_id, sibling.space),
        );
        assert!(db.space_keys().holds_space_key(&doomed_ns, &doomed_space));
        assert!(db.space_keys().holds_space_key(&sibling_ns, &sibling_space));

        assert!(purge(&db, doomed.namespace_id, doomed.space).existed);

        assert!(
            !db.space_keys().holds_space_key(&doomed_ns, &doomed_space),
            "the erased space kept live key material, so its rows stay decryptable in every backup",
        );
        assert!(
            db.space_keys().holds_space_key(&sibling_ns, &sibling_space),
            "erasing one space destroyed a sibling space's key",
        );
    }

    /// The namespace's reserved KNOWLEDGE SPACE survives the erase of an app
    /// space, with its registry row and its key intact.
    ///
    /// It is an ordinary space to a purge: it owns its rows under its own
    /// `(namespace, space)` prefix and holds a key of its own, minted the way
    /// every other space's is. A tenant-level fact therefore outlives the app
    /// space that was reading it — which is the whole reason the knowledge
    /// space exists.
    #[test]
    fn purging_an_app_space_leaves_the_knowledge_space_untouched() {
        let (_dir, db) = open_db();
        let doomed = seed(&db, "acme", "u:1");
        let knowledge = crate::tables::scope::knowledge_space(doomed.namespace_id);
        assert_ne!(
            knowledge, doomed.space,
            "no space string derives the knowledge space",
        );

        // Provisioning is the one a write naming the space already performs.
        {
            let wtxn = db.write_txn().expect("write txn");
            space_create(
                &wtxn,
                db.space_keys(),
                doomed.namespace_id,
                knowledge,
                String::new(),
                T0,
                None,
            )
            .expect("the knowledge space provisions like any other");
            wtxn.commit().expect("commit");
        }

        let (k_ns, k_space) = crate::registry::keys::keystore_names(RowScope::from_bytes(
            doomed.namespace_id,
            knowledge,
        ));
        assert!(
            db.space_keys().holds_space_key(&k_ns, &k_space),
            "the knowledge space must hold a key of its own, or nothing in it seals",
        );

        assert!(purge(&db, doomed.namespace_id, doomed.space).existed);

        assert!(
            db.space_keys().holds_space_key(&k_ns, &k_space),
            "erasing an app space destroyed the namespace's knowledge-space key",
        );
        let rtxn = db.read_txn().expect("read txn");
        assert!(
            crate::registry::space_get(&rtxn, doomed.namespace_id, knowledge)
                .expect("space_get")
                .is_some(),
            "erasing an app space removed the knowledge space's registry row",
        );
    }

    /// Erasing the knowledge space erases it and nothing else: an app space in
    /// the same namespace keeps its rows and its key.
    #[test]
    fn purging_the_knowledge_space_leaves_the_app_spaces_alone() {
        let (_dir, db) = open_db();
        let keeper = seed(&db, "acme", "u:1");
        let knowledge = crate::tables::scope::knowledge_space(keeper.namespace_id);
        {
            let wtxn = db.write_txn().expect("write txn");
            space_create(
                &wtxn,
                db.space_keys(),
                keeper.namespace_id,
                knowledge,
                String::new(),
                T0,
                None,
            )
            .expect("provision");
            wtxn.commit().expect("commit");
        }
        let (keeper_ns, keeper_space) = crate::registry::keys::keystore_names(
            RowScope::from_bytes(keeper.namespace_id, keeper.space),
        );

        assert!(purge(&db, keeper.namespace_id, knowledge).existed);

        assert!(
            db.space_keys().holds_space_key(&keeper_ns, &keeper_space),
            "erasing the knowledge space destroyed an app space's key",
        );
        let rtxn = db.read_txn().expect("read txn");
        assert!(
            crate::registry::space_get(&rtxn, keeper.namespace_id, keeper.space)
                .expect("space_get")
                .is_some(),
            "erasing the knowledge space removed an app space's registry row",
        );
    }

    /// Erasing an already-erased space is the no-op a replay of the durable
    /// delete record depends on.
    #[test]
    fn purging_an_already_erased_space_erases_nothing_more() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        assert!(purge(&db, seeded.namespace_id, seeded.space).existed);
        let after_first = total_rows(&db);

        let second = purge(&db, seeded.namespace_id, seeded.space);
        assert_eq!(second, SpacePurgeReport::default());
        assert_eq!(after_first, total_rows(&db));
    }

    /// Erasing a space's entity-type declarations keeps every entity-type id
    /// the store issues afterwards above every id it has ever issued.
    #[test]
    fn erasing_entity_types_keeps_future_ids_above_every_issued_id() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        purge(&db, seeded.namespace_id, seeded.space);

        let wtxn = db.write_txn().expect("write txn");
        let reissued = entity_type_intern(
            &wtxn,
            TypeScope::base(seeded.namespace_id),
            "Gadget",
            Vec::new(),
            T0,
        )
        .expect("intern after erase")
        .raw();
        wtxn.commit().expect("commit");
        assert!(
            reissued > seeded.entity_type,
            "entity-type id {reissued} was reissued at or below the erased id {}",
            seeded.entity_type
        );
    }

    /// A store holding a space's entity types without the entity-type id mark
    /// lost its record of the ids it issued: erasing those declarations is
    /// refused and leaves them, so no erased id can be issued again.
    #[test]
    fn erasing_entity_types_from_a_store_that_lost_its_id_mark_is_refused() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        {
            let wtxn = db.write_txn().expect("write txn");
            wtxn.open_table(ENTITY_TYPE_ID_CURSOR_TABLE)
                .expect("cursor")
                .remove(&())
                .expect("clear cursor");
            wtxn.commit().expect("commit");
        }
        let directory = tempfile::tempdir().expect("credential directory");
        let mut credentials = LlmCredentialDb::open(directory.path().join("llm_credentials.redb"))
            .expect("credential store");
        let wtxn = db.statement_write_txn().expect("write txn");
        let refused = space_purge(
            &wtxn,
            db.aids(),
            db.space_keys(),
            Some(&mut credentials),
            seeded.namespace_id,
            DeclScope::space("purge-fixture", seeded.space),
            T0 / 1_000_000,
        );
        assert!(
            matches!(refused, Err(SpacePurgeError::EntityTypeIdMarkLost)),
            "{refused:?}"
        );
        drop(wtxn);

        let rtxn = db.read_txn().expect("read txn");
        assert!(
            rtxn.open_table(ENTITY_TYPES_TABLE)
                .expect("entity types")
                .get(&seeded.entity_type)
                .expect("read entity type")
                .is_some(),
            "the declaration stays when the erase is refused"
        );
    }

    /// The namespace-wide declarations every space in the tenant resolves are
    /// a different scope and survive a space erase.
    #[test]
    fn purging_a_space_leaves_the_namespace_base_declarations() {
        let (_dir, db) = open_db();
        let seeded = seed(&db, "acme", "u:1");
        let base = {
            let wtxn = db.write_txn().expect("write txn");
            let id = entity_type_intern(
                &wtxn,
                TypeScope::base(seeded.namespace_id),
                "Gadget",
                Vec::new(),
                T0,
            )
            .expect("base entity type");
            let base_predicate = predicate_intern(
                &wtxn,
                DeclScope::base("acme"),
                "base_owns",
                Some(StatementKind::Fact),
                0,
                0,
                "",
                false,
                T0,
            )
            .expect("base predicate");
            let base_relation_type = relation_type_intern(
                &wtxn,
                DeclScope::base("acme"),
                "base_links",
                None,
                None,
                Cardinality::ManyToMany,
                false,
                1,
                "",
                T0,
            )
            .expect("base relation type");
            let base_extractor = extractor_intern(
                &wtxn,
                DeclScope::base("acme"),
                "base_reader",
                brain_core::ExtractorKind::Pattern,
                1,
                Vec::new(),
                T0,
            )
            .expect("base extractor");
            wtxn.open_table(SCHEMA_VERSIONS_TABLE)
                .expect("schema versions")
                .insert(
                    &("acme", crate::tables::scope::SPACE_BASE, 1u32),
                    &SchemaVersionRow {
                        namespace: "acme".into(),
                        version: 1,
                        uploaded_at_unix_nanos: T0,
                        source: b"{}".to_vec(),
                        source_text: None,
                    },
                )
                .expect("base schema version");
            wtxn.commit().expect("commit");
            (
                id.raw(),
                base_predicate.raw(),
                base_relation_type.raw(),
                base_extractor.raw(),
            )
        };

        purge(&db, seeded.namespace_id, seeded.space);

        let rtxn = db.read_txn().expect("read txn");
        let types = rtxn.open_table(ENTITY_TYPES_TABLE).expect("entity types");
        assert!(
            types.get(&base.0).expect("get base type").is_some(),
            "a namespace-wide entity type was erased with one space"
        );
        let by_scope = rtxn
            .open_table(ENTITY_TYPES_BY_SCOPE_TABLE)
            .expect("by scope");
        assert!(by_scope
            .get(&(
                seeded.namespace_id,
                crate::tables::scope::SPACE_BASE,
                "Gadget"
            ))
            .expect("get base scope row")
            .is_some());
        let versions = rtxn.open_table(SCHEMA_VERSIONS_TABLE).expect("versions");
        assert!(versions
            .get(&("acme", crate::tables::scope::SPACE_BASE, 1u32))
            .expect("get base version")
            .is_some());
        assert!(
            rtxn.open_table(PREDICATES_TABLE)
                .expect("predicates")
                .get(&base.1)
                .expect("base predicate")
                .is_some(),
            "a namespace-wide predicate was erased with one space"
        );
        assert!(
            rtxn.open_table(PREDICATES_BY_SCOPE_TABLE)
                .expect("predicate index")
                .get(&(crate::tables::scope::SPACE_BASE, "acme:base_owns"))
                .expect("base predicate index")
                .is_some(),
            "a namespace-wide predicate declaration was erased with one space"
        );
        assert!(
            rtxn.open_table(RELATION_TYPES_TABLE)
                .expect("relation types")
                .get(&base.2)
                .expect("base relation type")
                .is_some(),
            "a namespace-wide relation type was erased with one space"
        );
        assert!(
            rtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)
                .expect("relation type index")
                .get(&(crate::tables::scope::SPACE_BASE, "acme:base_links"))
                .expect("base relation type index")
                .is_some(),
            "a namespace-wide relation-type declaration was erased with one space"
        );
        assert!(
            rtxn.open_table(EXTRACTORS_TABLE)
                .expect("extractors")
                .get(&base.3)
                .expect("base extractor")
                .is_some(),
            "a namespace-wide extractor was erased with one space"
        );
        assert!(
            rtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)
                .expect("extractor index")
                .get(&(crate::tables::scope::SPACE_BASE, "acme:base_reader"))
                .expect("base extractor index")
                .is_some(),
            "a namespace-wide extractor declaration was erased with one space"
        );
    }

    // -----------------------------------------------------------------
    // Entity fixtures.
    //
    // An entity is created BY a mention: the identity row carries only
    // the name tag, and the spelling is sealed under the writing
    // subject's data key. A fixture needs a key source and a
    // contributing subject even when all it wants is for an entity to
    // exist.
}

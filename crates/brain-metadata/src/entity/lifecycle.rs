//! The entity lifecycle.
//!
//! An entity row holds no name and no subject, so it is never deleted by
//! a request. It is **determined by the mentions that survive**, and four
//! events change what survives.
//!
//! ```text
//!  FORGET of a citing memory
//!    its citations and relation rows are archived with the text, so they
//!    are restorable. Other citations keep the spelling live; at grace
//!    expiry only the archived citations are removed.
//!
//!  ERASE of the last contributing subject
//!    phase 1 destroys the data key, so every spelling and citation of that subject —
//!    live and archived — is unrecoverable at once. There is no grace:
//!    the row is marked ORPHANED at phase 1 and collected at phase 2
//!
//!  ERASE of one contributor of several
//!    that subject's citations and relation rows go; the entity keeps the
//!    earliest surviving spelling's name, so the displayed name may
//!    change, and it loses exactly the edges that subject asserted
//!
//!  SPACE or NAMESPACE purge
//!    the space key is destroyed first, so no tag is computable and no
//!    mention is readable; the directory is released
//! ```
//!
//! ## Two rules decide every collection
//!
//! **Collection is on unrecoverability, never on residency.** An archived
//! mention is ciphertext under a live key and restorable by id, so an
//! entity whose mentions are all archived still has a name to restore and
//! is **not** collected.
//!
//! **A row is collected only when nothing readable cites it.** A
//! surviving statement or relation row keeps the row, **unnamed**, rather
//! than leaving a citation pointing at nothing. A statement citing a
//! collected entity does **not** become `Unsupported` — its evidence is
//! its own memory, which is intact, and that state is reserved for a
//! claim whose evidence is all gone.
//!
//! A knowledge-base entity has no contributing subject and no lifecycle
//! here: it is curated, and no erasure reaches it.

use crate::space_stats::GraphRowTable;
use std::num::NonZeroUsize;

use brain_core::{EntityId, MemoryId, RelationId};
use redb::{ReadableTable, WriteTransaction};

use super::ops::{
    entity_identity_get_inside_wtxn, entity_is_cited_inside_wtxn, entity_mention_views_inside_wtxn,
    entity_mentions_inside_wtxn, rendered_name_from, subject_mention_key_page,
    teardown_resolver_indexes, EntityOpError, MentionResidency,
};
use super::wtxn_rows::{
    mark_orphaned, memory_mention_keys, mention_records_identity, remove_mention,
    set_mention_archived,
};
use crate::cascade::{record_cascade_change, CascadeHistory};
use crate::relation::ops::relation_before_image;
use crate::space_history::HistoryChange;
use crate::tables::entity::{
    merged_from_bounds, EntityMetadata, ENTITIES_TABLE, ENTITY_BY_TYPE_TABLE,
    ENTITY_MERGED_FROM_TABLE,
};
use crate::tables::entity_mention::{
    citations_for_mention_bounds, relations_of_subject_bounds, EntityKeys, SubjectId,
    SubjectKeyState, ENTITY_MENTIONS_BY_SUBJECT_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
    RELATIONS_BY_SUBJECT_TABLE,
};
use crate::tables::relation::{
    relation_flags, RelationMetadata, RELATIONS_BY_SESSION_TABLE, RELATION_BY_EVIDENCE_TABLE,
    RELATION_METADATA_TABLE,
};
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Relation attribution.
// ---------------------------------------------------------------------------

/// Record which subject's memory asserted a relation.
///
/// A relation row needs no name tag — two entity ids and a declared type
/// are already comparable without one — but it does belong to the
/// subject whose memory asserted it, and it is erased with that
/// subject's data key. This index is the enumeration an erasure walks to
/// drop exactly the edges one subject asserted.
///
/// **One row, several contributors.** The write path folds a
/// byte-identical `(from, type, to)` repeat onto the existing row, and
/// that fold is keyed on content with no subject in it — so two subjects
/// asserting the same edge share one row rather than producing two. A
/// contributor's erasure must therefore remove its **attribution** and
/// take the row only when the last attribution goes, exactly as a shared
/// memory row survives until its last wrapping is destroyed. Erasing one
/// contributor of a shared edge must not delete another's.
pub fn relation_attribute_to_subject(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
    subject: SubjectId,
) -> Result<(), EntityOpError> {
    let mut t = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    t.insert(
        &(
            scope.namespace_id,
            scope.space_id_bytes,
            subject.to_bytes(),
            relation_id.to_bytes(),
        ),
        &(),
    )?;
    Ok(())
}

/// Every relation one subject asserted in one scope.
pub fn relations_asserted_by(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
) -> Result<Vec<RelationId>, EntityOpError> {
    let t = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let (lo, hi) = relations_of_subject_bounds(scope, subject);
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        out.push(RelationId::from_bytes(k.value().3));
    }
    Ok(out)
}

/// Relations whose evidence includes `memory_id`.
fn relations_evidenced_by(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<Vec<RelationId>, EntityOpError> {
    let t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let m = memory_id.to_be_bytes();
    let lo = (scope.namespace_id, scope.space_id_bytes, m, [0u8; 16]);
    let hi = (scope.namespace_id, scope.space_id_bytes, m, [0xFFu8; 16]);
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        out.push(RelationId::from_bytes(k.value().3));
    }
    Ok(out)
}

/// Move a relation row to the archive, or bring it back. Archived is a
/// row-store state, not a delete: the row is restorable for as long as
/// the grace window lasts.
fn set_relation_archived(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
    archived: bool,
    memory_id: MemoryId,
    history: &mut CascadeHistory,
) -> Result<bool, EntityOpError> {
    let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let Some(mut m) = t.get(&relation_id.to_bytes())?.map(|g| g.value()) else {
        return Ok(false);
    };
    if m.namespace_id != scope.namespace_id
        || m.space_id_bytes != scope.space_id_bytes
        || (m.flags & relation_flags::ARCHIVED != 0) == archived
    {
        return Ok(false);
    }
    let before =
        relation_before_image(relation_id, &m).map_err(|_| EntityOpError::MentionIndexCorrupt)?;
    if archived {
        m.flags |= relation_flags::ARCHIVED;
    } else {
        m.flags &= !relation_flags::ARCHIVED;
    }
    t.put_graph_row(wtxn, &relation_id.to_bytes(), &m)?;
    record_cascade_change(
        history,
        memory_id,
        m.evidence_inline
            .iter()
            .copied()
            .map(MemoryId::from_be_bytes),
        if archived {
            HistoryChange::RelationArchived(before)
        } else {
            HistoryChange::RelationRestored(before)
        },
    );
    Ok(true)
}

/// Physically remove a relation row, its edge rows and its three index
/// rows. The inverse of the relation insert, used where a relation's
/// payload is already unrecoverable or its grace window has closed.
fn remove_relation(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
) -> Result<bool, EntityOpError> {
    use crate::tables::edge::{self, EDGES_REVERSE_TABLE, EDGES_TABLE};
    use brain_core::{EdgeKindRef, NodeRef, RelationTypeId};

    let row: Option<RelationMetadata> = {
        let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        let found = t.get(&relation_id.to_bytes())?.map(|g| g.value());
        found
    };
    let Some(m) = row else {
        return Ok(false);
    };

    // Typed entity edges have no memory link count contribution.
    if let Some((from, to)) = m.entity_endpoints() {
        let mut edges = wtxn.open_table(EDGES_TABLE)?;
        let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE)?;
        let kind = EdgeKindRef::Typed(RelationTypeId::from(m.relation_type_id));
        edge::unlink(
            &mut edges,
            &mut reverse,
            NodeRef::Entity(from),
            kind,
            NodeRef::Entity(to),
            relation_id.to_bytes(),
        )
        .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
        if m.is_symmetric() && from != to {
            edge::unlink(
                &mut edges,
                &mut reverse,
                NodeRef::Entity(to),
                kind,
                NodeRef::Entity(from),
                relation_id.to_bytes(),
            )
            .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
        }
    }
    {
        let mut t = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
        for mem in &m.evidence_inline {
            t.remove(&(
                scope.namespace_id,
                scope.space_id_bytes,
                *mem,
                relation_id.to_bytes(),
            ))?;
        }
    }
    {
        let mut t = wtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
        t.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            m.session_id,
            relation_id.to_bytes(),
        ))?;
    }
    {
        let mut t = wtxn.open_table(RELATION_METADATA_TABLE)?;
        t.remove_graph_row(wtxn, &relation_id.to_bytes())?;
    }
    Ok(true)
}

/// Whether any subject still attributes this relation.
fn relation_has_any_contributor(
    wtxn: &WriteTransaction,
    scope: RowScope,
    relation_id: RelationId,
) -> Result<bool, EntityOpError> {
    let t = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        [0u8; 16],
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        [0xFFu8; 16],
        [0xFFu8; 16],
    );
    for entry in t.range(lo..=hi)? {
        let (k, _) = entry?;
        if k.value().3 == relation_id.to_bytes() {
            return Ok(true);
        }
    }
    Ok(false)
}

fn forget_subject_attribution(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    relation_id: RelationId,
) -> Result<(), EntityOpError> {
    let mut t = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    t.remove(&(
        scope.namespace_id,
        scope.space_id_bytes,
        subject.to_bytes(),
        relation_id.to_bytes(),
    ))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// FORGET.
// ---------------------------------------------------------------------------

/// What a `FORGET` did to the entity graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ForgetReport {
    pub history_events: CascadeHistory,
    /// Memory citations moved to the archive segment.
    pub archived_mentions: usize,
    /// Relation rows moved with them.
    pub archived_relations: usize,
    /// Entities a read now returns **unnamed**: every one of their
    /// mentions is archived. The rows are kept and nothing is collected
    /// — the archived mentions are still restorable.
    pub unnamed: Vec<EntityId>,
}

/// `FORGET` of one memory, as the entity graph sees it.
///
/// The mentions this memory produced and the relation rows it evidenced
/// move to the archive with the text, so they are restorable. No row is
/// deleted and no key is destroyed: a `FORGET` is a claim about storage,
/// not about keys, and it does not reach a snapshot or a backup.
///
/// An entity that loses its last **live** mention keeps its identity row
/// and is unnamed to a read until the grace window closes. It is not
/// collected, because an archived mention is ciphertext under a live key.
///
/// The `FORGET` cascade calls this in the same write transaction as the
/// statement and edge cascade, so a reader never sees a forgotten
/// memory's statements withdrawn while its entity still renders a name
/// derived from that memory. It must run **before** the edge cascade:
/// the relation rows it archives are the ones the memory's
/// `RELATION_BY_EVIDENCE` entries name, and the edge cascade removes
/// those entries.
///
/// # Errors
/// Storage errors, and [`EntityOpError::Key`] only if the keyring cannot
/// answer what is still readable.
pub fn entity_forget_memory(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<ForgetReport, EntityOpError> {
    let (mut report, touched) = archive_memory_citations(wtxn, scope, memory_id)?;
    for entity in touched {
        if !has_name(wtxn, keys, entity, MentionResidency::Live)? {
            report.unnamed.push(entity);
        }
    }
    Ok(report)
}

/// The archive half of [`entity_forget_memory`], without the unnamed-entity
/// report: the memory's citations and the relation rows it evidenced move
/// to the archive, restorable by [`entity_forget_revert`]. It reads no key,
/// so the report's `unnamed` list is always empty.
///
/// Like [`entity_forget_memory`] it must run before the relation cascade
/// removes the memory's `RELATION_BY_EVIDENCE` entries.
///
/// # Errors
/// Storage errors.
pub fn entity_archive_memory(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<ForgetReport, EntityOpError> {
    archive_memory_citations(wtxn, scope, memory_id).map(|(report, _)| report)
}

fn archive_memory_citations(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<(ForgetReport, Vec<EntityId>), EntityOpError> {
    let mut report = ForgetReport::default();
    let mut touched: Vec<EntityId> = Vec::new();
    for (entity, key) in memory_mention_keys(wtxn, scope, memory_id)? {
        if set_mention_archived(wtxn, scope, key, true)? {
            report.archived_mentions += 1;
        }
        if !touched.contains(&entity) {
            touched.push(entity);
        }
    }
    for relation in relations_evidenced_by(wtxn, scope, memory_id)? {
        if set_relation_archived(
            wtxn,
            scope,
            relation,
            true,
            memory_id,
            &mut report.history_events,
        )? {
            report.archived_relations += 1;
        }
    }
    Ok((report, touched))
}

/// Undo a `FORGET` inside its grace window: the archived mentions and
/// relation rows come back, and every entity they named is named again.
///
/// Outside the window there is nothing to restore, which is why the
/// archived rows are range-deleted at expiry rather than at the forget.
///
/// The memory's citation index enumerates the rows it still cites. A
/// spelling that another memory has since cited is already live and
/// outside the original memory's index. The undo journal carries the
/// evidence entries, confidence and currency that the forward pass
/// removed.
///
/// The restore surface refuses a hard-forgotten memory and one past
/// grace before it submits the phase that reaches here, so this is
/// reached only where the forget is reversible. The cascade calls it in
/// the same write transaction as the statement and relation revert, and
/// **after** it: the relation rows it un-archives are the ones the
/// revert puts back into `RELATION_BY_EVIDENCE`.
pub fn entity_forget_revert(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<ForgetReport, EntityOpError> {
    let mut report = ForgetReport::default();
    for (_, key) in memory_mention_keys(wtxn, scope, memory_id)? {
        if set_mention_archived(wtxn, scope, key, false)? {
            report.archived_mentions += 1;
        }
    }
    for relation in relations_evidenced_by(wtxn, scope, memory_id)? {
        if set_relation_archived(
            wtxn,
            scope,
            relation,
            false,
            memory_id,
            &mut report.history_events,
        )? {
            report.archived_relations += 1;
        }
    }
    Ok(report)
}

/// What a grace expiry collected.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CollectionReport {
    /// Memory citations range-deleted.
    pub deleted_mentions: usize,
    /// Relation rows removed.
    pub deleted_relations: usize,
    /// Entity rows whose id has stopped resolving.
    pub collected: Vec<EntityId>,
    /// Entity rows kept **unnamed** because something readable still
    /// cites them. A citation never points at nothing.
    pub kept_unnamed: Vec<EntityId>,
}

/// The grace window on a `FORGET` has closed: range-delete this memory's
/// archived citations and relation rows, then collect every entity that is
/// left with neither a readable mention nor a readable citation.
///
/// # Errors
/// Storage errors.
pub fn entity_forget_grace_expire(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<CollectionReport, EntityOpError> {
    let identity = mention_records_identity(wtxn, scope)?;
    let mut report = CollectionReport::default();
    let mut touched: Vec<EntityId> = Vec::new();

    for (entity, key) in memory_mention_keys(wtxn, scope, memory_id)? {
        let archived = {
            let t = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
            let found = t.get(&key)?.map(|g| g.value().is_archived());
            found.unwrap_or(false)
        };
        if !archived {
            // The citation was reverted, or was never archived by this
            // forget. Nothing expires that is still live.
            continue;
        }
        if remove_mention(wtxn, scope, identity, key)? {
            report.deleted_mentions += 1;
        }
        if !touched.contains(&entity) {
            touched.push(entity);
        }
    }
    for relation in relations_evidenced_by(wtxn, scope, memory_id)? {
        let archived = {
            let t = wtxn.open_table(RELATION_METADATA_TABLE)?;
            let found = t
                .get(&relation.to_bytes())?
                .map(|g| g.value().flags & relation_flags::ARCHIVED != 0);
            found.unwrap_or(false)
        };
        if archived && remove_relation(wtxn, scope, relation)? {
            report.deleted_relations += 1;
        }
    }

    for entity in touched {
        match try_collect(wtxn, keys, scope, entity)? {
            Collected::Yes => report.collected.push(entity),
            Collected::KeptUnnamed => report.kept_unnamed.push(entity),
            Collected::StillNamed => {}
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Erasure.
// ---------------------------------------------------------------------------

/// What erasure phase 1 did to the entity graph.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ErasureReport {
    /// Mentions whose plaintext this erasure made unrecoverable, and
    /// whose rows it then removed from the live store.
    pub mentions_removed: usize,
    /// Relation rows this subject asserted, removed outright.
    pub relations_removed: usize,
    /// Entities left with no recoverable mention at all: marked
    /// `ORPHANED`, their name tag destroyed with the index rows that
    /// carried it. There is no grace window — the key destruction
    /// already happened.
    pub orphaned: Vec<EntityId>,
    /// Entities that keep a name, now rendered from the earliest
    /// mention that survives. The displayed name may have changed; that
    /// is the accepted cost of the name living on a mention.
    pub renamed: Vec<EntityId>,
}

/// Erasure phase 1, for the entity graph.
///
/// The caller has already appended the destruction record, confirmed its
/// write-once replica and destroyed the subject's wrapped data key —
/// that destruction is the guarantee, and this is the live-store
/// bookkeeping that follows it.
///
/// Refuses unless the key source can cite the destruction record:
/// marking rows orphaned before the destruction that orphaned them would
/// record a guarantee that does not exist, and a key that merely does not
/// open is not that record — a purged space and a keystore behind its
/// own destruction log both look exactly like it.
///
/// For every entity the subject mentioned:
/// - if **no** mention of any subject is still recoverable, the row is
///   marked `ORPHANED` and its name tag is destroyed along with every
///   index row that named it. The row itself waits for phase 2, because
///   something readable may still cite it.
/// - otherwise the entity keeps the earliest surviving mention's name,
///   and loses exactly the edges this subject asserted.
///
/// The subject's spelling and citation rows are removed rather than left in place: the
/// payload is already unrecoverable, and the row's remaining columns
/// state which subject held it, in which space, at which instant. The
/// key destruction answers what the payload was; this answers the
/// membership question, in the live store, which is a different claim.
///
/// **The knowledge-base subject is refused.** Its id is the subject
/// column of every knowledge-space mention and relation — rows that name
/// the tenant and no end user — so a sweep carrying it would enumerate
/// and destroy precisely the rows no erasure may reach. No application
/// string derives that id, so no honest erasure request carries it.
///
/// # Errors
/// [`EntityOpError::Key`] carrying
/// [`crate::tables::entity_mention::MentionKeyError::KnowledgeBaseSubject`]
/// for the knowledge-base
/// subject, or unless the key source answers
/// [`SubjectKeyState::Erased`] for this subject.
pub fn entity_erase_subject_phase1(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    subject: SubjectId,
) -> Result<ErasureReport, EntityOpError> {
    let step = entity_erase_subject_step(wtxn, keys, scope, subject, NonZeroUsize::MAX)?;
    Ok(step.report)
}

/// One bounded step of [`entity_erase_subject_phase1`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SubjectGraphStep {
    report: ErasureReport,
    surviving: Vec<RelationId>,
    cited: Vec<MemoryId>,
    changed: usize,
    more: bool,
}

impl SubjectGraphStep {
    /// What this step did to the entity graph. An entity is decided in the
    /// step that removes the subject's last mention of it, so no entity is
    /// reported by two steps.
    #[must_use]
    pub fn report(&self) -> &ErasureReport {
        &self.report
    }

    /// Relations this step took the subject's attribution from that another
    /// subject still asserts.
    #[must_use]
    pub fn surviving(&self) -> &[RelationId] {
        &self.surviving
    }

    /// Memories cited by the mentions this step removed, in first-seen order.
    #[must_use]
    pub fn cited(&self) -> &[MemoryId] {
        &self.cited
    }

    /// Relation attributions and mentions this step removed.
    #[must_use]
    pub fn changed(&self) -> usize {
        self.changed
    }

    /// Whether the subject still asserts a relation or holds a mention in
    /// the scope.
    #[must_use]
    pub fn more(&self) -> bool {
        self.more
    }

    /// Consumes the step into its report.
    #[must_use]
    pub fn into_report(self) -> ErasureReport {
        self.report
    }
}

/// Erasure phase 1 for the entity graph, removing at most `limit` of the
/// subject's relation attributions and mentions, relations first.
///
/// Each step selects from the state it runs against: what an earlier step
/// removed is no longer listed, so repeating steps until
/// [`SubjectGraphStep::more`] is false reaches the state one unbounded call
/// reaches. Refusals are those of [`entity_erase_subject_phase1`].
///
/// # Errors
/// As [`entity_erase_subject_phase1`].
pub fn entity_erase_subject_step(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    subject: SubjectId,
    limit: NonZeroUsize,
) -> Result<SubjectGraphStep, EntityOpError> {
    if subject.is_knowledge_base() {
        return Err(EntityOpError::Key(
            crate::tables::entity_mention::MentionKeyError::KnowledgeBaseSubject,
        ));
    }
    match keys.subject_key_state(subject) {
        SubjectKeyState::Erased => {}
        SubjectKeyState::Live => {
            return Err(EntityOpError::Key(
                crate::tables::entity_mention::MentionKeyError::SubjectKeyStillLive,
            ))
        }
        SubjectKeyState::Unknown => {
            return Err(EntityOpError::Key(
                crate::tables::entity_mention::MentionKeyError::SubjectDestructionUnrecorded,
            ))
        }
    }
    let limit = limit.get();
    let identity = mention_records_identity(wtxn, scope)?;
    let mut step = SubjectGraphStep::default();

    for relation in relations_asserted_first_n(wtxn, scope, subject, limit)? {
        forget_subject_attribution(wtxn, scope, subject, relation)?;
        step.changed += 1;
        // The row goes only when nothing attributes it any more. A
        // shared edge outlives one contributor's erasure; the edge this
        // subject alone asserted does not.
        if relation_has_any_contributor(wtxn, scope, relation)? {
            step.surviving.push(relation);
        } else if remove_relation(wtxn, scope, relation)? {
            step.report.relations_removed += 1;
        }
    }

    let mut touched: Vec<EntityId> = Vec::new();
    let mut after = None;
    while step.changed < limit {
        let (page, next) = subject_mention_key_page(wtxn, scope, subject, after)?;
        if page.is_empty() {
            break;
        }
        for (entity, key, memory) in page {
            if step.changed == limit {
                break;
            }
            if remove_mention(wtxn, scope, identity, key)? {
                step.report.mentions_removed += 1;
            }
            step.changed += 1;
            if !touched.contains(&entity) {
                touched.push(entity);
            }
            if !step.cited.contains(&memory) {
                step.cited.push(memory);
            }
        }
        let Some(cursor) = next else { break };
        after = Some(cursor);
    }

    for entity in touched {
        // A later step removes the rest of this subject's mentions of the
        // entity and decides it then.
        if subject_mentions_entity(wtxn, scope, subject, entity)? {
            continue;
        }
        if has_name(wtxn, keys, entity, MentionResidency::LiveOrArchived)? {
            step.report.renamed.push(entity);
        } else {
            mark_orphaned(wtxn, keys, entity)?;
            step.report.orphaned.push(entity);
        }
    }
    step.more = !relations_asserted_first_n(wtxn, scope, subject, 1)?.is_empty()
        || !subject_mention_key_page(wtxn, scope, subject, None)?
            .0
            .is_empty();
    Ok(step)
}

/// The first `take` relations one subject asserted in one scope.
fn relations_asserted_first_n(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    take: usize,
) -> Result<Vec<RelationId>, EntityOpError> {
    let t = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let (lo, hi) = relations_of_subject_bounds(scope, subject);
    let mut out = Vec::new();
    for entry in t.range(lo..=hi)?.take(take) {
        let (k, _) = entry?;
        out.push(RelationId::from_bytes(k.value().3));
    }
    Ok(out)
}

/// Whether `subject` still holds a mention of `entity` in `scope`.
fn subject_mentions_entity(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject: SubjectId,
    entity: EntityId,
) -> Result<bool, EntityOpError> {
    let t = wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let (s, e) = (subject.to_bytes(), entity.to_bytes());
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        s,
        e,
        0,
        [0x00; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        s,
        e,
        u64::MAX,
        [0xFF; 16],
    );
    let found = t.range(lo..=hi)?.next().transpose()?.is_some();
    Ok(found)
}

/// Erasure phase 2, for the entity graph: collect the orphaned rows
/// nothing readable cites.
///
/// Scheduled against the deadline the receipt names. Phase 1 was the
/// guarantee; this removes residual structure.
///
/// # Errors
/// Storage errors.
pub fn entity_collect_orphaned(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
) -> Result<CollectionReport, EntityOpError> {
    let mut candidates: Vec<EntityId> = Vec::new();
    {
        let t = wtxn.open_table(ENTITIES_TABLE)?;
        for entry in t.iter()? {
            let (_, v) = entry?;
            let m = v.value();
            if m.scope() == scope && m.is_orphaned() {
                candidates.push(m.entity_id());
            }
        }
    }
    let mut report = CollectionReport::default();
    for entity in candidates {
        match try_collect(wtxn, keys, scope, entity)? {
            Collected::Yes => report.collected.push(entity),
            Collected::KeptUnnamed => report.kept_unnamed.push(entity),
            Collected::StillNamed => {}
        }
    }
    Ok(report)
}

// ---------------------------------------------------------------------------
// Collection.
// ---------------------------------------------------------------------------

/// The outcome of testing one entity row for collection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Collected {
    /// The row is gone and its id has stopped resolving.
    Yes,
    /// Nothing readable names the entity, but something readable cites
    /// it, so the row stays — unnamed. A citation never points at
    /// nothing, and the citing statement does not become `Unsupported`:
    /// its evidence is its own memory, which is intact.
    ///
    /// A **merge redirect** keeps the row by the same rule. A merge
    /// leaves the merged entity's mentions where they are and reroutes
    /// its statements and relations onto the survivor, so the merged row
    /// is named by mentions and cited by nothing — and collecting it
    /// would stop the merged id resolving and leave the unmerge with no
    /// row to restore from. A **merge survivor** is kept too: every
    /// entity merged into it redirects to its row, and its
    /// `entity_merged_from` rows name it.
    KeptUnnamed,
    /// A mention is still recoverable, so the entity still has a name.
    /// Residency is not recoverability: an archived mention counts here.
    StillNamed,
}

/// Test one entity row for collection and act on the answer.
///
/// Four things keep a row: a recoverable mention, a merge redirect out
/// of it, an entity merged into it, and a readable citation of it. A row
/// with none of the four is collected and its id stops resolving, so
/// collection never leaves an `entity_merged_from` row naming a missing
/// entity.
///
/// # Errors
/// Storage errors.
pub fn try_collect(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    entity_id: EntityId,
) -> Result<Collected, EntityOpError> {
    let Some(row) = entity_identity_get_inside_wtxn(wtxn, entity_id)? else {
        return Ok(Collected::Yes);
    };
    if has_name(wtxn, keys, entity_id, MentionResidency::LiveOrArchived)? {
        return Ok(Collected::StillNamed);
    }
    // A merged row is a redirect: the merged id resolves through it and
    // an unmerge restores from it, so it is kept however little names
    // it. The merge rerouted its statements and relations onto the
    // survivor, so the citation test below answers for the survivor and
    // never for this row.
    if row.merged_into_bytes.is_some() {
        return Ok(Collected::KeptUnnamed);
    }
    if has_merged_from(wtxn, scope, entity_id)? {
        return Ok(Collected::KeptUnnamed);
    }
    if entity_is_cited_inside_wtxn(wtxn, scope, entity_id)? {
        return Ok(Collected::KeptUnnamed);
    }
    collect(wtxn, keys, &row)?;
    Ok(Collected::Yes)
}

/// Remove an entity row, every index row that reached it, and the spelling
/// citations nothing can read any more. Its id stops resolving.
fn collect(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    row: &EntityMetadata,
) -> Result<(), EntityOpError> {
    let scope = row.scope();
    let identity = mention_records_identity(wtxn, scope)?;
    teardown_resolver_indexes(wtxn, keys, row)?;
    for m in entity_mentions_inside_wtxn(wtxn, row.entity_id())? {
        let mut batch = Vec::with_capacity(64);
        loop {
            batch.clear();
            {
                let citations = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
                let (lo, hi) = citations_for_mention_bounds(m.key());
                for entry in citations.range(lo..=hi)?.take(64) {
                    let (key, _) = entry?;
                    batch.push(key.value());
                }
            }
            if batch.is_empty() {
                break;
            }
            for key in batch.drain(..) {
                remove_mention(wtxn, scope, identity, key)?;
            }
        }
    }
    {
        let mut t = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
        t.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            row.entity_type_id,
            row.entity_id_bytes,
        ))?;
    }
    {
        let mut t = wtxn.open_table(ENTITIES_TABLE)?;
        t.remove_graph_row(wtxn, &row.entity_id_bytes)?;
    }
    Ok(())
}

/// Whether any entity was merged directly into `survivor` in `scope`.
fn has_merged_from(
    wtxn: &WriteTransaction,
    scope: RowScope,
    survivor: EntityId,
) -> Result<bool, EntityOpError> {
    let t = wtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
    let (lo, hi) = merged_from_bounds(scope, survivor);
    let first = t.range(lo..=hi)?.next().transpose()?.is_some();
    Ok(first)
}

fn has_name(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity_id: EntityId,
    residency: MentionResidency,
) -> Result<bool, EntityOpError> {
    let Some(row) = entity_identity_get_inside_wtxn(wtxn, entity_id)? else {
        return Ok(false);
    };
    let mentions = entity_mention_views_inside_wtxn(wtxn, keys, entity_id)?;
    Ok(rendered_name_from(row.scope(), keys, &mentions, residency).is_some())
}

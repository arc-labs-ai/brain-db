//! The FORGET cascade inside one space generation.
//!
//! A FORGET of a memory and its cascade commit in the same write transaction,
//! so the one WAL record that carries the FORGET reproduces both on replay.
//! Every clock the cascade reads is the FORGET's own record time.
//!
//! A memory leaving the active set takes with it what it alone evidenced:
//!
//! - each live statement citing it loses that evidence entry and is re-scored;
//!   a statement left with no evidence is tombstoned `SourceMemoryForgotten`.
//!   A statement with other evidence survives.
//! - its entity citations, and the relation rows it evidenced, are archived.
//!   An entity's mention count counts active citing memories only, so it drops
//!   with the FORGET.
//! - an entity it cited loses its class tags when no active memory cites the
//!   entity, or anything merged into it, any more. A merged entity's tags are
//!   held by its survivor, so the test runs over the survivor's merge tree.
//! - each typed relation citing it loses that evidence; a relation left with
//!   none is tombstoned.
//! - its active assertion set and receipt leave the live table. A soft FORGET
//!   retains the sealed set for a restore during grace.
//! - its pending schema rebuild ticket is canceled. The extraction queue row
//!   survives only while the original write still owes extraction settlement.
//!
//! A hard FORGET also withdraws the memory's place in write order: its claims
//! leave the cell log and its relations the edge log, the cells and edge
//! groups they entered are folded again without them, and its kind votes
//! leave the entities it named, so those end as if it had never been
//! written. A re-derivation withdraws its previous set the same way.
//!
//! A hard FORGET also removes the memory from every shared related group
//! (shared entity, relation pair, exchange); a soft FORGET keeps those
//! memberships so a restore lists the memory again.
//!
//! Memory-to-memory edges stay: reads hide an edge whose endpoint is not
//! active, and a restore brings it back with the memory. Succession links are
//! the exception: the tombstone takes the memory off its event-time timeline,
//! its own succession links go and its predecessor links to its successor
//! (`space_link`'s succession), and a restore queues it to be placed again.
//!
//! A soft FORGET journals an undo record per changed statement and relation,
//! and one per class tag it removed, each expiring at the FORGET's record time plus the forget grace passed by the
//! caller. [`revert_space_forget`] replays them when the memory is restored before
//! that expiry. A hard FORGET journals nothing, and a hard FORGET of a
//! soft-forgotten memory discards the undo records the soft one left: the
//! cascade can no longer be reverted.

use std::collections::{btree_map::Entry, BTreeMap, BTreeSet};

use crate::StatementWriteTransaction;
use brain_core::derivation_order::OriginKey;
use brain_core::truth::WriterChannel;
use brain_core::{
    EdgeKindRef, EntityId, EntityTypeId, EvidenceEntry, EvidenceOverflowId, EvidenceRef, MemoryId,
    NodeRef, RelationId, RelationTypeId, StatementId, TombstoneReason,
};
use redb::{MultimapTableDefinition, ReadableTable, TableDefinition, WriteTransaction};

use crate::cascade::{
    cascade_forget_to_cited_statements, cascade_forget_to_relations, cascade_revert_forget,
    CascadeHistory, CascadeRevertError, EdgeCascadeError, ForgetGrace, UndoWriteCtx,
};
use crate::entity::lifecycle::{
    citation_support, entity_archive_memory, entity_forget_revert, CitationSupport,
};
use crate::entity::ops::{
    entity_identity_get_inside_wtxn, entity_withdraw_kind_votes, EntityOpError,
    MERGE_REDIRECT_MAX_HOPS,
};
use crate::evidence_reclaim::{read_statement_evidence_entries_w, rescore_after_removal};
use crate::extraction::queue::{extraction_queue_remove, ExtractionQueueError};
use crate::relation::ops::{relation_before_image, relation_tombstone, relation_withdraw_origin};
use crate::space_assertion::AssertionProjection;
use crate::space_derivation::{
    discard_document, outstanding_extraction_write, SpaceDerivationCorruption, SpaceDerivationError,
};
use crate::space_history::{HistoryRelation, HistoryStatement};
use crate::space_related::{remove_related_memberships, RelatedIndexError};
use crate::space_schema::{SchemaRebuildError, SchemaRebuildState};
use crate::space_settlement::{memory_resolution, SettlementError};
use crate::space_stats::GraphRowTable;
use crate::statement::{
    pack_evidence_entries, reclaim_evidence_overflow, statement_tombstone, withdraw_origin_claims,
    StatementOpError,
};
use crate::tables::edge::{
    derived_by, link, origin, unlink, zero_disambiguator, EdgeData, EdgeKey, EDGES_REVERSE_TABLE,
    EDGES_TABLE,
};
use crate::tables::entity_class::ClassTagWriter;
use crate::tables::entity_mention::{
    citation_key_of_by_memory, mentions_of_memory_bounds, remove_citation, MentionCitationKey,
    ENTITY_MENTIONS_BY_MEMORY_TABLE,
};
use crate::tables::forget_undo::{forget_undo_memory_bounds, FORGET_UNDO_LOG_TABLE};
use crate::tables::memory::restore_deadline;
use crate::tables::relation::{RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{EvidenceEntryRow, OpenStatementRows};
use crate::tables::{
    AssertionForgetUndoKey, SPACE_ASSERTION_FORGET_UNDO_TABLE, SPACE_ASSERTION_SETS_TABLE,
};

const ASSERTION_CITATIONS: MultimapTableDefinition<AssertionForgetUndoKey, MentionCitationKey> =
    MultimapTableDefinition::new("__space_assertion_mention_citations");
const ASSERTION_MENTION_EDGES: MultimapTableDefinition<AssertionForgetUndoKey, [u8; 16]> =
    MultimapTableDefinition::new("__space_assertion_mention_edges");
const ASSERTION_RELATION_EVIDENCE: MultimapTableDefinition<AssertionForgetUndoKey, [u8; 16]> =
    MultimapTableDefinition::new("__space_assertion_relation_evidence");

/// `(namespace_id, space, forgotten memory, entity, class type id)`.
pub type ForgottenClassTagKey = (u32, [u8; 16], [u8; 16], [u8; 16], u32);

/// The class tags a soft FORGET removed, by the memory whose FORGET removed
/// them. A restore of that memory tags them again; a hard FORGET of it
/// discards them.
pub const FORGOTTEN_CLASS_TAGS_TABLE: TableDefinition<'static, ForgottenClassTagKey, ()> =
    TableDefinition::new("__space_forgotten_class_tags");

/// The inclusive range of [`FORGOTTEN_CLASS_TAGS_TABLE`] rows of `scope`.
#[must_use]
pub fn forgotten_class_tags_scope_bounds(
    scope: RowScope,
) -> (ForgottenClassTagKey, ForgottenClassTagKey) {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    (
        (ns, space, [0; 16], [0; 16], 0),
        (ns, space, [0xff; 16], [0xff; 16], u32::MAX),
    )
}

fn forgotten_class_tags_memory_bounds(
    scope: RowScope,
    memory: MemoryId,
) -> (ForgottenClassTagKey, ForgottenClassTagKey) {
    let (ns, space, memory) = (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    );
    (
        (ns, space, memory, [0; 16], 0),
        (ns, space, memory, [0xff; 16], u32::MAX),
    )
}

/// What withdrawing a write's place in write order did beyond withdrawing its
/// evidence.
#[derive(Default)]
pub struct OriginWithdrawal {
    /// Rows of the write's claims a re-folded cell retired, each as it stood
    /// before.
    pub statements_retired: Vec<HistoryStatement>,
    /// Rows of the write's relations a re-folded group tombstoned, each as it
    /// stood before.
    pub relations_tombstoned: Vec<HistoryRelation>,
}

/// Withdraw the kind votes the write at `origin` cast on the entities
/// `memory` cites, so each entity holds the kind the remaining evidence gives
/// it. Runs while the memory's citations still name those entities.
pub fn withdraw_origin_votes(
    txn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    origin: OriginKey,
) -> Result<(), SpaceDerivationError> {
    let entities: BTreeSet<EntityId> = {
        let index = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        let (lo, hi) = mentions_of_memory_bounds(scope, memory);
        let mut entities = BTreeSet::new();
        for entry in index.range(lo..=hi)? {
            entities.insert(EntityId::from_bytes(entry?.0.value().3));
        }
        entities
    };
    for entity in entities {
        entity_withdraw_kind_votes(txn, entity, (origin, memory))?;
    }
    Ok(())
}

/// Withdraw the claims and relations `memory`, derived from the write at
/// `origin`, logged, after its evidence was withdrawn: every cell and edge group they entered is folded
/// again without them where its rows are a fold of its log, and their rows
/// are retired with `reason` at `at`.
pub fn withdraw_origin_order(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    origin: OriginKey,
    reason: TombstoneReason,
    at: u64,
) -> Result<OriginWithdrawal, SpaceDerivationError> {
    let cells = withdraw_origin_claims(txn, scope, origin, memory, reason, at)?;
    let relations_tombstoned = relation_withdraw_origin(txn, scope, origin, memory, at)?;
    tracing::debug!(
        target: "brain_metadata::statement",
        origin = origin.lsn(),
        cells_refolded = cells.refolded,
        statements_retired = cells.retired.len(),
        relations_tombstoned = relations_tombstoned.len(),
        "write withdrawn from write order",
    );
    Ok(OriginWithdrawal {
        statements_retired: cells
            .retired
            .iter()
            .map(|(row, evidence)| HistoryStatement {
                id: row.statement_id_bytes,
                confidence: row.confidence,
                valid_from: row.valid_from_unix_nanos,
                valid_to: row.valid_to_unix_nanos,
                superseded_by: row.superseded_by_bytes,
                tombstoned_at: row.tombstoned_at_unix_nanos,
                evidence: evidence.clone(),
            })
            .collect(),
        relations_tombstoned,
    })
}

/// What withdrawing one source's evidence did to a statement.
pub enum StatementWithdrawal {
    /// The statement held no live evidence of the source, so nothing a reader
    /// sees changed.
    Untouched,
    /// The source was the live statement's last evidence: it is retired.
    Retired(HistoryStatement),
    /// Other evidence keeps the statement live without the source's entry.
    EvidenceDropped,
}

/// What withdrawing one source's evidence did to a relation it evidenced.
pub enum RelationWithdrawal {
    /// The source was the relation's last evidence: it is tombstoned.
    Tombstoned(HistoryRelation),
    /// Other evidence keeps the relation without the source.
    EvidenceDropped(HistoryRelation),
}

/// The projections a source's previous assertion set no longer holds.
pub struct AssertionWithdrawal {
    /// Each relation the source evidenced, as it was before the withdrawal.
    pub relations: Vec<RelationWithdrawal>,
    /// Each entity the source mentioned.
    pub entities: Vec<EntityId>,
}

/// Effects added by the active assertion set of one source.
#[derive(Clone, Copy)]
pub struct AssertionProjectionSource {
    scope: RowScope,
    memory: MemoryId,
}

impl AssertionProjectionSource {
    pub fn new(scope: RowScope, memory: MemoryId) -> Self {
        Self { scope, memory }
    }

    fn key(self) -> AssertionForgetUndoKey {
        assertion_undo_key(self.scope, self.memory)
    }

    fn citations(
        self,
        txn: &WriteTransaction,
        entity: EntityId,
    ) -> Result<Vec<MentionCitationKey>, SpaceDerivationError> {
        let (ns, space, source) = self.key();
        let entity = entity.to_bytes();
        let lo = (ns, space, source, entity, 0, [0; 16]);
        let hi = (ns, space, source, entity, u64::MAX, [u8::MAX; 16]);
        let index = txn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
        let keys = index
            .range(lo..=hi)?
            .map(|entry| entry.map(|(key, _)| citation_key_of_by_memory(key.value())))
            .collect::<Result<_, _>>()?;
        Ok(keys)
    }

    pub fn record_relation(
        self,
        txn: &WriteTransaction,
        proposed: RelationId,
        stored: RelationId,
    ) -> Result<(), SpaceDerivationError> {
        let mut relations = txn.open_table(RELATION_METADATA_TABLE)?;
        let id = stored.to_bytes();
        let mut row = relations
            .get(id)?
            .map(|row| row.value())
            .ok_or(SpaceDerivationCorruption::MissingProjection)?;
        if row.scope() != self.scope {
            return Err(SpaceDerivationCorruption::WrongOwner.into());
        }
        let key = self.key();
        if proposed != stored {
            if row.evidence_inline.is_empty() || row.evidence_inline.contains(&key.2) {
                return Ok(());
            }
            row.evidence_inline.push(key.2);
            relations.put_graph_row(txn, &id, &row)?;
            txn.open_table(RELATION_BY_EVIDENCE_TABLE)?
                .insert((key.0, key.1, key.2, id), ())?;
        }
        txn.open_multimap_table(ASSERTION_RELATION_EVIDENCE)?
            .insert(key, id)?;
        Ok(())
    }

    /// Remove the source's evidence entry written by `writer` from the
    /// statement, retiring the statement when no evidence remains.
    pub fn withdraw_statement(
        self,
        txn: &StatementWriteTransaction,
        id: StatementId,
        writer: WriterChannel,
        at: u64,
    ) -> Result<StatementWithdrawal, SpaceDerivationError> {
        drop_statement_evidence(txn, self.scope, id, at, |entry| {
            entry.key() == (writer.source_group(), self.memory)
        })
    }

    /// Remove the source's mention citations, its mention edges and its
    /// evidence on the relations it evidenced.
    pub fn withdraw(
        self,
        txn: &StatementWriteTransaction,
        at: u64,
    ) -> Result<AssertionWithdrawal, SpaceDerivationError> {
        let mut withdrawal = AssertionWithdrawal {
            relations: Vec::new(),
            entities: Vec::new(),
        };
        let key = self.key();
        let identity = crate::entity::mention_records_identity(txn, self.scope)
            .map_err(EntityOpError::from)?;
        for entry in txn
            .open_multimap_table(ASSERTION_CITATIONS)?
            .remove_all(key)?
        {
            remove_citation(txn, self.scope, identity, entry?.value())
                .map_err(EntityOpError::from)?;
        }
        {
            let mut edges = txn.open_table(EDGES_TABLE)?;
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
            for entry in txn
                .open_multimap_table(ASSERTION_MENTION_EDGES)?
                .remove_all(key)?
            {
                let entity = EntityId::from_bytes(entry?.value());
                withdrawal.entities.push(entity);
                if !self.citations(txn, entity)?.is_empty() {
                    continue;
                }
                unlink(
                    &mut edges,
                    &mut reverse,
                    NodeRef::Memory(self.memory),
                    EdgeKindRef::Mentions,
                    NodeRef::Entity(entity),
                    zero_disambiguator(),
                )?;
            }
        }
        for entry in txn
            .open_multimap_table(ASSERTION_RELATION_EVIDENCE)?
            .remove_all(key)?
        {
            if let Some(relation) = self.withdraw_relation(txn, entry?.value(), at)? {
                withdrawal.relations.push(relation);
            }
        }
        Ok(withdrawal)
    }

    fn withdraw_relation(
        self,
        txn: &WriteTransaction,
        id: [u8; 16],
        at: u64,
    ) -> Result<Option<RelationWithdrawal>, SpaceDerivationError> {
        let (ns, space, memory) = self.key();
        let mut relations = txn.open_table(RELATION_METADATA_TABLE)?;
        let Some(mut row) = relations.get(id)?.map(|row| row.value()) else {
            return Ok(None);
        };
        if row.scope() != self.scope {
            return Err(SpaceDerivationCorruption::WrongOwner.into());
        }
        let image = relation_before_image(RelationId::from_bytes(id), &row)?;
        let live = !row.is_tombstoned();
        let before = row.evidence_inline.len();
        row.evidence_inline.retain(|source| *source != memory);
        if row.evidence_inline.len() == before {
            return Ok(None);
        }
        txn.open_table(RELATION_BY_EVIDENCE_TABLE)?
            .remove((ns, space, memory, id))?;
        relations.put_graph_row(txn, &id, &row)?;
        drop(relations);
        if row.evidence_inline.is_empty() {
            let (from, to) = row
                .entity_endpoints()
                .ok_or(SpaceDerivationCorruption::MissingProjection)?;
            let kind = EdgeKindRef::Typed(RelationTypeId::from(row.relation_type_id));
            let mut edges = txn.open_table(EDGES_TABLE)?;
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
            unlink(
                &mut edges,
                &mut reverse,
                NodeRef::Entity(from),
                kind,
                NodeRef::Entity(to),
                id,
            )?;
            if row.is_symmetric() && from != to {
                unlink(
                    &mut edges,
                    &mut reverse,
                    NodeRef::Entity(to),
                    kind,
                    NodeRef::Entity(from),
                    id,
                )?;
            }
            relation_tombstone(txn, RelationId::from_bytes(id), at)?;
            return Ok(live.then_some(RelationWithdrawal::Tombstoned(image)));
        }
        Ok(live.then_some(RelationWithdrawal::EvidenceDropped(image)))
    }

    fn discard_ownership(self, txn: &WriteTransaction) -> Result<(), SpaceForgetCascadeError> {
        let key = self.key();
        txn.open_multimap_table(ASSERTION_CITATIONS)?
            .remove_all(key)?;
        txn.open_multimap_table(ASSERTION_MENTION_EDGES)?
            .remove_all(key)?;
        txn.open_multimap_table(ASSERTION_RELATION_EVIDENCE)?
            .remove_all(key)?;
        Ok(())
    }
}

fn drop_statement_evidence(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    at: u64,
    withdrawn: impl Fn(&EvidenceEntry) -> bool,
) -> Result<StatementWithdrawal, SpaceDerivationError> {
    let mut statements = txn.open_statement_rows_mut()?;
    let Some(mut row) = statements.get(id.to_bytes())?.map(|row| row.value()) else {
        return Ok(StatementWithdrawal::Untouched);
    };
    if row.scope() != scope {
        return Err(SpaceDerivationCorruption::WrongOwner.into());
    }
    let prior_evidence = read_statement_evidence_entries_w(txn, &row)?;
    let (withdrawn, evidence): (Vec<_>, Vec<_>) =
        prior_evidence.iter().copied().partition(withdrawn);
    if withdrawn.is_empty() {
        return Ok(StatementWithdrawal::Untouched);
    }
    let live = !row.is_tombstoned();
    if evidence.is_empty() {
        let before = HistoryStatement {
            evidence: withdrawn,
            ..HistoryStatement::from_row(&row, &[])
        };
        drop(statements);
        statement_tombstone(txn, id, TombstoneReason::ExtractorRetraction, at)?;
        return Ok(if live {
            StatementWithdrawal::Retired(before)
        } else {
            StatementWithdrawal::Untouched
        });
    }
    let mut lost_sources: BTreeSet<_> = withdrawn.iter().map(|entry| entry.memory_id).collect();
    for entry in &evidence {
        lost_sources.remove(&entry.memory_id);
    }
    for memory in lost_sources {
        row.remove_canonical_citations(memory);
        txn.set_statement_evidence(&row, memory.to_be_bytes(), false)?;
        crate::space_occurrence::forget_event_fact(txn, id, Some(memory))
            .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
    }
    let rescored = rescore_after_removal(&mut row, &evidence, &prior_evidence, at);
    let prior = row.evidence_overflow_id_bytes.map(EvidenceOverflowId::from);
    let packed = pack_evidence_entries(txn, scope, evidence, at)?;
    match &packed {
        EvidenceRef::Inline(entries) => {
            row.evidence_inline = entries.iter().map(EvidenceEntryRow::from_entry).collect();
            row.evidence_overflow_id_bytes = None;
        }
        EvidenceRef::Overflow(id) => {
            row.evidence_inline.clear();
            row.evidence_overflow_id_bytes = Some(id.to_bytes());
        }
    }
    if let Some(prior) = prior {
        if packed != EvidenceRef::Overflow(prior) {
            reclaim_evidence_overflow(txn, scope, &EvidenceRef::Overflow(prior))?;
        }
    }
    statements.put_graph_row(&id.to_bytes(), &row)?;
    drop(statements);
    rescored.finish(txn)?;
    Ok(if live {
        StatementWithdrawal::EvidenceDropped
    } else {
        StatementWithdrawal::Untouched
    })
}

/// What withdrawing a fact took from the assertions that projected it.
pub struct FactWithdrawal {
    /// Each relation a source stopped evidencing, with that source.
    pub relations: Vec<(MemoryId, RelationWithdrawal)>,
    /// Every other claim those assertions filed that now stands on nothing:
    /// no assertion projects it and it cites no memory but the withdrawn
    /// assertions' sources. The caller withdraws each as it withdrew the fact.
    pub claims: Vec<StatementId>,
    /// Each source that stopped evidencing a surviving claim, with the claim's before-image.
    pub evidence_dropped: Vec<(MemoryId, HistoryStatement)>,
}

/// Withdraws everything the assertions that projected `fact` projected
/// besides the fact itself: each assertion's search document, its source's
/// evidence on every relation no other assertion of that source still
/// projects, and its projection of every other claim it filed. A relation
/// left without evidence is tombstoned and unlinked from the graph, and a
/// source that no longer evidences a relation leaves its related group. A
/// claim another assertion still projects stays. A claim with evidence
/// from another memory loses the withdrawn sources' evidence. Claims
/// supported only by the withdrawn sources are returned for the caller
/// to withdraw.
pub fn withdraw_fact_projections(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    fact: StatementId,
    at: u64,
) -> Result<FactWithdrawal, SpaceDerivationError> {
    let mut relations = Vec::new();
    let mut filed = BTreeSet::new();
    let origins = AssertionProjection::Statement(fact).origins(txn)?;
    let sources: BTreeSet<MemoryId> = origins.iter().map(|(memory, _)| *memory).collect();
    for (memory, assertion) in origins {
        let source = AssertionProjectionSource::new(scope, memory);
        for projection in
            AssertionProjection::remove_for_assertion(txn, memory, assertion.ordinal())?
        {
            match projection {
                AssertionProjection::Document(id) => {
                    discard_document(txn, scope, memory, id)?;
                }
                AssertionProjection::Relation(id) => {
                    if projection.projected_from(txn, memory)? {
                        continue;
                    }
                    txn.open_multimap_table(ASSERTION_RELATION_EVIDENCE)?
                        .remove(source.key(), id.to_bytes())?;
                    if let Some(withdrawal) = source.withdraw_relation(txn, id.to_bytes(), at)? {
                        crate::space_derivation::refresh_relation_pair(
                            txn,
                            scope,
                            memory,
                            id.to_bytes(),
                        )?;
                        relations.push((memory, withdrawal));
                    }
                }
                AssertionProjection::Statement(claim) if claim != fact => {
                    filed.insert(claim);
                }
                AssertionProjection::Statement(_) | AssertionProjection::Occurrence(_) => {}
            }
        }
    }
    let mut claims = Vec::new();
    let mut evidence_dropped = Vec::new();
    for claim in filed {
        if !AssertionProjection::Statement(claim)
            .origins(txn)?
            .is_empty()
        {
            continue;
        }
        let row = txn
            .open_statement_rows()?
            .get(&claim.to_bytes())?
            .map(|guard| guard.value());
        let Some(row) = row.filter(|row| row.scope() == scope && !row.is_tombstoned()) else {
            continue;
        };
        let cited = read_statement_evidence_entries_w(txn, &row)?;
        let withdrawn = |entry: &EvidenceEntry| sources.contains(&entry.memory_id);
        if cited.iter().all(withdrawn) {
            claims.push(claim);
        } else if matches!(
            drop_statement_evidence(txn, scope, claim, at, withdrawn)?,
            StatementWithdrawal::EvidenceDropped
        ) {
            let memories: BTreeSet<_> = cited
                .iter()
                .filter(|entry| withdrawn(entry))
                .map(|entry| entry.memory_id)
                .collect();
            let before = HistoryStatement {
                evidence: cited,
                ..HistoryStatement::from_row(&row, &[])
            };
            evidence_dropped.extend(memories.into_iter().map(|memory| (memory, before.clone())));
        }
    }
    Ok(FactWithdrawal {
        relations,
        claims,
        evidence_dropped,
    })
}

pub struct AssertionMentionWrites {
    source: AssertionProjectionSource,
    previous_citations: BTreeMap<EntityId, Vec<MentionCitationKey>>,
}

impl AssertionMentionWrites {
    pub fn new(source: AssertionProjectionSource) -> Self {
        Self {
            source,
            previous_citations: BTreeMap::new(),
        }
    }

    pub fn before_mention(
        &mut self,
        txn: &WriteTransaction,
        entity: EntityId,
    ) -> Result<(), SpaceDerivationError> {
        if let Entry::Vacant(entry) = self.previous_citations.entry(entity) {
            entry.insert(self.source.citations(txn, entity)?);
        }
        Ok(())
    }

    pub fn record_mentions(self, txn: &WriteTransaction) -> Result<(), SpaceDerivationError> {
        let key = self.source.key();
        let mut owned = txn.open_multimap_table(ASSERTION_CITATIONS)?;
        for (entity, previous) in self.previous_citations {
            for citation in self.source.citations(txn, entity)? {
                if previous.binary_search(&citation).is_err() {
                    owned.insert(key, citation)?;
                }
            }
        }
        Ok(())
    }

    pub fn link_mention(
        &self,
        txn: &WriteTransaction,
        entity: EntityId,
        at: u64,
    ) -> Result<(), SpaceDerivationError> {
        let key = EdgeKey {
            from: NodeRef::Memory(self.source.memory),
            kind: EdgeKindRef::Mentions,
            to: NodeRef::Entity(entity),
            disambiguator: zero_disambiguator(),
        };
        let mut edges = txn.open_table(EDGES_TABLE)?;
        if edges.get(key.encode().as_slice())?.is_none() {
            let mut reverse = txn.open_table(EDGES_REVERSE_TABLE)?;
            let data = EdgeData::new(1.0, origin::AUTO_DERIVED, derived_by::EXTRACTOR_WORKER, at);
            link(
                &mut edges,
                &mut reverse,
                key.from,
                key.kind,
                key.to,
                key.disambiguator,
                &data,
            )?;
            txn.open_multimap_table(ASSERTION_MENTION_EDGES)?
                .insert(self.source.key(), entity.to_bytes())?;
        }
        Ok(())
    }
}

/// How a committed FORGET changed its memory, which decides its cascade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceForgetTransition {
    /// An active memory was soft-forgotten: the cascade runs and is reversible.
    SoftFromActive,
    /// An active memory was hard-forgotten: the cascade runs and is final.
    HardFromActive,
    /// A soft-forgotten memory was hard-forgotten: its cascade already ran and
    /// becomes final.
    HardFromSoft,
}

impl SpaceForgetTransition {
    /// The transition a FORGET in `hard` mode makes from the memory's prior
    /// state, or `None` when it changes nothing the cascade owns.
    #[must_use]
    pub fn of(prior: SpaceMemoryState, hard: bool) -> Option<Self> {
        match (prior, hard) {
            (SpaceMemoryState::Active, false) => Some(Self::SoftFromActive),
            (SpaceMemoryState::Active, true) => Some(Self::HardFromActive),
            (SpaceMemoryState::SoftForgotten, true) => Some(Self::HardFromSoft),
            (SpaceMemoryState::SoftForgotten, false)
            | (SpaceMemoryState::HardForgotten | SpaceMemoryState::Absent, _) => None,
        }
    }
}

/// A memory's lifecycle in its space generation before a FORGET or restore.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpaceMemoryState {
    Active,
    SoftForgotten,
    HardForgotten,
    /// No row of this space holds the memory.
    Absent,
}

/// What one space FORGET cascade changed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpaceForgetCascade {
    pub history_events: CascadeHistory,
    /// Statements tombstoned because their last evidence was forgotten.
    pub statements_tombstoned: Vec<StatementId>,
    /// Statements that lost the forgotten evidence and kept other evidence.
    pub statements_evidence_dropped: Vec<StatementId>,
    /// Entity citations moved to the archive.
    pub mentions_archived: usize,
    /// Relation rows moved to the archive with the citations.
    pub relations_archived: usize,
    /// Relations tombstoned because their last evidence was forgotten.
    pub relations_tombstoned: u64,
    /// Relations that lost the forgotten evidence and kept other evidence.
    pub relations_evidence_dropped: u64,
    /// Undo records discarded by a hard FORGET of a soft-forgotten memory.
    pub undo_discarded: u64,
}

/// What one space restore reverted.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpaceForgetRevert {
    pub history_events: CascadeHistory,
    pub statements_reverted: u64,
    pub statements_untombstoned: u64,
    pub relations_reverted: u64,
    pub relations_untombstoned: u64,
    pub mentions_restored: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceForgetCascadeError {
    #[error("assertion projection cleanup: {0}")]
    Assertion(#[from] crate::AssertionTableError),
    #[error("statement cascade: {0}")]
    Statement(#[from] StatementOpError),
    #[error("relation cascade: {0}")]
    Relation(#[from] EdgeCascadeError),
    #[error("entity citations: {0}")]
    Entity(#[from] EntityOpError),
    #[error("cascade revert: {0}")]
    Revert(#[from] CascadeRevertError),
    #[error("schema rebuild ticket: {0}")]
    SchemaRebuild(#[from] SchemaRebuildError),
    #[error("extraction queue: {0}")]
    Queue(#[from] ExtractionQueueError),
    #[error("extraction settlement: {0}")]
    Settlement(#[from] SettlementError),
    #[error("related index: {0}")]
    Related(#[from] RelatedIndexError),
    #[error("write-order withdrawal: {0}")]
    Order(#[from] SpaceDerivationError),
    #[error("open reference bookkeeping: {0}")]
    OpenReference(#[from] crate::entity::merge::EntityMergeOpError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
}

/// Apply the cascade of a FORGET of `memory_id` in `scope`, committed at
/// `forgot_at_unix_nanos`, inside the exact-space owner's write transaction.
/// A soft FORGET's undo records expire at `forgot_at_unix_nanos` plus `grace`.
///
/// # Errors
/// Storage errors, and dependent rows that do not decode.
pub fn apply_space_forget_cascade(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    transition: SpaceForgetTransition,
    forgot_at_unix_nanos: u64,
    grace: ForgetGrace,
) -> Result<SpaceForgetCascade, SpaceForgetCascadeError> {
    if SchemaRebuildState::cancel_ticket(wtxn, scope, memory_id)?
        && outstanding_extraction_write(wtxn, memory_id)?.is_none()
    {
        extraction_queue_remove(wtxn, memory_id)?;
    }
    let undo = match transition {
        SpaceForgetTransition::SoftFromActive => Some(UndoWriteCtx {
            grace_expiry_unix_nanos: restore_deadline(forgot_at_unix_nanos, grace.as_nanos()),
        }),
        SpaceForgetTransition::HardFromActive | SpaceForgetTransition::HardFromSoft => {
            discard_source_assertions(wtxn, scope, memory_id)?;
            remove_related_memberships(wtxn, scope, memory_id)?;
            None
        }
    };
    if transition == SpaceForgetTransition::HardFromSoft {
        let mut cascade = SpaceForgetCascade {
            undo_discarded: discard_forget_undo(wtxn, scope, memory_id)?,
            ..SpaceForgetCascade::default()
        };
        let cited = cited_entities(wtxn, scope, memory_id)?;
        settle_cited_open_entities(wtxn, scope, &cited, Some(memory_id), forgot_at_unix_nanos)?;
        if let Some(origin) = memory_origin(wtxn, memory_id)? {
            withdraw_origin_votes(wtxn, scope, memory_id, origin)?;
            let ordered = withdraw_origin_order(
                wtxn,
                scope,
                memory_id,
                origin,
                TombstoneReason::SourceMemoryForgotten,
                forgot_at_unix_nanos,
            )?;
            record_order_withdrawal(&mut cascade, memory_id, ordered);
        }
        return Ok(cascade);
    }
    if let Some(undo) = undo {
        archive_assertions(wtxn, scope, memory_id, undo.grace_expiry_unix_nanos)?;
    }
    // A hard FORGET is final, so the memory leaves write order too; a soft
    // one keeps its place for a restore.
    let origin = match undo {
        Some(_) => None,
        None => memory_origin(wtxn, memory_id)?,
    };
    if let Some(origin) = origin {
        withdraw_origin_votes(wtxn, scope, memory_id, origin)?;
    }
    let mut statements =
        cascade_forget_to_cited_statements(wtxn, scope, memory_id, forgot_at_unix_nanos, undo)?;
    let cited = cited_entities(wtxn, scope, memory_id)?;
    let archived = entity_archive_memory(wtxn, scope, memory_id)?;
    untag_unsupported_classes(wtxn, scope, memory_id, &cited, undo.is_some())?;
    let departing = undo.is_none().then_some(memory_id);
    settle_cited_open_entities(wtxn, scope, &cited, departing, forgot_at_unix_nanos)?;
    let relations =
        cascade_forget_to_relations(wtxn, scope, memory_id, forgot_at_unix_nanos, undo)?;
    let ordered = match origin {
        Some(origin) => Some(withdraw_origin_order(
            wtxn,
            scope,
            memory_id,
            origin,
            TombstoneReason::SourceMemoryForgotten,
            forgot_at_unix_nanos,
        )?),
        None => None,
    };
    let mut archive_history = archived.history_events;
    retain_standing_archives(wtxn, &mut archive_history)?;
    merge_history(&mut statements.history_events, archive_history);
    merge_history(&mut statements.history_events, relations.history_events);
    let mut cascade = SpaceForgetCascade {
        history_events: statements.history_events,
        statements_tombstoned: statements.tombstoned_statement_ids,
        statements_evidence_dropped: statements.evidence_dropped,
        mentions_archived: archived.archived_mentions,
        relations_archived: archived.archived_relations,
        relations_tombstoned: relations.relations_tombstoned,
        relations_evidence_dropped: relations.relations_evidence_dropped,
        undo_discarded: 0,
    };
    if let Some(ordered) = ordered {
        record_order_withdrawal(&mut cascade, memory_id, ordered);
    }
    Ok(cascade)
}

/// Adds what withdrawing `memory`'s place in write order retired to the
/// cascade's report and history.
fn record_order_withdrawal(
    cascade: &mut SpaceForgetCascade,
    memory: MemoryId,
    ordered: OriginWithdrawal,
) {
    for before in ordered.statements_retired {
        cascade
            .statements_tombstoned
            .push(StatementId::from_bytes(before.id));
        crate::cascade::record_cascade_change(
            &mut cascade.history_events,
            memory,
            [],
            crate::space_history::HistoryChange::FactRetracted(std::sync::Arc::new(before)),
        );
    }
    for before in ordered.relations_tombstoned {
        cascade.relations_tombstoned += 1;
        crate::cascade::record_cascade_change(
            &mut cascade.history_events,
            memory,
            [],
            crate::space_history::HistoryChange::RelationTombstoned(before),
        );
    }
}

/// Reverse the cascade of a soft FORGET of `memory_id` when the memory is
/// restored at `restored_at_unix_nanos`, inside the restore's write
/// transaction. Each consumed undo record is deleted, so a second revert
/// changes nothing.
///
/// # Errors
/// Storage errors, and dependent rows that do not decode.
pub fn revert_space_forget(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
    restored_at_unix_nanos: u64,
) -> Result<SpaceForgetRevert, SpaceForgetCascadeError> {
    let mut reverted =
        cascade_revert_forget(wtxn, scope, memory_id, restored_at_unix_nanos, usize::MAX)?;
    let mentions = entity_forget_revert(wtxn, scope, memory_id)?;
    let cited = cited_entities(wtxn, scope, memory_id)?;
    restore_classes(wtxn, scope, memory_id)?;
    restore_assertions(wtxn, scope, memory_id, restored_at_unix_nanos)?;
    settle_cited_open_entities(wtxn, scope, &cited, None, restored_at_unix_nanos)?;
    merge_history(&mut reverted.history_events, mentions.history_events);
    Ok(SpaceForgetRevert {
        history_events: reverted.history_events,
        statements_reverted: reverted.statements_reverted,
        statements_untombstoned: reverted.statements_untombstoned,
        relations_reverted: reverted.relations_reverted,
        relations_untombstoned: reverted.relations_untombstoned,
        mentions_restored: mentions.archived_mentions,
    })
}

fn archive_assertions(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    grace_expiry: u64,
) -> Result<(), SpaceForgetCascadeError> {
    let mut active = wtxn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
    if let Some(set) = active.remove(memory.to_be_bytes())? {
        let (lsn, sealed) = set.value();
        wtxn.open_table(SPACE_ASSERTION_FORGET_UNDO_TABLE)?.insert(
            assertion_undo_key(scope, memory),
            (grace_expiry, lsn, sealed),
        )?;
    }
    drop(active);
    memory_resolution::withdraw(wtxn, scope, memory)?;
    Ok(())
}

fn restore_assertions(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    restored_at: u64,
) -> Result<(), SpaceForgetCascadeError> {
    let removed = {
        let mut undo = wtxn.open_table(SPACE_ASSERTION_FORGET_UNDO_TABLE)?;
        let removed = undo.remove(assertion_undo_key(scope, memory))?;
        removed.map(|set| {
            let (grace_expiry, lsn, sealed) = set.value();
            (grace_expiry, lsn, sealed.to_vec())
        })
    };
    let Some((grace_expiry, lsn, sealed)) = removed else {
        memory_resolution::remove(wtxn, scope, memory)?;
        return Ok(());
    };
    if restored_at > grace_expiry {
        memory_resolution::remove(wtxn, scope, memory)?;
        return Ok(());
    }
    {
        let mut active = wtxn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
        let key = memory.to_be_bytes();
        if active.get(key)?.is_none() {
            active.insert(key, (lsn, &sealed[..]))?;
        }
    }
    memory_resolution::restore(wtxn, scope, memory)?;
    Ok(())
}

/// The origin of `memory`'s current revision: the LSN that encoded it.
fn memory_origin(
    wtxn: &WriteTransaction,
    memory: MemoryId,
) -> Result<Option<OriginKey>, SpaceForgetCascadeError> {
    let row = wtxn
        .open_table(crate::tables::memory::MEMORIES_TABLE)?
        .get(memory.to_be_bytes())?
        .map(|row| row.value());
    Ok(row.and_then(|row| OriginKey::new(row.encoded_at_lsn)))
}

/// Erase the sealed active set and any FORGET undo for an owned source.
pub fn discard_source_assertions(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SpaceForgetCascadeError> {
    wtxn.open_table(SPACE_ASSERTION_SETS_TABLE)?
        .remove(memory.to_be_bytes())?;
    wtxn.open_table(SPACE_ASSERTION_FORGET_UNDO_TABLE)?
        .remove(assertion_undo_key(scope, memory))?;
    memory_resolution::remove(wtxn, scope, memory)?;
    crate::AssertionProjection::remove_for_source(wtxn, memory)?;
    take_forgotten_class_tags(wtxn, scope, memory)?;
    AssertionProjectionSource::new(scope, memory).discard_ownership(wtxn)
}

/// The distinct entities `memory` cites in `scope`.
fn cited_entities(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<BTreeSet<EntityId>, SpaceForgetCascadeError> {
    let index = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let (lo, hi) = mentions_of_memory_bounds(scope, memory);
    let mut entities = BTreeSet::new();
    for entry in index.range(lo..=hi)? {
        entities.insert(EntityId::from_bytes(entry?.0.value().3));
    }
    Ok(entities)
}

/// The entity holding `entity`'s class tags: the end of its merge redirect
/// chain.
fn class_holder(
    wtxn: &WriteTransaction,
    entity: EntityId,
) -> Result<EntityId, SpaceForgetCascadeError> {
    let mut at = entity;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        let Some(next) =
            entity_identity_get_inside_wtxn(wtxn, at)?.and_then(|row| row.merged_into_bytes)
        else {
            return Ok(at);
        };
        at = EntityId::from_bytes(next);
    }
    Err(EntityOpError::MergeRedirectCycle(entity).into())
}

/// Whether an active memory cites `holder` or any entity merged into it.
fn cited_by_active_memory(
    wtxn: &WriteTransaction,
    scope: RowScope,
    holder: EntityId,
) -> Result<bool, SpaceForgetCascadeError> {
    Ok(citation_support(wtxn, scope, holder, None)? == CitationSupport::Active)
}

/// Gives every live open entity `cited` names the standing its citations
/// support at `at_unix_nanos` ([`crate::entity::merge::settle_open_support`]),
/// `departing` being the memory a hard FORGET removes.
fn settle_cited_open_entities(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    cited: &BTreeSet<EntityId>,
    departing: Option<MemoryId>,
    at_unix_nanos: u64,
) -> Result<(), SpaceForgetCascadeError> {
    for &entity in cited {
        let row = entity_identity_get_inside_wtxn(wtxn, entity)?;
        if let Some(row) = row.filter(|row| row.scope() == scope) {
            crate::entity::merge::settle_open_support(wtxn, &row, departing, at_unix_nanos)?;
        }
    }
    Ok(())
}

/// Remove the class tags of every entity `memory` cited that no active memory
/// cites any more. A soft FORGET journals each removed tag for the restore.
fn untag_unsupported_classes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
    cited: &BTreeSet<EntityId>,
    journal: bool,
) -> Result<(), SpaceForgetCascadeError> {
    let mut holders = BTreeSet::new();
    for entity in cited {
        holders.insert(class_holder(wtxn, *entity)?);
    }
    let mut tags = ClassTagWriter::open(wtxn)?;
    let mut forgotten = wtxn.open_table(FORGOTTEN_CLASS_TAGS_TABLE)?;
    for holder in holders {
        let classes = tags.classes_of(scope, holder, usize::MAX)?;
        if classes.is_empty() || cited_by_active_memory(wtxn, scope, holder)? {
            continue;
        }
        for class in classes {
            tags.untag(scope, holder, class)?;
            if journal {
                forgotten.insert(
                    &(
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory.to_be_bytes(),
                        holder.to_bytes(),
                        class.raw(),
                    ),
                    &(),
                )?;
            }
        }
    }
    Ok(())
}

/// Tag again every class the soft FORGET of `memory` removed, on the entity
/// that holds the tagged entity's classes now.
fn restore_classes(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<(), SpaceForgetCascadeError> {
    let tags = take_forgotten_class_tags(wtxn, scope, memory)?;
    let mut holders = Vec::with_capacity(tags.len());
    for (entity, class) in tags {
        holders.push((class_holder(wtxn, entity)?, class));
    }
    let mut tags = ClassTagWriter::open(wtxn)?;
    for (holder, class) in holders {
        tags.tag(scope, holder, class)?;
    }
    Ok(())
}

/// Remove and return the class tags the soft FORGET of `memory` journaled.
fn take_forgotten_class_tags(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory: MemoryId,
) -> Result<Vec<(EntityId, EntityTypeId)>, SpaceForgetCascadeError> {
    let mut table = wtxn.open_table(FORGOTTEN_CLASS_TAGS_TABLE)?;
    let (lo, hi) = forgotten_class_tags_memory_bounds(scope, memory);
    let mut tags = Vec::new();
    for entry in table.extract_if(lo..=hi, |_, _| true)? {
        let (_, _, _, entity, class) = entry?.0.value();
        tags.push((EntityId::from_bytes(entity), EntityTypeId::from(class)));
    }
    Ok(tags)
}

fn assertion_undo_key(scope: RowScope, memory: MemoryId) -> AssertionForgetUndoKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        memory.to_be_bytes(),
    )
}

/// A relation another memory still evidences stays live through the forget, so
/// its archive is not history: only archives that stand after the cascade are
/// recorded.
fn retain_standing_archives(
    wtxn: &WriteTransaction,
    history: &mut CascadeHistory,
) -> Result<(), SpaceForgetCascadeError> {
    use crate::space_history::HistoryChange;
    use crate::tables::relation::relation_flags;

    let relations = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let mut standing = BTreeMap::new();
    for events in history.values() {
        for event in events {
            if let HistoryChange::RelationArchived(before) = &event.change {
                if let Entry::Vacant(slot) = standing.entry(before.id) {
                    let archived = relations
                        .get(&before.id)?
                        .is_some_and(|row| row.value().flags & relation_flags::ARCHIVED != 0);
                    slot.insert(archived);
                }
            }
        }
    }
    for events in history.values_mut() {
        events.retain(|event| match &event.change {
            HistoryChange::RelationArchived(before) => standing[&before.id],
            _ => true,
        });
    }
    history.retain(|_, events| !events.is_empty());
    Ok(())
}

fn merge_history(target: &mut CascadeHistory, source: CascadeHistory) {
    for (memory, events) in source {
        target.entry(memory).or_default().extend(events);
    }
}

fn discard_forget_undo(
    wtxn: &WriteTransaction,
    scope: RowScope,
    memory_id: MemoryId,
) -> Result<u64, SpaceForgetCascadeError> {
    let mut table = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    let (lo, hi) = forget_undo_memory_bounds(scope, memory_id.to_be_bytes());
    let keys = table
        .range(lo..=hi)?
        .map(|entry| entry.map(|(key, _)| key.value()))
        .collect::<Result<Vec<_>, _>>()?;
    for key in &keys {
        table.remove(key)?;
    }
    Ok(keys.len() as u64)
}

#[cfg(all(test, not(miri)))]
mod tests;
#[cfg(all(test, not(miri)))]
mod write_order_tests;

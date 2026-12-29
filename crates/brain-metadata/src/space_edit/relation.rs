//! Relation edits: supersede and tombstone.
//!
//! An edit names relations of its own `(namespace, space)`; a relation of
//! another scope reads as absent. A replacement keeps the old relation's
//! type, ordered endpoints and qualifications and carries no properties.

use std::collections::HashSet;

use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    ExtractorId, MemoryId, Relation, RelationId, RelationTypeId, SessionId, SubjectId,
    INLINE_EVIDENCE_CAP,
};
use redb::{ReadableTable, WriteTransaction};

use super::{EditHistory, SpaceEditAnswer, SpaceEditError, SpaceEditInvalid};
use crate::relation::ops::{relation_supersede, relation_tombstone, RelationOpError};
use crate::space_history::{HistoryChange, HistoryRelation};
use crate::tables::relation::{RelationAttribution, RelationMetadata, RELATION_METADATA_TABLE};
use crate::tables::scope::RowScope;

/// The fields of the relation a supersede writes in place of the old one.
#[derive(Debug, Clone, PartialEq)]
pub struct RelationReplacementFields {
    /// Minted before the WAL record, so a replay writes the same row.
    pub relation_id: RelationId,
    pub confidence: f32,
    pub evidence: Vec<MemoryId>,
    /// An absent start ends the old relation at the edit's instant.
    pub valid_from_unix_nanos: Option<u64>,
    pub valid_to_unix_nanos: Option<u64>,
    pub extractor_id: ExtractorId,
    pub session_id: SessionId,
}

/// A validated replacement relation: a non-nil id, a confidence in
/// `[0, 1]`, at most [`INLINE_EVIDENCE_CAP`] distinct evidence memories and
/// a validity interval whose end does not precede its start.
#[derive(Debug, Clone, PartialEq)]
pub struct RelationReplacement {
    fields: RelationReplacementFields,
}

impl RelationReplacement {
    pub fn new(mut fields: RelationReplacementFields) -> Result<Self, SpaceEditInvalid> {
        if fields.relation_id.to_bytes() == [0; 16] {
            return Err(SpaceEditInvalid::NilRelation);
        }
        if !fields.confidence.is_finite() || !(0.0..=1.0).contains(&fields.confidence) {
            return Err(SpaceEditInvalid::Confidence);
        }
        // -0.0 is stored as 0.0, so equal confidences store the same bits.
        fields.confidence += 0.0;
        let unique: HashSet<_> = fields.evidence.iter().copied().collect();
        if fields.evidence.len() > INLINE_EVIDENCE_CAP || unique.len() != fields.evidence.len() {
            return Err(SpaceEditInvalid::RelationEvidence);
        }
        ValidityInterval::new(fields.valid_from_unix_nanos, fields.valid_to_unix_nanos)
            .map_err(|_| SpaceEditInvalid::Validity)?;
        Ok(Self { fields })
    }

    #[must_use]
    pub fn fields(&self) -> &RelationReplacementFields {
        &self.fields
    }
}

/// Writes the replacement under the edit's subject and retires `old_id`,
/// extending its chain.
pub fn supersede(
    txn: &WriteTransaction,
    scope: RowScope,
    subject: Option<SubjectId>,
    at_unix_nanos: u64,
    old_id: RelationId,
    new: &RelationReplacement,
    history: &mut EditHistory,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    let old = row_in_scope(txn, scope, old_id)?;
    let (from, to) = old
        .entity_endpoints()
        .ok_or(RelationOpError::EndpointMismatch)?;
    let fields = &new.fields;
    let interval = ValidityInterval::new(fields.valid_from_unix_nanos, fields.valid_to_unix_nanos)
        .map_err(|_| SpaceEditInvalid::Validity)?;
    let relation = Relation {
        asserted_by: subject,
        polarity: old.polarity(),
        modality: old.modality(),
        ..Relation::new_root(
            fields.relation_id,
            RelationTypeId::from(old.relation_type_id),
            from,
            to,
            fields.confidence,
            fields.evidence.clone(),
            fields.extractor_id,
            at_unix_nanos,
            old.is_symmetric(),
        )
        .with_validity_and_properties(interval, Vec::new())
    };
    let attribution = RelationAttribution::Sealed {
        subject,
        properties: None,
    };
    record_retirement(txn, history, old_id, &old)?;
    let new_id = relation_supersede(
        txn,
        scope,
        &attribution,
        fields.session_id,
        old_id,
        &relation,
        at_unix_nanos,
    )?;
    let stored = row_in_scope(txn, scope, new_id)?;
    history.record(
        txn,
        stored.evidence_inline.iter().copied(),
        HistoryChange::RelationAdded(new_id.to_bytes()),
    )?;
    Ok(SpaceEditAnswer::RelationSuperseded {
        old: old_id,
        new: new_id,
        chain_root: RelationId::from(stored.chain_root_bytes),
        version: stored.version,
    })
}

/// Retires the relation. A relation already tombstoned is left as it is.
pub fn tombstone(
    txn: &WriteTransaction,
    scope: RowScope,
    at_unix_nanos: u64,
    id: RelationId,
    history: &mut EditHistory,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    let old = row_in_scope(txn, scope, id)?;
    if old.is_tombstoned() {
        return Ok(SpaceEditAnswer::RelationAlreadyTombstoned { id });
    }
    record_retirement(txn, history, id, &old)?;
    relation_tombstone(txn, id, at_unix_nanos)?;
    Ok(SpaceEditAnswer::RelationTombstoned { id })
}

fn record_retirement(
    txn: &WriteTransaction,
    history: &mut EditHistory,
    id: RelationId,
    row: &RelationMetadata,
) -> Result<(), SpaceEditError> {
    let before = HistoryRelation {
        id: id.to_bytes(),
        source: row
            .source_node()
            .map_err(|_| RelationOpError::EndpointMismatch)?,
        target: row
            .target_node()
            .map_err(|_| RelationOpError::EndpointMismatch)?,
        relation_type_id: row.relation_type_id,
        polarity: row.polarity(),
        valid_from: row.valid_from_unix_nanos,
        valid_to: row.valid_to_unix_nanos,
        superseded_by: row.superseded_by_bytes,
    };
    history.record(
        txn,
        row.evidence_inline.iter().copied(),
        HistoryChange::RelationSuperseded(before),
    )
}

/// The row `id` names in `scope`; a row of another scope reads as absent.
fn row_in_scope(
    txn: &WriteTransaction,
    scope: RowScope,
    id: RelationId,
) -> Result<RelationMetadata, SpaceEditError> {
    let table = txn.open_table(RELATION_METADATA_TABLE)?;
    let row: Option<RelationMetadata> = table.get(&id.to_bytes())?.map(|guard| guard.value());
    row.filter(|row| row.scope() == scope)
        .ok_or_else(|| RelationOpError::NotFound(id).into())
}

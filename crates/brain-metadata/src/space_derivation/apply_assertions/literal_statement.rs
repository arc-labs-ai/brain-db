//! Filing the statement of a fact whose subject is words no entity is bound to.

use std::collections::BTreeSet;

use brain_core::nodes::statement::EvidenceSpan;
use brain_core::nodes::Assertion;
use brain_core::nodes::Polarity as AssertionPolarity;
use brain_core::truth::{ClaimModality, Polarity, TrustTier, WriterChannel};
use brain_core::{
    EntityId, EvidenceRef, ExtractorId, LiteralId, OccurredTime, PredicateId, SessionId, Statement,
    StatementId, StatementKind, SubjectId, SubjectRef,
};

use redb::ReadableTable;

use crate::assertion_ports::OwnerRefusal;
use crate::entity::merge::MERGE_REROUTE_MAX_STATEMENTS;
use crate::entity::ops::EntityOpError;
use crate::entity::rotation::TagSnapshot;
use crate::entity::subject_names::subject_name_tag;
use crate::statement::{
    cell_index_resubject, cell_resettle, statement_create_resolved, StatementOpError,
};
use crate::tables::entity_mention::{EntityKeys, TagGeneration};
use crate::tables::predicate::PREDICATES_TABLE;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    subject_kind_byte, STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
};
use crate::StatementWriteTransaction;

use super::super::assertion_projection::{LiteralEffect, ProjectedPredicate};
use super::super::{SpaceDerivationError, SpaceStatementDocument};

/// Everything a literal-subject statement takes from its fact besides the
/// effect: its identity, predicate, kind, provenance and times.
pub struct Filing<'a> {
    pub scope: RowScope,
    pub session: SessionId,
    pub id: StatementId,
    pub predicate: PredicateId,
    pub kind: StatementKind,
    pub assertion: &'a Assertion,
    pub evidence: EvidenceRef,
    pub citations: &'a [EvidenceSpan],
    pub tier: TrustTier,
    pub writer: WriterChannel,
    pub asserted_by: Option<SubjectId>,
    /// The entity that stated the fact.
    pub stated_by: Option<EntityId>,
    /// Valid from, valid to and event time.
    pub validity: (Option<u64>, Option<u64>, Option<u64>),
    pub occurred: Option<OccurredTime>,
    pub at: u64,
}

/// The stored statement and the text its lexical document carries.
pub struct Filed {
    pub id: StatementId,
    pub predicate: PredicateId,
    pub predicate_name: String,
    pub kind: StatementKind,
    pub subject_name: String,
    pub object_text: String,
}

/// The literal id of `words` in the space `keys` seal: every spelling that
/// folds alike ("The patient's daughter", "the patient's  daughter") has one.
/// None for words that fold to nothing.
fn literal_id(
    keys: &dyn EntityKeys,
    generation: TagGeneration,
    words: &str,
) -> Result<Option<LiteralId>, SpaceDerivationError> {
    let Some(tag) =
        subject_name_tag(keys, generation, words).map_err(SpaceDerivationError::Seal)?
    else {
        return Ok(None);
    };
    // The subject column of every statement index is 16 bytes: the id is the
    // tag's leading 16 bytes, as an entity id fills the column with its own.
    let mut id = [0_u8; 16];
    id.copy_from_slice(&tag[..16]);
    Ok(Some(LiteralId::from_bytes(id)))
}

/// Store `effect` as a statement about its words: current as stored, in no
/// cell, and indexed by its literal id so a later binding of the words finds
/// it.
pub fn file(
    txn: &StatementWriteTransaction,
    keys: &dyn EntityKeys,
    filing: Filing<'_>,
    effect: LiteralEffect,
) -> Result<Filed, SpaceDerivationError> {
    let predicate = txn
        .open_table(PREDICATES_TABLE)?
        .get(filing.predicate.raw())?
        .ok_or(OwnerRefusal::EffectsMismatch)?
        .value();
    let kind = crate::tables::predicate::decode_kind_constraint(predicate.kind_constraint)
        .unwrap_or(filing.kind);
    let polarity = match filing.assertion.polarity() {
        AssertionPolarity::Positive => Polarity::Affirmed,
        AssertionPolarity::Negative => Polarity::Denied,
    };
    let subject = SubjectRef::Literal(
        literal_id(
            keys,
            txn.tag_generation(filing.scope)
                .map_err(EntityOpError::from)?,
            effect.subject.words(),
        )?
        .ok_or(OwnerRefusal::EffectsMismatch)?,
    );
    let mut statement = Statement::new_root(
        filing.id,
        kind,
        subject,
        filing.predicate,
        effect.object,
        polarity,
        filing.tier,
        filing.writer,
        1.0,
        filing.evidence,
        ExtractorId::from(0_u32),
        filing.at,
        1,
    );
    statement.literal_subject = Some(effect.subject);
    statement.asserted_by = filing.asserted_by;
    statement.stated_by = filing.stated_by;
    statement.modality =
        ClaimModality::of(filing.assertion.modality()).ok_or(OwnerRefusal::EffectsMismatch)?;
    let (from, to, event_at) = filing.validity;
    statement.valid_from_unix_nanos = from;
    statement.valid_to_unix_nanos = to;
    statement.event_at_unix_nanos = event_at;
    statement.occurred = filing.occurred;
    if kind == StatementKind::Event {
        statement.event_time = filing.assertion.time().and_then(brain_core::StatedTime::of);
    }
    let ending =
        statement_create_resolved(txn, filing.scope, filing.session, &statement, filing.at)?;
    let id = ending.stored_id(statement.id);
    {
        let mut rows = txn.open_statement_rows_mut()?;
        let id_bytes = id.to_bytes();
        let mut row = rows
            .get(id_bytes)?
            .map(|row| row.value())
            .ok_or(StatementOpError::NotFound(id))?;
        row.extend_canonical_citations(filing.citations);
        rows.put_graph_row(&id_bytes, &row)?;
    }
    let (subject_name, object_text) = SpaceStatementDocument::project_text(
        &statement,
        |_| Ok::<_, SpaceDerivationError>(None),
        |entity| super::super::entity_name(txn, keys, entity),
    )?
    .ok_or(OwnerRefusal::EffectsMismatch)?;
    Ok(Filed {
        id,
        predicate: filing.predicate,
        predicate_name: match effect.predicate {
            ProjectedPredicate::Open => filing.assertion.predicate().map_or_else(
                || predicate.name.clone(),
                |sense| sense.base_form().to_owned(),
            ),
            ProjectedPredicate::Property => filing.assertion.property().map_or_else(
                || predicate.name.clone(),
                |property| property.name().to_owned(),
            ),
            ProjectedPredicate::Declared(_) => predicate.name.clone(),
        },
        kind,
        subject_name,
        object_text,
    })
}

/// Promote to `entity` every live literal-subject statement whose words fold
/// like `words` and whose reference record says they identify their referent
/// ([`brain_core::LiteralSubject::identifies_by_words`]): the statement becomes
/// a claim of the entity, joins its `(entity, predicate)` cell and is resolved
/// there. A pro-form or an unlabelled literal stays as it is.
///
/// - "The patient's daughter called the ward" (described), then "The
///   patient's daughter, Ana Ruiz, visited" binding the words to Ana Ruiz →
///   Ana Ruiz call "the ward".
///
/// At most [`MERGE_REROUTE_MAX_STATEMENTS`] statements move per binding; the
/// rest stay literal until the words are bound again.
pub fn promote(
    txn: &StatementWriteTransaction,
    scope: RowScope,
    keys: &dyn EntityKeys,
    entity: EntityId,
    words: &str,
    at: u64,
) -> Result<Vec<StatementId>, SpaceDerivationError> {
    let generation = txn.tag_generation(scope).map_err(EntityOpError::from)?;
    let Some(literal) = literal_id(keys, generation, words)?.map(LiteralId::to_bytes) else {
        return Ok(Vec::new());
    };
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let entity_bytes = entity.to_bytes();
    let mut ids = Vec::new();
    {
        let by_subject = txn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        let lo = (ns, space, literal, 0_u8, 0_u32, 0_u8, [0_u8; 16]);
        let hi = (
            ns,
            space,
            literal,
            u8::MAX,
            u32::MAX,
            u8::MAX,
            [u8::MAX; 16],
        );
        for entry in by_subject
            .range(lo..=hi)?
            .take(MERGE_REROUTE_MAX_STATEMENTS)
        {
            ids.push(entry?.1.value());
        }
    }
    let mut promoted = Vec::new();
    let mut cells: BTreeSet<u32> = BTreeSet::new();
    {
        let mut rows = txn.open_statement_rows_mut()?;
        let mut by_subject = txn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        let mut by_subject_id = txn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
        for id in ids {
            let Some(mut row) = rows.get(id)?.map(|row| row.value()) else {
                continue;
            };
            if row.scope() != scope
                || row.is_tombstoned()
                || row.subject_kind != subject_kind_byte::LITERAL
                || !row
                    .literal_subject()
                    .is_some_and(|subject| subject.identifies_by_words())
            {
                continue;
            }
            let index = |subject| {
                (
                    ns,
                    space,
                    subject,
                    row.kind,
                    row.predicate_id,
                    row.is_current,
                    row.statement_id_bytes,
                )
            };
            by_subject.remove(&index(literal))?;
            by_subject.insert(&index(entity_bytes), &row.statement_id_bytes)?;
            by_subject_id.remove(&(ns, space, literal, row.statement_id_bytes))?;
            by_subject_id.insert(&(ns, space, entity_bytes, row.statement_id_bytes), &())?;
            cell_index_resubject(
                txn,
                scope,
                literal,
                entity_bytes,
                row.predicate_id,
                row.is_current,
                &row.statement_id_bytes,
            )?;
            row.promote_literal_subject(entity);
            rows.put_graph_row(&row.statement_id_bytes, &row)?;
            cells.insert(row.predicate_id);
            promoted.push(StatementId::from_bytes(row.statement_id_bytes));
        }
    }
    for predicate in cells {
        cell_resettle(txn, scope, entity, PredicateId(predicate), &promoted, at)?;
    }
    Ok(promoted)
}

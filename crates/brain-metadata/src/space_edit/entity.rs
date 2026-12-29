//! Entity identity edits: added spellings, rename, merge, unmerge and
//! tombstone.
//!
//! Every edit names entities of the edit's own `(namespace, space)`; an id
//! of another scope reads as absent. A merge or tombstone removes every
//! merge proposal naming the entity it retires, so no proposal points at an
//! entity that no longer stands on its own.

use crate::StatementWriteTransaction;
use std::collections::HashSet;

use brain_core::{EntityId, MemoryId, SessionId, SubjectId};
use redb::WriteTransaction;

use super::{SpaceEditAnswer, SpaceEditError, SpaceEditInvalid};
use crate::entity::duplicates::merge_proposals_remove_entity;
use crate::entity::merge::{
    merge_entity, unmerge_entity, MergeActor, DEFAULT_MERGE_GRACE_NANOS, MIN_MERGE_CONFIDENCE,
};
use crate::entity::ops::{
    entity_identity_get_inside_wtxn, entity_mention_record, entity_rename, entity_tombstone,
    normalize_name, EntityOpError, MentionWrite,
};
use crate::tables::entity::EntityMetadata;
use crate::tables::entity_mention::{AttributeIntent, EntityKeys, MentionPayload};
use crate::tables::scope::RowScope;

/// Longest spelling, in bytes, an edit may give an entity.
pub const ENTITY_SPELLING_MAX_BYTES: usize = 256;
/// Most spellings one ENTITY_UPDATE adds.
pub const ENTITY_SPELLINGS_MAX: usize = 8;
/// Longest attribute blob, in bytes, one ENTITY_UPDATE sets.
pub const ENTITY_ATTRIBUTES_MAX_BYTES: usize = 16 * 1024;
/// Longest merge reason, in bytes.
pub const MERGE_REASON_MAX_BYTES: usize = 512;
/// Longest grace period, in seconds, during which a merge may be undone.
pub const MERGE_GRACE_MAX_SECONDS: u64 = DEFAULT_MERGE_GRACE_NANOS / 1_000_000_000;

/// A spelling asserted directly by a subject cites no memory, so forgetting
/// a memory never archives it; erasing the subject still does.
const NO_CITING_MEMORY: MemoryId = MemoryId::from_raw(0);

/// One spelling of an entity's name: non-blank once normalized and at most
/// [`ENTITY_SPELLING_MAX_BYTES`] long.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntitySpelling(String);

impl EntitySpelling {
    pub fn new(spelling: impl Into<String>) -> Result<Self, SpaceEditInvalid> {
        let spelling = spelling.into();
        if spelling.len() > ENTITY_SPELLING_MAX_BYTES || normalize_name(&spelling).is_empty() {
            return Err(SpaceEditInvalid::Spelling);
        }
        Ok(Self(spelling))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The spellings an ENTITY_UPDATE adds: 1..=[`ENTITY_SPELLINGS_MAX`],
/// distinct once normalized. The attributes, when present, are set by the
/// first spelling's mention.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntitySpellings {
    spellings: Vec<EntitySpelling>,
    attributes: Option<Vec<u8>>,
}

impl EntitySpellings {
    pub fn new(
        spellings: Vec<EntitySpelling>,
        attributes: Option<Vec<u8>>,
    ) -> Result<Self, SpaceEditInvalid> {
        let distinct: HashSet<String> = spellings
            .iter()
            .map(|spelling| normalize_name(spelling.as_str()))
            .collect();
        if spellings.is_empty()
            || spellings.len() > ENTITY_SPELLINGS_MAX
            || distinct.len() != spellings.len()
        {
            return Err(SpaceEditInvalid::SpellingCount);
        }
        if attributes
            .as_ref()
            .is_some_and(|blob| blob.len() > ENTITY_ATTRIBUTES_MAX_BYTES)
        {
            return Err(SpaceEditInvalid::Attributes);
        }
        Ok(Self {
            spellings,
            attributes,
        })
    }

    #[must_use]
    pub fn spellings(&self) -> &[EntitySpelling] {
        &self.spellings
    }

    #[must_use]
    pub fn attributes(&self) -> Option<&[u8]> {
        self.attributes.as_deref()
    }
}

/// The terms of a merge: a confidence in `[MIN_MERGE_CONFIDENCE, 1]`, a
/// reason of at most [`MERGE_REASON_MAX_BYTES`] and a grace period of at most
/// [`MERGE_GRACE_MAX_SECONDS`].
#[derive(Debug, Clone, PartialEq)]
pub struct EntityMergeTerms {
    confidence: f32,
    reason: String,
    grace_seconds: u64,
}

impl EntityMergeTerms {
    pub fn new(
        confidence: f32,
        reason: impl Into<String>,
        grace_seconds: u64,
    ) -> Result<Self, SpaceEditInvalid> {
        if !confidence.is_finite() || !(MIN_MERGE_CONFIDENCE..=1.0).contains(&confidence) {
            return Err(SpaceEditInvalid::MergeConfidence);
        }
        let reason = reason.into();
        if reason.len() > MERGE_REASON_MAX_BYTES {
            return Err(SpaceEditInvalid::MergeReason);
        }
        if grace_seconds > MERGE_GRACE_MAX_SECONDS {
            return Err(SpaceEditInvalid::MergeGrace);
        }
        Ok(Self {
            confidence,
            reason,
            grace_seconds,
        })
    }

    #[must_use]
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    #[must_use]
    pub fn reason(&self) -> &str {
        &self.reason
    }

    #[must_use]
    pub fn grace_seconds(&self) -> u64 {
        self.grace_seconds
    }
}

/// Where and when an entity edit runs, and for whom.
#[derive(Clone, Copy)]
pub struct EntityEditContext<'a> {
    pub keys: &'a dyn EntityKeys,
    pub scope: RowScope,
    pub subject: Option<SubjectId>,
    pub at_unix_nanos: u64,
}

impl EntityEditContext<'_> {
    fn mention(&self, session: SessionId, payload: MentionPayload) -> MentionWrite {
        MentionWrite {
            subject: self.subject,
            session,
            memory_id: NO_CITING_MEMORY,
            recorded_at_unix_nanos: self.at_unix_nanos,
            payload,
        }
    }

    fn actor(&self) -> MergeActor {
        MergeActor::Space(self.scope.space_id_bytes)
    }
}

/// Records each spelling as a mention by the edit's subject; a spelling that
/// normalizes away from the identity becomes an alias.
pub fn update(
    txn: &WriteTransaction,
    cx: &EntityEditContext<'_>,
    id: EntityId,
    session: SessionId,
    spellings: &EntitySpellings,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    row_in_scope(txn, cx.scope, id)?;
    for (index, spelling) in spellings.spellings.iter().enumerate() {
        let intent = match (&spellings.attributes, index) {
            (Some(blob), 0) => AttributeIntent::Set(blob.clone()),
            _ => AttributeIntent::Unchanged,
        };
        let mention = cx.mention(session, MentionPayload::new(spelling.as_str(), intent));
        entity_mention_record(txn, cx.keys, id, &mention)?;
    }
    Ok(SpaceEditAnswer::EntityUpdated {
        id,
        spellings: u32::try_from(spellings.spellings.len()).unwrap_or(u32::MAX),
    })
}

/// Moves the entity's identity to `spelling`; the old spelling still
/// resolves to the same entity, as an alias.
pub fn rename(
    txn: &WriteTransaction,
    cx: &EntityEditContext<'_>,
    id: EntityId,
    session: SessionId,
    spelling: &EntitySpelling,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    row_in_scope(txn, cx.scope, id)?;
    let mention = cx.mention(session, MentionPayload::named(spelling.as_str()));
    entity_rename(txn, cx.keys, id, &mention)?;
    Ok(SpaceEditAnswer::EntityRenamed { id })
}

/// Merges `merged` into `survivor` and removes every proposal naming
/// `merged`.
pub fn merge(
    txn: &StatementWriteTransaction,
    cx: &EntityEditContext<'_>,
    survivor: EntityId,
    merged: EntityId,
    terms: &EntityMergeTerms,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    row_in_scope(txn, cx.scope, survivor)?;
    row_in_scope(txn, cx.scope, merged)?;
    let outcome = merge_entity(
        txn,
        survivor,
        merged,
        terms.confidence,
        terms.reason.clone(),
        cx.actor(),
        crate::entity::merge::MergeAuthority::Reviewer,
        terms.grace_seconds,
        cx.at_unix_nanos,
    )?;
    let proposals_removed = merge_proposals_remove_entity(txn, merged)?;
    Ok(SpaceEditAnswer::EntityMerged {
        survivor,
        merged,
        merge_id: outcome.merge_id,
        statements_rerouted: outcome.statements_rerouted,
        relations_rerouted: outcome.relations_rerouted,
        proposals_removed: u32::try_from(proposals_removed).unwrap_or(u32::MAX),
    })
}

/// Reverses the merge of `merged` within its grace period.
pub fn unmerge(
    txn: &StatementWriteTransaction,
    cx: &EntityEditContext<'_>,
    merged: EntityId,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    row_in_scope(txn, cx.scope, merged)?;
    let survivor = unmerge_entity(txn, merged, cx.actor(), cx.at_unix_nanos)?;
    Ok(SpaceEditAnswer::EntityUnmerged {
        restored: merged,
        survivor,
    })
}

/// Retires the entity from resolution and removes every proposal naming it.
/// An entity already tombstoned is left as it is.
pub fn tombstone(
    txn: &WriteTransaction,
    cx: &EntityEditContext<'_>,
    id: EntityId,
) -> Result<SpaceEditAnswer, SpaceEditError> {
    if row_in_scope(txn, cx.scope, id)?.is_tombstoned() {
        return Ok(SpaceEditAnswer::EntityAlreadyTombstoned { id });
    }
    let proposals_removed = entity_tombstone(txn, cx.keys, id)?;
    Ok(SpaceEditAnswer::EntityTombstoned {
        id,
        proposals_removed: u32::try_from(proposals_removed).unwrap_or(u32::MAX),
    })
}

/// The row `id` names in `scope`; a row of another scope reads as absent.
fn row_in_scope(
    txn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<EntityMetadata, SpaceEditError> {
    entity_identity_get_inside_wtxn(txn, id)?
        .filter(|row| row.scope() == scope)
        .ok_or_else(|| EntityOpError::NotFound(id).into())
}

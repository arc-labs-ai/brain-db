//! Entity and relation corrections on a created space: ENTITY_UPDATE,
//! RENAME, MERGE, UNMERGE and TOMBSTONE, and RELATION_SUPERSEDE and
//! TOMBSTONE.
//!
//! An ENTITY_UPDATE records its canonical name and every alias as spellings
//! of the entity, up to [`ENTITY_SPELLINGS_MAX`], and sets the entity's
//! attributes to the request's blob. A rename keeps the old spelling as an
//! alias. A merge may be undone for [`MERGE_GRACE_MAX_SECONDS`]. A relation
//! supersede names the old relation's type and endpoints and carries no
//! properties. The gate is the operation's capability, which authorization
//! already checked; a row of another space reads as absent.

use brain_core::{EntityId, ExtractorId, RelationId, RelationTypeId, SessionId};
use brain_metadata::entity::duplicates::MergeProposalError;
use brain_metadata::entity::merge::EntityMergeOpError;
use brain_metadata::relation::types::relation_type_get;
use brain_metadata::space_edit::{
    EntityMergeTerms, EntitySpelling, EntitySpellings, RelationReplacement,
    RelationReplacementFields, SpaceEditAnswer, SpaceEditKind, SpaceEditOp, ENTITY_SPELLINGS_MAX,
    MERGE_GRACE_MAX_SECONDS,
};
use brain_metadata::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::RelationOpError;
use brain_planner::executor::writer::WriteRefusal;
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    evidence_memory_ids_from_wire, EntityMergeResponse, EntityTombstoneResponse,
    EntityUnmergeResponse, RelationCreateRequest, RelationSupersedeResponse,
    RelationTombstoneResponse,
};
use redb::{ReadTransaction, ReadableTable};

use crate::error::{caller_tombstone_reason, OpError};
use crate::handlers::limits::{check_byte_len, REASON_MESSAGE_MAX_BYTES};
use crate::ExactSpaceRefusal;

#[cfg(test)]
mod tests;

/// A validated entity or relation correction, before its gate runs.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphRequest {
    EntityUpdate {
        id: EntityId,
        spellings: EntitySpellings,
    },
    EntityRename {
        id: EntityId,
        spelling: EntitySpelling,
    },
    EntityMerge {
        survivor: EntityId,
        merged: EntityId,
        terms: EntityMergeTerms,
    },
    EntityUnmerge {
        merged: EntityId,
    },
    EntityTombstone {
        id: EntityId,
    },
    RelationSupersede {
        old: RelationId,
        relation_type: String,
        from: EntityId,
        to: EntityId,
        new: RelationReplacement,
    },
    RelationTombstone {
        id: RelationId,
    },
}

/// An answer, or the entity whose committed view answers it.
pub enum GraphAnswer {
    Ready(Box<ResponseBody>),
    EntityView { id: EntityId, renamed: bool },
}

impl GraphRequest {
    /// Validates `body` and folds its content into `hasher`. Answers the
    /// request and its request id; any other request kind is refused.
    pub fn prepare(
        hasher: &mut blake3::Hasher,
        body: RequestBody,
        request_id: [u8; 16],
    ) -> Result<(Self, [u8; 16]), OpError> {
        let kind = |kind: SpaceEditKind| [kind.as_u8()];
        Ok(match body {
            RequestBody::EntityUpdate(request) => {
                let mut spellings = Vec::with_capacity(1 + request.aliases.len());
                spellings.push(spelling("canonical_name", &request.canonical_name)?);
                for alias in &request.aliases {
                    spellings.push(spelling("aliases", alias)?);
                }
                let spellings =
                    EntitySpellings::new(spellings, Some(request.attributes_blob.clone()))
                        .map_err(|error| {
                            OpError::InvalidRequest(format!(
                                "ENTITY_UPDATE names its canonical name and at most {} aliases, \
                             distinct, with attributes in bounds: {error}",
                                ENTITY_SPELLINGS_MAX - 1
                            ))
                        })?;
                hasher.update(&kind(SpaceEditKind::EntityUpdate));
                hasher.update(&request.entity_id);
                hash_bytes(hasher, request.canonical_name.as_bytes());
                hasher.update(&(request.aliases.len() as u64).to_be_bytes());
                for alias in &request.aliases {
                    hash_bytes(hasher, alias.as_bytes());
                }
                hash_bytes(hasher, &request.attributes_blob);
                let id = entity(request.entity_id)?;
                (Self::EntityUpdate { id, spellings }, request_id)
            }
            RequestBody::EntityRename(request) => {
                let spelling = spelling("new_canonical_name", &request.new_canonical_name)?;
                hasher.update(&kind(SpaceEditKind::EntityRename));
                hasher.update(&request.entity_id);
                hash_bytes(hasher, request.new_canonical_name.as_bytes());
                let id = entity(request.entity_id)?;
                (Self::EntityRename { id, spelling }, request_id)
            }
            RequestBody::EntityMerge(request) => {
                let terms = EntityMergeTerms::new(
                    request.confidence,
                    &request.reason,
                    MERGE_GRACE_MAX_SECONDS,
                )
                .map_err(|error| OpError::InvalidRequest(format!("ENTITY_MERGE: {error}")))?;
                hasher.update(&kind(SpaceEditKind::EntityMerge));
                hasher.update(&request.survivor);
                hasher.update(&request.merged);
                hasher.update(&request.confidence.to_bits().to_be_bytes());
                hash_bytes(hasher, request.reason.as_bytes());
                let survivor = entity(request.survivor)?;
                let merged = entity(request.merged)?;
                if survivor == merged {
                    return Err(OpError::InvalidRequest(
                        "an entity cannot be merged into itself".into(),
                    ));
                }
                (
                    Self::EntityMerge {
                        survivor,
                        merged,
                        terms,
                    },
                    request_id,
                )
            }
            RequestBody::EntityUnmerge(request) => {
                hasher.update(&kind(SpaceEditKind::EntityUnmerge));
                hasher.update(&request.merged_entity);
                let merged = entity(request.merged_entity)?;
                (Self::EntityUnmerge { merged }, request_id)
            }
            RequestBody::EntityTombstone(request) => {
                check_byte_len("reason", request.reason.len(), REASON_MESSAGE_MAX_BYTES)?;
                hasher.update(&kind(SpaceEditKind::EntityTombstone));
                hasher.update(&request.entity_id);
                hash_bytes(hasher, request.reason.as_bytes());
                let id = entity(request.entity_id)?;
                (Self::EntityTombstone { id }, request_id)
            }
            RequestBody::RelationSupersede(request) => {
                let new = replacement(&request.new_relation)?;
                hasher.update(&kind(SpaceEditKind::RelationSupersede));
                hasher.update(&request.old_relation_id);
                hash_relation(hasher, &request.new_relation);
                let old = relation(request.old_relation_id)?;
                let supersede = Self::RelationSupersede {
                    old,
                    relation_type: request.new_relation.relation_type,
                    from: EntityId::from_bytes(request.new_relation.from_entity),
                    to: EntityId::from_bytes(request.new_relation.to_entity),
                    new,
                };
                (supersede, request_id)
            }
            RequestBody::RelationTombstone(request) => {
                check_byte_len(
                    "reason_message",
                    request.reason_message.len(),
                    REASON_MESSAGE_MAX_BYTES,
                )?;
                caller_tombstone_reason(request.reason)?;
                hasher.update(&kind(SpaceEditKind::RelationTombstone));
                hasher.update(&[request.reason]);
                hasher.update(&request.relation_id);
                hash_bytes(hasher, request.reason_message.as_bytes());
                let id = relation(request.relation_id)?;
                (Self::RelationTombstone { id }, request_id)
            }
            _ => {
                return Err(OpError::InvalidRequest(
                    "a space edit is a STATEMENT_SUPERSEDE, TOMBSTONE, RETRACT, VOID, \
                     RESOLVE_CONFLICT or RETIER, an ENTITY_UPDATE, RENAME, MERGE, UNMERGE or \
                     TOMBSTONE, or a RELATION_SUPERSEDE or TOMBSTONE"
                        .into(),
                ))
            }
        })
    }

    /// The operation this request performs in `scope`. A relation
    /// supersede must name the old relation's type and endpoints, in either
    /// order for a symmetric relation; a relation of another scope reads as
    /// NotFound.
    pub fn stage(
        &self,
        snapshot: &ReadTransaction,
        scope: RowScope,
        session: SessionId,
    ) -> Result<SpaceEditOp, OpError> {
        Ok(match self {
            Self::EntityUpdate { id, spellings } => SpaceEditOp::EntityUpdate {
                id: *id,
                session,
                spellings: spellings.clone(),
            },
            Self::EntityRename { id, spelling } => SpaceEditOp::EntityRename {
                id: *id,
                session,
                spelling: spelling.clone(),
            },
            Self::EntityMerge {
                survivor,
                merged,
                terms,
            } => SpaceEditOp::EntityMerge {
                survivor: *survivor,
                merged: *merged,
                terms: terms.clone(),
            },
            Self::EntityUnmerge { merged } => SpaceEditOp::EntityUnmerge { merged: *merged },
            Self::EntityTombstone { id } => SpaceEditOp::EntityTombstone { id: *id },
            Self::RelationSupersede {
                old,
                relation_type,
                from,
                to,
                new,
            } => {
                let row = relation_in(snapshot, scope, *old)?;
                let named = Some((*from, *to));
                let reversed = Some((*to, *from));
                if row.entity_endpoints() != named
                    && !(row.is_symmetric() && row.entity_endpoints() == reversed)
                {
                    return Err(OpError::InvalidRequest(
                        "endpoints must match on supersede".into(),
                    ));
                }
                let stored =
                    relation_type_get(snapshot, RelationTypeId::from(row.relation_type_id))
                        .map_err(OpError::from)?
                        .ok_or_else(|| {
                            OpError::PermanentFault(format!(
                                "relation {old:?} names relation type {} that has no row",
                                row.relation_type_id
                            ))
                        })?;
                if format!("{}:{}", stored.namespace, stored.name) != *relation_type {
                    return Err(OpError::InvalidRequest(
                        "relation_type must match on supersede".into(),
                    ));
                }
                SpaceEditOp::RelationSupersede {
                    old: *old,
                    new: new.clone(),
                }
            }
            Self::RelationTombstone { id } => SpaceEditOp::RelationTombstone { id: *id },
        })
    }

    /// The wire answer for `answer`, stamped with `at_unix_nanos`. An answer
    /// of another operation is an engine fault.
    pub fn answer(
        &self,
        answer: &SpaceEditAnswer,
        at_unix_nanos: u64,
    ) -> Result<GraphAnswer, OpError> {
        use SpaceEditAnswer as A;
        let ready = |body| GraphAnswer::Ready(Box::new(body));
        Ok(match (self, *answer) {
            (Self::EntityUpdate { .. }, A::EntityUpdated { id, .. }) => {
                GraphAnswer::EntityView { id, renamed: false }
            }
            (Self::EntityRename { .. }, A::EntityRenamed { id }) => {
                GraphAnswer::EntityView { id, renamed: true }
            }
            (Self::EntityMerge { terms, .. }, A::EntityMerged { merge_id, .. }) => {
                ready(ResponseBody::EntityMerge(EntityMergeResponse {
                    audit_id: merge_id.to_bytes(),
                    grace_period_seconds: terms.grace_seconds(),
                }))
            }
            (Self::EntityUnmerge { .. }, A::EntityUnmerged { restored, .. }) => {
                ready(ResponseBody::EntityUnmerge(EntityUnmergeResponse {
                    restored_entity_id: restored.to_bytes(),
                }))
            }
            (
                Self::EntityTombstone { .. },
                A::EntityTombstoned { .. } | A::EntityAlreadyTombstoned { .. },
            ) => ready(ResponseBody::EntityTombstone(EntityTombstoneResponse {
                tombstoned_at_unix_nanos: at_unix_nanos,
            })),
            (Self::RelationSupersede { .. }, A::RelationSuperseded { new, version, .. }) => {
                ready(ResponseBody::RelationSupersede(RelationSupersedeResponse {
                    new_relation_id: new.to_bytes(),
                    version,
                }))
            }
            (
                Self::RelationTombstone { .. },
                A::RelationTombstoned { .. } | A::RelationAlreadyTombstoned { .. },
            ) => ready(ResponseBody::RelationTombstone(RelationTombstoneResponse {
                tombstoned_at_unix_nanos: at_unix_nanos,
            })),
            (_, answer) => {
                return Err(OpError::PermanentFault(format!(
                    "space edit answered {answer:?} to another operation"
                )))
            }
        })
    }
}

/// A merge or unmerge the generation refused. Missing rows are NotFound,
/// merge-state and scope refusals a merge conflict, a type refusal a type
/// mismatch, storage faults internal and anything else an engine fault.
pub fn merge_refusal(error: EntityMergeOpError) -> OpError {
    use brain_metadata::entity::review::MergeReviewError;
    use EntityMergeOpError as E;
    match error {
        E::EntityNotFound(id) => OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        },
        E::EntityOp(inner) => OpError::from(inner),
        E::RelationOp(inner) => relation_refusal(inner),
        E::TypeMismatch { survivor, merged } if survivor != merged => OpError::Refused(
            WriteRefusal::EntityTypeMismatch("entities have different types".into()),
        ),
        error @ (E::AlreadyMerged(..)
        | E::TypeMismatch { .. }
        | E::SelfMerge
        | E::JudgedDistinct { .. }
        | E::Tombstoned(_)
        | E::NotMerged(_)
        | E::LowConfidence(_)
        | E::OutOfGracePeriod
        | E::AuditMissing(_)
        | E::BoundExceeded(_)) => {
            OpError::Refused(WriteRefusal::EntityMergeConflict(error.to_string()))
        }
        error @ (E::Storage(_) | E::Table(_) | E::TrigramOp(_)) => {
            OpError::Internal(format!("entity merge: {error}"))
        }
        E::Review(MergeReviewError::Settlement(inner)) => OpError::from(inner),
        error @ E::Review(MergeReviewError::Storage(_) | MergeReviewError::Table(_)) => {
            OpError::Internal(format!("entity merge: {error}"))
        }
        error @ (E::EdgeOp(_)
        | E::EdgeKey(_)
        | E::StatementOp(_)
        | E::Review(
            MergeReviewError::NotFound(_) | MergeReviewError::AlreadyResolved { .. },
        )) => OpError::PermanentFault(format!("entity merge: {error}")),
    }
}

/// A relation edit the generation refused. A missing relation or endpoint
/// is NotFound, a relation already retired a conflict, a malformed
/// replacement invalid, storage faults internal and anything else an engine
/// fault.
pub fn relation_refusal(error: RelationOpError) -> OpError {
    use RelationOpError as E;
    match error {
        E::NotFound(id) => OpError::NotFound {
            what: "relation",
            detail: format!("{id:?}"),
        },
        E::UnknownEntity(id) => OpError::NotFound {
            what: "entity",
            detail: format!("{id:?}"),
        },
        E::EntityOp(inner) => OpError::from(inner),
        E::RelationTypeOp(inner) => OpError::from(inner),
        error @ (E::AlreadyExists(_)
        | E::AlreadySuperseded(..)
        | E::AlreadyTombstoned(_)
        | E::CardinalityViolation { .. }) => OpError::Conflict(error.to_string()),
        error @ (E::UnknownRelationType(_)
        | E::InvalidArgument(_)
        | E::TypeMismatch { .. }
        | E::EndpointMismatch
        | E::EndpointTypeViolation { .. }
        | E::Properties(_)) => OpError::InvalidRequest(error.to_string()),
        error @ (E::Storage(_) | E::Table(_)) => {
            OpError::Internal(format!("relation edit: {error}"))
        }
        error => OpError::PermanentFault(format!("relation edit: {error}")),
    }
}

/// A merge-proposal fault met while retiring an entity.
pub fn proposal_refusal(error: MergeProposalError) -> OpError {
    match error {
        error @ (MergeProposalError::Storage(_) | MergeProposalError::Table(_)) => {
            OpError::Internal(format!("merge proposals: {error}"))
        }
        error => OpError::PermanentFault(format!("merge proposals: {error}")),
    }
}

fn spelling(field: &str, value: &str) -> Result<EntitySpelling, OpError> {
    EntitySpelling::new(value).map_err(|error| OpError::InvalidField {
        field: field.into(),
        expected: None,
        actual: None,
        reason: error.to_string(),
    })
}

fn entity(id: [u8; 16]) -> Result<EntityId, OpError> {
    if id == [0; 16] {
        return Err(OpError::InvalidRequest("entity id must be nonzero".into()));
    }
    Ok(EntityId::from_bytes(id))
}

fn relation(id: [u8; 16]) -> Result<RelationId, OpError> {
    if id == [0; 16] {
        return Err(OpError::InvalidRequest(
            "relation id must be nonzero".into(),
        ));
    }
    Ok(RelationId::from_bytes(id))
}

/// The replacement relation a supersede writes, under a freshly minted id.
fn replacement(request: &RelationCreateRequest) -> Result<RelationReplacement, OpError> {
    if !request.properties_blob.is_empty() {
        return Err(OpError::ExactSpaceUnsupported(
            ExactSpaceRefusal::relation_properties("RELATION_SUPERSEDE"),
        ));
    }
    if request.definition.is_some() {
        return Err(OpError::InvalidRequest(
            "RELATION_SUPERSEDE inherits the original open relation label; omit definition".into(),
        ));
    }
    let evidence = evidence_memory_ids_from_wire(&request.evidence)
        .map_err(|error| OpError::InvalidRequest(format!("evidence decode: {error}")))?;
    let optional = |value: u64| (value != 0).then_some(value);
    RelationReplacement::new(RelationReplacementFields {
        relation_id: RelationId::new(),
        confidence: request.confidence,
        evidence,
        valid_from_unix_nanos: optional(request.valid_from_unix_nanos),
        valid_to_unix_nanos: optional(request.valid_to_unix_nanos),
        extractor_id: ExtractorId::from(request.extractor_id),
        session_id: SessionId::from(request.session_id),
    })
    .map_err(|error| OpError::InvalidRequest(format!("RELATION_SUPERSEDE new_relation: {error}")))
}

/// The relation `id` names in `scope`; a relation of another scope reads as
/// absent.
fn relation_in(
    snapshot: &ReadTransaction,
    scope: RowScope,
    id: RelationId,
) -> Result<RelationMetadata, OpError> {
    let table = snapshot
        .open_table(RELATION_METADATA_TABLE)
        .map_err(|e| OpError::Internal(format!("relations table: {e}")))?;
    let row: Option<RelationMetadata> = table
        .get(&id.to_bytes())
        .map_err(|e| OpError::Internal(format!("relation read: {e}")))?
        .map(|guard| guard.value());
    row.filter(|row| row.scope() == scope)
        .ok_or_else(|| OpError::NotFound {
            what: "relation",
            detail: format!("{id:?}"),
        })
}

fn hash_relation(hasher: &mut blake3::Hasher, relation: &RelationCreateRequest) {
    hash_bytes(hasher, relation.relation_type.as_bytes());
    hasher.update(&relation.from_entity);
    hasher.update(&relation.to_entity);
    hash_bytes(hasher, &relation.properties_blob);
    let brain_protocol::EvidenceRefWire::Inline(evidence) = &relation.evidence;
    hasher.update(&(evidence.len() as u64).to_be_bytes());
    for memory in evidence {
        hasher.update(memory);
    }
    hasher.update(&relation.extractor_id.to_be_bytes());
    hasher.update(&relation.confidence.to_bits().to_be_bytes());
    hasher.update(&relation.valid_from_unix_nanos.to_be_bytes());
    hasher.update(&relation.valid_to_unix_nanos.to_be_bytes());
    hasher.update(&relation.session_id.to_be_bytes());
}

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

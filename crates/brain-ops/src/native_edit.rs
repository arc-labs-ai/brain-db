//! Corrections to a created space's claims and graph, each committed as one
//! edit of the caller's exact generation: STATEMENT_SUPERSEDE, TOMBSTONE,
//! RETRACT, VOID, RESOLVE_CONFLICT and RETIER; ENTITY_UPDATE, RENAME, MERGE,
//! UNMERGE and TOMBSTONE; RELATION_SUPERSEDE and TOMBSTONE.
//!
//! [`NativeSpaceEdit::prepare`] authorizes a request for the effective caller,
//! refuses a malformed one as an invalid request and binds it to the caller's
//! space, writer and content under a digest. The space owner's write lane
//! then calls [`NativeSpaceEdit::stage`] on the snapshot it stages on: the
//! gate runs there, the inputs the generation does not hold are read there,
//! and the result is the [`SpaceEdit`] the WAL record carries. Replay never
//! re-runs the gate; the record is already authorised.
//!
//! The gate, per operation:
//! - SUPERSEDE: the acting identity's tier is at least the highest tier in
//!   the old claim's contest. `RESOLVE` is not required.
//! - RETRACT, VOID, RESOLVE_CONFLICT and RETIER: `RESOLVE` and that tier, as
//!   on the namespace path. A re-tier never sets a tier above the acting
//!   identity's own.
//! - TOMBSTONE: the `FORGET` capability alone.
//! - Entity and relation edits: their operation's capability alone.
//!
//! A request that changes nothing is answered, never refused: a void of a
//! voided claim answers that nothing was restored, a re-tier to the claim's
//! own tier answers that tier as the previous one, and a tombstone of a
//! withdrawn claim answers that it is withdrawn. A retract of a claim
//! withdrawn for another reason is refused as a conflict, because that claim
//! is not reclaimed.

use brain_core::truth::TrustTier;
use brain_core::{
    EntityId, ExtractorId, MemoryId, NamespaceId, PredicateId, RequestId, SessionId, SpaceId,
    StatementId, SubjectId, TombstoneReason,
};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::space_edit::{
    Replacement, ReplacementFields, SpaceEdit, SpaceEditAnswer, SpaceEditCorruption,
    SpaceEditError, SpaceEditOp, SpaceEditOrigin, SpaceEditOutcome, SpaceEditReceipt,
    SpaceEditRefusal, VOID_DISPLACED_MAX,
};
use brain_metadata::statement::resolve::{tier_from_byte, tier_to_byte};
use brain_metadata::tables::entity_mention::EntityKeys;
use brain_metadata::tables::scope::RowScope;
use brain_metadata::tables::statement::{OpenStatementRows, StatementMetadata};
use brain_protocol::envelope::request::RequestBody;
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{
    statement_kind_from_wire, statement_object_from_wire, EntityGetRequest, EntityRenameResponse,
    EntityUpdateResponse, EvidenceRefWire, StatementCreateRequest, StatementObjectWire,
    StatementResolveConflictResponse, StatementRetierResponse, StatementRetractResponse,
    StatementSupersedeResponse, StatementTombstoneResponse, StatementValueWire,
    StatementVoidResponse,
};
use brain_storage::wal::payload::ClaimWriter;
use brain_storage::SpaceIdentity;
use redb::{ReadTransaction, ReadableTable};

use crate::dispatch::{authorize_native_request, RequestCaller};
use crate::error::{caller_tombstone_reason, OpError};
use crate::handlers::entity::entity_get_in;
use crate::handlers::limits::{check_byte_len, REASON_MESSAGE_MAX_BYTES};
use crate::handlers::statement::{validate_statement_create_request, RETRACT_GRACE_NANOS};
use crate::handlers::{contest_in, require_currency_move_as, require_tier_over};

mod graph;

use graph::{merge_refusal, proposal_refusal, relation_refusal, GraphAnswer, GraphRequest};

const DIGEST_CONTEXT: &str = "brain native space edit digest";

/// An authorized, well-formed claim correction bound to the caller's space.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeSpaceEdit {
    space: SpaceId,
    request_id: RequestId,
    digest: [u8; 32],
    writer: ClaimWriter,
    subject: Option<SubjectId>,
    actor: TrustTier,
    permissions: u32,
    request: EditRequest,
}

#[derive(Clone, Debug, PartialEq)]
enum EditRequest {
    Supersede {
        old: StatementId,
        subject: [u8; 16],
        predicate: String,
        new: Replacement,
    },
    Tombstone {
        id: StatementId,
        reason: TombstoneReason,
    },
    Retract {
        id: StatementId,
    },
    Void {
        id: StatementId,
    },
    ResolveConflict {
        survivor: StatementId,
    },
    Retier {
        id: StatementId,
        new_tier: TrustTier,
    },
    Graph(GraphRequest),
}

/// The generation an answer reads an entity's view from: a snapshot of its
/// committed rows, the caller's scope in it and its keys.
pub struct EditView<'a> {
    pub snapshot: &'a ReadTransaction,
    pub scope: RowScope,
    pub keys: &'a dyn EntityKeys,
}

/// The generation an edit is staged for, and the instant it is stamped with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EditTarget {
    pub identity: SpaceIdentity,
    pub namespace: NamespaceId,
    pub at_unix_nanos: u64,
}

impl NativeSpaceEdit {
    /// Authorize `body` for the effective caller and validate it. Refuses a
    /// nil request or statement id, a reason message over its cap, a
    /// tombstone reason a caller may not name, a tier byte that names no
    /// tier, and a replacement claim that is an Event, carries an event
    /// instant, or has no valid evidence, confidence or interval. A
    /// supersede's replacement id is minted here.
    pub fn prepare(caller: &RequestCaller, body: RequestBody) -> Result<Self, OpError> {
        authorize_native_request(caller, &body)?;
        let writer = caller.claim_writer()?;
        let space = caller.space_id;
        let mut hasher = blake3::Hasher::new_derive_key(DIGEST_CONTEXT);
        hasher.update(space.0.as_bytes());
        hash_writer(&mut hasher, &writer);
        let request_id = caller.operation_key()?;
        let (request, request_id) = match body {
            RequestBody::StatementSupersede(request) => {
                let old = statement(request.old_statement_id)?;
                let new = replacement(&request.new_statement)?;
                hasher.update(&[1]);
                hasher.update(&request.old_statement_id);
                hash_claim(&mut hasher, &request.new_statement);
                let edit = EditRequest::Supersede {
                    old,
                    subject: request.new_statement.subject,
                    predicate: request.new_statement.predicate,
                    new,
                };
                (edit, request_id)
            }
            RequestBody::StatementTombstone(request) => {
                reason_message(&request.reason_message)?;
                let reason = caller_tombstone_reason(request.reason)?;
                hasher.update(&[2, request.reason]);
                hash_target(&mut hasher, request.statement_id, &request.reason_message);
                let id = statement(request.statement_id)?;
                (EditRequest::Tombstone { id, reason }, request_id)
            }
            RequestBody::StatementRetract(request) => {
                reason_message(&request.reason_message)?;
                caller_tombstone_reason(request.reason)?;
                hasher.update(&[3, request.reason]);
                hash_target(&mut hasher, request.statement_id, &request.reason_message);
                let id = statement(request.statement_id)?;
                (EditRequest::Retract { id }, request_id)
            }
            RequestBody::StatementVoid(request) => {
                reason_message(&request.reason_message)?;
                hasher.update(&[4]);
                hash_target(&mut hasher, request.statement_id, &request.reason_message);
                let id = statement(request.statement_id)?;
                (EditRequest::Void { id }, request_id)
            }
            RequestBody::StatementResolveConflict(request) => {
                reason_message(&request.reason_message)?;
                hasher.update(&[5]);
                hash_target(
                    &mut hasher,
                    request.survivor_statement_id,
                    &request.reason_message,
                );
                let survivor = statement(request.survivor_statement_id)?;
                (EditRequest::ResolveConflict { survivor }, request_id)
            }
            RequestBody::StatementRetier(request) => {
                reason_message(&request.reason_message)?;
                let new_tier = tier_from_byte(request.new_tier).ok_or_else(|| {
                    OpError::InvalidRequest(format!(
                        "new_tier {} names no trust tier (0=Reported 1=Observed 2=Asserted \
                         3=Curated)",
                        request.new_tier
                    ))
                })?;
                hasher.update(&[6, request.new_tier]);
                hash_target(&mut hasher, request.statement_id, &request.reason_message);
                let id = statement(request.statement_id)?;
                (EditRequest::Retier { id, new_tier }, request_id)
            }
            body => {
                let (graph, request_id) = GraphRequest::prepare(&mut hasher, body, request_id)?;
                (EditRequest::Graph(graph), request_id)
            }
        };
        if request_id == [0; 16] {
            return Err(OpError::InvalidRequest("request_id must be set".into()));
        }
        hasher.update(&request_id);
        Ok(Self {
            space,
            request_id: RequestId::from(request_id),
            digest: *hasher.finalize().as_bytes(),
            writer,
            subject: caller.mention_subject(),
            actor: caller.trust_tier(),
            permissions: caller.permissions,
            request,
        })
    }

    /// The space this edit was authorized for.
    #[must_use]
    pub fn space(&self) -> SpaceId {
        self.space
    }

    /// The idempotency key the WAL record and the receipt carry.
    #[must_use]
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    /// Binds the request id to the space, the authenticated writer and the
    /// request's content; the minted replacement id is not part of it.
    #[must_use]
    pub fn digest(&self) -> [u8; 32] {
        self.digest
    }

    /// Run the gate against `snapshot` and build the edit for `target`.
    ///
    /// A claim outside the target's scope reads as NotFound. A supersede must
    /// name the old claim's subject and predicate. A void restores the claims
    /// the target displaced, at most [`VOID_DISPLACED_MAX`]; a void that would
    /// restore more is refused. A target in another space than the one
    /// authorized is an engine fault.
    pub fn stage(
        &self,
        snapshot: &ReadTransaction,
        target: EditTarget,
    ) -> Result<SpaceEdit, OpError> {
        if target.identity.space() != self.space {
            return Err(OpError::PermanentFault(
                "space edit target is not the authorized space".into(),
            ));
        }
        let scope = RowScope::new(target.namespace, self.space);
        let op = match &self.request {
            EditRequest::Supersede {
                old,
                subject,
                predicate,
                new,
            } => {
                let contest = contest_in(snapshot, scope, *old)?;
                require_tier_over(self.actor, "STATEMENT_SUPERSEDE", &contest)?;
                let row = row_in(snapshot, scope, *old)?;
                if row.subject_entity_bytes != *subject {
                    return Err(OpError::InvalidRequest(
                        "subject must match on supersede".into(),
                    ));
                }
                let stored = predicate_get(snapshot, PredicateId::from(row.predicate_id))?
                    .ok_or_else(|| {
                        OpError::PermanentFault(format!(
                            "statement {old:?} names predicate {} that has no row",
                            row.predicate_id
                        ))
                    })?;
                if format!("{}:{}", stored.namespace, stored.name) != *predicate {
                    return Err(OpError::InvalidRequest(
                        "predicate must match on supersede".into(),
                    ));
                }
                SpaceEditOp::Supersede {
                    old: *old,
                    new: new.clone(),
                }
            }
            EditRequest::Tombstone { id, reason } => SpaceEditOp::Tombstone {
                id: *id,
                reason: *reason,
            },
            EditRequest::Retract { id } => {
                let contest = contest_in(snapshot, scope, *id)?;
                require_currency_move_as(
                    self.actor,
                    "STATEMENT_RETRACT",
                    self.permissions,
                    &contest,
                )?;
                SpaceEditOp::Retract { id: *id }
            }
            EditRequest::Void { id } => {
                let contest = contest_in(snapshot, scope, *id)?;
                require_currency_move_as(self.actor, "STATEMENT_VOID", self.permissions, &contest)?;
                let displaced = contest.displaced();
                if displaced.len() > VOID_DISPLACED_MAX {
                    return Err(OpError::QuotaExceeded(format!(
                        "STATEMENT_VOID would restore {} claims; a space void restores at most \
                         {VOID_DISPLACED_MAX}",
                        displaced.len()
                    )));
                }
                SpaceEditOp::Void {
                    id: *id,
                    caused_end_unix_nanos: row_in(snapshot, scope, *id)?.valid_from_unix_nanos,
                    displaced: displaced.to_vec(),
                }
            }
            EditRequest::ResolveConflict { survivor } => {
                let contest = contest_in(snapshot, scope, *survivor)?;
                require_currency_move_as(
                    self.actor,
                    "STATEMENT_RESOLVE_CONFLICT",
                    self.permissions,
                    &contest,
                )?;
                let row = row_in(snapshot, scope, *survivor)?;
                SpaceEditOp::ResolveConflict {
                    subject: EntityId::from_bytes(row.subject_entity_bytes),
                    predicate: PredicateId::from(row.predicate_id),
                    survivor: *survivor,
                }
            }
            EditRequest::Retier { id, new_tier } => {
                let contest = contest_in(snapshot, scope, *id)?;
                require_currency_move_as(
                    self.actor,
                    "STATEMENT_RETIER",
                    self.permissions,
                    &contest,
                )?;
                if *new_tier > self.actor {
                    return Err(OpError::Unauthorized(format!(
                        "STATEMENT_RETIER: a tier is never settable above the acting \
                         identity's own ({:?}); {new_tier:?} was asked for",
                        self.actor
                    )));
                }
                SpaceEditOp::Retier {
                    id: *id,
                    new_tier: *new_tier,
                }
            }
            EditRequest::Graph(graph) => graph.stage(snapshot, scope, SessionId::NONE)?,
        };
        let origin = SpaceEditOrigin {
            identity: target.identity,
            namespace: target.namespace,
            request_id: self.request_id,
            request_digest: self.digest,
            at_unix_nanos: target.at_unix_nanos,
            writer: self.writer,
            subject: self.subject,
        };
        SpaceEdit::new(origin, op).map_err(|error| OpError::InvalidRequest(error.to_string()))
    }

    /// Whether this request answers `answer`, what checking its edit
    /// answered, without refusing it: a retract of a claim withdrawn for
    /// another reason is a conflict, and an answer of another operation is an
    /// engine fault.
    pub fn check_answer(&self, answer: &SpaceEditAnswer) -> Result<(), OpError> {
        self.reply(answer, 0).map(drop)
    }

    /// The wire answer to this request for `outcome`, the commit of `edit`.
    /// It is stamped with `edit`'s instant when the edit applied now and with
    /// the first commit's instant when it is an exact repeat, so a repeat
    /// answers byte-identically. An entity update or rename answers the
    /// entity as `view` reads it. A retract of a claim withdrawn for another
    /// reason is a conflict; an `edit` of another request and an answer of
    /// another operation are engine faults.
    pub fn response(
        &self,
        edit: &SpaceEdit,
        outcome: &SpaceEditOutcome,
        view: &EditView<'_>,
    ) -> Result<ResponseBody, OpError> {
        if edit.origin().request_id != self.request_id {
            return Err(OpError::PermanentFault(
                "space edit answered for another request".into(),
            ));
        }
        self.answer_at(outcome.answer(), outcome.at_unix_nanos(edit), view)
    }

    /// The wire answer `receipt`, this request id's record, gives: what the
    /// first commit answered, stamped with that commit's instant. A receipt
    /// of this request id with other content is a conflict; a receipt of
    /// another request is an engine fault.
    pub fn recorded_response(
        &self,
        receipt: &SpaceEditReceipt,
        view: &EditView<'_>,
    ) -> Result<ResponseBody, OpError> {
        if receipt.request_id() != self.request_id {
            return Err(OpError::PermanentFault(
                "space edit answered from another request's receipt".into(),
            ));
        }
        if receipt.request_digest() != self.digest {
            return Err(edit_refusal(SpaceEditCorruption::ConflictingRepeat.into()));
        }
        self.answer_at(&receipt.answer(), receipt.at_unix_nanos(), view)
    }

    fn answer_at(
        &self,
        answer: &SpaceEditAnswer,
        at_unix_nanos: u64,
        view: &EditView<'_>,
    ) -> Result<ResponseBody, OpError> {
        let (id, renamed) = match self.reply(answer, at_unix_nanos)? {
            GraphAnswer::Ready(body) => return Ok(*body),
            GraphAnswer::EntityView { id, renamed } => (id, renamed),
        };
        let request = EntityGetRequest {
            entity_id: id.to_bytes(),
            act_as: None,
        };
        let entity = entity_get_in(view.snapshot, view.scope, view.keys, request)?.entity;
        Ok(if renamed {
            ResponseBody::EntityRename(EntityRenameResponse { entity })
        } else {
            ResponseBody::EntityUpdate(EntityUpdateResponse { entity })
        })
    }

    fn reply(&self, answer: &SpaceEditAnswer, at_unix_nanos: u64) -> Result<GraphAnswer, OpError> {
        use SpaceEditAnswer as A;
        let body = match (&self.request, *answer) {
            (
                EditRequest::Supersede { .. },
                A::Superseded {
                    new,
                    chain_root,
                    version,
                    ..
                },
            ) => ResponseBody::StatementSupersede(StatementSupersedeResponse {
                new_statement_id: new.to_bytes(),
                chain_root: chain_root.to_bytes(),
                version,
            }),
            (EditRequest::Tombstone { .. }, A::Tombstoned { .. } | A::AlreadyWithdrawn { .. }) => {
                ResponseBody::StatementTombstone(StatementTombstoneResponse {
                    tombstoned_at_unix_nanos: at_unix_nanos,
                })
            }
            (
                EditRequest::Retract { .. },
                A::Retracted { .. }
                | A::AlreadyWithdrawn {
                    reason: TombstoneReason::Retract,
                    ..
                },
            ) => ResponseBody::StatementRetract(StatementRetractResponse {
                retracted_at_unix_nanos: at_unix_nanos,
                will_zero_at_unix_nanos: at_unix_nanos.saturating_add(RETRACT_GRACE_NANOS),
            }),
            (EditRequest::Retract { id }, A::AlreadyWithdrawn { reason, .. }) => {
                return Err(OpError::Conflict(format!(
                    "statement {id:?} is already withdrawn ({reason:?}) and is not retracted"
                )))
            }
            (
                EditRequest::Void { .. },
                A::Voided {
                    reverted_valid_to_count,
                    ..
                },
            ) => ResponseBody::StatementVoid(StatementVoidResponse {
                voided_at_unix_nanos: at_unix_nanos,
                reverted_valid_to_count,
            }),
            (EditRequest::Void { .. }, A::AlreadyVoided { .. }) => {
                ResponseBody::StatementVoid(StatementVoidResponse {
                    voided_at_unix_nanos: at_unix_nanos,
                    reverted_valid_to_count: 0,
                })
            }
            (
                EditRequest::ResolveConflict { .. },
                A::ConflictResolved {
                    superseded_count, ..
                },
            ) => ResponseBody::StatementResolveConflict(StatementResolveConflictResponse {
                resolved_at_unix_nanos: at_unix_nanos,
                superseded_count,
            }),
            (EditRequest::Retier { .. }, A::Retiered { previous_tier, .. })
            | (
                EditRequest::Retier { .. },
                A::AlreadyAtTier {
                    tier: previous_tier,
                    ..
                },
            ) => ResponseBody::StatementRetier(StatementRetierResponse {
                retiered_at_unix_nanos: at_unix_nanos,
                previous_tier: tier_to_byte(previous_tier),
            }),
            (EditRequest::Graph(graph), answer) => return graph.answer(&answer, at_unix_nanos),
            (_, answer) => {
                return Err(OpError::PermanentFault(format!(
                    "space edit answered {answer:?} to another operation"
                )))
            }
        };
        Ok(GraphAnswer::Ready(Box::new(body)))
    }
}

/// The caller-facing error for an edit the generation refused or could not
/// check. A request id on record with other content is a conflict; a stored
/// receipt that cannot be read is an engine fault.
#[must_use]
pub fn edit_refusal(error: SpaceEditError) -> OpError {
    match error {
        SpaceEditError::Invalid(invalid) => OpError::InvalidRequest(invalid.to_string()),
        SpaceEditError::Refused(refusal @ SpaceEditRefusal::Contested(_)) => {
            OpError::Conflict(refusal.to_string())
        }
        SpaceEditError::Refused(SpaceEditRefusal::NoOpenContest) => OpError::NotFound {
            what: "contest",
            detail: "no open contest over the survivor's cell".into(),
        },
        SpaceEditError::Corruption(SpaceEditCorruption::ConflictingRepeat) => {
            OpError::Conflict("space edit request_id replay with different params".into())
        }
        SpaceEditError::Statement(error) => OpError::from(error),
        SpaceEditError::Entity(error) => OpError::from(error),
        SpaceEditError::EntityMerge(error) => merge_refusal(error),
        SpaceEditError::MergeProposal(error) => proposal_refusal(error),
        SpaceEditError::Relation(error) => relation_refusal(error),
        error @ (SpaceEditError::Corruption(_)
        | SpaceEditError::Projection(_)
        | SpaceEditError::MissingLsn) => OpError::PermanentFault(format!("space edit: {error}")),
        error @ (SpaceEditError::Table(_)
        | SpaceEditError::Storage(_)
        | SpaceEditError::Commit(_)
        | SpaceEditError::LexicalChange(_)) => OpError::Internal(format!("space edit: {error}")),
    }
}

fn statement(id: [u8; 16]) -> Result<StatementId, OpError> {
    if id == [0; 16] {
        return Err(OpError::InvalidRequest(
            "statement id must be nonzero".into(),
        ));
    }
    Ok(StatementId::from_bytes(id))
}

fn reason_message(message: &str) -> Result<(), OpError> {
    check_byte_len("reason_message", message.len(), REASON_MESSAGE_MAX_BYTES)
}

/// The replacement claim a supersede writes, under a freshly minted id.
fn replacement(request: &StatementCreateRequest) -> Result<Replacement, OpError> {
    validate_statement_create_request(request)?;
    if request.event_at_unix_nanos != 0 {
        return Err(OpError::InvalidRequest(
            "only Event kind may set event_at_unix_nanos".into(),
        ));
    }
    let EvidenceRefWire::Inline(evidence) = &request.evidence;
    let optional = |value: u64| (value != 0).then_some(value);
    Replacement::new(ReplacementFields {
        statement_id: StatementId::new(),
        kind: statement_kind_from_wire(request.kind),
        object: statement_object_from_wire(&request.object),
        confidence: request.confidence,
        evidence: evidence
            .iter()
            .map(|id| MemoryId::from_be_bytes(*id))
            .collect(),
        valid_from_unix_nanos: optional(request.valid_from_unix_nanos),
        valid_to_unix_nanos: optional(request.valid_to_unix_nanos),
        extractor_id: ExtractorId::from(request.extractor_id),
        session_id: SessionId::from(request.session_id),
        schema_version: request.schema_version,
    })
    .map_err(|error| OpError::InvalidRequest(format!("STATEMENT_SUPERSEDE new_statement: {error}")))
}

/// The row `id` names in `scope`; a row of another scope reads as absent.
fn row_in(
    snapshot: &ReadTransaction,
    scope: RowScope,
    id: StatementId,
) -> Result<StatementMetadata, OpError> {
    let table = snapshot
        .open_statement_rows()
        .map_err(|e| OpError::Internal(format!("statements table: {e}")))?;
    let row: Option<StatementMetadata> = table
        .get(&id.to_bytes())
        .map_err(|e| OpError::Internal(format!("statement read: {e}")))?
        .map(|guard| guard.value());
    row.filter(|row| row.scope() == scope)
        .ok_or_else(|| OpError::NotFound {
            what: "statement",
            detail: format!("{id:?}"),
        })
}

fn hash_writer(hasher: &mut blake3::Hasher, writer: &ClaimWriter) {
    hasher.update(&[tier_to_byte(writer.tier())]);
    hasher.update(&writer.key_id().to_be_bytes());
    hasher.update(&writer.source_group_id().to_be_bytes());
    hash_optional(hasher, writer.acts_as());
    hash_optional(hasher, writer.asserted_by());
}

fn hash_target(hasher: &mut blake3::Hasher, id: [u8; 16], reason_message: &str) {
    hasher.update(&id);
    hash_bytes(hasher, reason_message.as_bytes());
}

fn hash_claim(hasher: &mut blake3::Hasher, claim: &StatementCreateRequest) {
    hasher.update(&[claim.kind.as_storage_byte()]);
    hasher.update(&claim.subject);
    hash_bytes(hasher, claim.predicate.as_bytes());
    hasher.update(&[claim.object.discriminant()]);
    match &claim.object {
        StatementObjectWire::EntityRef(id)
        | StatementObjectWire::MemoryRef(id)
        | StatementObjectWire::StatementRef(id) => {
            hasher.update(id);
        }
        StatementObjectWire::Value(value) => match value {
            StatementValueWire::Text(text) => {
                hasher.update(b"T");
                hash_bytes(hasher, text.as_bytes());
            }
            StatementValueWire::Integer(value) => {
                hasher.update(b"I");
                hasher.update(&value.to_be_bytes());
            }
            StatementValueWire::Float(value) => {
                hasher.update(b"F");
                hasher.update(&value.to_bits().to_be_bytes());
            }
            StatementValueWire::Bool(value) => {
                hasher.update(b"B");
                hasher.update(&[u8::from(*value)]);
            }
            StatementValueWire::UnixNanos(value) => {
                hasher.update(b"N");
                hasher.update(&value.to_be_bytes());
            }
            StatementValueWire::Blob(bytes) => {
                hasher.update(b"L");
                hash_bytes(hasher, bytes);
            }
            StatementValueWire::Time(time) => {
                hasher.update(b"D");
                hash_bytes(hasher, time.as_str().as_bytes());
            }
        },
    }
    hasher.update(&claim.confidence.to_bits().to_be_bytes());
    let EvidenceRefWire::Inline(evidence) = &claim.evidence;
    hasher.update(&(evidence.len() as u64).to_be_bytes());
    for memory in evidence {
        hasher.update(memory);
    }
    hasher.update(&claim.extractor_id.to_be_bytes());
    hasher.update(&claim.valid_from_unix_nanos.to_be_bytes());
    hasher.update(&claim.valid_to_unix_nanos.to_be_bytes());
    hasher.update(&claim.event_at_unix_nanos.to_be_bytes());
    hasher.update(&claim.schema_version.to_be_bytes());
    hasher.update(&claim.session_id.to_be_bytes());
}

fn hash_bytes(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

fn hash_optional(hasher: &mut blake3::Hasher, id: Option<[u8; 16]>) {
    match id {
        Some(id) => {
            hasher.update(&[1]);
            hasher.update(&id);
        }
        None => {
            hasher.update(&[0]);
        }
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{
        Entity, EntityTypeId, EvidenceEntry, EvidenceRef, Polarity, Statement, StatementKind,
        StatementObject, StatementValue, SubjectRef, WriterChannel,
    };
    use brain_metadata::api_keys::bits;
    use brain_metadata::entity::ops::entity_put_named;
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::space_edit::{
        check_space_edit, commit_space_edit, materialize_space_edit_receipts,
    };
    use brain_metadata::statement::statement_create;
    use brain_metadata::tables::entity_mention::{
        fixture_entity_keys, InMemoryEntityKeys, FIXTURE_SUBJECT,
    };
    use brain_metadata::{DeclScope, MetadataDb};
    use brain_protocol::{
        StatementKindWire, StatementResolveConflictRequest, StatementRetierRequest,
        StatementRetractRequest, StatementSupersedeRequest, StatementTombstoneRequest,
        StatementVoidRequest,
    };
    use brain_storage::wal::Lsn;
    use brain_storage::NamespaceUuid;

    use super::*;
    use crate::{NativeRoute, OwnerRequest};

    /// The generation's committed rows as an answer reads them.
    macro_rules! view {
        ($generation:expr) => {
            &$generation.view(&$generation.db.read_txn().unwrap())
        };
    }

    const T0: u64 = 1_700_000_000_000_000_000;
    const DAY: u64 = 86_400_000_000_000;
    const NS: u32 = 7;
    /// Every bundle bit, and `RESOLVE`, which no bundle holds.
    const RESOLVING: u32 = bits::FULL | bits::RESOLVE;

    fn space() -> SpaceId {
        SpaceId(uuid::Uuid::from_bytes([0x5A; 16]))
    }

    fn caller(permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(
            space(),
            [0; 16],
            FIXTURE_SUBJECT.to_bytes(),
            String::new(),
            permissions,
        )
    }

    /// A delegated caller acts at `Observed`.
    fn delegated(permissions: u32) -> RequestCaller {
        caller(permissions).delegated(Some(FIXTURE_SUBJECT))
    }

    fn prepare(
        caller: &RequestCaller,
        (key, body): ([u8; 16], RequestBody),
    ) -> Result<NativeSpaceEdit, OpError> {
        NativeSpaceEdit::prepare(&caller.clone().with_operation_key(key), body)
    }

    fn retract(id: StatementId, request: u8) -> ([u8; 16], RequestBody) {
        (
            [request; 16],
            RequestBody::StatementRetract(StatementRetractRequest {
                statement_id: id.to_bytes(),
                reason: TombstoneReason::UserRequest.as_u8(),
                reason_message: "wrong".into(),
                act_as: None,
            }),
        )
    }

    fn tombstone(id: StatementId, request: u8) -> ([u8; 16], RequestBody) {
        (
            [request; 16],
            RequestBody::StatementTombstone(StatementTombstoneRequest {
                statement_id: id.to_bytes(),
                reason: TombstoneReason::UserRequest.as_u8(),
                reason_message: String::new(),
                act_as: None,
            }),
        )
    }

    fn void(id: StatementId, request: u8) -> ([u8; 16], RequestBody) {
        (
            [request; 16],
            RequestBody::StatementVoid(StatementVoidRequest {
                statement_id: id.to_bytes(),
                reason_message: "never true".into(),
                act_as: None,
            }),
        )
    }

    fn retier(id: StatementId, tier: TrustTier, request: u8) -> ([u8; 16], RequestBody) {
        (
            [request; 16],
            RequestBody::StatementRetier(StatementRetierRequest {
                statement_id: id.to_bytes(),
                new_tier: tier_to_byte(tier),
                reason_message: String::new(),
                act_as: None,
            }),
        )
    }

    fn resolve(survivor: StatementId, request: u8) -> ([u8; 16], RequestBody) {
        (
            [request; 16],
            RequestBody::StatementResolveConflict(StatementResolveConflictRequest {
                survivor_statement_id: survivor.to_bytes(),
                reason_message: String::new(),
                act_as: None,
            }),
        )
    }

    fn refused_as_invalid(result: Result<NativeSpaceEdit, OpError>, needle: &str) {
        match result {
            Err(OpError::InvalidRequest(reason)) => {
                assert!(reason.contains(needle), "{reason:?} lacks {needle:?}");
            }
            other => panic!("expected an invalid request naming {needle:?}, got {other:?}"),
        }
    }

    struct Generation {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        identity: SpaceIdentity,
        scope: RowScope,
        keys: InMemoryEntityKeys,
        subject: EntityId,
        evidence: MemoryId,
        predicate: PredicateId,
    }

    impl Generation {
        fn open() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = brain_metadata::test_support::open_fixture_store(
                dir.path().join("records.redb"),
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            );
            let identity =
                SpaceIdentity::new(NamespaceUuid::allocate(), space(), uuid::Uuid::now_v7())
                    .unwrap();
            let scope = RowScope::new(NamespaceId::from(NS), space());
            let keys = fixture_entity_keys();
            let subject = EntityId::new();
            let evidence = MemoryId::pack(NS, 1, 1);
            let wtxn = db.write_txn().unwrap();
            materialize_space_edit_receipts(&wtxn).unwrap();
            brain_metadata::test_support::write_memory(&wtxn, scope, evidence).unwrap();
            brain_metadata::test_support::write_memory_text(
                &wtxn,
                evidence,
                "ada lives in london, then paris",
            );
            entity_put_named(
                &wtxn,
                &keys,
                scope,
                &Entity::new_active(subject, EntityTypeId(1), "ada".into(), "ada".into(), T0),
                Some(FIXTURE_SUBJECT),
                SessionId::NONE,
                evidence,
                T0,
            )
            .unwrap();
            let predicate = predicate_intern_or_get(
                &wtxn,
                DeclScope::space("facts", scope.space_id_bytes),
                "lives_in",
                1,
                T0,
            )
            .unwrap();
            wtxn.commit().unwrap();
            Self {
                _dir: dir,
                db,
                identity,
                scope,
                keys,
                subject,
                evidence,
                predicate,
            }
        }

        fn target(&self, at_unix_nanos: u64) -> EditTarget {
            EditTarget {
                identity: self.identity,
                namespace: NamespaceId::from(NS),
                at_unix_nanos,
            }
        }

        /// Stores one claim in the generation's cell through the ladder.
        fn claim(&self, object: &str, tier: TrustTier) -> StatementId {
            let id = StatementId::new();
            let entry = EvidenceEntry::from_parts(
                self.evidence,
                brain_core::SourceGroup::from_group_id(1),
                0.9,
                T0,
                ExtractorId::default(),
            );
            let mut statement = Statement::new_root(
                id,
                StatementKind::Fact,
                SubjectRef::Entity(self.subject),
                self.predicate,
                StatementObject::Value(StatementValue::Text(object.into())),
                Polarity::Affirmed,
                tier,
                WriterChannel::first_party(1),
                0.9,
                EvidenceRef::inline_from_slice(&[entry]),
                ExtractorId::default(),
                T0,
                1,
            );
            statement.valid_from_unix_nanos = Some(T0);
            let wtxn = self.db.statement_write_txn().unwrap();
            statement_create(&wtxn, self.scope, SessionId::NONE, &statement, T0).unwrap();
            wtxn.commit().unwrap();
            id
        }

        fn supersede(
            &self,
            old: StatementId,
            object: &str,
            request: u8,
        ) -> ([u8; 16], RequestBody) {
            (
                [request; 16],
                RequestBody::StatementSupersede(StatementSupersedeRequest {
                    old_statement_id: old.to_bytes(),
                    new_statement: StatementCreateRequest {
                        kind: StatementKindWire::Fact,
                        subject: self.subject.to_bytes(),
                        predicate: "facts:lives_in".into(),
                        object: StatementObjectWire::Value(StatementValueWire::Text(object.into())),
                        confidence: 0.8,
                        evidence: EvidenceRefWire::Inline(vec![self.evidence.to_be_bytes()]),
                        extractor_id: 0,
                        valid_from_unix_nanos: T0 + DAY,
                        valid_to_unix_nanos: 0,
                        event_at_unix_nanos: 0,
                        schema_version: 0,
                        session_id: 0,
                        act_as: None,
                    },
                    act_as: None,
                }),
            )
        }

        fn stage(&self, edit: &NativeSpaceEdit, at: u64) -> Result<SpaceEdit, OpError> {
            let rtxn = self.db.read_txn().unwrap();
            edit.stage(&rtxn, self.target(at))
        }

        fn check(&self, edit: &SpaceEdit) -> Result<SpaceEditAnswer, OpError> {
            let wtxn = self.db.statement_write_txn().unwrap();
            check_space_edit(&wtxn, edit, &self.keys).map_err(edit_refusal)
        }

        fn commit(&self, edit: &SpaceEdit, lsn: u64) -> SpaceEditOutcome {
            commit_space_edit(
                self.db.statement_write_txn().unwrap(),
                edit,
                &self.keys,
                Lsn(lsn),
            )
            .unwrap()
            .into_parts()
            .0
        }

        fn receipt(&self, request: RequestId) -> Option<SpaceEditReceipt> {
            let target = self.target(T0);
            brain_metadata::space_edit::read_space_edit_receipt(
                &self.db.read_txn().unwrap(),
                target.identity,
                target.namespace,
                request,
            )
            .unwrap()
        }

        fn view<'a>(&'a self, snapshot: &'a ReadTransaction) -> EditView<'a> {
            EditView {
                snapshot,
                scope: self.scope,
                keys: &self.keys,
            }
        }

        fn row(&self, id: StatementId) -> StatementMetadata {
            row_in(&self.db.read_txn().unwrap(), self.scope, id).unwrap()
        }
    }

    #[test]
    fn native_edit_classifies_claim_corrections_as_edits() {
        let id = StatementId::new();
        let generation = Generation::open();
        for body in [
            generation.supersede(id, "x", 1),
            tombstone(id, 1),
            retract(id, 1),
            void(id, 1),
            resolve(id, 1),
            retier(id, TrustTier::Observed, 1),
        ] {
            assert!(
                matches!(
                    NativeRoute::of(body.1.clone(), brain_core::SpaceId::from([7; 16])),
                    NativeRoute::Owner(OwnerRequest::Edit(_))
                ),
                "{body:?}"
            );
        }
        let read = RequestBody::EntityGet(EntityGetRequest {
            entity_id: [1; 16],
            act_as: None,
        });
        assert!(matches!(
            NativeRoute::of(read.clone(), brain_core::SpaceId::from([7; 16])),
            NativeRoute::Owner(OwnerRequest::Read(_))
        ));
        refused_as_invalid(
            prepare(&caller(RESOLVING), ([1; 16], read)),
            "a space edit is",
        );
    }

    #[test]
    fn native_edit_refuses_malformed_requests_as_invalid() {
        let full = caller(RESOLVING);
        let id = StatementId::new();
        refused_as_invalid(
            prepare(&full, retract(StatementId::from_bytes([0; 16]), 1)),
            "nonzero",
        );
        refused_as_invalid(prepare(&full, void(id, 0)), "request_id");
        let (bad_tier_key, RequestBody::StatementRetier(mut bad_tier)) =
            retier(id, TrustTier::Observed, 1)
        else {
            unreachable!()
        };
        bad_tier.new_tier = 9;
        refused_as_invalid(
            prepare(
                &full,
                (bad_tier_key, RequestBody::StatementRetier(bad_tier)),
            ),
            "new_tier",
        );
        let (bad_reason_key, RequestBody::StatementTombstone(mut bad_reason)) = tombstone(id, 1)
        else {
            unreachable!()
        };
        bad_reason.reason = 0;
        refused_as_invalid(
            prepare(
                &full,
                (bad_reason_key, RequestBody::StatementTombstone(bad_reason)),
            ),
            "tombstone_reason",
        );
        let (long_key, RequestBody::StatementVoid(mut long)) = void(id, 1) else {
            unreachable!()
        };
        long.reason_message = "x".repeat(REASON_MESSAGE_MAX_BYTES + 1);
        assert!(matches!(
            prepare(&full, (long_key, RequestBody::StatementVoid(long))),
            Err(OpError::InvalidField { field, .. }) if field == "reason_message"
        ));

        let generation = Generation::open();
        let with = |edit: &dyn Fn(&mut StatementCreateRequest)| {
            let (request_key, RequestBody::StatementSupersede(mut request)) =
                generation.supersede(id, "x", 1)
            else {
                unreachable!()
            };
            edit(&mut request.new_statement);
            prepare(
                &full,
                (request_key, RequestBody::StatementSupersede(request)),
            )
        };
        refused_as_invalid(with(&|r| r.kind = StatementKindWire::Event), "Event");
        refused_as_invalid(with(&|r| r.event_at_unix_nanos = T0), "event_at");
        refused_as_invalid(
            with(&|r| r.evidence = EvidenceRefWire::Inline(Vec::new())),
            "evidence",
        );
        refused_as_invalid(with(&|r| r.confidence = 1.5), "confidence");
        refused_as_invalid(with(&|r| r.valid_to_unix_nanos = T0), "interval");
        assert!(with(&|_| {}).is_ok());
    }

    #[test]
    fn native_edit_requires_resolve_for_currency_moves_and_not_for_supersede() {
        let generation = Generation::open();
        let id = StatementId::new();
        let encode = caller(bits::ENCODE | bits::FORGET);
        for body in [retract(id, 1), void(id, 1), resolve(id, 1)] {
            assert!(matches!(
                prepare(&encode, body),
                Err(OpError::Unauthorized(_))
            ));
        }
        assert!(prepare(&encode, generation.supersede(id, "x", 1)).is_ok());
        assert!(prepare(&encode, tombstone(id, 1)).is_ok());
    }

    #[test]
    fn native_edit_digest_binds_content_writer_and_request_not_the_minted_id() {
        let generation = Generation::open();
        let id = StatementId::new();
        let full = caller(RESOLVING);
        let first = prepare(&full, generation.supersede(id, "x", 1)).unwrap();
        let again = prepare(&full, generation.supersede(id, "x", 1)).unwrap();
        assert_eq!(first.digest(), again.digest());
        assert_ne!(first, again, "each prepare mints its own replacement id");
        assert_ne!(first.digest(), [0; 32]);
        let other_object = prepare(&full, generation.supersede(id, "y", 1)).unwrap();
        assert_ne!(first.digest(), other_object.digest());
        let other_writer =
            prepare(&delegated(RESOLVING), generation.supersede(id, "x", 1)).unwrap();
        assert_ne!(first.digest(), other_writer.digest());

        let (reworded_key, RequestBody::StatementVoid(mut reworded)) = void(id, 1) else {
            unreachable!()
        };
        reworded.reason_message = "other".into();
        let plain = prepare(&full, void(id, 1)).unwrap();
        let reworded =
            prepare(&full, (reworded_key, RequestBody::StatementVoid(reworded))).unwrap();
        assert_ne!(plain.digest(), reworded.digest());
        assert_eq!(plain.request_id(), RequestId::from([1; 16]));
        assert_eq!(plain.space(), space());
    }

    #[test]
    fn native_edit_supersede_gate_is_the_contest_tier_without_resolve() {
        let generation = Generation::open();
        let asserted = generation.claim("london", TrustTier::Asserted);
        let observed_caller = delegated(bits::ENCODE);
        let low = prepare(&observed_caller, generation.supersede(asserted, "paris", 1)).unwrap();
        assert!(matches!(
            generation.stage(&low, T0 + DAY),
            Err(OpError::Unauthorized(_))
        ));

        let asserted_caller = caller(bits::ENCODE);
        let edit = prepare(&asserted_caller, generation.supersede(asserted, "paris", 2)).unwrap();
        let staged = generation.stage(&edit, T0 + DAY).unwrap();
        let SpaceEditOp::Supersede { old, new } = staged.op() else {
            panic!("expected a supersede, got {:?}", staged.op());
        };
        assert_eq!(*old, asserted);
        assert_ne!(new.fields().statement_id, asserted);
        assert_eq!(staged.origin().request_digest, edit.digest());
        assert_eq!(staged.origin().at_unix_nanos, T0 + DAY);

        let (other_predicate_key, RequestBody::StatementSupersede(mut other_predicate)) =
            generation.supersede(asserted, "paris", 3)
        else {
            unreachable!()
        };
        other_predicate.new_statement.predicate = "facts:works_at".into();
        let edit = prepare(
            &asserted_caller,
            (
                other_predicate_key,
                RequestBody::StatementSupersede(other_predicate),
            ),
        )
        .unwrap();
        assert!(matches!(
            generation.stage(&edit, T0),
            Err(OpError::InvalidRequest(reason)) if reason.contains("predicate")
        ));
        let (other_subject_key, RequestBody::StatementSupersede(mut other_subject)) =
            generation.supersede(asserted, "paris", 4)
        else {
            unreachable!()
        };
        other_subject.new_statement.subject = [0x33; 16];
        let edit = prepare(
            &asserted_caller,
            (
                other_subject_key,
                RequestBody::StatementSupersede(other_subject),
            ),
        )
        .unwrap();
        assert!(matches!(
            generation.stage(&edit, T0),
            Err(OpError::InvalidRequest(reason)) if reason.contains("subject")
        ));
    }

    #[test]
    fn native_edit_currency_moves_need_resolve_and_the_contest_tier() {
        let generation = Generation::open();
        let asserted = generation.claim("london", TrustTier::Asserted);
        let low = delegated(RESOLVING);
        for body in [
            retract(asserted, 1),
            void(asserted, 2),
            resolve(asserted, 3),
            retier(asserted, TrustTier::Observed, 4),
        ] {
            let edit = prepare(&low, body).unwrap();
            assert!(
                matches!(generation.stage(&edit, T0), Err(OpError::Unauthorized(_))),
                "{edit:?}"
            );
        }
        let high = caller(RESOLVING);
        let edit = prepare(&high, retract(asserted, 5)).unwrap();
        assert!(matches!(
            generation.stage(&edit, T0).unwrap().op(),
            SpaceEditOp::Retract { id } if *id == asserted
        ));
        let above_own = prepare(&high, retier(asserted, TrustTier::Curated, 6)).unwrap();
        assert!(matches!(
            generation.stage(&above_own, T0),
            Err(OpError::Unauthorized(reason)) if reason.contains("above")
        ));
        let resolve = prepare(&high, resolve(asserted, 7)).unwrap();
        assert!(matches!(
            generation.stage(&resolve, T0).unwrap().op(),
            SpaceEditOp::ResolveConflict { subject, predicate, survivor }
                if *subject == generation.subject
                    && *predicate == generation.predicate
                    && *survivor == asserted
        ));
    }

    #[test]
    fn native_edit_stage_refuses_another_space_and_an_absent_claim() {
        let generation = Generation::open();
        let full = caller(RESOLVING);
        let absent = prepare(&full, retract(StatementId::new(), 1)).unwrap();
        assert!(matches!(
            generation.stage(&absent, T0),
            Err(OpError::NotFound { .. })
        ));
        let claim = generation.claim("london", TrustTier::Asserted);
        let edit = prepare(&full, retract(claim, 2)).unwrap();
        let mut target = generation.target(T0);
        target.namespace = NamespaceId::from(NS + 1);
        let rtxn = generation.db.read_txn().unwrap();
        assert!(matches!(
            edit.stage(&rtxn, target),
            Err(OpError::NotFound { .. })
        ));
        target.identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId(uuid::Uuid::from_bytes([0x5B; 16])),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        assert!(matches!(
            edit.stage(&rtxn, target),
            Err(OpError::PermanentFault(_))
        ));
    }

    /// A supersede then a void of its replacement restores the old claim
    /// once; a later void of the same claim answers that nothing was restored.
    #[test]
    fn native_edit_void_restores_displaced_once_and_a_repeat_answers_already_voided() {
        let generation = Generation::open();
        let full = caller(RESOLVING);
        let old = generation.claim("london", TrustTier::Asserted);
        let supersede = prepare(&full, generation.supersede(old, "paris", 1)).unwrap();
        let staged = generation.stage(&supersede, T0 + DAY).unwrap();
        let outcome = generation.commit(&staged, 10);
        assert!(
            matches!(outcome, SpaceEditOutcome::Applied(_)),
            "the supersede must apply"
        );
        let ResponseBody::StatementSupersede(superseded) = supersede
            .response(&staged, &outcome, view!(generation))
            .unwrap()
        else {
            panic!("expected a supersede answer");
        };
        let new = StatementId::from_bytes(superseded.new_statement_id);
        assert_eq!(
            generation.row(old).superseded_by_bytes,
            Some(new.to_bytes())
        );

        let first = prepare(&full, void(new, 2)).unwrap();
        let staged = generation.stage(&first, T0 + 2 * DAY).unwrap();
        let SpaceEditOp::Void {
            caused_end_unix_nanos,
            displaced,
            ..
        } = staged.op()
        else {
            panic!("expected a void, got {:?}", staged.op());
        };
        assert_eq!(displaced, &[old]);
        assert_eq!(*caused_end_unix_nanos, Some(T0 + DAY));
        let outcome = generation.commit(&staged, 11);
        assert_eq!(
            first
                .response(&staged, &outcome, view!(generation))
                .unwrap(),
            ResponseBody::StatementVoid(StatementVoidResponse {
                voided_at_unix_nanos: T0 + 2 * DAY,
                reverted_valid_to_count: 1,
            })
        );
        assert!(generation.row(old).is_current());

        let again = prepare(&full, void(new, 3)).unwrap();
        let staged = generation.stage(&again, T0 + 3 * DAY).unwrap();
        let checked = generation.check(&staged).unwrap();
        assert_eq!(checked, SpaceEditAnswer::AlreadyVoided { id: new });
        assert_eq!(
            again
                .response(
                    &staged,
                    &SpaceEditOutcome::Applied(checked),
                    view!(generation)
                )
                .unwrap(),
            ResponseBody::StatementVoid(StatementVoidResponse {
                voided_at_unix_nanos: T0 + 3 * DAY,
                reverted_valid_to_count: 0,
            })
        );
        assert_eq!(
            generation.commit(&staged, 12),
            SpaceEditOutcome::Applied(SpaceEditAnswer::AlreadyVoided { id: new })
        );
        assert!(generation.row(old).is_current());
    }

    #[test]
    fn native_edit_repeat_retier_answers_the_tier_it_already_holds() {
        let generation = Generation::open();
        let full = caller(RESOLVING);
        let claim = generation.claim("london", TrustTier::Asserted);
        let first = prepare(&full, retier(claim, TrustTier::Observed, 1)).unwrap();
        let staged = generation.stage(&first, T0).unwrap();
        let outcome = generation.commit(&staged, 10);
        assert_eq!(
            first
                .response(&staged, &outcome, view!(generation))
                .unwrap(),
            ResponseBody::StatementRetier(StatementRetierResponse {
                retiered_at_unix_nanos: T0,
                previous_tier: tier_to_byte(TrustTier::Asserted),
            })
        );
        let again = prepare(&full, retier(claim, TrustTier::Observed, 2)).unwrap();
        let staged = generation.stage(&again, T0 + 1).unwrap();
        let checked = generation.check(&staged).unwrap();
        assert_eq!(
            checked,
            SpaceEditAnswer::AlreadyAtTier {
                id: claim,
                tier: TrustTier::Observed
            }
        );
        assert_eq!(
            again
                .response(
                    &staged,
                    &SpaceEditOutcome::Applied(checked),
                    view!(generation)
                )
                .unwrap(),
            ResponseBody::StatementRetier(StatementRetierResponse {
                retiered_at_unix_nanos: T0 + 1,
                previous_tier: tier_to_byte(TrustTier::Observed),
            })
        );
    }

    #[test]
    fn native_edit_answers_withdrawn_claims_and_maps_refusals() {
        let generation = Generation::open();
        let full = caller(RESOLVING);
        let claim = generation.claim("london", TrustTier::Asserted);
        let tombstoned = prepare(&full, tombstone(claim, 1)).unwrap();
        let staged = generation.stage(&tombstoned, T0).unwrap();
        generation.commit(&staged, 10);

        let withdrawn = SpaceEditAnswer::AlreadyWithdrawn {
            id: claim,
            reason: TombstoneReason::UserRequest,
        };
        assert!(matches!(
            tombstoned.response(
                &staged,
                &SpaceEditOutcome::Applied(withdrawn),
                view!(generation)
            ),
            Ok(ResponseBody::StatementTombstone(_))
        ));
        let retracted = prepare(&full, retract(claim, 2)).unwrap();
        let staged = generation.stage(&retracted, T0 + 1).unwrap();
        let checked = generation.check(&staged).unwrap();
        assert_eq!(checked, withdrawn);
        assert!(matches!(
            retracted.response(
                &staged,
                &SpaceEditOutcome::Applied(checked),
                view!(generation)
            ),
            Err(OpError::Conflict(_))
        ));
        let retract_repeat = SpaceEditAnswer::AlreadyWithdrawn {
            id: claim,
            reason: TombstoneReason::Retract,
        };
        assert_eq!(
            retracted
                .response(
                    &staged,
                    &SpaceEditOutcome::Applied(retract_repeat),
                    view!(generation)
                )
                .unwrap(),
            ResponseBody::StatementRetract(StatementRetractResponse {
                retracted_at_unix_nanos: T0 + 1,
                will_zero_at_unix_nanos: T0 + 1 + RETRACT_GRACE_NANOS,
            })
        );
        assert!(matches!(
            retracted.response(
                &staged,
                &SpaceEditOutcome::Applied(SpaceEditAnswer::AlreadyVoided { id: claim }),
                view!(generation)
            ),
            Err(OpError::PermanentFault(_))
        ));

        assert!(matches!(
            edit_refusal(SpaceEditCorruption::ConflictingRepeat.into()),
            OpError::Conflict(_)
        ));
        assert!(matches!(
            edit_refusal(SpaceEditRefusal::Contested(claim).into()),
            OpError::Conflict(reason) if reason.contains("STATEMENT_RESOLVE_CONFLICT")
        ));
        assert!(matches!(
            edit_refusal(SpaceEditRefusal::NoOpenContest.into()),
            OpError::NotFound {
                what: "contest",
                ..
            }
        ));
        assert!(matches!(
            edit_refusal(SpaceEditCorruption::WrongOwner.into()),
            OpError::PermanentFault(_)
        ));
    }

    /// The same request staged again later commits as an exact repeat and
    /// answers the first commit's bytes, instant included.
    #[test]
    fn native_edit_exact_repeat_answers_the_first_commits_instant() {
        let generation = Generation::open();
        let full = caller(RESOLVING);
        let claim = generation.claim("london", TrustTier::Asserted);
        let first = prepare(&full, retract(claim, 1)).unwrap();
        let staged = generation.stage(&first, T0).unwrap();
        let applied = generation.commit(&staged, 10);
        let answered = first
            .response(&staged, &applied, view!(generation))
            .unwrap();
        assert_eq!(
            answered,
            ResponseBody::StatementRetract(StatementRetractResponse {
                retracted_at_unix_nanos: T0,
                will_zero_at_unix_nanos: T0 + RETRACT_GRACE_NANOS,
            })
        );

        let again = prepare(&full, retract(claim, 1)).unwrap();
        let restaged = generation.stage(&again, T0 + DAY).unwrap();
        let repeat = generation.commit(&restaged, 11);
        assert!(
            matches!(repeat, SpaceEditOutcome::ExactRepeat { at_unix_nanos, .. } if at_unix_nanos == T0),
            "{repeat:?}"
        );
        assert_eq!(
            again
                .response(&restaged, &repeat, view!(generation))
                .unwrap(),
            answered
        );

        let other = prepare(&full, retract(claim, 2)).unwrap();
        assert!(matches!(
            other.response(&restaged, &repeat, view!(generation)),
            Err(OpError::PermanentFault(_))
        ));

        let receipt = generation
            .receipt(first.request_id())
            .expect("the commit's receipt");
        assert_eq!(
            again
                .recorded_response(&receipt, view!(generation))
                .unwrap(),
            answered
        );
        assert!(matches!(
            other.recorded_response(&receipt, view!(generation)),
            Err(OpError::PermanentFault(_))
        ));
        let mut changed = retract(claim, 1);
        if let RequestBody::StatementRetract(request) = &mut changed.1 {
            request.reason_message = "another reason".into();
        }
        let changed = prepare(&full, changed).unwrap();
        assert!(matches!(
            changed.recorded_response(&receipt, view!(generation)),
            Err(OpError::Conflict(_))
        ));
    }

    /// A currency move reads the whole cell or refuses: a cell at the row
    /// cap is read, one past it is refused as over quota.
    #[test]
    fn native_edit_refuses_a_cell_past_the_row_cap() {
        use brain_metadata::tables::statement::{cell_index_key, STATEMENTS_BY_CELL_TABLE};
        use brain_planner::resolution::CELL_ROW_CAP;

        let generation = Generation::open();
        let claim = generation.claim("london", TrustTier::Asserted);
        let fill = |count: usize| {
            let wtxn = generation.db.write_txn().unwrap();
            {
                let mut cells = wtxn.open_table(STATEMENTS_BY_CELL_TABLE).unwrap();
                for _ in 0..count {
                    let member = StatementId::new().to_bytes();
                    let key = cell_index_key(
                        generation.scope,
                        generation.subject.to_bytes(),
                        generation.predicate.raw(),
                        0,
                        member,
                    );
                    cells.insert(key, member).unwrap();
                }
            }
            wtxn.commit().unwrap();
        };
        fill(CELL_ROW_CAP - 1);
        let rtxn = generation.db.read_txn().unwrap();
        assert!(contest_in(&rtxn, generation.scope, claim).is_ok());
        drop(rtxn);

        fill(1);
        let rtxn = generation.db.read_txn().unwrap();
        assert!(matches!(
            contest_in(&rtxn, generation.scope, claim),
            Err(OpError::QuotaExceeded(_))
        ));
        drop(rtxn);
        let edit = prepare(&caller(RESOLVING), retract(claim, 1)).unwrap();
        assert!(matches!(
            generation.stage(&edit, T0),
            Err(OpError::QuotaExceeded(_))
        ));
    }
}

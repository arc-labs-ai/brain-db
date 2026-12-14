//! Generation-local claim rows and idempotency receipts.
//!
//! A space claim is resolved in its `(subject, predicate)` cell by the truth
//! ladder, exactly as a namespace STATEMENT_CREATE is: it may be admitted,
//! supersede what it outranks, lose, fold into the claim it re-asserts, or
//! join a contest. The receipt records that ending and the id the content is
//! stored under, so a repeated request answers exactly as the first did.

use crate::StatementWriteTransaction;
use std::collections::HashSet;

use brain_core::truth::{Polarity, WriterChannel};
use brain_core::{
    AuditId, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    NamespaceId, PredicateId, RequestId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectId, SubjectRef, INLINE_EVIDENCE_CAP,
};
use brain_protocol::schema::{
    AttrType, FactTypeAst, ObjectTypeDecl, PredicateDef, RoleMultiplicity, RoleValueShape,
    SubjectTypeDecl,
};
use brain_storage::{
    wal::{
        payload::{ClaimWriter, SpaceClaimPayload},
        Lsn,
    },
    SpaceIdentity,
};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::entity::ops::require_live;
use crate::entity::types::{entity_type_lookup, EntityTypeOpError};
use crate::schema::predicate::{
    predicate_id_by_qname, predicate_system_declared, PredicateOpError,
};
use crate::space_schema::{space_predicate_rule, SpacePredicateRule};
use crate::statement::{
    statement_create_resolved, statement_schema_version, CellEnding, StatementOpError,
};
use crate::system_schema::{system_declarations, SystemDeclarationError, SYSTEM_SCHEMA_NAMESPACE};
use crate::tables::entity::ENTITIES_TABLE;
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::{DeclScope, RowScope, TypeScope};
use crate::tables::statement::OpenStatementRows;

/// Key: `namespace u32 | space id (16) | request id (16)`, so a space's
/// receipts are one contiguous range.
const RECEIPTS: TableDefinition<&[u8; KEY_LEN], &[u8]> =
    TableDefinition::new("__space_claim_receipts");
const KEY_LEN: usize = 4 + 16 + 16;
const TAG: [u8; 4] = *b"BCLM";
/// Tag, owner identity (48), namespace, request id, digest, requested statement id,
/// predicate id, LSN, stored statement id, ending tag.
const RECEIPT_HEADER_LEN: usize = 4 + 16 + 16 + 16 + 4 + 16 + 32 + 16 + 4 + 8 + 16 + 1;

const ENDING_ADMITTED: u8 = 1;
const ENDING_WON: u8 = 2;
const ENDING_LOST: u8 = 3;
const ENDING_FOLDED: u8 = 4;
const ENDING_CONTESTED: u8 = 5;

#[derive(Debug, thiserror::Error)]
pub enum SpaceClaimInvalid {
    #[error("claim requires a user namespace")]
    SystemNamespace,
    #[error("claim request digest must be nonzero")]
    ZeroDigest,
    #[error("claim statement id must be non-nil")]
    NilStatement,
    #[error("claim cell subject must be non-nil")]
    NilSubject,
    #[error("claim kind Custom({byte}) aliases a built-in kind byte")]
    NonCanonicalKind { byte: u8 },
    #[error("claim cannot use Event kind")]
    EventKind,
    #[error("claim confidence must be finite and in [0, 1]")]
    Confidence,
    #[error("claim evidence must contain 1..={INLINE_EVIDENCE_CAP} distinct memories")]
    EvidenceCount,
    #[error("claim evidence memory {:032x} is not an active memory of this space", .0.raw())]
    ForeignEvidence(MemoryId),
    #[error("claim validity interval is empty")]
    Validity,
    #[error("predicate {0:?} is not declared")]
    UnknownPredicate(String),
    #[error("predicate {predicate:?} admits only {declared:?} claims, not {claimed:?}")]
    KindConstraint {
        predicate: String,
        declared: StatementKind,
        claimed: StatementKind,
    },
    #[error("predicate {0:?} does not admit the claim fact type")]
    FactTypeConstraint(String),
    #[error("predicate {0:?} does not admit the claim subject and object in that order")]
    RoleShape(String),
}

/// Stored claim data is corrupt when a receipt or statement identity is inconsistent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SpaceClaimCorruption {
    #[error("claim request id was repeated with different content")]
    ConflictingRepeat,
    #[error("claim statement id is already in use")]
    StatementIdTaken,
    #[error("claim receipt encoding is invalid")]
    ReceiptEncoding,
    #[error("claim receipt belongs to another owner")]
    WrongOwner,
    #[error("claim receipt request key does not match its row")]
    RequestKeyMismatch,
}

/// A claim operation was refused or encountered a storage fault.
#[derive(Debug, thiserror::Error)]
pub enum SpaceClaimError {
    #[error("invalid claim: {0}")]
    InvalidClaim(#[from] SpaceClaimInvalid),
    #[error("space claim requires the actual WAL sequence number")]
    MissingLsn,
    #[error("claim evidence memory is not active in this generation: {0:?}")]
    EvidenceNotFound(MemoryId),
    #[error("space claim corruption: {0}")]
    Corruption(#[from] SpaceClaimCorruption),
    #[error("predicate operation: {0}")]
    Predicate(#[from] PredicateOpError),
    #[error(transparent)]
    SystemDeclaration(#[from] SystemDeclarationError),
    #[error(transparent)]
    EntityType(#[from] EntityTypeOpError),
    #[error("statement operation: {0}")]
    Statement(#[from] StatementOpError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("claim predicate {0:?} is not a qualified name")]
    PredicateName(String),
    #[error("claim ending names {claims} claims, more than a receipt records")]
    ReceiptTooLarge { claims: usize },
}

/// A caller-declared claim whose evidence belongs to one generation owner. It is stored under
/// its authenticated writer's tier and identity, and under a schema version of at least 1.
pub struct SpaceClaim {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    statement_id: StatementId,
    subject: EntityId,
    predicate_namespace: String,
    predicate_name: String,
    kind: StatementKind,
    object: StatementObject,
    confidence: f32,
    evidence: Vec<MemoryId>,
    valid_from_unix_nanos: u64,
    valid_to_unix_nanos: Option<u64>,
    extractor_id: ExtractorId,
    session_id: SessionId,
    operation_time_unix_nanos: u64,
    schema_version: u32,
    writer: ClaimWriter,
}

impl SpaceClaim {
    /// Refuses invalid owners, identities, evidence, confidence, kinds, or validity intervals.
    /// A requested schema version of 0 is stored as 1.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        request_digest: [u8; 32],
        statement_id: StatementId,
        subject: EntityId,
        predicate_namespace: String,
        predicate_name: String,
        kind: StatementKind,
        object: StatementObject,
        confidence: f32,
        evidence: Vec<MemoryId>,
        valid_from_unix_nanos: u64,
        valid_to_unix_nanos: Option<u64>,
        extractor_id: ExtractorId,
        session_id: SessionId,
        operation_time_unix_nanos: u64,
        schema_version: u32,
        writer: ClaimWriter,
    ) -> Result<Self, SpaceClaimError> {
        if namespace.is_system() {
            return Err(SpaceClaimInvalid::SystemNamespace.into());
        }
        if request_digest == [0; 32] {
            return Err(SpaceClaimInvalid::ZeroDigest.into());
        }
        if statement_id.to_bytes() == [0; 16] {
            return Err(SpaceClaimInvalid::NilStatement.into());
        }
        if subject.to_bytes() == [0; 16] {
            return Err(SpaceClaimInvalid::NilSubject.into());
        }
        if !kind.is_canonical() {
            return Err(SpaceClaimInvalid::NonCanonicalKind { byte: kind.as_u8() }.into());
        }
        if kind == StatementKind::Event {
            return Err(SpaceClaimInvalid::EventKind.into());
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(SpaceClaimInvalid::Confidence.into());
        }
        // -0.0 is stored as 0.0, so equal confidences store the same bits.
        let confidence = confidence + 0.0;
        let unique: HashSet<_> = evidence.iter().copied().collect();
        if evidence.is_empty()
            || evidence.len() > INLINE_EVIDENCE_CAP
            || unique.len() != evidence.len()
        {
            return Err(SpaceClaimInvalid::EvidenceCount.into());
        }
        if let Some(foreign) = evidence.iter().find(|id| id.namespace() != namespace) {
            return Err(SpaceClaimInvalid::ForeignEvidence(*foreign).into());
        }
        if valid_to_unix_nanos.is_some_and(|to| valid_from_unix_nanos >= to) {
            return Err(SpaceClaimInvalid::Validity.into());
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            request_digest,
            statement_id,
            subject,
            predicate_namespace,
            predicate_name,
            kind,
            object,
            confidence,
            evidence,
            valid_from_unix_nanos,
            valid_to_unix_nanos,
            extractor_id,
            session_id,
            operation_time_unix_nanos,
            schema_version: statement_schema_version(schema_version),
            writer,
        })
    }
}

impl SpaceClaim {
    /// Rebuilds the claim a WAL record carries for the generation that owns `identity`.
    /// A claim that names no validity start holds from the record's operation time, so one
    /// writer's successive open-ended claims on a cell are ordered by when they were made; a
    /// `valid_to` at or before that time is an empty interval and is refused.
    pub fn from_wal(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        payload: &SpaceClaimPayload,
    ) -> Result<Self, SpaceClaimError> {
        let claim = payload.claim();
        let (predicate_namespace, predicate_name) = claim
            .predicate()
            .split_once(':')
            .ok_or_else(|| SpaceClaimError::PredicateName(claim.predicate().to_owned()))?;
        Self::new(
            identity,
            namespace,
            payload.request_id(),
            payload.request_hash(),
            claim.statement_id(),
            EntityId::from_bytes(claim.subject()),
            predicate_namespace.to_owned(),
            predicate_name.to_owned(),
            claim.kind(),
            claim.object().clone(),
            claim.confidence(),
            claim.evidence().to_vec(),
            claim
                .valid_from_unix_nanos()
                .unwrap_or(payload.created_at_unix_nanos()),
            claim.valid_to_unix_nanos(),
            ExtractorId::from(claim.extractor_id()),
            SessionId(claim.session_id()),
            payload.created_at_unix_nanos(),
            claim.schema_version(),
            claim.writer(),
        )
    }
}

/// Durable binding between a claim request and how it ended in its cell.
///
/// `statement_id` is the id the request minted; `stored_statement_id` is where
/// its content lives, which differs only when the claim folded into a claim
/// already on record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpaceClaimReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    statement_id: StatementId,
    predicate_id: u32,
    lsn: Lsn,
    ending: CellEnding,
}

impl SpaceClaimReceipt {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
    pub fn request_digest(&self) -> [u8; 32] {
        self.request_digest
    }
    /// The id the request minted for its claim.
    pub fn statement_id(&self) -> StatementId {
        self.statement_id
    }
    /// The id the claim's content is stored under: the minted id, or the claim it folded into.
    pub fn stored_statement_id(&self) -> StatementId {
        self.ending.stored_id(self.statement_id)
    }
    pub fn predicate_id(&self) -> u32 {
        self.predicate_id
    }
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
    /// How the claim ended in its `(subject, predicate)` cell when it was applied.
    pub fn ending(&self) -> &CellEnding {
        &self.ending
    }
}

/// Inserted means the claim was resolved in its cell and its receipt written in this
/// transaction; ExactRepeat means the same request id and content wrote nothing and answers
/// with the receipt, ending included, that the first application recorded.
pub enum SpaceClaimOutcome {
    Inserted(SpaceClaimReceipt),
    ExactRepeat(SpaceClaimReceipt),
}

impl SpaceClaimOutcome {
    pub fn receipt(&self) -> &SpaceClaimReceipt {
        match self {
            Self::Inserted(receipt) | Self::ExactRepeat(receipt) => receipt,
        }
    }

    pub fn into_receipt(self) -> SpaceClaimReceipt {
        match self {
            Self::Inserted(receipt) | Self::ExactRepeat(receipt) => receipt,
        }
    }
}

/// Applies the claim, advances the generation's next LSN past `lsn`, and commits `txn` as one
/// atomic step. A refusal commits nothing.
pub fn commit_space_claim(
    txn: StatementWriteTransaction,
    claim: &SpaceClaim,
    lsn: Lsn,
    keys: &dyn SubjectDataKeys,
) -> Result<SpaceClaimOutcome, SpaceClaimError> {
    let outcome = apply_space_claim_in_txn(&txn, claim, lsn, keys)?;
    {
        let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
        let current = table.get(&())?.map_or(0, |value| value.value());
        table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    }
    txn.commit()?;
    Ok(outcome)
}

/// Resolves the claim in its `(subject, predicate)` cell through the truth ladder and records
/// the ending under the request id.
///
/// Refused: an LSN of 0; a recorded request id with different content (corruption); a
/// statement id already in use (corruption); evidence that is not an active memory of this
/// space; a subject entity that does not reside in this space, is tombstoned, or was merged
/// into another; a predicate outside the active vocabulary; or a kind or role
/// mismatch. The caller drops the transaction on refusal.
///
///
/// The ladder runs at the claim's operation time, so replaying the record reaches the same
/// ending.
pub fn apply_space_claim_in_txn(
    txn: &StatementWriteTransaction,
    claim: &SpaceClaim,
    lsn: Lsn,
    keys: &dyn SubjectDataKeys,
) -> Result<SpaceClaimOutcome, SpaceClaimError> {
    if lsn.raw() == 0 {
        return Err(SpaceClaimError::MissingLsn);
    }
    let key = receipt_key(claim.namespace, claim.identity.space(), claim.request_id);
    let stored = {
        let table = txn.open_table(RECEIPTS)?;
        let result = table
            .get(&key)?
            .map(|v| decode_receipt(v.value(), claim.identity, claim.namespace, claim.request_id))
            .transpose()?;
        result
    };
    if let Some(receipt) = stored {
        if receipt.request_digest == claim.request_digest
            && receipt.statement_id == claim.statement_id
        {
            return Ok(SpaceClaimOutcome::ExactRepeat(receipt));
        }
        return Err(SpaceClaimCorruption::ConflictingRepeat.into());
    }
    {
        let statements = txn.open_statement_rows()?;
        if statements.get(&claim.statement_id.to_bytes())?.is_some() {
            return Err(SpaceClaimCorruption::StatementIdTaken.into());
        }
    }
    let scope = RowScope::from_bytes(claim.namespace.raw(), claim.identity.space().into());
    {
        let memories = txn.open_table(MEMORIES_TABLE)?;
        for id in &claim.evidence {
            let row = memories.get(&id.to_be_bytes())?.map(|r| r.value());
            if !row.is_some_and(|r| {
                r.namespace_id == claim.namespace.raw()
                    && r.space_id_bytes == scope.space_id_bytes
                    && r.is_active()
            }) {
                return Err(SpaceClaimError::EvidenceNotFound(*id));
            }
        }
    }
    let entities = txn.open_table(ENTITIES_TABLE)?;
    let subject = entities
        .get(&claim.subject.to_bytes())?
        .map(|row| row.value())
        .filter(|row| row.scope() == scope)
        .ok_or(StatementOpError::UnknownSubject(claim.subject))?;
    require_live(&subject).map_err(StatementOpError::EntityOp)?;
    let object_type = match claim.object {
        StatementObject::Entity(id) => {
            let object = entities
                .get(&id.to_bytes())?
                .map(|row| row.value())
                .filter(|row| row.scope() == scope)
                .ok_or(StatementOpError::UnknownObjectEntity(id))?;
            require_live(&object).map_err(StatementOpError::EntityOp)?;
            Some(EntityTypeId::from(object.entity_type_id))
        }
        _ => None,
    };
    drop(entities);

    let predicate = claim_predicate(
        txn,
        claim,
        scope,
        EntityTypeId::from(subject.entity_type_id),
        object_type,
    )?;
    let writer = WriterChannel {
        key_id: claim.writer.key_id(),
        source_group_id: claim.writer.source_group_id(),
        acts_as: claim
            .writer
            .acts_as()
            .map(|subject| SubjectRef::Entity(EntityId::from_bytes(subject))),
    };
    let entries = claim
        .evidence
        .iter()
        .map(|id| {
            EvidenceEntry::from_parts(
                *id,
                writer.source_group(),
                claim.confidence,
                claim.operation_time_unix_nanos,
                claim.extractor_id,
            )
        })
        .collect();
    let mut statement = Statement::new_root(
        claim.statement_id,
        claim.kind,
        SubjectRef::Entity(claim.subject),
        predicate,
        claim.object.clone(),
        Polarity::Affirmed,
        claim.writer.tier(),
        writer,
        claim.confidence,
        EvidenceRef::inline(entries),
        claim.extractor_id,
        claim.operation_time_unix_nanos,
        claim.schema_version,
    );
    statement.asserted_by = claim.writer.asserted_by().map(SubjectId::from_bytes);
    statement.valid_from_unix_nanos = Some(claim.valid_from_unix_nanos);
    statement.valid_to_unix_nanos = claim.valid_to_unix_nanos;
    let ending = match &statement.object {
        StatementObject::Value(brain_core::StatementValue::Blob(_)) => statement_create_resolved(
            txn,
            scope,
            claim.session_id,
            &statement,
            claim.operation_time_unix_nanos,
        )?,
        _ => txn.create_authored_fact(
            scope,
            claim.session_id,
            &statement,
            keys,
            claim.operation_time_unix_nanos,
        )?,
    };
    let receipt = SpaceClaimReceipt {
        identity: claim.identity,
        namespace: claim.namespace,
        request_id: claim.request_id,
        request_digest: claim.request_digest,
        statement_id: claim.statement_id,
        predicate_id: predicate.raw(),
        lsn,
        ending,
    };
    let bytes = encode_receipt(&receipt)?;
    {
        let mut table = txn.open_table(RECEIPTS)?;
        table.insert(&key, bytes.as_slice())?;
    }
    Ok(SpaceClaimOutcome::Inserted(receipt))
}

fn claim_predicate(
    txn: &WriteTransaction,
    claim: &SpaceClaim,
    scope: RowScope,
    subject_type: EntityTypeId,
    object_type: Option<EntityTypeId>,
) -> Result<PredicateId, SpaceClaimError> {
    let qname = format!("{}:{}", claim.predicate_namespace, claim.predicate_name);
    let unknown = || SpaceClaimInvalid::UnknownPredicate(qname.clone());
    if claim.predicate_namespace != SYSTEM_SCHEMA_NAMESPACE {
        match space_predicate_rule(txn, scope, &qname)? {
            SpacePredicateRule::Declared { kind } => {
                if let Some(declared) = kind.filter(|&kind| kind != claim.kind) {
                    return Err(SpaceClaimInvalid::KindConstraint {
                        predicate: qname,
                        declared,
                        claimed: claim.kind,
                    }
                    .into());
                }
            }
            SpacePredicateRule::Open | SpacePredicateRule::Undeclared => {
                return Err(unknown().into());
            }
        }
        return predicate_id_by_qname(
            txn,
            DeclScope::space(&claim.predicate_namespace, scope.space_id_bytes),
            &claim.predicate_name,
        )?
        .ok_or_else(|| unknown().into());
    }

    let system = system_declarations()?;
    let definition = system
        .predicate(&claim.predicate_name)
        .ok_or_else(&unknown)?;
    let fact_type = match claim.kind {
        StatementKind::Fact => FactTypeAst::State,
        StatementKind::Preference => FactTypeAst::Preference,
        StatementKind::Event => FactTypeAst::Event,
        StatementKind::Attribute => FactTypeAst::Attribute,
        StatementKind::Relation => FactTypeAst::Relationship,
        StatementKind::Directive => FactTypeAst::Rule,
        StatementKind::Custom(_) => return Err(SpaceClaimInvalid::FactTypeConstraint(qname).into()),
    };
    if !definition.resolved_fact_types().contains(&fact_type) {
        return Err(SpaceClaimInvalid::FactTypeConstraint(qname).into());
    }
    if !validate_system_roles(txn, definition, subject_type, object_type, &claim.object)? {
        return Err(SpaceClaimInvalid::RoleShape(qname).into());
    }
    predicate_system_declared(txn, &definition.name)?.ok_or_else(|| unknown().into())
}

fn validate_system_roles(
    txn: &WriteTransaction,
    predicate: &PredicateDef,
    subject_type: EntityTypeId,
    object_type: Option<EntityTypeId>,
    object: &StatementObject,
) -> Result<bool, SpaceClaimError> {
    let matches_type = |name: &str, actual: Option<EntityTypeId>| {
        let Some(actual) = actual else {
            return Ok(false);
        };
        if name == "Any" {
            return Ok(true);
        }
        let expected = entity_type_lookup(txn, TypeScope::base(NamespaceId::SYSTEM.raw()), name)?;
        Ok::<_, SpaceClaimError>(expected.is_some_and(|ty| actual.raw() == ty.entity_type_id))
    };
    let matches_role = |role: &RoleValueShape, actual, value: Option<&StatementValue>| match role {
        RoleValueShape::Entity(name) => matches_type(name, actual),
        RoleValueShape::Scalar(shape) => Ok(value.is_some_and(|v| matches_scalar(shape, v))),
        RoleValueShape::Union(_) | RoleValueShape::Quantity => Ok(false),
    };
    if predicate.roles.is_empty() {
        if let Some(SubjectTypeDecl::Entity { entity_type }) = &predicate.subject {
            if !matches_type(entity_type, Some(subject_type))? {
                return Ok(false);
            }
        }
        return match (&predicate.object, object) {
            (ObjectTypeDecl::Entity { entity_type }, _) => matches_type(entity_type, object_type),
            (ObjectTypeDecl::Value { value_type }, StatementObject::Value(value)) => {
                Ok(matches_scalar(value_type, value))
            }
            (ObjectTypeDecl::Memory, StatementObject::Memory(_))
            | (ObjectTypeDecl::Statement, StatementObject::Statement(_)) => Ok(true),
            (ObjectTypeDecl::Any, object)
                if predicate.kind == brain_protocol::schema::StatementKindAst::Relation =>
            {
                Ok(matches!(object, StatementObject::Entity(_)))
            }
            (ObjectTypeDecl::Any, _) => Ok(true),
            _ => Ok(false),
        };
    }
    let (subject, object_role) = match &predicate.relation {
        Some(relation) => {
            let position = |name: &str| predicate.roles.iter().position(|role| role.name == name);
            let (Some(subject), Some(object)) =
                (position(&relation.from_role), position(&relation.to_role))
            else {
                return Ok(false);
            };
            (subject, object)
        }
        None => (0, 1),
    };
    for (ordinal, role) in predicate.roles.iter().enumerate() {
        let (actual, value) = if ordinal == subject {
            (Some(subject_type), None)
        } else if ordinal == object_role {
            let value = match object {
                StatementObject::Value(value) => Some(value),
                _ => None,
            };
            (object_type, value)
        } else if role.multiplicity == RoleMultiplicity::Optional {
            continue;
        } else {
            return Ok(false);
        };
        let alternatives = match &role.shape {
            RoleValueShape::Union(alternatives) => alternatives.as_slice(),
            shape => std::slice::from_ref(shape),
        };
        let mut matched = false;
        for alternative in alternatives {
            if matches_role(alternative, actual, value)? {
                matched = true;
                break;
            }
        }
        if !matched {
            return Ok(false);
        }
    }
    Ok(true)
}

fn matches_scalar(shape: &AttrType, value: &StatementValue) -> bool {
    match (shape, value) {
        (AttrType::Text, StatementValue::Text(_))
        | (AttrType::Number, StatementValue::Integer(_))
        | (AttrType::Bool, StatementValue::Bool(_))
        | (AttrType::Timestamp, StatementValue::UnixNanos(_)) => true,
        (AttrType::Number, StatementValue::Float(value)) => value.is_finite(),
        (AttrType::Enum { variants }, StatementValue::Text(value)) => variants.contains(value),
        _ => false,
    }
}

/// Reads a claim receipt only when its owner and request key match the supplied identity.
pub fn read_space_claim_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceClaimReceipt>, SpaceClaimError> {
    let key = receipt_key(namespace, identity.space(), request_id);
    txn.open_table(RECEIPTS)?
        .get(&key)?
        .map(|v| decode_receipt(v.value(), identity, namespace, request_id))
        .transpose()
}

/// Creates the receipt table, so a read transaction finds it on a store no
/// claim has reached yet.
pub fn materialize_space_claim_receipts(txn: &WriteTransaction) -> Result<(), redb::TableError> {
    txn.open_table(RECEIPTS)?;
    Ok(())
}

fn receipt_key(
    namespace: NamespaceId,
    space: brain_core::SpaceId,
    request_id: RequestId,
) -> [u8; KEY_LEN] {
    let mut key = [0u8; KEY_LEN];
    key[..4].copy_from_slice(&namespace.raw().to_be_bytes());
    key[4..20].copy_from_slice(space.0.as_bytes());
    key[20..].copy_from_slice(&<[u8; 16]>::from(request_id));
    key
}

fn encode_receipt(receipt: &SpaceClaimReceipt) -> Result<Vec<u8>, SpaceClaimError> {
    let mut bytes = Vec::with_capacity(RECEIPT_HEADER_LEN + 20);
    bytes.extend_from_slice(&TAG);
    bytes.extend_from_slice(receipt.identity.namespace().as_bytes());
    bytes.extend_from_slice(receipt.identity.space().0.as_bytes());
    bytes.extend_from_slice(receipt.identity.generation().as_bytes());
    bytes.extend_from_slice(&receipt.namespace.raw().to_be_bytes());
    bytes.extend_from_slice(&<[u8; 16]>::from(receipt.request_id));
    bytes.extend_from_slice(&receipt.request_digest);
    bytes.extend_from_slice(&receipt.statement_id.to_bytes());
    bytes.extend_from_slice(&receipt.predicate_id.to_be_bytes());
    bytes.extend_from_slice(&receipt.lsn.raw().to_be_bytes());
    bytes.extend_from_slice(&receipt.stored_statement_id().to_bytes());
    let ids = |bytes: &mut Vec<u8>, ids: &[StatementId]| -> Result<(), SpaceClaimError> {
        let count = u32::try_from(ids.len())
            .map_err(|_| SpaceClaimError::ReceiptTooLarge { claims: ids.len() })?;
        bytes.extend_from_slice(&count.to_be_bytes());
        for id in ids {
            bytes.extend_from_slice(&id.to_bytes());
        }
        Ok(())
    };
    match &receipt.ending {
        CellEnding::Admitted => bytes.push(ENDING_ADMITTED),
        CellEnding::Won {
            superseded,
            chain_root,
        } => {
            bytes.push(ENDING_WON);
            bytes.extend_from_slice(&chain_root.to_bytes());
            ids(&mut bytes, superseded)?;
        }
        CellEnding::Lost { winner } => {
            bytes.push(ENDING_LOST);
            bytes.extend_from_slice(&winner.to_bytes());
        }
        CellEnding::Folded { into } => {
            bytes.push(ENDING_FOLDED);
            bytes.extend_from_slice(&into.to_bytes());
        }
        CellEnding::Contested { conflict_id, with } => {
            bytes.push(ENDING_CONTESTED);
            bytes.extend_from_slice(&conflict_id.to_bytes());
            ids(&mut bytes, with)?;
        }
    }
    Ok(bytes)
}

/// Reads fixed-width fields off a receipt; running short is an encoding fault.
struct ReceiptReader<'a> {
    rest: &'a [u8],
}

impl<'a> ReceiptReader<'a> {
    fn take<const N: usize>(&mut self) -> Result<[u8; N], SpaceClaimCorruption> {
        let (head, rest) = self
            .rest
            .split_first_chunk::<N>()
            .ok_or(SpaceClaimCorruption::ReceiptEncoding)?;
        self.rest = rest;
        Ok(*head)
    }

    fn statement(&mut self) -> Result<StatementId, SpaceClaimCorruption> {
        let id = StatementId::from_bytes(self.take::<16>()?);
        if id.to_bytes() == [0; 16] {
            return Err(SpaceClaimCorruption::ReceiptEncoding);
        }
        Ok(id)
    }

    /// A counted list of statement ids; the count is checked against the bytes left before
    /// anything is allocated.
    fn statements(&mut self) -> Result<Vec<StatementId>, SpaceClaimCorruption> {
        let count = u32::from_be_bytes(self.take::<4>()?) as usize;
        if count > self.rest.len() / 16 {
            return Err(SpaceClaimCorruption::ReceiptEncoding);
        }
        (0..count).map(|_| self.statement()).collect()
    }
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceClaimReceipt, SpaceClaimError> {
    let mut reader = ReceiptReader { rest: bytes };
    if reader.take::<4>()? != TAG {
        return Err(SpaceClaimCorruption::ReceiptEncoding.into());
    }
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(reader.take::<16>()?),
        brain_core::SpaceId(uuid::Uuid::from_bytes(reader.take::<16>()?)),
        uuid::Uuid::from_bytes(reader.take::<16>()?),
    )
    .map_err(|_| SpaceClaimCorruption::ReceiptEncoding)?;
    let stored_namespace = NamespaceId::from(u32::from_be_bytes(reader.take::<4>()?));
    if owner != identity || stored_namespace != namespace {
        return Err(SpaceClaimCorruption::WrongOwner.into());
    }
    if <[u8; 16]>::from(request_id) != reader.take::<16>()? {
        return Err(SpaceClaimCorruption::RequestKeyMismatch.into());
    }
    let request_digest = reader.take::<32>()?;
    let statement_id = reader.statement()?;
    let predicate_id = u32::from_be_bytes(reader.take::<4>()?);
    let lsn = Lsn(u64::from_be_bytes(reader.take::<8>()?));
    if lsn.raw() == 0 {
        return Err(SpaceClaimCorruption::ReceiptEncoding.into());
    }
    let stored_statement_id = reader.statement()?;
    let ending = match reader.take::<1>()?[0] {
        ENDING_ADMITTED => CellEnding::Admitted,
        ENDING_WON => CellEnding::Won {
            chain_root: reader.statement()?,
            superseded: reader.statements()?,
        },
        ENDING_LOST => CellEnding::Lost {
            winner: reader.statement()?,
        },
        ENDING_FOLDED => CellEnding::Folded {
            into: reader.statement()?,
        },
        ENDING_CONTESTED => CellEnding::Contested {
            conflict_id: AuditId::from_bytes(reader.take::<16>()?),
            with: reader.statements()?,
        },
        _ => return Err(SpaceClaimCorruption::ReceiptEncoding.into()),
    };
    if !reader.rest.is_empty() || ending.stored_id(statement_id) != stored_statement_id {
        return Err(SpaceClaimCorruption::ReceiptEncoding.into());
    }
    Ok(SpaceClaimReceipt {
        identity: owner,
        namespace: stored_namespace,
        request_id,
        request_digest,
        statement_id,
        predicate_id,
        lsn,
        ending,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::predicate::PREDICATES_TABLE;
    use crate::tables::statement::{
        cell_index_bounds, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
    };
    use brain_core::{EntityId, SpaceId};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use redb::{ReadableTable, ReadableTableMetadata};

    fn fixture() -> (
        tempfile::TempDir,
        crate::MetadataDb,
        SpaceIdentity,
        NamespaceId,
        RowScope,
        MemoryId,
    ) {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let namespace = NamespaceId::from(7);
        let space = SpaceId::new();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(namespace, space);
        let evidence = MemoryId::pack(namespace.raw(), 1, 1);
        let wtxn = db.write_txn().unwrap();
        crate::test_support::write_memory(&wtxn, scope, evidence).unwrap();
        seed_citation(&wtxn, evidence);
        crate::test_support::fixture_entity_type(&wtxn, scope.namespace_id, "Person");
        put_entity(&wtxn, scope, SUBJECT, "priya");
        put_entity(&wtxn, scope, OBJECT, "acme");
        wtxn.commit().unwrap();
        (dir, db, identity, namespace, scope, evidence)
    }

    fn seed_citation(txn: &WriteTransaction, evidence: MemoryId) {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories
            .get(evidence.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let text = b"claim evidence";
        row.text_size = text.len() as u32;
        memories.insert(evidence.to_be_bytes(), &row).unwrap();
        drop(memories);
        crate::tables::memory_payload::put_text_self_scoped(
            txn,
            Some(&crate::tables::entity_mention::fixture_entity_keys()),
            evidence,
            text,
        )
        .unwrap();
    }

    /// The claim subject every fixture creates in its space.
    const SUBJECT: EntityId = EntityId::from_bytes([0x31; 16]);
    /// An entity every fixture creates in its space, for entity objects.
    const OBJECT: EntityId = EntityId::from_bytes([0x52; 16]);

    fn put_entity(wtxn: &WriteTransaction, scope: RowScope, id: EntityId, name: &str) {
        let entity = brain_core::Entity::new_active(
            id,
            brain_core::EntityType::PERSON_ID,
            name.to_owned(),
            crate::entity::ops::normalize_name(name),
            1,
        );
        crate::entity::ops::entity_put_named(
            wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            scope,
            &entity,
            Some(crate::tables::entity_mention::FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::from_raw(1),
            0,
        )
        .unwrap();
    }

    fn claim(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: Vec<MemoryId>,
        request_id: RequestId,
        digest: [u8; 32],
        statement_id: StatementId,
    ) -> SpaceClaim {
        SpaceClaim::new(
            identity,
            namespace,
            request_id,
            digest,
            statement_id,
            EntityId::from_bytes([0x31; 16]),
            "facts".to_owned(),
            "likes".to_owned(),
            StatementKind::Fact,
            StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
            0.8,
            evidence,
            10,
            None,
            ExtractorId::default(),
            SessionId(4),
            11,
            1,
            writer(),
        )
        .unwrap()
    }

    fn writer() -> ClaimWriter {
        ClaimWriter::new(2, 7, 9, None, Some([0x44; 16])).unwrap()
    }

    fn claim_with(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: MemoryId,
        object: StatementObject,
        writer: ClaimWriter,
    ) -> SpaceClaim {
        SpaceClaim::new(
            identity,
            namespace,
            RequestId::new(),
            [9; 32],
            StatementId::new(),
            EntityId::from_bytes([0x31; 16]),
            "facts".to_owned(),
            "likes".to_owned(),
            StatementKind::Fact,
            object,
            0.8,
            vec![evidence],
            10,
            None,
            ExtractorId::default(),
            SessionId(4),
            11,
            1,
            writer,
        )
        .unwrap()
    }

    fn table_len<K: redb::Key + 'static, V: redb::Value + 'static>(
        rtxn: &ReadTransaction,
        table: TableDefinition<K, V>,
    ) -> u64 {
        rtxn.open_table(table).unwrap().len().unwrap()
    }

    #[test]
    fn space_claim_populates_every_statement_index() {
        use crate::statement::{statement_history, statement_list_in_session, StatementPageExtra};
        use crate::statement::{statement_list, StatementListFilter};
        use crate::tables::statement::{
            STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_PREDICATE_ID_TABLE,
            STATEMENTS_BY_PREDICATE_TABLE, STATEMENTS_BY_SESSION_TABLE,
            STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE, STATEMENT_CHAIN_TABLE,
        };
        let objects = [
            (
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                0,
            ),
            (StatementObject::Entity(OBJECT), 1),
        ];
        for (object, object_entity_rows) in objects {
            let (_dir, db, identity, namespace, scope, evidence) = fixture();
            let claim = claim_with(identity, namespace, evidence, object, writer());
            let sid = claim.statement_id;
            let wtxn = db.statement_write_txn().unwrap();
            let receipt = apply_space_claim_in_txn(
                &wtxn,
                &claim,
                Lsn(2),
                &crate::tables::entity_mention::fixture_entity_keys(),
            )
            .unwrap()
            .receipt()
            .to_owned();
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
                1
            );
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SUBJECT_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SUBJECT_ID_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_CELL_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_PREDICATE_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_PREDICATE_ID_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SESSION_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_EVIDENCE_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENT_CHAIN_TABLE), 1);
            assert_eq!(
                table_len(&rtxn, STATEMENTS_BY_OBJECT_ENTITY_TABLE),
                object_entity_rows
            );

            let ids = |rows: Vec<Statement>| rows.into_iter().map(|s| s.id).collect::<Vec<_>>();
            let by_subject = StatementListFilter {
                subject: Some(claim.subject),
                ..StatementListFilter::default()
            };
            assert_eq!(
                ids(statement_list(&rtxn, scope, &by_subject).unwrap()),
                vec![sid]
            );
            let by_predicate = StatementListFilter {
                predicate: Some(brain_core::PredicateId::from(receipt.predicate_id())),
                ..StatementListFilter::default()
            };
            assert_eq!(
                ids(statement_list(&rtxn, scope, &by_predicate).unwrap()),
                vec![sid]
            );
            assert_eq!(
                ids(statement_list_in_session(
                    &rtxn,
                    scope,
                    SessionId(4),
                    &StatementListFilter::default(),
                    &StatementPageExtra::default(),
                )
                .unwrap()),
                vec![sid]
            );
            assert_eq!(
                ids(statement_history(&rtxn, scope, sid).unwrap()),
                vec![sid]
            );
        }
    }

    #[test]
    fn space_claim_stores_writer_tier_and_source_group() {
        use brain_core::truth::{SourceGroup, TrustTier};
        let cases = [
            (2, TrustTier::Asserted, None),
            (1, TrustTier::Observed, Some([0x45; 16])),
        ];
        for (tier_byte, tier, acts_as) in cases {
            let (_dir, db, identity, namespace, _scope, evidence) = fixture();
            let writer = ClaimWriter::new(tier_byte, 7, 9, acts_as, Some([0x44; 16])).unwrap();
            let claim = claim_with(
                identity,
                namespace,
                evidence,
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                writer,
            );
            let wtxn = db.statement_write_txn().unwrap();
            apply_space_claim_in_txn(
                &wtxn,
                &claim,
                Lsn(2),
                &crate::tables::entity_mention::fixture_entity_keys(),
            )
            .unwrap();
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            let row = crate::statement::statement_get(&rtxn, claim.statement_id)
                .unwrap()
                .unwrap();
            assert_eq!(row.tier, tier);
            assert_eq!(row.writer.key_id, 7);
            assert_eq!(
                row.writer.acts_as,
                acts_as.map(|s| SubjectRef::Entity(EntityId::from_bytes(s)))
            );
            assert_eq!(row.asserted_by, Some(SubjectId::from_bytes([0x44; 16])));
            let EvidenceRef::Inline(entries) = &row.evidence else {
                panic!("claim evidence is inline");
            };
            assert_eq!(entries.len(), 1);
            assert_eq!(entries[0].memory_id, evidence);
            assert_eq!(entries[0].source_group, SourceGroup::from_group_id(9));
        }
    }

    #[test]
    fn space_claim_from_wal_keeps_schema_version() {
        use brain_storage::wal::payload::SpaceClaim as WalClaim;
        for (requested, stored) in [(5, 5), (0, 1)] {
            let (_dir, db, identity, namespace, _scope, evidence) = fixture();
            let sid = StatementId::new();
            let wal = WalClaim::new(
                sid,
                StatementKind::Fact,
                [0x31; 16],
                "facts:likes".to_owned(),
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                0.8,
                0,
                requested,
                4,
                Some(10),
                None,
                None,
                vec![evidence],
                writer(),
            )
            .unwrap();
            let payload =
                SpaceClaimPayload::new(identity, RequestId::new(), [9; 32], 11, wal).unwrap();
            let claim = SpaceClaim::from_wal(identity, namespace, &payload).unwrap();
            assert_eq!(claim.schema_version, stored);
            assert_eq!(claim.writer, writer());
            let wtxn = db.statement_write_txn().unwrap();
            apply_space_claim_in_txn(
                &wtxn,
                &claim,
                Lsn(2),
                &crate::tables::entity_mention::fixture_entity_keys(),
            )
            .unwrap();
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            let row = crate::statement::statement_get(&rtxn, sid)
                .unwrap()
                .unwrap();
            assert_eq!(row.schema_version, stored);
            assert_eq!(row.tier, brain_core::truth::TrustTier::Asserted);
        }
    }

    #[test]
    fn space_claim_inserts_row_cell_and_evidence_index() {
        let (_dir, db, identity, namespace, scope, evidence) = fixture();
        let request = RequestId::new();
        let sid = StatementId::new();
        let claim = claim(identity, namespace, vec![evidence], request, [9; 32], sid);
        let wtxn = db.statement_write_txn().unwrap();
        let receipt = match apply_space_claim_in_txn(
            &wtxn,
            &claim,
            Lsn(2),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap()
        {
            SpaceClaimOutcome::Inserted(receipt) => receipt,
            SpaceClaimOutcome::ExactRepeat(_) => panic!("first claim is inserted"),
        };
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_statement_rows()
            .unwrap()
            .get(&sid.to_bytes())
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(row.predicate_id, receipt.predicate_id());
        assert_eq!(row.session_id, 4);
        let (low, high) = cell_index_bounds(
            scope,
            EntityId::from_bytes([0x31; 16]).to_bytes(),
            receipt.predicate_id(),
        );
        let cells = rtxn.open_table(STATEMENTS_BY_CELL_TABLE).unwrap();
        let ids: Vec<_> = cells
            .range(low..=high)
            .unwrap()
            .map(|item| item.unwrap().1.value())
            .collect();
        assert_eq!(ids, vec![sid.to_bytes()]);
        let evidence_rows = rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE).unwrap();
        assert!(evidence_rows
            .get(&(
                scope.namespace_id,
                scope.space_id_bytes,
                evidence.to_be_bytes(),
                sid.to_bytes()
            ))
            .unwrap()
            .is_some());
        assert_eq!(
            read_space_claim_receipt(&rtxn, identity, namespace, request).unwrap(),
            Some(receipt)
        );
    }

    #[test]
    fn space_claim_repeat_is_exact_repeat() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let request = RequestId::new();
        let claim = claim(
            identity,
            namespace,
            vec![evidence],
            request,
            [9; 32],
            StatementId::new(),
        );
        let first = db.statement_write_txn().unwrap();
        let inserted = match apply_space_claim_in_txn(
            &first,
            &claim,
            Lsn(2),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap()
        {
            SpaceClaimOutcome::Inserted(r) => r,
            _ => unreachable!(),
        };
        first.commit().unwrap();
        let second = db.statement_write_txn().unwrap();
        let repeated = match apply_space_claim_in_txn(
            &second,
            &claim,
            Lsn(3),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap()
        {
            SpaceClaimOutcome::ExactRepeat(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(inserted, repeated);
        second.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
    }

    #[test]
    fn space_claim_refuses_missing_evidence() {
        let (_dir, db, identity, namespace, scope, _active) = fixture();
        let missing = MemoryId::pack(namespace.raw(), 77, 1);
        let forgotten = MemoryId::pack(namespace.raw(), 78, 1);
        let seed = db.write_txn().unwrap();
        crate::test_support::write_memory(&seed, scope, forgotten).unwrap();
        {
            let mut memories = seed.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories
                .get(&forgotten.to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            row.set_flag(crate::tables::memory::flags::ACTIVE, false);
            memories.insert(&forgotten.to_be_bytes(), row).unwrap();
        }
        seed.commit().unwrap();
        for evidence in [missing, forgotten] {
            let claim = claim(
                identity,
                namespace,
                vec![evidence],
                RequestId::new(),
                [8; 32],
                StatementId::new(),
            );
            let wtxn = db.statement_write_txn().unwrap();
            assert!(
                matches!(apply_space_claim_in_txn(&wtxn, &claim, Lsn(9), &crate::tables::entity_mention::fixture_entity_keys()), Err(SpaceClaimError::EvidenceNotFound(id)) if id == evidence)
            );
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            assert!(
                read_space_claim_receipt(&rtxn, identity, namespace, claim.request_id)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
                0
            );
            assert_eq!(
                rtxn.open_table(STATEMENTS_BY_CELL_TABLE)
                    .unwrap()
                    .len()
                    .unwrap(),
                0
            );
            assert_eq!(
                rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                    .unwrap()
                    .len()
                    .unwrap(),
                0
            );
            let predicates = rtxn.open_table(PREDICATES_TABLE).unwrap();
            assert!(predicates
                .iter()
                .unwrap()
                .all(|row| row.unwrap().1.value().name != "likes"));
        }
    }

    fn reserved_claim(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: MemoryId,
        predicate: &str,
    ) -> SpaceClaim {
        SpaceClaim::new(
            identity,
            namespace,
            RequestId::new(),
            [9; 32],
            StatementId::new(),
            EntityId::from_bytes([0x31; 16]),
            SYSTEM_SCHEMA_NAMESPACE.to_owned(),
            predicate.to_owned(),
            StatementKind::Preference,
            StatementObject::Value(brain_core::StatementValue::Text("concise".to_owned())),
            0.8,
            vec![evidence],
            10,
            None,
            ExtractorId::default(),
            SessionId(4),
            11,
            1,
            writer(),
        )
        .unwrap()
    }

    #[test]
    fn space_claim_refuses_an_undeclared_reserved_predicate() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let predicates_before = {
            let rtxn = db.read_txn().unwrap();
            table_len(&rtxn, PREDICATES_TABLE)
        };
        let undeclared = reserved_claim(identity, namespace, evidence, "not_registered");
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(&wtxn, &undeclared, Lsn(2), &crate::tables::entity_mention::fixture_entity_keys()),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::UnknownPredicate(name)))
                if name == "brain:not_registered"
        ));
        drop(wtxn);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(table_len(&rtxn, PREDICATES_TABLE), predicates_before);
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            0
        );
        drop(rtxn);

        let declared = reserved_claim(identity, namespace, evidence, "behavior_tone");
        let wtxn = db.statement_write_txn().unwrap();
        let receipt = apply_space_claim_in_txn(
            &wtxn,
            &declared,
            Lsn(3),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap()
        .into_receipt();
        let system = predicate_system_declared(&wtxn, "behavior_tone")
            .unwrap()
            .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(receipt.predicate_id(), system.raw());
        let rtxn = db.read_txn().unwrap();
        assert_eq!(table_len(&rtxn, PREDICATES_TABLE), predicates_before);
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
    }

    #[test]
    fn space_claim_statement_id_taken_is_corruption() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let sid = StatementId::new();
        let first = claim(
            identity,
            namespace,
            vec![evidence],
            RequestId::new(),
            [3; 32],
            sid,
        );
        let wtxn = db.statement_write_txn().unwrap();
        apply_space_claim_in_txn(
            &wtxn,
            &first,
            Lsn(1),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        let second = claim(
            identity,
            namespace,
            vec![evidence],
            RequestId::new(),
            [4; 32],
            sid,
        );
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(
                &wtxn,
                &second,
                Lsn(2),
                &crate::tables::entity_mention::fixture_entity_keys()
            ),
            Err(SpaceClaimError::Corruption(
                SpaceClaimCorruption::StatementIdTaken
            ))
        ));
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
        assert!(
            read_space_claim_receipt(&rtxn, identity, namespace, second.request_id)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn space_claim_zero_lsn_is_refused() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let claim = claim(
            identity,
            namespace,
            vec![evidence],
            RequestId::new(),
            [5; 32],
            StatementId::new(),
        );
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(
                &wtxn,
                &claim,
                Lsn(0),
                &crate::tables::entity_mention::fixture_entity_keys()
            ),
            Err(SpaceClaimError::MissingLsn)
        ));
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            0
        );
        let predicates = rtxn.open_table(PREDICATES_TABLE).unwrap();
        assert!(predicates
            .iter()
            .unwrap()
            .all(|row| row.unwrap().1.value().name != "likes"));
    }

    #[test]
    fn space_claim_conflicting_repeat_is_corruption() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let request = RequestId::new();
        let original = claim(
            identity,
            namespace,
            vec![evidence],
            request,
            [1; 32],
            StatementId::new(),
        );
        let first = db.statement_write_txn().unwrap();
        apply_space_claim_in_txn(
            &first,
            &original,
            Lsn(2),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap();
        first.commit().unwrap();
        for conflicting in [
            claim(
                identity,
                namespace,
                vec![evidence],
                request,
                [2; 32],
                original.statement_id,
            ),
            claim(
                identity,
                namespace,
                vec![evidence],
                request,
                [1; 32],
                StatementId::new(),
            ),
        ] {
            let wtxn = db.statement_write_txn().unwrap();
            assert!(matches!(
                apply_space_claim_in_txn(
                    &wtxn,
                    &conflicting,
                    Lsn(3),
                    &crate::tables::entity_mention::fixture_entity_keys()
                ),
                Err(SpaceClaimError::Corruption(
                    SpaceClaimCorruption::ConflictingRepeat
                ))
            ));
            wtxn.commit().unwrap();
        }
        let rtxn = db.read_txn().unwrap();
        assert!(
            read_space_claim_receipt(&rtxn, identity, namespace, request)
                .unwrap()
                .is_some()
        );
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            1
        );
    }

    #[test]
    fn space_claim_new_refuses_invalid_claims() {
        let namespace = NamespaceId::from(7);
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let evidence = MemoryId::pack(namespace.raw(), 1, 1);
        let valid = || {
            claim(
                identity,
                namespace,
                vec![evidence],
                RequestId::new(),
                [1; 32],
                StatementId::new(),
            )
        };
        let base = valid();
        let make = |subject, digest, evidence, confidence, from, to, kind| {
            SpaceClaim::new(
                identity,
                namespace,
                base.request_id,
                digest,
                base.statement_id,
                subject,
                "facts".into(),
                "likes".into(),
                kind,
                base.object.clone(),
                confidence,
                evidence,
                from,
                to,
                ExtractorId::default(),
                SessionId::DEFAULT,
                1,
                1,
                writer(),
            )
        };
        assert!(matches!(
            make(
                EntityId::from_bytes([0; 16]),
                [1; 32],
                vec![evidence],
                0.5,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::NilSubject))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [0; 32],
                vec![evidence],
                0.5,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::ZeroDigest))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![],
                0.5,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::EvidenceCount
            ))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence; INLINE_EVIDENCE_CAP + 1],
                0.5,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::EvidenceCount
            ))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence, evidence],
                0.5,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::EvidenceCount
            ))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence],
                f32::NAN,
                1,
                None,
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::Confidence))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence],
                0.5,
                2,
                Some(2),
                StatementKind::Fact
            ),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::Validity))
        ));
        assert!(matches!(
            make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence],
                0.5,
                1,
                None,
                StatementKind::Event
            ),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::EventKind))
        ));
        for byte in 0..StatementKind::FIRST_CUSTOM_BYTE {
            let refused = make(
                EntityId::from_bytes([1; 16]),
                [1; 32],
                vec![evidence],
                0.5,
                1,
                None,
                StatementKind::Custom(byte),
            );
            assert!(
                matches!(
                    refused,
                    Err(SpaceClaimError::InvalidClaim(
                        SpaceClaimInvalid::NonCanonicalKind { byte: b }
                    )) if b == byte
                ),
                "Custom({byte}) gave {:?}",
                refused.as_ref().err()
            );
        }
        let custom = make(
            EntityId::from_bytes([1; 16]),
            [1; 32],
            vec![evidence],
            0.5,
            1,
            None,
            StatementKind::Custom(StatementKind::FIRST_CUSTOM_BYTE),
        );
        assert!(custom.is_ok(), "{:?}", custom.err());
        let negative_zero = make(
            EntityId::from_bytes([1; 16]),
            [1; 32],
            vec![evidence],
            -0.0,
            1,
            None,
            StatementKind::Fact,
        )
        .unwrap();
        assert_eq!(negative_zero.confidence.to_bits(), 0.0f32.to_bits());

        let system = NamespaceId::SYSTEM;
        assert!(matches!(
            SpaceClaim::new(
                identity,
                system,
                RequestId::new(),
                [1; 32],
                StatementId::new(),
                EntityId::from_bytes([1; 16]),
                "facts".into(),
                "likes".into(),
                StatementKind::Fact,
                base.object.clone(),
                0.5,
                vec![MemoryId::pack(system.raw(), 1, 1)],
                1,
                None,
                ExtractorId::default(),
                SessionId::DEFAULT,
                1,
                1,
                writer(),
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::SystemNamespace
            ))
        ));
        assert!(matches!(
            SpaceClaim::new(
                identity,
                namespace,
                RequestId::new(),
                [1; 32],
                StatementId::new(),
                EntityId::from_bytes([1; 16]),
                "facts".into(),
                "likes".into(),
                StatementKind::Fact,
                base.object.clone(),
                0.5,
                vec![MemoryId::pack(NamespaceId::from(8).raw(), 1, 1)],
                1,
                None,
                ExtractorId::default(),
                SessionId::DEFAULT,
                1,
                1,
                writer(),
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::ForeignEvidence(id)
            )) if id == MemoryId::pack(NamespaceId::from(8).raw(), 1, 1)
        ));
        assert!(matches!(
            SpaceClaim::new(
                identity,
                namespace,
                RequestId::new(),
                [1; 32],
                StatementId::from_bytes([0; 16]),
                EntityId::from_bytes([1; 16]),
                "facts".into(),
                "likes".into(),
                StatementKind::Fact,
                base.object.clone(),
                0.5,
                vec![evidence],
                1,
                None,
                ExtractorId::default(),
                SessionId::DEFAULT,
                1,
                1,
                writer(),
            ),
            Err(SpaceClaimError::InvalidClaim(
                SpaceClaimInvalid::NilStatement
            ))
        ));
    }

    /// An Attribute claim on `SUBJECT`'s `facts:home_city` cell. Attribute is
    /// single-valued by kind; the predicate itself is interned open-vocabulary,
    /// so it is neither stateful nor volatile.
    fn attribute(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: MemoryId,
        city: &str,
        valid_from: u64,
        writer: ClaimWriter,
    ) -> SpaceClaim {
        claim_of_kind(
            identity,
            namespace,
            evidence,
            StatementKind::Attribute,
            city,
            valid_from,
            writer,
        )
    }

    fn claim_of_kind(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: MemoryId,
        kind: StatementKind,
        value: &str,
        valid_from: u64,
        writer: ClaimWriter,
    ) -> SpaceClaim {
        SpaceClaim::new(
            identity,
            namespace,
            RequestId::new(),
            [7; 32],
            StatementId::new(),
            SUBJECT,
            "facts".to_owned(),
            "home_city".to_owned(),
            kind,
            StatementObject::Value(brain_core::StatementValue::Text(value.to_owned())),
            0.8,
            vec![evidence],
            valid_from,
            None,
            ExtractorId::default(),
            SessionId(4),
            100,
            1,
            writer,
        )
        .unwrap()
    }

    /// A first-party writer: `tier` 1 is Observed, 2 is Asserted.
    fn writer_of(tier: u8, key_id: u64) -> ClaimWriter {
        ClaimWriter::new(tier, key_id, key_id + 100, None, None).unwrap()
    }

    fn apply(db: &crate::MetadataDb, claim: &SpaceClaim, lsn: u64) -> SpaceClaimOutcome {
        let wtxn = db.statement_write_txn().unwrap();
        let outcome = apply_space_claim_in_txn(
            &wtxn,
            claim,
            Lsn(lsn),
            &crate::tables::entity_mention::fixture_entity_keys(),
        )
        .unwrap();
        wtxn.commit().unwrap();
        outcome
    }

    fn inserted(outcome: SpaceClaimOutcome) -> SpaceClaimReceipt {
        match outcome {
            SpaceClaimOutcome::Inserted(receipt) => receipt,
            SpaceClaimOutcome::ExactRepeat(_) => panic!("a new request is inserted"),
        }
    }

    fn currency(db: &crate::MetadataDb, id: StatementId) -> brain_core::Currency {
        let rtxn = db.read_txn().unwrap();
        crate::statement::statement_get(&rtxn, id)
            .unwrap()
            .unwrap()
            .currency
    }

    fn raw_receipt(db: &crate::MetadataDb, claim: &SpaceClaim) -> Vec<u8> {
        let rtxn = db.read_txn().unwrap();
        let table = rtxn.open_table(RECEIPTS).unwrap();
        let key = receipt_key(claim.namespace, claim.identity.space(), claim.request_id);
        let bytes = table.get(&key).unwrap().unwrap().value().to_vec();
        bytes
    }

    #[test]
    fn higher_tier_claim_supersedes_and_receipt_repeats_ending() {
        use brain_core::Currency;
        let (_dir, db, identity, namespace, scope, evidence) = fixture();
        let observed = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(1, 7));
        let first = inserted(apply(&db, &observed, 2));
        assert_eq!(first.ending(), &CellEnding::Admitted);

        let asserted = attribute(identity, namespace, evidence, "berlin", 10, writer_of(2, 8));
        let won = inserted(apply(&db, &asserted, 3));
        assert_eq!(
            won.ending(),
            &CellEnding::Won {
                superseded: vec![observed.statement_id],
                chain_root: observed.statement_id,
            }
        );
        assert_eq!(won.stored_statement_id(), asserted.statement_id);
        assert_eq!(currency(&db, observed.statement_id), Currency::Superseded);
        assert_eq!(currency(&db, asserted.statement_id), Currency::Current);
        let rtxn = db.read_txn().unwrap();
        let history: Vec<_> =
            crate::statement::statement_history(&rtxn, scope, observed.statement_id)
                .unwrap()
                .into_iter()
                .map(|s| s.id)
                .collect();
        assert_eq!(history, vec![observed.statement_id, asserted.statement_id]);
        drop(rtxn);

        let bytes = raw_receipt(&db, &asserted);
        let repeat = match apply(&db, &asserted, 4) {
            SpaceClaimOutcome::ExactRepeat(receipt) => receipt,
            SpaceClaimOutcome::Inserted(_) => panic!("a repeated request writes nothing"),
        };
        assert_eq!(repeat, won);
        assert_eq!(raw_receipt(&db, &asserted), bytes);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            read_space_claim_receipt(&rtxn, identity, namespace, asserted.request_id).unwrap(),
            Some(won)
        );
        assert_eq!(
            crate::space_stats::statement_snapshot(&rtxn)
                .unwrap()
                .len()
                .unwrap(),
            2
        );
    }

    /// A space predicate is volatile only once a schema overlay declares it;
    /// the flag is set directly here to stand for that declaration.
    #[test]
    fn single_volatile_supersedes() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let before = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        let first = inserted(apply(&db, &before, 2));
        let wtxn = db.write_txn().unwrap();
        crate::schema::predicate::predicate_set_volatile(
            &wtxn,
            PredicateId::from(first.predicate_id()),
            true,
        )
        .unwrap();
        wtxn.commit().unwrap();

        let later = attribute(identity, namespace, evidence, "berlin", 20, writer_of(2, 8));
        let won = inserted(apply(&db, &later, 3));
        assert_eq!(
            won.ending(),
            &CellEnding::Won {
                superseded: vec![before.statement_id],
                chain_root: before.statement_id,
            }
        );
        assert_eq!(
            currency(&db, before.statement_id),
            brain_core::Currency::Superseded
        );
    }

    #[test]
    fn single_nonvolatile_contests() {
        use brain_core::Currency;
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let before = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        inserted(apply(&db, &before, 2));
        let later = attribute(identity, namespace, evidence, "berlin", 20, writer_of(2, 8));
        let contested = inserted(apply(&db, &later, 3));
        let CellEnding::Contested { conflict_id, with } = contested.ending() else {
            panic!("two writers on a non-volatile cell contest: {contested:?}");
        };
        assert_ne!(conflict_id.to_bytes(), [0; 16]);
        assert_eq!(with, &vec![before.statement_id]);
        assert_eq!(currency(&db, before.statement_id), Currency::Contested);
        assert_eq!(currency(&db, later.statement_id), Currency::Contested);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            read_space_claim_receipt(&rtxn, identity, namespace, later.request_id).unwrap(),
            Some(contested)
        );
    }

    #[test]
    fn unknown_subject_refused() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let elsewhere = EntityId::from_bytes([0x78; 16]);
        let seed = db.write_txn().unwrap();
        put_entity(
            &seed,
            RowScope::new(namespace, SpaceId::new()),
            elsewhere,
            "other space",
        );
        seed.commit().unwrap();
        for subject in [EntityId::from_bytes([0x77; 16]), elsewhere] {
            let claim = SpaceClaim::new(
                identity,
                namespace,
                RequestId::new(),
                [7; 32],
                StatementId::new(),
                subject,
                "facts".to_owned(),
                "likes".to_owned(),
                StatementKind::Fact,
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                0.8,
                vec![evidence],
                10,
                None,
                ExtractorId::default(),
                SessionId(4),
                11,
                1,
                writer(),
            )
            .unwrap();
            let wtxn = db.statement_write_txn().unwrap();
            assert!(matches!(
                apply_space_claim_in_txn(&wtxn, &claim, Lsn(2), &crate::tables::entity_mention::fixture_entity_keys()),
                Err(SpaceClaimError::Statement(StatementOpError::UnknownSubject(id))) if id == subject
            ));
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            assert_eq!(
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
                0
            );
            assert!(
                read_space_claim_receipt(&rtxn, identity, namespace, claim.request_id)
                    .unwrap()
                    .is_none()
            );
            let predicates = rtxn.open_table(PREDICATES_TABLE).unwrap();
            assert!(predicates
                .iter()
                .unwrap()
                .all(|row| row.unwrap().1.value().name != "likes"));
        }
    }

    /// One writer updating a single-valued cell with a later world time
    /// supersedes it, and the record keeps both versions as one chain. The
    /// cell is single-valued by its kind (Attribute); the interned predicate
    /// is neither stateful nor volatile.
    #[test]
    fn same_writer_attribute_update_supersedes_with_history() {
        let (_dir, db, identity, namespace, scope, evidence) = fixture();
        let first = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        inserted(apply(&db, &first, 2));
        let second = attribute(identity, namespace, evidence, "berlin", 20, writer_of(2, 7));
        let won = inserted(apply(&db, &second, 3));
        assert_eq!(
            won.ending(),
            &CellEnding::Won {
                superseded: vec![first.statement_id],
                chain_root: first.statement_id,
            }
        );
        let rtxn = db.read_txn().unwrap();
        let predicate = crate::statement::statement_get(&rtxn, first.statement_id)
            .unwrap()
            .unwrap()
            .predicate;
        let row = rtxn
            .open_table(PREDICATES_TABLE)
            .unwrap()
            .get(&predicate.raw())
            .unwrap()
            .unwrap()
            .value()
            .to_predicate();
        assert!(!row.is_stateful && !row.volatile);
        let history: Vec<_> = crate::statement::statement_history(&rtxn, scope, first.statement_id)
            .unwrap()
            .into_iter()
            .map(|s| (s.id, s.version))
            .collect();
        assert_eq!(
            history,
            vec![(first.statement_id, 1), (second.statement_id, 2)]
        );
    }

    /// Equal world times carry no ordering, so even one writer's update
    /// contests.
    #[test]
    fn same_writer_equal_valid_from_contests() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let first = attribute(identity, namespace, evidence, "lisbon", 0, writer_of(2, 7));
        inserted(apply(&db, &first, 2));
        let second = attribute(identity, namespace, evidence, "berlin", 0, writer_of(2, 7));
        let receipt = inserted(apply(&db, &second, 3));
        assert!(
            matches!(receipt.ending(), CellEnding::Contested { with, .. } if with == &vec![first.statement_id]),
            "{receipt:?}"
        );
    }

    /// An undeclared predicate on a multi-valued kind keeps every distinct
    /// value its writers state, at any tiers: tier orders only two claims
    /// naming one object in such a cell.
    #[test]
    fn undeclared_fact_cell_stays_multi_valued() {
        use brain_core::Currency;
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let tea = claim_of_kind(
            identity,
            namespace,
            evidence,
            StatementKind::Fact,
            "tea",
            10,
            writer_of(1, 7),
        );
        let coffee = claim_of_kind(
            identity,
            namespace,
            evidence,
            StatementKind::Fact,
            "coffee",
            20,
            writer_of(2, 8),
        );
        assert_eq!(
            inserted(apply(&db, &tea, 2)).ending(),
            &CellEnding::Admitted
        );
        assert_eq!(
            inserted(apply(&db, &coffee, 3)).ending(),
            &CellEnding::Admitted
        );
        assert_eq!(currency(&db, tea.statement_id), Currency::Current);
        assert_eq!(currency(&db, coffee.statement_id), Currency::Current);
    }

    /// The claim a WAL record carries for `SUBJECT`'s single-valued
    /// `facts:home_city` cell, naming no validity start, recorded at `at`.
    fn undated_wal_claim(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        evidence: MemoryId,
        city: &str,
        at: u64,
    ) -> SpaceClaim {
        use brain_storage::wal::payload::SpaceClaim as WalClaim;
        let wal = WalClaim::new(
            StatementId::new(),
            StatementKind::Attribute,
            SUBJECT.to_bytes(),
            "facts:home_city".to_owned(),
            StatementObject::Value(brain_core::StatementValue::Text(city.to_owned())),
            0.8,
            0,
            1,
            4,
            None,
            None,
            None,
            vec![evidence],
            writer_of(2, 7),
        )
        .unwrap();
        let payload = SpaceClaimPayload::new(identity, RequestId::new(), [9; 32], at, wal).unwrap();
        SpaceClaim::from_wal(identity, namespace, &payload).unwrap()
    }

    /// A claim naming no validity start holds from its operation time, so one
    /// writer's later undated update supersedes its earlier one instead of
    /// contesting it.
    #[test]
    fn undated_claims_from_one_writer_are_ordered_by_operation_time() {
        use brain_core::Currency;
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let first = undated_wal_claim(identity, namespace, evidence, "lisbon", 50);
        assert_eq!(first.valid_from_unix_nanos, 50);
        inserted(apply(&db, &first, 2));
        let second = undated_wal_claim(identity, namespace, evidence, "berlin", 60);
        let won = inserted(apply(&db, &second, 3));
        assert_eq!(
            won.ending(),
            &CellEnding::Won {
                superseded: vec![first.statement_id],
                chain_root: first.statement_id,
            }
        );
        assert_eq!(currency(&db, first.statement_id), Currency::Superseded);
        let rtxn = db.read_txn().unwrap();
        let row = crate::statement::statement_get(&rtxn, second.statement_id)
            .unwrap()
            .unwrap();
        assert_eq!(row.valid_from_unix_nanos, Some(60));
    }

    /// An undated claim starts at its operation time, so a `valid_to` at or
    /// before that time leaves it an empty interval.
    #[test]
    fn undated_claim_ending_before_its_operation_time_is_refused() {
        use brain_storage::wal::payload::SpaceClaim as WalClaim;
        let (_dir, _db, identity, namespace, _scope, evidence) = fixture();
        let wal = WalClaim::new(
            StatementId::new(),
            StatementKind::Attribute,
            SUBJECT.to_bytes(),
            "facts:home_city".to_owned(),
            StatementObject::Value(brain_core::StatementValue::Text("lisbon".to_owned())),
            0.8,
            0,
            1,
            4,
            None,
            Some(40),
            None,
            vec![evidence],
            writer_of(2, 7),
        )
        .unwrap();
        let payload = SpaceClaimPayload::new(identity, RequestId::new(), [9; 32], 50, wal).unwrap();
        assert!(matches!(
            SpaceClaim::from_wal(identity, namespace, &payload),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::Validity))
        ));
    }

    #[test]
    fn restated_claim_folds_and_receipt_names_the_stored_id() {
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let first = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        inserted(apply(&db, &first, 2));
        let again = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        let folded = inserted(apply(&db, &again, 3));
        assert_eq!(
            folded.ending(),
            &CellEnding::Folded {
                into: first.statement_id
            }
        );
        assert_eq!(folded.statement_id(), again.statement_id);
        assert_eq!(folded.stored_statement_id(), first.statement_id);
        let rtxn = db.read_txn().unwrap();
        assert!(crate::statement::statement_get(&rtxn, again.statement_id)
            .unwrap()
            .is_none());
        assert_eq!(
            read_space_claim_receipt(&rtxn, identity, namespace, again.request_id).unwrap(),
            Some(folded)
        );
    }

    #[test]
    fn receipt_round_trips_every_ending_and_refuses_damage() {
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let namespace = NamespaceId::from(7);
        let request_id = RequestId::new();
        let (a, b) = (StatementId::new(), StatementId::new());
        let endings = [
            CellEnding::Admitted,
            CellEnding::Won {
                superseded: vec![a, b],
                chain_root: a,
            },
            CellEnding::Won {
                superseded: Vec::new(),
                chain_root: a,
            },
            CellEnding::Lost { winner: a },
            CellEnding::Folded { into: a },
            CellEnding::Contested {
                conflict_id: AuditId::new(),
                with: vec![b],
            },
        ];
        for ending in endings {
            let receipt = SpaceClaimReceipt {
                identity,
                namespace,
                request_id,
                request_digest: [3; 32],
                statement_id: StatementId::new(),
                predicate_id: 9,
                lsn: Lsn(5),
                ending,
            };
            let bytes = encode_receipt(&receipt).unwrap();
            assert_eq!(
                decode_receipt(&bytes, identity, namespace, request_id).unwrap(),
                receipt
            );
            let decode = |bytes: &[u8]| decode_receipt(bytes, identity, namespace, request_id);
            let encoding = |result: Result<SpaceClaimReceipt, SpaceClaimError>| {
                matches!(
                    result,
                    Err(SpaceClaimError::Corruption(
                        SpaceClaimCorruption::ReceiptEncoding
                    ))
                )
            };
            assert!(encoding(decode(&bytes[..bytes.len() - 1])));
            let mut trailing = bytes.clone();
            trailing.push(0);
            assert!(encoding(decode(&trailing)));
            let mut stored = bytes.clone();
            stored[RECEIPT_HEADER_LEN - 2] ^= 1;
            assert!(encoding(decode(&stored)));
        }
    }

    #[test]
    fn space_claim_receipt_read_on_a_fresh_store_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let db = crate::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(
            read_space_claim_receipt(&rtxn, identity, NamespaceId::from(7), RequestId::new())
                .unwrap()
                .is_none()
        );
    }

    /// Commits `mode` as `identity`'s space schema at `version`.
    fn commit_schema(
        db: &crate::MetadataDb,
        identity: SpaceIdentity,
        namespace: NamespaceId,
        mode: crate::space_schema::SpaceSchemaMode,
        version: u32,
    ) {
        use crate::space_schema::{commit_space_schema, SpaceSchemaOrigin, SpaceSchemaRequest};
        let origin = SpaceSchemaOrigin {
            identity,
            namespace,
            request_id: RequestId::new(),
            request_digest: [version as u8; 32],
            at_unix_nanos: 5,
        };
        let request = SpaceSchemaRequest::new(origin, mode, version).unwrap();
        commit_space_schema(db.statement_write_txn().unwrap(), &request, Lsn(1)).unwrap();
    }

    fn refused_as_undeclared(db: &crate::MetadataDb, claim: &SpaceClaim, qname: &str) {
        let before = {
            let rtxn = db.read_txn().unwrap();
            (
                table_len(&rtxn, PREDICATES_TABLE),
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
            )
        };
        let wtxn = db.statement_write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(&wtxn, claim, Lsn(9), &crate::tables::entity_mention::fixture_entity_keys()),
            Err(SpaceClaimError::InvalidClaim(SpaceClaimInvalid::UnknownPredicate(name)))
                if name == qname
        ));
        drop(wtxn);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            (
                table_len(&rtxn, PREDICATES_TABLE),
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
            ),
            before
        );
    }

    /// A space with an active schema admits a claim only on a predicate that
    /// schema declares, and every declared `brain:` predicate; a schema whose
    /// declarations were all dropped still refuses undeclared predicates.
    #[test]
    fn a_space_schema_refuses_undeclared_claim_predicates() {
        use crate::space_schema::{
            PredicateCardinality, PredicateDecl, QualifiedName, SpaceSchemaDecls, SpaceSchemaMode,
        };
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let home_city = QualifiedName::new("facts:home_city").unwrap();
        let declared = SpaceSchemaDecls::new(
            Vec::new(),
            vec![
                PredicateDecl::new(home_city.clone(), PredicateCardinality::Single, true, None)
                    .unwrap(),
            ],
            Vec::new(),
        )
        .unwrap();
        commit_schema(
            &db,
            identity,
            namespace,
            SpaceSchemaMode::Merge(declared),
            1,
        );

        let likes = claim_with(
            identity,
            namespace,
            evidence,
            StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
            writer(),
        );
        refused_as_undeclared(&db, &likes, "facts:likes");

        let lisbon = attribute(identity, namespace, evidence, "lisbon", 10, writer_of(2, 7));
        assert_eq!(
            inserted(apply(&db, &lisbon, 2)).ending(),
            &CellEnding::Admitted
        );
        let tone = reserved_claim(identity, namespace, evidence, "behavior_tone");
        assert_eq!(
            inserted(apply(&db, &tone, 3)).ending(),
            &CellEnding::Admitted
        );

        let drop = SpaceSchemaMode::Drop {
            qualified_names: vec![home_city],
        };
        commit_schema(&db, identity, namespace, drop, 2);
        let berlin = attribute(identity, namespace, evidence, "berlin", 20, writer_of(2, 7));
        refused_as_undeclared(&db, &berlin, "facts:home_city");
    }

    /// Applies `claim` and expects it refused with nothing written: no row,
    /// no receipt and no predicate interned.
    fn refused_untouched(
        db: &crate::MetadataDb,
        claim: &SpaceClaim,
        expected: impl FnOnce(&SpaceClaimError) -> bool,
    ) {
        let before = {
            let rtxn = db.read_txn().unwrap();
            (
                table_len(&rtxn, PREDICATES_TABLE),
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
            )
        };
        let wtxn = db.statement_write_txn().unwrap();
        let Err(error) = apply_space_claim_in_txn(
            &wtxn,
            claim,
            Lsn(9),
            &crate::tables::entity_mention::fixture_entity_keys(),
        ) else {
            panic!("the claim was admitted");
        };
        assert!(expected(&error), "{error:?}");
        drop(wtxn);
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            (
                table_len(&rtxn, PREDICATES_TABLE),
                crate::space_stats::statement_snapshot(&rtxn)
                    .unwrap()
                    .len()
                    .unwrap(),
            ),
            before
        );
        assert!(
            read_space_claim_receipt(&rtxn, claim.identity, claim.namespace, claim.request_id)
                .unwrap()
                .is_none()
        );
    }

    /// A claim on a tombstoned subject is refused as tombstoned, and one on a
    /// merged subject as merged, naming the survivor, which still takes the
    /// claim.
    #[test]
    fn a_tombstoned_or_merged_subject_is_refused() {
        use crate::entity::merge::{merge_entity, MergeActor};
        use crate::entity::ops::{entity_tombstone, EntityOpError};
        let (_dir, db, identity, namespace, scope, evidence) = fixture();
        let wtxn = db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            OBJECT,
            SUBJECT,
            0.9,
            "the same person".to_owned(),
            MergeActor::Space(scope.space_id_bytes),
            60,
            5,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let likes = claim(
            identity,
            namespace,
            vec![evidence],
            RequestId::new(),
            [7; 32],
            StatementId::new(),
        );
        refused_untouched(&db, &likes, |error| {
            matches!(
                error,
                SpaceClaimError::Statement(StatementOpError::EntityOp(EntityOpError::Merged {
                    id,
                    into,
                })) if *id == SUBJECT && *into == OBJECT
            )
        });

        let retired = EntityId::from_bytes([0x66; 16]);
        let wtxn = db.write_txn().unwrap();
        put_entity(&wtxn, scope, retired, "omar");
        entity_tombstone(
            &wtxn,
            &crate::tables::entity_mention::fixture_entity_keys(),
            retired,
        )
        .unwrap();
        wtxn.commit().unwrap();
        let on = |subject| {
            SpaceClaim::new(
                identity,
                namespace,
                RequestId::new(),
                [8; 32],
                StatementId::new(),
                subject,
                "facts".to_owned(),
                "likes".to_owned(),
                StatementKind::Fact,
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                0.8,
                vec![evidence],
                10,
                None,
                ExtractorId::default(),
                SessionId(4),
                11,
                1,
                writer(),
            )
            .unwrap()
        };
        refused_untouched(&db, &on(retired), |error| {
            matches!(
                error,
                SpaceClaimError::Statement(StatementOpError::EntityOp(
                    EntityOpError::Tombstoned(id)
                )) if *id == retired
            )
        });
        assert_eq!(
            inserted(apply(&db, &on(OBJECT), 2)).ending(),
            &CellEnding::Admitted
        );
    }

    /// A predicate the space schema declares with a kind admits claims of that
    /// kind only; one declared without a kind admits every kind; dropping the
    /// constraint by redeclaring the predicate admits the other kind.
    #[test]
    fn a_declared_kind_constrains_claims() {
        use crate::space_schema::{
            PredicateCardinality, PredicateDecl, QualifiedName, SpaceSchemaDecls, SpaceSchemaMode,
        };
        let (_dir, db, identity, namespace, _scope, evidence) = fixture();
        let declare = |kind| {
            SpaceSchemaMode::Merge(
                SpaceSchemaDecls::new(
                    Vec::new(),
                    vec![PredicateDecl::new(
                        QualifiedName::new("facts:home_city").unwrap(),
                        PredicateCardinality::Multi,
                        false,
                        kind,
                    )
                    .unwrap()],
                    Vec::new(),
                )
                .unwrap(),
            )
        };
        commit_schema(
            &db,
            identity,
            namespace,
            declare(Some(StatementKind::Attribute)),
            1,
        );
        let fact = claim_of_kind(
            identity,
            namespace,
            evidence,
            StatementKind::Fact,
            "lisbon",
            10,
            writer_of(2, 7),
        );
        refused_untouched(&db, &fact, |error| {
            matches!(
                error,
                SpaceClaimError::InvalidClaim(SpaceClaimInvalid::KindConstraint {
                    predicate,
                    declared: StatementKind::Attribute,
                    claimed: StatementKind::Fact,
                }) if predicate == "facts:home_city"
            )
        });
        let attribute = attribute(identity, namespace, evidence, "porto", 10, writer_of(2, 7));
        assert_eq!(
            inserted(apply(&db, &attribute, 2)).ending(),
            &CellEnding::Admitted
        );

        commit_schema(&db, identity, namespace, declare(None), 2);
        assert_eq!(
            inserted(apply(&db, &fact, 3)).ending(),
            &CellEnding::Admitted
        );
    }
}

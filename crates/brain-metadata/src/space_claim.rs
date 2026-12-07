//! Generation-local claim rows and idempotency receipts.

use std::collections::HashSet;

use brain_core::truth::{Currency, Polarity, WriterChannel};
use brain_core::{
    EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, RequestId, SessionId,
    Statement, StatementId, StatementKind, StatementObject, SubjectId, SubjectRef,
    INLINE_EVIDENCE_CAP,
};
use brain_storage::{
    wal::{
        payload::{ClaimWriter, SpaceClaimPayload},
        Lsn,
    },
    SpaceIdentity,
};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::schema::predicate::{predicate_intern_or_get, PredicateOpError};
use crate::statement::{statement_schema_version, write_statement_rows, StatementOpError};
use crate::tables::memory::MEMORIES_TABLE;
use crate::tables::scope::{DeclScope, RowScope};
use crate::tables::statement::STATEMENTS_TABLE;

const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_claim_receipts");
const TAG: [u8; 4] = *b"BCLM";
const RECEIPT_LEN: usize = 4 + 16 + 16 + 16 + 4 + 16 + 32 + 16 + 4 + 8;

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
    #[error("claim cannot use Event kind")]
    EventKind,
    #[error("claim confidence must be finite and in [0, 1]")]
    Confidence,
    #[error("claim evidence must contain 1..={INLINE_EVIDENCE_CAP} distinct memories")]
    EvidenceCount,
    #[error("claim evidence memory belongs to another namespace")]
    EvidenceNamespace,
    #[error("claim validity interval is empty")]
    Validity,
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
        if kind == StatementKind::Event {
            return Err(SpaceClaimInvalid::EventKind.into());
        }
        if !confidence.is_finite() || !(0.0..=1.0).contains(&confidence) {
            return Err(SpaceClaimInvalid::Confidence.into());
        }
        let unique: HashSet<_> = evidence.iter().copied().collect();
        if evidence.is_empty()
            || evidence.len() > INLINE_EVIDENCE_CAP
            || unique.len() != evidence.len()
        {
            return Err(SpaceClaimInvalid::EvidenceCount.into());
        }
        if evidence.iter().any(|id| id.namespace() != namespace) {
            return Err(SpaceClaimInvalid::EvidenceNamespace.into());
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
    /// An absent validity start is the epoch.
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
            claim.valid_from_unix_nanos().unwrap_or(0),
            claim.valid_to_unix_nanos(),
            ExtractorId::from(claim.extractor_id()),
            SessionId(claim.session_id()),
            payload.created_at_unix_nanos(),
            claim.schema_version(),
            claim.writer(),
        )
    }
}

/// Durable binding between a claim request and its generation row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpaceClaimReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    statement_id: StatementId,
    predicate_id: u32,
    lsn: Lsn,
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
    pub fn statement_id(&self) -> StatementId {
        self.statement_id
    }
    pub fn predicate_id(&self) -> u32 {
        self.predicate_id
    }
    pub fn lsn(&self) -> Lsn {
        self.lsn
    }
}

/// Inserted means rows and receipt were written in this transaction; ExactRepeat means the same request id and content wrote nothing.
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
}

/// Applies the claim, advances the generation's next LSN past `lsn`, and commits `txn` as one
/// atomic step. A refusal commits nothing.
pub fn commit_space_claim(
    txn: WriteTransaction,
    claim: &SpaceClaim,
    lsn: Lsn,
) -> Result<SpaceClaimOutcome, SpaceClaimError> {
    let outcome = apply_space_claim_in_txn(&txn, claim, lsn)?;
    {
        let mut table = txn.open_table(crate::tables::next_lsn::NEXT_LSN_TABLE)?;
        let current = table.get(&())?.map_or(0, |value| value.value());
        table.insert(&(), &lsn.raw().saturating_add(1).max(current))?;
    }
    txn.commit()?;
    Ok(outcome)
}

/// A refusal writes nothing even if the caller commits; evidence must be resident and active in this generation, and a different claim under a recorded request id is corruption.
pub fn apply_space_claim_in_txn(
    txn: &WriteTransaction,
    claim: &SpaceClaim,
    lsn: Lsn,
) -> Result<SpaceClaimOutcome, SpaceClaimError> {
    if lsn.raw() == 0 {
        return Err(SpaceClaimError::MissingLsn);
    }
    let key: [u8; 16] = claim.request_id.into();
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
        let statements = txn.open_table(STATEMENTS_TABLE)?;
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

    let predicate = predicate_intern_or_get(
        txn,
        DeclScope::space(&claim.predicate_namespace, scope.space_id_bytes),
        &claim.predicate_name,
        lsn.raw(),
        claim.operation_time_unix_nanos,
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
    statement.currency = Currency::Current;
    statement.state_since_unix_nanos = claim.operation_time_unix_nanos;
    write_statement_rows(txn, scope, claim.session_id, &statement)?;
    let receipt = SpaceClaimReceipt {
        identity: claim.identity,
        namespace: claim.namespace,
        request_id: claim.request_id,
        request_digest: claim.request_digest,
        statement_id: claim.statement_id,
        predicate_id: predicate.raw(),
        lsn,
    };
    {
        let mut table = txn.open_table(RECEIPTS)?;
        table.insert(&key, encode_receipt(receipt).as_slice())?;
    }
    Ok(SpaceClaimOutcome::Inserted(receipt))
}

/// Reads a claim receipt only when its owner and request key match the supplied identity.
pub fn read_space_claim_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceClaimReceipt>, SpaceClaimError> {
    let key: [u8; 16] = request_id.into();
    match txn.open_table(RECEIPTS) {
        Ok(table) => table
            .get(&key)?
            .map(|v| decode_receipt(v.value(), identity, namespace, request_id))
            .transpose(),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn encode_receipt(receipt: SpaceClaimReceipt) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(RECEIPT_LEN);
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
    bytes
}

fn decode_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceClaimReceipt, SpaceClaimError> {
    if bytes.len() != RECEIPT_LEN || bytes[..4] != TAG {
        return Err(SpaceClaimCorruption::ReceiptEncoding.into());
    }
    let uuid = |range: std::ops::Range<usize>| {
        uuid::Uuid::from_bytes(bytes[range].try_into().expect("fixed receipt range"))
    };
    let owner = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes(
            bytes[4..20].try_into().expect("fixed receipt range"),
        ),
        brain_core::SpaceId(uuid(20..36)),
        uuid(36..52),
    )
    .map_err(|_| SpaceClaimCorruption::ReceiptEncoding)?;
    let stored_namespace = NamespaceId::from(u32::from_be_bytes(
        bytes[52..56].try_into().expect("fixed receipt range"),
    ));
    if owner != identity || stored_namespace != namespace {
        return Err(SpaceClaimCorruption::WrongOwner.into());
    }
    let stored_request_id: [u8; 16] = bytes[56..72].try_into().expect("fixed receipt range");
    if <[u8; 16]>::from(request_id) != stored_request_id {
        return Err(SpaceClaimCorruption::RequestKeyMismatch.into());
    }
    let statement_id =
        StatementId::from_bytes(bytes[104..120].try_into().expect("fixed receipt range"));
    let predicate_id = u32::from_be_bytes(bytes[120..124].try_into().expect("fixed receipt range"));
    let lsn = Lsn(u64::from_be_bytes(
        bytes[124..132].try_into().expect("fixed receipt range"),
    ));
    if lsn.raw() == 0 || statement_id.to_bytes() == [0; 16] {
        return Err(SpaceClaimCorruption::ReceiptEncoding.into());
    }
    Ok(SpaceClaimReceipt {
        identity: owner,
        namespace: stored_namespace,
        request_id,
        request_digest: bytes[72..104].try_into().expect("fixed receipt range"),
        statement_id,
        predicate_id,
        lsn,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tables::predicate::PREDICATES_TABLE;
    use crate::tables::statement::{
        cell_index_bounds, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_TABLE,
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
        wtxn.commit().unwrap();
        (dir, db, identity, namespace, scope, evidence)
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
            STATEMENT_EMBED_QUEUE_TABLE,
        };
        let objects = [
            (
                StatementObject::Value(brain_core::StatementValue::Text("tea".to_owned())),
                0,
            ),
            (StatementObject::Entity(EntityId::from_bytes([0x52; 16])), 1),
        ];
        for (object, object_entity_rows) in objects {
            let (_dir, db, identity, namespace, scope, evidence) = fixture();
            let claim = claim_with(identity, namespace, evidence, object, writer());
            let sid = claim.statement_id;
            let wtxn = db.write_txn().unwrap();
            let receipt = apply_space_claim_in_txn(&wtxn, &claim, Lsn(2))
                .unwrap()
                .receipt()
                .to_owned();
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            assert_eq!(table_len(&rtxn, STATEMENTS_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SUBJECT_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SUBJECT_ID_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_CELL_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_PREDICATE_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_PREDICATE_ID_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_SESSION_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENTS_BY_EVIDENCE_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENT_CHAIN_TABLE), 1);
            assert_eq!(table_len(&rtxn, STATEMENT_EMBED_QUEUE_TABLE), 1);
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
            let wtxn = db.write_txn().unwrap();
            apply_space_claim_in_txn(&wtxn, &claim, Lsn(2)).unwrap();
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
            let wtxn = db.write_txn().unwrap();
            apply_space_claim_in_txn(&wtxn, &claim, Lsn(2)).unwrap();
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
        let wtxn = db.write_txn().unwrap();
        let receipt = match apply_space_claim_in_txn(&wtxn, &claim, Lsn(2)).unwrap() {
            SpaceClaimOutcome::Inserted(receipt) => receipt,
            SpaceClaimOutcome::ExactRepeat(_) => panic!("first claim is inserted"),
        };
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        let row = rtxn
            .open_table(STATEMENTS_TABLE)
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
        let first = db.write_txn().unwrap();
        let inserted = match apply_space_claim_in_txn(&first, &claim, Lsn(2)).unwrap() {
            SpaceClaimOutcome::Inserted(r) => r,
            _ => unreachable!(),
        };
        first.commit().unwrap();
        let second = db.write_txn().unwrap();
        let repeated = match apply_space_claim_in_txn(&second, &claim, Lsn(3)).unwrap() {
            SpaceClaimOutcome::ExactRepeat(r) => r,
            _ => unreachable!(),
        };
        assert_eq!(inserted, repeated);
        second.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap(), 1);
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
            let wtxn = db.write_txn().unwrap();
            assert!(
                matches!(apply_space_claim_in_txn(&wtxn, &claim, Lsn(9)), Err(SpaceClaimError::EvidenceNotFound(id)) if id == evidence)
            );
            wtxn.commit().unwrap();
            let rtxn = db.read_txn().unwrap();
            assert!(
                read_space_claim_receipt(&rtxn, identity, namespace, claim.request_id)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap(), 0);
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
        let wtxn = db.write_txn().unwrap();
        apply_space_claim_in_txn(&wtxn, &first, Lsn(1)).unwrap();
        wtxn.commit().unwrap();
        let second = claim(
            identity,
            namespace,
            vec![evidence],
            RequestId::new(),
            [4; 32],
            sid,
        );
        let wtxn = db.write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(&wtxn, &second, Lsn(2)),
            Err(SpaceClaimError::Corruption(
                SpaceClaimCorruption::StatementIdTaken
            ))
        ));
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap(), 1);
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
        let wtxn = db.write_txn().unwrap();
        assert!(matches!(
            apply_space_claim_in_txn(&wtxn, &claim, Lsn(0)),
            Err(SpaceClaimError::MissingLsn)
        ));
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert_eq!(rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap(), 0);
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
        let first = db.write_txn().unwrap();
        apply_space_claim_in_txn(&first, &original, Lsn(2)).unwrap();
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
            let wtxn = db.write_txn().unwrap();
            assert!(matches!(
                apply_space_claim_in_txn(&wtxn, &conflicting, Lsn(3)),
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
        assert_eq!(rtxn.open_table(STATEMENTS_TABLE).unwrap().len().unwrap(), 1);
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
                SpaceClaimInvalid::EvidenceNamespace
            ))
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
}

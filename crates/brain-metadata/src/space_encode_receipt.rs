//! Native ENCODE outcomes and typed derivation receipts.

use std::num::NonZeroU64;
use std::ops::Range;

use brain_core::nodes::assertion_derivation::{
    AdmissionDisposition, AdmissionReason, ComposeReason, ComposeRefusal, DerivationKey,
    DerivationReceipt, DesignationFailure, LinkFailure, OpenedRole, ReferentKeyKind, RefusalCause,
    SchemaGenerationId, StageState,
};
use brain_core::nodes::SourceContext;
use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId};
use brain_storage::wal::payload::{SpaceEncodeEffects, SpaceEncodePayload, SpaceEncodeStage};
use brain_storage::{wal::Lsn, NamespaceUuid, SpaceIdentity};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use crate::assertion_ports::OwnerRefusal;
use crate::space_derivation::memory_write_root;
use crate::space_settlement::{
    read_pipeline, read_pipeline_in_txn, MemoryPipeline, SettlementError, WriteKey,
};
use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::memory::MemoryMetadata;
use crate::tables::memory_payload::MemoryPayloadError;

pub struct DerivationSummary<'a> {
    key: DerivationKey,
    schema_generation_id: SchemaGenerationId,
    receipt: Option<&'a DerivationReceipt>,
}

impl<'a> DerivationSummary<'a> {
    pub const fn new(
        key: DerivationKey,
        schema_generation_id: SchemaGenerationId,
        receipt: Option<&'a DerivationReceipt>,
    ) -> Self {
        Self {
            key,
            schema_generation_id,
            receipt,
        }
    }

    pub fn render(self, refusal: Option<&OwnerRefusal>) {
        use tracing::Level;

        let enabled = if refusal.is_some() {
            tracing::enabled!(Level::WARN)
        } else {
            tracing::enabled!(Level::DEBUG)
        };
        if !enabled {
            return;
        }
        let detect = self.receipt.map(DerivationReceipt::detect);
        let compose = self.receipt.map(DerivationReceipt::compose);
        let admit = self.receipt.map(DerivationReceipt::admit);
        let findings = completed(detect).map_or(0, |rows| rows.as_slice().len());
        let used = completed(compose).map_or(0, |rows| rows.used().len());
        let unused = completed(compose).map_or(0, |rows| rows.unused().len());
        let proposed = completed(compose).map_or(0, |rows| rows.outcomes().len());
        let downgraded = completed(admit).map_or(0, |rows| rows.downgrades().len());
        let mut counts = AdmissionCounts::default();
        if let Some(rows) = completed(admit) {
            for row in rows.outcomes() {
                counts.record(row.disposition);
            }
        }
        let mut refused = RefusalCauseCounts::default();
        let mut opened = OpenedKeyCounts::default();
        if let Some(rows) = completed(compose) {
            for refusal in rows
                .outcomes()
                .iter()
                .filter_map(|row| row.outcome.refusal())
            {
                refused.record(refusal);
            }
            for role in rows.opened() {
                opened.record(role);
            }
        }
        macro_rules! summary_event {
            ($level:expr) => {
                tracing::event!(
                    $level,
                    memory_id = %format_args!("{:032x}", self.key.memory_id().raw()),
                    generation = self.key.generation().get(),
                    schema_generation_id = %blake3::Hash::from_bytes(
                        *self.schema_generation_id.as_bytes(),
                    ),
                    detect = stage_status(detect),
                    compose = stage_status(compose),
                    admit = stage_status(admit),
                    findings,
                    used,
                    unused,
                    proposed,
                    admitted = counts.admitted,
                    dropped = counts.dropped,
                    downgraded,
                    malformed_candidate = counts.malformed_candidate,
                    malformed_citation = counts.malformed_citation,
                    malformed_time = counts.malformed_time,
                    malformed_quantity = counts.malformed_quantity,
                    limit_exceeded = counts.limit_exceeded,
                    invalid_citation = counts.invalid_citation,
                    invalid_reference = counts.invalid_reference,
                    cyclic_reference = counts.cyclic_reference,
                    invalid_role_shape = counts.invalid_role_shape,
                    incompatible_value = counts.incompatible_value,
                    invalid_assertion = counts.invalid_assertion,
                    compose_schema_mismatch = counts.compose_schema_mismatch,
                    compose_invalid_slot = counts.compose_invalid_slot,
                    compose_invalid_reference = counts.compose_invalid_reference,
                    compose_duplicate_identity = counts.compose_duplicate_identity,
                    noun_phrase_decomposition = counts.noun_phrase_decomposition,
                    unsourced_denial = counts.unsourced_denial,
                    speech_act = counts.speech_act,
                    duplicate_identity = counts.duplicate_identity,
                    out_of_scope_reference = counts.out_of_scope_reference,
                    stale_reference = counts.stale_reference,
                    invalid_link = counts.invalid_link,
                    invalid_time_anchor = counts.invalid_time_anchor,
                    invalid_quantity_reference = counts.invalid_quantity_reference,
                    self_relation = counts.self_relation,
                    refused_uncited = refused.uncited,
                    refused_no_window_fact = refused.no_window_fact,
                    refused_no_prior_fact = refused.no_prior_fact,
                    opened_name = opened.name,
                    opened_description = opened.description,
                    opened_words = opened.words,
                    refusal = refusal.map(refusal_code),
                    "assertion derivation"
                );
            };
        }
        if refusal.is_some() {
            summary_event!(Level::WARN);
        } else {
            summary_event!(Level::DEBUG);
        }
    }
}

fn completed<T, E>(stage: Option<&StageState<T, E>>) -> Option<&T> {
    match stage {
        Some(StageState::Completed(rows)) => Some(rows),
        _ => None,
    }
}

fn stage_status<T, E>(stage: Option<&StageState<T, E>>) -> Option<&'static str> {
    Some(match stage? {
        StageState::NotRun => "not_run",
        StageState::Failed(_) => "failed",
        StageState::Completed(_) => "completed",
    })
}

fn refusal_code(refusal: &OwnerRefusal) -> &'static str {
    match refusal {
        OwnerRefusal::WrongScope => "wrong_scope",
        OwnerRefusal::SourceNotActive => "source_not_active",
        OwnerRefusal::StaleSourceRevision => "stale_source_revision",
        OwnerRefusal::StaleSchemaGeneration => "stale_schema_generation",
        OwnerRefusal::StaleDerivationGeneration => "stale_derivation_generation",
        OwnerRefusal::ReservationExpired => "reservation_expired",
        OwnerRefusal::InvalidRows(_) => "invalid_rows",
        OwnerRefusal::EffectsLimit => "effects_limit",
        OwnerRefusal::EffectsMismatch => "effects_mismatch",
        OwnerRefusal::Projection { .. } => "projection",
        OwnerRefusal::TicketMismatch => "ticket_mismatch",
        OwnerRefusal::Publication(_) => "publication",
    }
}

#[derive(Default)]
struct AdmissionCounts {
    admitted: usize,
    dropped: usize,
    malformed_candidate: usize,
    malformed_citation: usize,
    malformed_time: usize,
    malformed_quantity: usize,
    limit_exceeded: usize,
    invalid_citation: usize,
    invalid_reference: usize,
    cyclic_reference: usize,
    invalid_role_shape: usize,
    incompatible_value: usize,
    invalid_assertion: usize,
    compose_schema_mismatch: usize,
    compose_invalid_slot: usize,
    compose_invalid_reference: usize,
    compose_duplicate_identity: usize,
    noun_phrase_decomposition: usize,
    unsourced_denial: usize,
    speech_act: usize,
    duplicate_identity: usize,
    out_of_scope_reference: usize,
    stale_reference: usize,
    invalid_link: usize,
    invalid_time_anchor: usize,
    invalid_quantity_reference: usize,
    self_relation: usize,
}

impl AdmissionCounts {
    fn record(&mut self, disposition: AdmissionDisposition) {
        let AdmissionDisposition::Dropped(reason) = disposition else {
            self.admitted += 1;
            return;
        };
        self.dropped += 1;
        let count = match reason {
            AdmissionReason::ComposeRejected(reason) => match reason {
                ComposeReason::MalformedCandidate
                | ComposeReason::InvalidPredicate
                | ComposeReason::InvalidSource
                | ComposeReason::InvalidSchema => &mut self.malformed_candidate,
                ComposeReason::MalformedCitation
                | ComposeReason::QuoteNotFound
                | ComposeReason::QuoteAmbiguous => &mut self.malformed_citation,
                ComposeReason::MalformedTime | ComposeReason::MalformedTimeAt(_) => {
                    &mut self.malformed_time
                }
                ComposeReason::MalformedQuantity => &mut self.malformed_quantity,
                ComposeReason::LimitExceeded => &mut self.limit_exceeded,
                ComposeReason::SchemaMismatch => &mut self.compose_schema_mismatch,
                ComposeReason::InvalidSlot => &mut self.compose_invalid_slot,
                ComposeReason::InvalidReference => &mut self.compose_invalid_reference,
                ComposeReason::DuplicateIdentity => &mut self.compose_duplicate_identity,
                ComposeReason::NounPhraseDecomposition => &mut self.noun_phrase_decomposition,
                ComposeReason::UnsourcedDenial => &mut self.unsourced_denial,
                ComposeReason::SpeechAct => &mut self.speech_act,
            },
            AdmissionReason::InvalidCitation => &mut self.invalid_citation,
            AdmissionReason::InvalidReference => &mut self.invalid_reference,
            AdmissionReason::CyclicReference => &mut self.cyclic_reference,
            AdmissionReason::InvalidRoleShape => &mut self.invalid_role_shape,
            AdmissionReason::IncompatibleValue => &mut self.incompatible_value,
            AdmissionReason::InvalidAssertion => &mut self.invalid_assertion,
            AdmissionReason::DuplicateIdentity => &mut self.duplicate_identity,
            AdmissionReason::OutOfScopeReference => &mut self.out_of_scope_reference,
            AdmissionReason::StaleReference => &mut self.stale_reference,
            AdmissionReason::InvalidLink => &mut self.invalid_link,
            AdmissionReason::InvalidTimeAnchor => &mut self.invalid_time_anchor,
            AdmissionReason::InvalidQuantityReference => &mut self.invalid_quantity_reference,
            AdmissionReason::SelfRelation => &mut self.self_relation,
        };
        *count += 1;
    }
}

/// Compose refusals of one memory counted by the typed cause their detail
/// records; a refusal without a detail counts under none.
#[derive(Debug, Default, Eq, PartialEq)]
struct RefusalCauseCounts {
    uncited: usize,
    no_window_fact: usize,
    no_prior_fact: usize,
}

impl RefusalCauseCounts {
    fn record(&mut self, refusal: &ComposeRefusal) {
        let Some(detail) = refusal.detail() else {
            return;
        };
        let count = match detail.cause() {
            RefusalCause::Designation(DesignationFailure::Uncited) => &mut self.uncited,
            RefusalCause::Link(LinkFailure::NoWindowFact) => &mut self.no_window_fact,
            RefusalCause::Link(LinkFailure::NoPriorFact) => &mut self.no_prior_fact,
        };
        *count += 1;
    }
}

/// Referring roles one memory's decoded facts kept open, counted by the
/// kind of key their referent waits under; `words` counts roles kept as
/// their words under no key.
#[derive(Debug, Default, Eq, PartialEq)]
struct OpenedKeyCounts {
    name: usize,
    description: usize,
    words: usize,
}

impl OpenedKeyCounts {
    fn record(&mut self, role: &OpenedRole) {
        let count = match role.opening.key() {
            Some(ReferentKeyKind::Name) => &mut self.name,
            Some(ReferentKeyKind::Description) => &mut self.description,
            None => &mut self.words,
        };
        *count += 1;
    }
}

const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_encode_receipts");

const TAG: [u8; 4] = *b"BENC";
const NAMESPACE: Range<usize> = 4..20;
const SPACE: Range<usize> = 20..36;
const GENERATION: Range<usize> = 36..52;
const LOCAL_NAMESPACE: Range<usize> = 52..56;
const REQUEST_ID: Range<usize> = 56..72;
const DIGEST: Range<usize> = 72..104;
const INGESTED_AT: Range<usize> = 104..112;
const SOURCE_LSN: Range<usize> = 112..120;
const MEMORY_ID: Range<usize> = 120..136;
const SESSION: Range<usize> = 136..144;
const KIND: usize = 144;
const SALIENCE: Range<usize> = 145..149;
const MODEL: Range<usize> = 149..165;
const EFFECTS: Range<usize> = 165..167;
const OUTCOME: usize = EFFECTS.end;
const ENCODED_LENGTH: usize = OUTCOME + 1;

#[derive(Debug, thiserror::Error)]
pub enum SpaceEncodeReceiptError {
    #[error("space ENCODE insert receipts require no inline edges or opaque response")]
    UnsupportedReplyBody,
    #[error("space ENCODE receipts require a user namespace")]
    SystemNamespace,
    #[error("space ENCODE receipt memory belongs to another local namespace")]
    MemoryNamespaceMismatch,
    #[error("space ENCODE receipt requires a canonical allocated memory identifier")]
    InvalidMemoryId,
    #[error("space ENCODE receipt requires the canonical request digest")]
    MissingRequestDigest,
    #[error("space ENCODE receipt requires the actual WAL sequence number")]
    MissingLsn,
    #[error("space ENCODE receipt has an invalid encoding")]
    InvalidEncoding,
    #[error("space ENCODE receipt belongs to another records owner")]
    WrongOwner,
    #[error("space ENCODE receipt request does not match its table key")]
    RequestKeyMismatch,
    #[error("space ENCODE receipt conflicts with the existing committed result")]
    Conflict,
    #[error("space ENCODE receipt table: {0}")]
    Table(#[from] redb::TableError),
    #[error("space ENCODE receipt storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("content-hit transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("content-hit commit requires reconciliation: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("content-hit owner admission: {0}")]
    Owner(#[from] brain_storage::recovery::MetadataSinkError),
    #[error("content-hit dedup key: {0}")]
    DedupKey(#[from] crate::tables::fingerprint::DedupKeyError),
    #[error("content-hit index and authoritative memory disagree")]
    InvalidDedupEvidence,
    #[error("content-hit pipeline: {0}")]
    Settlement(#[from] SettlementError),
}

/// An authenticated query against one selected physical generation.
#[derive(Clone, Copy, Debug)]
pub struct ContentHitRequest {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    content_hash: [u8; 32],
    session_id: SessionId,
    subject: Option<crate::tables::memory::MemorySubject>,
}

impl ContentHitRequest {
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        request_id: RequestId,
        request_digest: [u8; 32],
        content_hash: [u8; 32],
        session_id: SessionId,
        subject: Option<crate::tables::memory::MemorySubject>,
    ) -> Result<Self, SpaceEncodeReceiptError> {
        if namespace.is_system() {
            return Err(SpaceEncodeReceiptError::SystemNamespace);
        }
        if request_digest == [0; 32] {
            return Err(SpaceEncodeReceiptError::MissingRequestDigest);
        }
        Ok(Self {
            identity,
            namespace,
            request_id,
            request_digest,
            content_hash,
            session_id,
            subject,
        })
    }
    pub fn require_owner(
        &self,
        identity: SpaceIdentity,
        namespace: NamespaceId,
    ) -> Result<(), SpaceEncodeReceiptError> {
        if self.identity != identity || self.namespace != namespace {
            return Err(SpaceEncodeReceiptError::WrongOwner);
        }
        Ok(())
    }
}

/// The transaction owner commits only a newly inserted request binding. A
/// binding carries the matched memory's stages still outstanding in the
/// transaction that resolved it.
pub enum ContentHitBinding {
    Existing(SpaceEncodeReplay),
    Inserted(SpaceEncodeReplay),
    Miss,
}

/// Resolve the content and bind its original acknowledgment in this transaction.
pub fn bind_content_hit_in_txn(
    txn: &WriteTransaction,
    request: &ContentHitRequest,
    has_active_schema: bool,
    keys: Option<&dyn SubjectDataKeys>,
) -> Result<ContentHitBinding, SpaceEncodeReceiptError> {
    use crate::tables::{fingerprint as fp, memory::MEMORIES_TABLE};
    let key: [u8; 16] = request.request_id.into();
    let stored = {
        let table = txn.open_table(RECEIPTS)?;
        let value = table.get(&key)?;
        value
            .map(|value| {
                check_stored_receipt(
                    value.value(),
                    request.identity,
                    request.namespace,
                    request.request_id,
                )
            })
            .transpose()?
    };
    if let Some(receipt) = stored {
        if receipt.request_digest != request.request_digest {
            return Err(SpaceEncodeReceiptError::Conflict);
        }
        return Ok(ContentHitBinding::Existing(SpaceEncodeReplay::read_in_txn(
            txn, receipt,
        )?));
    }
    let subject = request.subject.map(|subject| subject.subject());
    let fingerprints = txn.open_table(fp::FINGERPRINTS_TABLE)?;
    let mac = match fp::dedup_mac_in_write(
        txn,
        keys,
        request.namespace.raw(),
        request.identity.space(),
        subject,
    )? {
        Some(mac) => mac,
        None => {
            let (low, high) = fp::partition_bounds(request.identity.space(), subject);
            if fingerprints
                .range(low..=high)?
                .next()
                .transpose()?
                .is_some()
            {
                return Err(SpaceEncodeReceiptError::InvalidDedupEvidence);
            }
            return Ok(ContentHitBinding::Miss);
        }
    };
    let digest = mac.digest(&request.content_hash);
    let lookup = fp::fingerprint_key(request.identity.space(), subject, &digest);
    let Some(entry) = fingerprints.get(&lookup)? else {
        return Ok(ContentHitBinding::Miss);
    };
    let memory_id = entry.value().memory_id();
    let memories = txn.open_table(MEMORIES_TABLE)?;
    let row = memories
        .get(memory_id.to_be_bytes())?
        .ok_or(SpaceEncodeReceiptError::InvalidDedupEvidence)?
        .value();
    if memory_id.namespace() != request.namespace
        || memory_id.version() == 0
        || memory_id.reserved() != 0
        || row.memory_id_bytes != memory_id.to_be_bytes()
        || row.namespace_id != request.namespace.raw()
        || row.space_id_bytes != *request.identity.space().0.as_bytes()
        || row.subject_bytes != subject.map(|subject| subject.to_bytes())
        || row.slot_id != memory_id.slot()
        || row.slot_version != memory_id.version()
        || !row.is_active()
        || row.content_hash != Some(digest)
        || row.encoded_at_lsn == 0
    {
        return Err(SpaceEncodeReceiptError::InvalidDedupEvidence);
    }
    let receipt = SpaceEncodeReceipt {
        identity: request.identity,
        namespace: request.namespace,
        request_id: request.request_id,
        request_digest: request.request_digest,
        ingested_at: row.ingested_at,
        outcome: ReceiptOutcome::content_hit(Lsn(row.encoded_at_lsn), has_active_schema)?,
        memory_id,
        session_id: request.session_id,
        kind: MemoryKind::Episodic,
        salience_bits: 0.5f32.to_bits(),
        embedding_model_fp: row.embedding_model_fp,
    }
    .checked()?;
    insert_space_encode_receipt(txn, request.identity, request.namespace, &receipt)?;
    Ok(ContentHitBinding::Inserted(SpaceEncodeReplay::read_in_txn(
        txn, receipt,
    )?))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ReceiptOutcome {
    Insert {
        lsn: NonZeroU64,
        effects: SpaceEncodeEffects,
    },
    ContentHit {
        source_lsn: NonZeroU64,
        has_active_schema: bool,
    },
}

impl ReceiptOutcome {
    fn insert(lsn: Lsn, effects: SpaceEncodeEffects) -> Result<Self, SpaceEncodeReceiptError> {
        let lsn = NonZeroU64::new(lsn.raw()).ok_or(SpaceEncodeReceiptError::MissingLsn)?;
        Ok(Self::Insert { lsn, effects })
    }
    fn content_hit(
        source_lsn: Lsn,
        has_active_schema: bool,
    ) -> Result<Self, SpaceEncodeReceiptError> {
        let source_lsn =
            NonZeroU64::new(source_lsn.raw()).ok_or(SpaceEncodeReceiptError::MissingLsn)?;
        Ok(Self::ContentHit {
            source_lsn,
            has_active_schema,
        })
    }
}

/// Immutable success facts in the exact generation's request table.
/// Insert outcomes commit with their memory. Content hits bind already committed
/// data. Either outcome is acknowledged only after its transaction is durable.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SpaceEncodeReceipt {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
    request_digest: [u8; 32],
    ingested_at: u64,
    outcome: ReceiptOutcome,
    memory_id: MemoryId,
    session_id: SessionId,
    kind: MemoryKind,
    salience_bits: u32,
    embedding_model_fp: [u8; 16],
}

impl SpaceEncodeReceipt {
    pub fn from_payload(
        namespace: NamespaceId,
        lsn: Lsn,
        record: &SpaceEncodePayload,
    ) -> Result<Self, SpaceEncodeReceiptError> {
        let body = record
            .body_for(record.identity(), namespace)
            .map_err(|_| SpaceEncodeReceiptError::WrongOwner)?;
        if !body.edges.is_empty() || !body.response_payload.is_empty() {
            return Err(SpaceEncodeReceiptError::UnsupportedReplyBody);
        }
        Self {
            identity: record.identity(),
            namespace,
            request_id: record.native_request_id(),
            request_digest: body.request_hash,
            ingested_at: body.created_at_unix_nanos,
            outcome: ReceiptOutcome::insert(lsn, record.effects())?,
            memory_id: body.memory_id,
            session_id: body.session_id,
            kind: body.kind,
            salience_bits: body.salience_initial.to_bits(),
            embedding_model_fp: body.embedding_model_fp,
        }
        .checked()
    }

    fn checked(self) -> Result<Self, SpaceEncodeReceiptError> {
        use SpaceEncodeReceiptError as Error;
        if self.namespace.is_system() {
            return Err(Error::SystemNamespace);
        }
        if self.memory_id.version() == 0 || self.memory_id.reserved() != 0 {
            return Err(Error::InvalidMemoryId);
        }
        if self.memory_id.namespace() != self.namespace {
            return Err(Error::MemoryNamespaceMismatch);
        }
        if self.request_digest == [0; 32] {
            return Err(Error::MissingRequestDigest);
        }
        let salience = f32::from_bits(self.salience_bits);
        if !salience.is_finite() || !(0.0..=1.0).contains(&salience) {
            return Err(Error::InvalidEncoding);
        }
        if self.was_deduplicated()
            && (self.kind != MemoryKind::Episodic || self.salience_bits != 0.5f32.to_bits())
        {
            return Err(Error::InvalidEncoding);
        }
        Ok(self)
    }

    pub const fn session_id(&self) -> SessionId {
        self.session_id
    }
    pub const fn kind(&self) -> MemoryKind {
        self.kind
    }
    pub fn salience(&self) -> f32 {
        f32::from_bits(self.salience_bits)
    }
    pub const fn embedding_model_fp(&self) -> [u8; 16] {
        self.embedding_model_fp
    }
    pub const fn was_deduplicated(&self) -> bool {
        matches!(self.outcome, ReceiptOutcome::ContentHit { .. })
    }
    pub const fn has_active_schema(&self) -> bool {
        match self.outcome {
            ReceiptOutcome::Insert { effects, .. } => effects.has_active_schema(),
            ReceiptOutcome::ContentHit {
                has_active_schema, ..
            } => has_active_schema,
        }
    }
    pub fn queued_stages(
        &self,
    ) -> impl Iterator<Item = brain_storage::wal::payload::SpaceEncodeStage> {
        let effects = match self.outcome {
            ReceiptOutcome::Insert { effects, .. } => Some(effects),
            ReceiptOutcome::ContentHit { .. } => None,
        };
        effects.into_iter().flat_map(|effects| effects.stages())
    }
    pub const fn source_lsn(&self) -> Lsn {
        match self.outcome {
            ReceiptOutcome::Insert { lsn, .. } => Lsn(lsn.get()),
            ReceiptOutcome::ContentHit { source_lsn, .. } => Lsn(source_lsn.get()),
        }
    }

    #[must_use]
    pub const fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    #[must_use]
    pub const fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    #[must_use]
    pub const fn request_id(&self) -> RequestId {
        self.request_id
    }

    #[must_use]
    pub const fn request_digest(&self) -> &[u8; 32] {
        &self.request_digest
    }

    #[must_use]
    pub const fn ingested_at(&self) -> u64 {
        self.ingested_at
    }

    /// Open the original source context from its authorized memory revision.
    pub fn open_source_context(
        &self,
        row: &MemoryMetadata,
        keys: Option<&dyn SubjectDataKeys>,
        text: &str,
    ) -> Result<Option<SourceContext>, MemoryPayloadError> {
        if row.memory_id() != self.memory_id
            || row.namespace_id != self.namespace.raw()
            || row.space_id() != self.identity.space()
            || row.encoded_at_lsn != self.source_lsn().raw()
            || row.ingested_at != self.ingested_at
        {
            return Err(MemoryPayloadError::NoRow);
        }
        row.open_source_context(keys, text)
    }

    #[must_use]
    pub const fn lsn(&self) -> Lsn {
        match self.outcome {
            ReceiptOutcome::Insert { lsn, .. } => Lsn(lsn.get()),
            ReceiptOutcome::ContentHit { .. } => Lsn::ZERO,
        }
    }

    #[must_use]
    pub const fn memory_id(&self) -> MemoryId {
        self.memory_id
    }

    fn require_owner(
        &self,
        identity: SpaceIdentity,
        namespace: NamespaceId,
    ) -> Result<(), SpaceEncodeReceiptError> {
        if self.identity != identity || self.namespace != namespace {
            return Err(SpaceEncodeReceiptError::WrongOwner);
        }
        Ok(())
    }

    fn encode(&self) -> [u8; ENCODED_LENGTH] {
        let mut bytes = [0; ENCODED_LENGTH];
        bytes[..TAG.len()].copy_from_slice(&TAG);
        bytes[NAMESPACE].copy_from_slice(self.identity.namespace().as_bytes());
        bytes[SPACE].copy_from_slice(self.identity.space().0.as_bytes());
        bytes[GENERATION].copy_from_slice(self.identity.generation().as_bytes());
        bytes[LOCAL_NAMESPACE].copy_from_slice(&self.namespace.raw().to_le_bytes());
        bytes[REQUEST_ID].copy_from_slice(self.request_id.0.as_bytes());
        bytes[DIGEST].copy_from_slice(&self.request_digest);
        bytes[INGESTED_AT].copy_from_slice(&self.ingested_at.to_le_bytes());
        bytes[SOURCE_LSN].copy_from_slice(&self.source_lsn().raw().to_le_bytes());
        bytes[MEMORY_ID].copy_from_slice(&self.memory_id.to_be_bytes());
        bytes[SESSION].copy_from_slice(&self.session_id.raw().to_le_bytes());
        bytes[KIND] = self.kind as u8;
        bytes[SALIENCE].copy_from_slice(&self.salience_bits.to_le_bytes());
        bytes[MODEL].copy_from_slice(&self.embedding_model_fp);
        match self.outcome {
            ReceiptOutcome::Insert { effects, .. } => {
                bytes[OUTCOME] = 0;
                bytes[EFFECTS].copy_from_slice(&effects.encoded());
            }
            ReceiptOutcome::ContentHit {
                has_active_schema, ..
            } => {
                bytes[OUTCOME] = 1;
                bytes[EFFECTS].copy_from_slice(&[has_active_schema as u8, 0]);
            }
        }
        bytes
    }

    fn decode(bytes: &[u8]) -> Result<Self, SpaceEncodeReceiptError> {
        use SpaceEncodeReceiptError as Error;

        if bytes.len() != ENCODED_LENGTH || !bytes.starts_with(&TAG) {
            return Err(Error::InvalidEncoding);
        }
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes(field(bytes, NAMESPACE)),
            SpaceId::from(field(bytes, SPACE)),
            SpaceId::from(field(bytes, GENERATION)).0,
        )
        .map_err(|_| Error::InvalidEncoding)?;
        Self {
            identity,
            namespace: NamespaceId::from(u32::from_le_bytes(field(bytes, LOCAL_NAMESPACE))),
            request_id: RequestId::from(field(bytes, REQUEST_ID)),
            request_digest: field(bytes, DIGEST),
            ingested_at: u64::from_le_bytes(field(bytes, INGESTED_AT)),
            outcome: match bytes[OUTCOME] {
                0 => ReceiptOutcome::insert(
                    Lsn(u64::from_le_bytes(field(bytes, SOURCE_LSN))),
                    SpaceEncodeEffects::from_encoded(
                        bytes[EFFECTS.start],
                        bytes[EFFECTS.start + 1],
                    )
                    .map_err(|_| Error::InvalidEncoding)?,
                )?,
                1 if bytes[EFFECTS.start] <= 1 && bytes[EFFECTS.start + 1] == 0 => {
                    ReceiptOutcome::content_hit(
                        Lsn(u64::from_le_bytes(field(bytes, SOURCE_LSN))),
                        bytes[EFFECTS.start] == 1,
                    )?
                }
                _ => return Err(Error::InvalidEncoding),
            },
            memory_id: MemoryId::from_be_bytes(field(bytes, MEMORY_ID)),
            session_id: SessionId::from(u64::from_le_bytes(field(bytes, SESSION))),
            kind: match bytes[KIND] {
                0 => MemoryKind::Episodic,
                1 => MemoryKind::Semantic,
                2 => MemoryKind::Consolidated,
                _ => return Err(Error::InvalidEncoding),
            },
            salience_bits: u32::from_le_bytes(field(bytes, SALIENCE)),
            embedding_model_fp: field(bytes, MODEL),
        }
        .checked()
    }
}

fn field<const N: usize>(bytes: &[u8], range: Range<usize>) -> [u8; N] {
    bytes[range].try_into().expect("fixed receipt field width")
}

fn check_stored_receipt(
    bytes: &[u8],
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<SpaceEncodeReceipt, SpaceEncodeReceiptError> {
    let receipt = SpaceEncodeReceipt::decode(bytes)?;
    receipt.require_owner(identity, namespace)?;
    if receipt.request_id != request_id {
        return Err(SpaceEncodeReceiptError::RequestKeyMismatch);
    }
    Ok(receipt)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SpaceEncodeReceiptInsert {
    Inserted,
    ExactRepeat,
}

/// Insert in the caller's transaction on its admitted exact records store.
/// An existing request must match every committed field before it is reused.
pub fn insert_space_encode_receipt(
    txn: &WriteTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    receipt: &SpaceEncodeReceipt,
) -> Result<SpaceEncodeReceiptInsert, SpaceEncodeReceiptError> {
    receipt.require_owner(identity, namespace)?;
    let key: [u8; 16] = receipt.request_id.into();
    let mut table = txn.open_table(RECEIPTS)?;
    if let Some(bytes) = table.get(&key)? {
        let stored = check_stored_receipt(bytes.value(), identity, namespace, receipt.request_id)?;
        return if stored == *receipt {
            Ok(SpaceEncodeReceiptInsert::ExactRepeat)
        } else {
            Err(SpaceEncodeReceiptError::Conflict)
        };
    }
    table.insert(&key, receipt.encode().as_slice())?;
    Ok(SpaceEncodeReceiptInsert::Inserted)
}

/// A committed ENCODE answered again: the durable receipt and the stages of
/// its memory that still hold outstanding work in the snapshot the answer was
/// read from. The request is either repeated or a content hit bound to the
/// original acknowledgment of a memory with the same content. A settled
/// memory holds none.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SpaceEncodeReplay {
    receipt: SpaceEncodeReceipt,
    outstanding: Vec<SpaceEncodeStage>,
}

impl SpaceEncodeReplay {
    /// Read the outstanding stages of `receipt`'s memory from its write's
    /// pipeline: one write lookup and one pipeline lookup. A memory with no
    /// recorded pipeline holds no outstanding work.
    pub fn read(
        txn: &ReadTransaction,
        receipt: SpaceEncodeReceipt,
    ) -> Result<Self, SettlementError> {
        let pipeline = match WriteKey::for_memory(txn, receipt.memory_id())? {
            Some(write) => read_pipeline(txn, write)?,
            None => None,
        };
        Ok(Self::outstanding_in(receipt, pipeline))
    }

    /// [`Self::read`] in the transaction that resolved the content hit.
    fn read_in_txn(
        txn: &WriteTransaction,
        receipt: SpaceEncodeReceipt,
    ) -> Result<Self, SettlementError> {
        let pipeline = match memory_write_root(txn, receipt.memory_id())? {
            Some(write) => read_pipeline_in_txn(txn, write)?,
            None => None,
        };
        Ok(Self::outstanding_in(receipt, pipeline))
    }

    /// The stages the receipt answers for that `pipeline` still holds. An
    /// insert answers for the stages its write queued. A content hit answers
    /// for the matched memory's write, which admitted one obligation per
    /// stage it queued, so every stage a write can queue is asked and a stage
    /// that write never queued holds nothing.
    fn outstanding_in(receipt: SpaceEncodeReceipt, pipeline: Option<MemoryPipeline>) -> Self {
        let answered = match receipt.outcome {
            ReceiptOutcome::Insert { effects, .. } => effects,
            ReceiptOutcome::ContentHit { .. } => SpaceEncodeEffects::embedded_later(false),
        };
        let outstanding = pipeline.map_or_else(Vec::new, |pipeline| {
            answered
                .stages()
                .filter(|stage| pipeline.holds(*stage))
                .collect()
        });
        Self {
            receipt,
            outstanding,
        }
    }

    pub const fn receipt(&self) -> &SpaceEncodeReceipt {
        &self.receipt
    }

    pub fn outstanding_stages(&self) -> &[SpaceEncodeStage] {
        &self.outstanding
    }
}

/// Read from the caller's admitted exact records store. An empty store has
/// no receipt table until its first committed insert.
pub fn read_space_encode_receipt(
    txn: &ReadTransaction,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    request_id: RequestId,
) -> Result<Option<SpaceEncodeReceipt>, SpaceEncodeReceiptError> {
    if namespace.is_system() {
        return Err(SpaceEncodeReceiptError::SystemNamespace);
    }
    let table = match txn.open_table(RECEIPTS) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let key: [u8; 16] = request_id.into();
    let Some(bytes) = table.get(&key)? else {
        return Ok(None);
    };
    check_stored_receipt(bytes.value(), identity, namespace, request_id).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::{Database, Durability, ReadableDatabase, ReadableTableMetadata};

    use SpaceEncodeReceiptError as Error;
    use SpaceEncodeReceiptInsert::{ExactRepeat, Inserted};

    fn identity(namespace_byte: u8, space: u8, generation: u8) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace_byte; 16]),
            SpaceId::from([space; 16]),
            uuid::Uuid::from_bytes([generation; 16]),
        )
        .unwrap()
    }

    fn receipt(identity: SpaceIdentity, slot: u64, lsn: u64) -> SpaceEncodeReceipt {
        SpaceEncodeReceipt {
            identity,
            namespace: NamespaceId::from(17),
            request_id: RequestId::from([39; 16]),
            request_digest: [22; 32],
            ingested_at: 4_248,
            outcome: ReceiptOutcome::insert(Lsn(lsn), SpaceEncodeEffects::derivations(true))
                .unwrap(),
            memory_id: MemoryId::pack(17, slot, 1),
            session_id: SessionId::from(91),
            kind: MemoryKind::Episodic,
            salience_bits: 0.5f32.to_bits(),
            embedding_model_fp: [7; 16],
        }
        .checked()
        .unwrap()
    }

    fn lookup(
        db: &Database,
        owner: SpaceEncodeReceipt,
    ) -> Result<Option<SpaceEncodeReceipt>, Error> {
        read_space_encode_receipt(
            &db.begin_read().unwrap(),
            owner.identity(),
            owner.namespace(),
            owner.request_id(),
        )
    }

    fn persist(db: &Database, receipt: &SpaceEncodeReceipt) {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::Immediate).unwrap();
        assert_eq!(
            insert_space_encode_receipt(&txn, receipt.identity(), receipt.namespace(), receipt)
                .unwrap(),
            Inserted,
        );
        txn.commit().unwrap();
    }

    fn content_receipt(original: SpaceEncodeReceipt) -> SpaceEncodeReceipt {
        SpaceEncodeReceipt {
            outcome: ReceiptOutcome::content_hit(
                original.source_lsn(),
                original.has_active_schema(),
            )
            .unwrap(),
            ..original
        }
        .checked()
        .unwrap()
    }

    #[test]
    fn space_encode_receipt_content_hit_roundtrip_and_cross_outcome_conflict() {
        let insert = receipt(identity(1, 2, 3), 5, 123);
        let hit = content_receipt(insert);
        assert_eq!(hit.lsn(), Lsn::ZERO);
        assert_eq!(hit.source_lsn(), insert.lsn());
        assert_eq!(hit.ingested_at(), insert.ingested_at());
        assert!(hit.was_deduplicated());
        assert!(hit.queued_stages().next().is_none());
        assert_eq!(SpaceEncodeReceipt::decode(&hit.encode()).unwrap(), hit);
        for (first, other) in [(insert, hit), (hit, insert)] {
            let root = tempfile::tempdir().unwrap();
            let path = root.path().join("records.redb");
            let db = Database::create(&path).unwrap();
            persist(&db, &first);
            let txn = db.begin_write().unwrap();
            assert!(matches!(
                insert_space_encode_receipt(&txn, first.identity(), first.namespace(), &other),
                Err(Error::Conflict)
            ));
            txn.commit().unwrap();
            drop(db);
            let db = Database::open(path).unwrap();
            assert_eq!(lookup(&db, first).unwrap(), Some(first));
        }
    }

    #[test]
    fn space_encode_receipt_outcome_encoding_refuses_impossible_states() {
        let insert = receipt(identity(1, 2, 3), 5, 123);
        let hit = content_receipt(insert);
        for original in [insert, hit] {
            let mut bytes = original.encode();
            bytes[OUTCOME] = 2;
            assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
            let mut bytes = original.encode();
            bytes[SOURCE_LSN].fill(0);
            assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
            assert!(SpaceEncodeReceipt::decode(&original.encode()[..167]).is_err());
        }
        let mut bytes = hit.encode();
        bytes[EFFECTS.start + 1] = 12;
        assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
        let mut bytes = insert.encode();
        bytes[EFFECTS.start + 1] = 0;
        assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
        for (offset, value) in [(EFFECTS.start, 2), (KIND, 1)] {
            let mut bytes = hit.encode();
            bytes[offset] = value;
            assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
        }
    }

    #[test]
    fn space_encode_receipt_restores_reply_facts_from_wal() {
        use brain_storage::wal::payload::{EncodePayload, SpaceEncodeStage};
        // A body without its vector promises the embedding after the ack.
        let expected = SpaceEncodeReceipt {
            outcome: ReceiptOutcome::insert(Lsn(123), SpaceEncodeEffects::embedded_later(true))
                .unwrap(),
            ..receipt(identity(1, 2, 3), 5, 123)
        }
        .checked()
        .unwrap();
        let body = EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id: expected.memory_id(),
            request_id: RequestId::from([9; 16]),
            space_id: expected.identity().space(),
            namespace_id: expected.namespace(),
            session_id: expected.session_id(),
            kind: expected.kind(),
            salience_initial: expected.salience(),
            embedding_model_fp: expected.embedding_model_fp(),
            sealed_text: vec![1; 48],
            text_len: 5,
            sealed_vector: vec![],
            vector_dims: 0,
            edges: vec![],
            request_hash: *expected.request_digest(),
            response_payload: vec![],
            content_hash: None,
            created_at_unix_nanos: expected.ingested_at(),
            subject: None,
            tier: 1,
        };
        let invalid = SpaceEncodePayload::new(
            expected.identity(),
            expected.request_id(),
            EncodePayload {
                response_payload: vec![1],
                ..body.clone()
            },
        )
        .unwrap();
        assert!(matches!(
            SpaceEncodeReceipt::from_payload(expected.namespace(), expected.lsn(), &invalid),
            Err(Error::UnsupportedReplyBody)
        ));
        let payload = SpaceEncodePayload::new(expected.identity(), expected.request_id(), body)
            .unwrap()
            .with_effects(SpaceEncodeEffects::embedded_later(
                expected.has_active_schema(),
            ));
        let decoded = SpaceEncodePayload::decode(&payload.encode_to_bytes()).unwrap();
        let restored =
            SpaceEncodeReceipt::from_payload(expected.namespace(), expected.lsn(), &decoded)
                .unwrap();
        assert_eq!(restored, expected);
        assert_eq!(
            restored.queued_stages().collect::<Vec<_>>(),
            [
                SpaceEncodeStage::Embedding,
                SpaceEncodeStage::AutoEdge,
                SpaceEncodeStage::TemporalEdge,
                SpaceEncodeStage::Extractor
            ]
        );
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("records.redb");
        let db = Database::create(&path).unwrap();
        persist(&db, &restored);
        drop(db);
        let db = Database::open(path).unwrap();
        let txn = db.begin_write().unwrap();
        assert_eq!(
            insert_space_encode_receipt(&txn, restored.identity(), restored.namespace(), &restored)
                .unwrap(),
            ExactRepeat
        );
        txn.commit().unwrap();
        assert_eq!(lookup(&db, expected).unwrap(), Some(expected));
    }

    #[test]
    fn space_encode_receipt_rejects_malformed_reply_facts() {
        let original = receipt(identity(1, 2, 3), 5, 123);
        for (offset, value) in [
            (KIND, 255),
            (EFFECTS.start, 2),
            (EFFECTS.start + 1, 0),
            (EFFECTS.start + 1, 4),
            (EFFECTS.start + 1, 3),
            (EFFECTS.start + 1, 12),
            (EFFECTS.start + 1, 8),
            (EFFECTS.start + 1, 11),
            (EFFECTS.start + 1, 16),
        ] {
            let mut bytes = original.encode();
            bytes[offset] = value;
            assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
        }
        for salience in [f32::NAN, f32::INFINITY, -1.0, 2.0] {
            let mut bytes = original.encode();
            bytes[SALIENCE].copy_from_slice(&salience.to_bits().to_le_bytes());
            assert!(SpaceEncodeReceipt::decode(&bytes).is_err());
        }
        assert!(SpaceEncodeReceipt::decode(&original.encode()[..136]).is_err());
    }

    #[test]
    fn roundtrip_reopens_exact_committed_fields() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("records.redb");
        let db = Database::create(&path).unwrap();
        let expected = receipt(identity(1, 2, 3), 0, 123);
        assert_eq!(lookup(&db, expected).unwrap(), None);
        persist(&db, &expected);
        drop(db);

        let db = Database::open(&path).unwrap();
        let loaded = lookup(&db, expected).unwrap().unwrap();
        assert_eq!(loaded, expected);
        assert_eq!(loaded.memory_id(), MemoryId::pack(17, 0, 1));
        assert_eq!(loaded.ingested_at(), 4_248);
        assert_eq!(loaded.lsn(), Lsn(123));
        assert_eq!(loaded.request_digest(), &[22; 32]);
    }

    #[test]
    fn repeat_is_exact_and_conflicts_never_replace_the_one_committed_row() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        persist(&db, &original);

        let txn = db.begin_write().unwrap();
        let insert = |receipt: &SpaceEncodeReceipt| {
            insert_space_encode_receipt(&txn, original.identity(), original.namespace(), receipt)
        };
        assert_eq!(insert(&original).unwrap(), ExactRepeat);
        for conflict in [
            SpaceEncodeReceipt {
                request_digest: [33; 32],
                ..original
            },
            SpaceEncodeReceipt {
                memory_id: MemoryId::pack(17, 99, 1),
                ..original
            },
            SpaceEncodeReceipt {
                outcome: ReceiptOutcome::insert(Lsn(125), SpaceEncodeEffects::derivations(true))
                    .unwrap(),
                ..original
            },
            SpaceEncodeReceipt {
                ingested_at: 4_249,
                ..original
            },
            SpaceEncodeReceipt {
                session_id: SessionId::from(92),
                ..original
            },
            SpaceEncodeReceipt {
                kind: MemoryKind::Semantic,
                ..original
            },
            SpaceEncodeReceipt {
                salience_bits: 0.6f32.to_bits(),
                ..original
            },
            SpaceEncodeReceipt {
                embedding_model_fp: [8; 16],
                ..original
            },
            SpaceEncodeReceipt {
                outcome: ReceiptOutcome::insert(
                    original.lsn(),
                    SpaceEncodeEffects::derivations(false),
                )
                .unwrap(),
                ..original
            },
        ] {
            assert!(matches!(insert(&conflict), Err(Error::Conflict)));
        }
        assert_eq!(insert(&original).unwrap(), ExactRepeat);
        txn.commit().unwrap();

        assert_eq!(lookup(&db, original).unwrap(), Some(original));
        let txn = db.begin_read().unwrap();
        assert_eq!(txn.open_table(RECEIPTS).unwrap().len().unwrap(), 1);
    }

    #[test]
    fn abort_keeps_the_receipt_and_its_table_absent() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let receipt = receipt(identity(1, 2, 3), 5, 123);
        let txn = db.begin_write().unwrap();
        assert_eq!(
            insert_space_encode_receipt(&txn, receipt.identity(), receipt.namespace(), &receipt)
                .unwrap(),
            Inserted,
        );
        txn.abort().unwrap();

        assert_eq!(lookup(&db, receipt).unwrap(), None);
        let txn = db.begin_read().unwrap();
        assert!(matches!(
            txn.open_table(RECEIPTS),
            Err(redb::TableError::TableDoesNotExist(_))
        ));
    }

    #[test]
    fn same_request_is_independent_in_sibling_and_recreated_space_files() {
        let root = tempfile::tempdir().unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        let sibling = receipt(identity(1, 4, 3), 6, 124);
        let recreated = receipt(identity(1, 2, 5), 7, 125);
        assert_eq!(original.request_id(), sibling.request_id());
        assert_eq!(original.request_id(), recreated.request_id());

        let files = [
            ("original.redb", original),
            ("sibling.redb", sibling),
            ("recreated.redb", recreated),
        ];
        for (name, receipt) in files {
            let db = Database::create(root.path().join(name)).unwrap();
            persist(&db, &receipt);
        }
        for (name, receipt) in files {
            let db = Database::open(root.path().join(name)).unwrap();
            assert_eq!(lookup(&db, receipt).unwrap(), Some(receipt));
        }
    }

    #[test]
    fn foreign_identity_and_local_namespace_are_refused_before_reusing_evidence() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let original = receipt(identity(1, 2, 3), 5, 123);
        let other_generation = receipt(identity(1, 2, 4), 5, 123);
        let other_namespace = receipt(identity(9, 2, 3), 5, 123);
        let txn = db.begin_write().unwrap();
        for foreign in [other_generation, other_namespace] {
            assert!(matches!(
                insert_space_encode_receipt(
                    &txn,
                    original.identity(),
                    original.namespace(),
                    &foreign
                ),
                Err(Error::WrongOwner),
            ));
        }
        txn.commit().unwrap();
        assert_eq!(lookup(&db, original).unwrap(), None);

        persist(&db, &original);
        for foreign in [other_generation, other_namespace] {
            assert!(matches!(lookup(&db, foreign), Err(Error::WrongOwner)));
            let txn = db.begin_write().unwrap();
            // Even a receipt matching the requested owner cannot replace
            // an existing row that names a different owner.
            assert!(matches!(
                insert_space_encode_receipt(
                    &txn,
                    foreign.identity(),
                    foreign.namespace(),
                    &foreign
                ),
                Err(Error::WrongOwner),
            ));
            txn.commit().unwrap();
        }
        assert!(matches!(
            read_space_encode_receipt(
                &db.begin_read().unwrap(),
                original.identity(),
                NamespaceId::from(18),
                original.request_id(),
            ),
            Err(Error::WrongOwner),
        ));
        assert_eq!(lookup(&db, original).unwrap(), Some(original));
    }

    #[test]
    fn malformed_receipt_or_mismatched_key_is_never_overwritten() {
        let root = tempfile::tempdir().unwrap();
        let db = Database::create(root.path().join("records.redb")).unwrap();
        let valid = receipt(identity(1, 2, 3), 5, 123);
        let good = valid.encode();
        let key: [u8; 16] = valid.request_id().into();
        let mut trailing = good.to_vec();
        trailing.push(0);
        let mut wrong_tag = good;
        wrong_tag[0] ^= 1;
        let mut nil_generation = good;
        nil_generation[GENERATION].fill(0);
        let mut wrong_key = good;
        wrong_key[REQUEST_ID].fill(45);

        for (bad, mismatched_key) in [
            (&good[..ENCODED_LENGTH - 1], false),
            (trailing.as_slice(), false),
            (wrong_tag.as_slice(), false),
            (nil_generation.as_slice(), false),
            (wrong_key.as_slice(), true),
        ] {
            let txn = db.begin_write().unwrap();
            txn.open_table(RECEIPTS).unwrap().insert(&key, bad).unwrap();
            txn.commit().unwrap();

            let check = |error| {
                if mismatched_key {
                    assert!(matches!(error, Error::RequestKeyMismatch));
                } else {
                    assert!(matches!(error, Error::InvalidEncoding));
                }
            };
            check(lookup(&db, valid).unwrap_err());
            let txn = db.begin_write().unwrap();
            check(
                insert_space_encode_receipt(&txn, valid.identity(), valid.namespace(), &valid)
                    .unwrap_err(),
            );
            txn.commit().unwrap();
            let txn = db.begin_read().unwrap();
            let table = txn.open_table(RECEIPTS).unwrap();
            assert_eq!(table.get(&key).unwrap().unwrap().value(), bad);
        }
    }

    #[test]
    fn invalid_committed_facts_are_refused() {
        let original = receipt(identity(1, 2, 3), 5, 123);
        let build = |namespace, digest, lsn, memory_id| {
            SpaceEncodeReceipt {
                namespace,
                request_digest: digest,
                outcome: ReceiptOutcome::insert(lsn, SpaceEncodeEffects::derivations(true))?,
                memory_id,
                ..original
            }
            .checked()
        };
        let namespace = original.namespace();
        let digest = *original.request_digest();
        let lsn = original.lsn();
        let memory = original.memory_id();
        assert!(matches!(
            build(NamespaceId::SYSTEM, digest, lsn, memory),
            Err(Error::SystemNamespace)
        ));
        assert!(matches!(
            build(namespace, digest, lsn, MemoryId::pack(18, 5, 1)),
            Err(Error::MemoryNamespaceMismatch)
        ));
        for invalid in [
            MemoryId::pack(17, 5, 0),
            MemoryId::from_raw(memory.raw() | 1),
        ] {
            assert!(matches!(
                build(namespace, digest, lsn, invalid),
                Err(Error::InvalidMemoryId)
            ));
        }
        assert!(matches!(
            build(namespace, [0; 32], lsn, memory),
            Err(Error::MissingRequestDigest)
        ));
        assert!(matches!(
            build(namespace, digest, Lsn::ZERO, memory),
            Err(Error::MissingLsn)
        ));
    }

    #[cfg(target_os = "linux")]
    mod replay {
        use super::*;
        use crate::space_derivation::{admit_memory_write, memory_obligation};
        use crate::space_settlement::{
            apply_transition, initialize_settlement, FailureCause, OperationKey, ProgressChange,
            Stage, Transition,
        };
        use SpaceEncodeStage::{AutoEdge, Embedding, Extractor, TemporalEdge};

        fn root() -> WriteKey {
            WriteKey::new(1, 0)
        }

        struct Written {
            db: Database,
            receipt: SpaceEncodeReceipt,
            next_operation: u64,
        }

        impl Written {
            /// One committed ENCODE whose write queued extraction and both link stages.
            fn new() -> Self {
                Self::admitted(false)
            }

            /// One committed ENCODE whose write also queued the memory's embedding.
            fn embedded_later() -> Self {
                Self::admitted(true)
            }

            fn admitted(embedding: bool) -> Self {
                let db = Database::builder()
                    .create_with_backend(redb::backends::InMemoryBackend::new())
                    .unwrap();
                let receipt = receipt(identity(1, 2, 3), 5, root().lsn());
                let txn = db.begin_write().unwrap();
                initialize_settlement(&txn).unwrap();
                admit_memory_write(
                    &txn,
                    receipt.memory_id(),
                    Lsn(root().lsn()),
                    0,
                    10,
                    embedding,
                )
                .unwrap();
                txn.commit().unwrap();
                Self {
                    db,
                    receipt,
                    next_operation: root().lsn() + 1,
                }
            }

            fn apply(&mut self, change: ProgressChange) {
                let txn = self.db.begin_write().unwrap();
                let operation = WriteKey::new(self.next_operation, 0);
                self.next_operation += 1;
                apply_transition(
                    &txn,
                    Transition::new(OperationKey::wal_member(operation), root(), change),
                )
                .unwrap();
                txn.commit().unwrap();
            }

            fn complete(&mut self, stage: Stage) {
                let obligation = memory_obligation(root(), self.receipt.memory_id(), stage);
                self.apply(ProgressChange::Start(obligation));
                self.apply(ProgressChange::Complete {
                    obligation,
                    count: 0,
                    extracted: None,
                    successors: Vec::new(),
                });
            }

            fn fail(&mut self, stage: Stage) {
                let obligation = memory_obligation(root(), self.receipt.memory_id(), stage);
                self.apply(ProgressChange::Start(obligation));
                self.apply(ProgressChange::Fail {
                    obligation,
                    cause: FailureCause::PermanentProviderFailure,
                });
            }

            fn replay(&self) -> SpaceEncodeReplay {
                SpaceEncodeReplay::read(&self.db.begin_read().unwrap(), self.receipt).unwrap()
            }

            /// Another request's content hit on the written memory, answered
            /// in the binding transaction; a repeat of that request reads the
            /// same stages from a snapshot.
            fn content_hit(&self) -> Vec<SpaceEncodeStage> {
                let hit = content_receipt(self.receipt);
                let txn = self.db.begin_write().unwrap();
                let bound = SpaceEncodeReplay::read_in_txn(&txn, hit).unwrap();
                txn.abort().unwrap();
                let repeated =
                    SpaceEncodeReplay::read(&self.db.begin_read().unwrap(), hit).unwrap();
                assert_eq!(bound, repeated);
                assert_eq!(*bound.receipt(), hit);
                bound.outstanding_stages().to_vec()
            }
        }

        #[test]
        fn a_content_hit_while_the_matched_memory_derives_lists_exactly_its_outstanding_stages() {
            let mut written = Written::new();
            assert_eq!(written.content_hit(), [AutoEdge, TemporalEdge, Extractor]);
            written.complete(Stage::AutoEdges);
            assert_eq!(written.content_hit(), [TemporalEdge, Extractor]);
            written.complete(Stage::Extraction);
            assert_eq!(written.content_hit(), [TemporalEdge]);
        }

        #[test]
        fn a_content_hit_lists_the_matched_memory_embedding_only_while_its_write_awaits_it() {
            let mut written = Written::embedded_later();
            assert_eq!(
                written.content_hit(),
                [Embedding, AutoEdge, TemporalEdge, Extractor]
            );
            written.complete(Stage::Embedding);
            assert_eq!(written.content_hit(), [AutoEdge, TemporalEdge, Extractor]);
        }

        #[test]
        fn a_content_hit_after_the_matched_memory_settled_lists_no_stages() {
            let mut written = Written::new();
            for stage in [Stage::Extraction, Stage::AutoEdges, Stage::TemporalEdges] {
                written.complete(stage);
            }
            assert!(written.content_hit().is_empty());
        }

        #[test]
        fn a_content_hit_on_a_halted_memory_leaves_the_failed_stage_out() {
            let mut written = Written::new();
            written.fail(Stage::Extraction);
            assert_eq!(written.content_hit(), [AutoEdge, TemporalEdge]);
            written.complete(Stage::AutoEdges);
            written.complete(Stage::TemporalEdges);
            let txn = written.db.begin_read().unwrap();
            let pipeline = read_pipeline(&txn, root()).unwrap().unwrap();
            assert!(pipeline.halted());
            assert!(written.content_hit().is_empty());
        }

        #[test]
        fn a_replay_while_derivation_runs_lists_exactly_the_outstanding_stages() {
            let mut written = Written::new();
            assert_eq!(
                written.replay().outstanding_stages(),
                [AutoEdge, TemporalEdge, Extractor]
            );
            written.complete(Stage::AutoEdges);
            assert_eq!(
                written.replay().outstanding_stages(),
                [TemporalEdge, Extractor]
            );
            written.complete(Stage::Extraction);
            assert_eq!(written.replay().outstanding_stages(), [TemporalEdge]);
        }

        #[test]
        fn a_replay_after_the_write_settled_lists_no_stages_and_keeps_the_receipt() {
            let mut written = Written::new();
            for stage in [Stage::Extraction, Stage::AutoEdges, Stage::TemporalEdges] {
                written.complete(stage);
            }
            let replay = written.replay();
            assert!(replay.outstanding_stages().is_empty());
            assert_eq!(*replay.receipt(), written.receipt);
        }

        #[test]
        fn a_failed_stage_is_not_pending_while_its_independent_stages_still_are() {
            let mut written = Written::new();
            written.fail(Stage::Extraction);
            assert_eq!(
                written.replay().outstanding_stages(),
                [AutoEdge, TemporalEdge]
            );
            written.complete(Stage::AutoEdges);
            written.complete(Stage::TemporalEdges);
            assert!(written.replay().outstanding_stages().is_empty());
        }
    }

    #[test]
    fn compose_refusals_are_counted_by_the_cause_their_detail_records() {
        use brain_core::nodes::assertion_derivation::{
            RefusalDetail, RefusedLink, RefusedRole, RefusedWords,
        };
        use brain_core::nodes::{ReferenceLabel, StructuralSlot};

        let role = |path: &str, label, words: &str, cause| {
            ComposeRefusal::unresolved(
                path.parse().unwrap(),
                RefusalDetail::Role(RefusedRole::new(
                    RefusedWords::new("report"),
                    StructuralSlot::Subject,
                    label,
                    RefusedWords::new(words),
                    cause,
                )),
            )
        };
        let link = |cause| {
            ComposeRefusal::unresolved(
                "facts[0].links".parse().unwrap(),
                RefusalDetail::Link(RefusedLink::new(None, cause)),
            )
        };
        let refusals = [
            // Clinical note: a named role cited nowhere, twice.
            role(
                "facts[0].roles[0]",
                ReferenceLabel::Named,
                "Ilse Varga",
                DesignationFailure::Uncited,
            ),
            role(
                "facts[1].roles[0]",
                ReferenceLabel::Named,
                "Ilse Varga",
                DesignationFailure::Uncited,
            ),
            // Retail chat: a description cited nowhere in the memory.
            role(
                "facts[3].roles[0]",
                ReferenceLabel::Described,
                "la cliente épuisée",
                DesignationFailure::Uncited,
            ),
            link(LinkFailure::NoWindowFact),
            link(LinkFailure::NoPriorFact),
            link(LinkFailure::NoPriorFact),
            ComposeRefusal::new(
                ComposeReason::QuoteNotFound,
                "facts[6].quote".parse().unwrap(),
            ),
        ];
        let mut counts = RefusalCauseCounts::default();
        for refusal in &refusals {
            counts.record(refusal);
        }
        assert_eq!(
            counts,
            RefusalCauseCounts {
                uncited: 3,
                no_window_fact: 1,
                no_prior_fact: 2,
            }
        );
    }

    #[test]
    fn opened_roles_are_counted_by_the_kind_of_key_their_referent_waits_under() {
        use brain_core::nodes::assertion_derivation::{
            PlacementFailure, RefusedWords, RoleOpening,
        };
        use brain_core::nodes::{ReferenceLabel, StructuralSlot};

        let opened = |ordinal, label, key, words: Option<&str>, cause| OpenedRole {
            ordinal,
            opening: RoleOpening::new(
                "facts[0].roles[0]".parse().unwrap(),
                StructuralSlot::Subject,
                label,
                key,
                words.and_then(RefusedWords::new),
                cause,
            ),
        };
        let roles = [
            // Ops log "the standby generator tripped", no identity declared.
            opened(
                0,
                ReferenceLabel::Described,
                Some(ReferentKeyKind::Description),
                Some("standby generator"),
                PlacementFailure::NoIdentity,
            ),
            // Court record "the presiding judge recused".
            opened(
                1,
                ReferenceLabel::Described,
                Some(ReferentKeyKind::Description),
                Some("presiding judge"),
                PlacementFailure::NoIdentity,
            ),
            // Lab note naming "Neria Lopez", whom the context contradicts.
            opened(
                2,
                ReferenceLabel::Named,
                Some(ReferentKeyKind::Name),
                Some("Neria Lopez"),
                PlacementFailure::Contradicted,
            ),
            // Chat "They are so cute", kept as its words; and a wordless role.
            opened(
                3,
                ReferenceLabel::ProForm,
                None,
                Some("They"),
                PlacementFailure::NoReferent,
            ),
            opened(
                4,
                ReferenceLabel::ProForm,
                None,
                None,
                PlacementFailure::NoMembers,
            ),
        ];
        let mut counts = OpenedKeyCounts::default();
        for role in &roles {
            counts.record(role);
        }
        assert_eq!(
            counts,
            OpenedKeyCounts {
                name: 1,
                description: 2,
                words: 2,
            }
        );
    }
}

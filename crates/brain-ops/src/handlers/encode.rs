//! ENCODE handler — the write router.
//!
//! ENCODE expresses *intent*: the text to remember, where it belongs,
//! and when its content happened. The mechanical decisions — memory
//! `kind`, `salience`, whether the write deduplicates, and which edges
//! get wired — are decided here, server-side, not by the client. The
//! wire `EncodeRequest` does not carry them.
//!
//! Without `txn_id`: validate + dedup check + embed + reserve id +
//! build a single-phase Write (UpsertMemory) and submit.
//! With `txn_id`: validate + embed + reserve a `MemoryId`, push to
//! the buffer, return a preview response. Writes happen at TXN_COMMIT.

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId, SpaceId};
use brain_core::{SubjectId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject};
use brain_metadata::{ContentHitRequest, SpaceEncodeReceipt, SpaceEncodeReceiptError};
use brain_protocol::envelope::request::EncodeRequest;
use brain_protocol::envelope::response::EncodeResponse;
use brain_protocol::{StageKind, WaitMode};
use brain_storage::SpaceIdentity;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::txn::BufferedEncode;
use crate::write::{Phase, Write, WriteId};
use crate::RequestCaller;

/// Router-owned memory kind for an ENCODE. A real classifier is future
/// work; until then every text encode files as Episodic.
const DEFAULT_KIND: MemoryKind = MemoryKind::Episodic;

/// Router-owned salience floor for an ENCODE. The client supplies no
/// hint; the write router decides it.
const DEFAULT_SALIENCE: f32 = 0.5;

fn require_llm_for_encode(
    resolver: &dyn brain_llm::LlmCredentialResolver,
    namespace: &str,
) -> Result<(), OpError> {
    if resolver.can_serve(namespace, None) == Some(false) {
        return Err(OpError::LlmCredentialMissing {
            namespace: namespace.to_owned(),
            detail: resolver.missing_reason(namespace),
        });
    }
    Ok(())
}

fn validate_encode_request(
    request: &EncodeRequest,
    context: &brain_planner::PlannerContext,
) -> Result<(), OpError> {
    brain_planner::validate_text(&request.text)?;
    brain_planner::cost::check_budget(brain_planner::cost::cost_encode(false, 0), context)?;
    Ok(())
}

/// An owned ENCODE authorized for the effective caller's named space.
pub struct ValidatedNativeEncode {
    request: EncodeRequest,
    namespace_name: String,
    space: SpaceId,
    candidate_subject: Option<SubjectId>,
    tier: TrustTier,
}

impl ValidatedNativeEncode {
    pub fn new(
        request: EncodeRequest,
        caller: &RequestCaller,
        context: &brain_planner::PlannerContext,
    ) -> Result<Self, OpError> {
        caller.require(brain_metadata::api_keys::bits::ENCODE, "ENCODE")?;
        if caller.space_id == SpaceId::NIL || caller.namespace.is_empty() {
            return Err(OpError::Unauthorized(
                "ENCODE requires an authenticated namespace and space".into(),
            ));
        }
        validate_encode_request(&request, context)?;
        Ok(Self {
            request,
            namespace_name: caller.namespace.clone(),
            space: caller.space_id,
            candidate_subject: caller.mention_subject(),
            tier: caller.trust_tier(),
        })
    }

    pub fn namespace_name(&self) -> &str {
        &self.namespace_name
    }

    pub fn space_id(&self) -> SpaceId {
        self.space
    }

    /// Select the serving dispatcher for the authorized, resolved scope.
    pub async fn select(
        self,
        ctx: &OpsContext,
        namespace: NamespaceId,
        identity: SpaceIdentity,
    ) -> Result<PreparedNativeEncode, OpError> {
        if let Some(resolver) = ctx.llm_credential_resolver.clone() {
            let namespace = self.namespace_name.clone();
            glommio::executor()
                .spawn_blocking(move || require_llm_for_encode(resolver.as_ref(), &namespace))
                .await?;
        }
        let dispatcher = crate::handlers::embed_credential::embedder_for_reactor_safe(
            ctx,
            &self.namespace_name,
            self.space.into(),
        )
        .await?;
        self.prepare(namespace, identity, dispatcher)
    }

    /// Bind the request to the generation and dispatcher selected by its serving owner.
    pub fn prepare(
        self,
        namespace: NamespaceId,
        identity: SpaceIdentity,
        dispatcher: Arc<dyn Dispatcher>,
    ) -> Result<PreparedNativeEncode, OpError> {
        if namespace.is_system() || identity.space() != self.space {
            return Err(OpError::Unauthorized(
                "ENCODE requires the authenticated namespace and selected space".into(),
            ));
        }
        let subject = MemorySubject::for_scope(namespace, self.space, self.candidate_subject)
            .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
        let embedding_model_fp = dispatcher.fingerprint();
        let request_digest = encode_request_hash(
            &self.request,
            embedding_model_fp,
            self.space,
            subject,
            self.tier,
        );
        let content_hash = (!self.request.allow_duplicates)
            .then(|| *blake3::hash(self.request.text.as_bytes()).as_bytes());
        Ok(PreparedNativeEncode {
            request: self.request,
            identity,
            namespace,
            subject,
            tier: self.tier,
            dispatcher,
            embedding_model_fp,
            request_digest,
            content_hash,
        })
    }
}

/// Exact request facts retained through preflight, embedding and write assembly.
pub struct PreparedNativeEncode {
    request: EncodeRequest,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    subject: Option<MemorySubject>,
    tier: TrustTier,
    dispatcher: Arc<dyn Dispatcher>,
    embedding_model_fp: [u8; 16],
    request_digest: [u8; 32],
    content_hash: Option<[u8; 32]>,
}

impl PreparedNativeEncode {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn request_id(&self) -> RequestId {
        RequestId::from(self.request.request_id)
    }

    pub fn request_digest(&self) -> &[u8; 32] {
        &self.request_digest
    }

    pub fn subject(&self) -> Option<MemorySubject> {
        self.subject
    }

    pub fn tier(&self) -> TrustTier {
        self.tier
    }

    pub fn session_id(&self) -> SessionId {
        SessionId::from(self.request.session_id)
    }

    pub fn content_hash(&self) -> Option<[u8; 32]> {
        self.content_hash
    }

    pub fn deduplicate(&self) -> bool {
        self.content_hash.is_some()
    }

    pub fn wait(&self) -> WaitMode {
        self.request.wait
    }

    pub fn txn_id(&self) -> Option<[u8; 16]> {
        self.request.txn_id
    }

    pub fn embedding_model_fp(&self) -> [u8; 16] {
        self.embedding_model_fp
    }

    pub fn content_hit_request(
        &self,
    ) -> Result<Option<ContentHitRequest>, SpaceEncodeReceiptError> {
        self.content_hash
            .map(|content_hash| {
                ContentHitRequest::new(
                    self.identity,
                    self.namespace,
                    self.request_id(),
                    self.request_digest,
                    content_hash,
                    SessionId::from(self.request.session_id),
                    self.subject,
                )
            })
            .transpose()
    }

    pub async fn embed(&self) -> Result<[f32; VECTOR_DIM], OpError> {
        crate::embedding::embed_batched_reactor_safe(&self.dispatcher, &self.request.text)
            .await
            .map_err(|error| OpError::ExecError(brain_planner::ExecError::EmbedFailed(error)))
    }

    /// Assemble a single write using the ID reserved by the owning generation.
    pub fn into_write(
        self,
        memory_id: MemoryId,
        vector: [f32; VECTOR_DIM],
        created_at_unix_nanos: u64,
    ) -> Result<Write, OpError> {
        if memory_id.namespace() != self.namespace
            || memory_id.version() == 0
            || memory_id.reserved() != 0
        {
            return Err(OpError::Internal(
                "allocated memory ID does not belong to the prepared ENCODE".into(),
            ));
        }
        let space = self.identity.space();
        let write_id = WriteId::from_request(self.request_id(), space);
        let deduplicate = self.deduplicate();
        let phase = Phase::UpsertMemory {
            id: memory_id,
            text: self.request.text,
            vector: Box::new(vector),
            kind: DEFAULT_KIND,
            salience: Salience::new(DEFAULT_SALIENCE),
            session_id: SessionId::from(self.request.session_id),
            subject: self.subject,
            tier: self.tier,
            created_at_unix_nanos,
            occurred_at_unix_nanos: self.request.occurred_at_unix_nanos,
            arena_slot: memory_id.slot(),
            embedding_model_fp: self.embedding_model_fp,
            content_hash: self.content_hash,
            deduplicate,
        };
        Ok(Write::single(write_id, space, phase)
            .with_namespace(self.namespace)
            .with_request_hash(self.request_digest))
    }

    /// Consume the prepared native request into the transaction's bounded
    /// ENCODE value. Keeping this construction beside `into_write` ensures
    /// standalone and buffered writes retain the same validated facts.
    pub fn into_buffered_encode(
        self,
        memory_id: MemoryId,
        vector: [f32; VECTOR_DIM],
        created_at_unix_nanos: u64,
    ) -> Result<BufferedEncode, OpError> {
        if memory_id.namespace() != self.namespace
            || memory_id.version() == 0
            || memory_id.reserved() != 0
        {
            return Err(OpError::Internal(
                "allocated memory ID does not belong to the prepared ENCODE".into(),
            ));
        }
        let text_size = u32::try_from(self.request.text.len()).map_err(|_| {
            OpError::InvalidRequest("ENCODE text length exceeds metadata capacity".into())
        })?;
        let space_id = self.identity.space();
        let session_id = SessionId::from(self.request.session_id);
        let metadata = MemoryMetadata::new_active(
            memory_id,
            self.namespace,
            space_id,
            session_id,
            memory_id.slot(),
            memory_id.version(),
            self.subject,
            self.tier,
            DEFAULT_KIND,
            self.embedding_model_fp,
            DEFAULT_SALIENCE,
            text_size,
            created_at_unix_nanos,
        )
        .with_occurred_at(self.request.occurred_at_unix_nanos);

        Ok(BufferedEncode {
            memory_id,
            metadata,
            text: self.request.text,
            vector,
            edges: Vec::new(),
            kind: DEFAULT_KIND,
            session_id,
            salience_initial: DEFAULT_SALIENCE,
            fingerprint: self.embedding_model_fp,
            request_id: self.request.request_id,
            request_hash: self.request_digest,
            created_at_unix_nanos,
            occurred_at_unix_nanos: self.request.occurred_at_unix_nanos,
            space_id,
            subject: self.subject,
            tier: self.tier,
        })
    }
}

/// Project the immutable acknowledgment for a committed exact-space request.
pub fn encode_ack(receipt: &SpaceEncodeReceipt) -> EncodeResponse {
    use brain_storage::wal::payload::SpaceEncodeStage;
    EncodeResponse {
        memory_id: receipt.memory_id().raw(),
        was_deduplicated: receipt.was_deduplicated(),
        salience: receipt.salience(),
        auto_edges_added: 0,
        lsn: receipt.lsn().raw(),
        space_id: receipt.identity().space().into(),
        session_id: receipt.session_id().raw(),
        kind: receipt.kind().into(),
        created_at_unix_nanos: receipt.operation_time_unix_nanos(),
        edges_out_count: 0,
        embedding_model_fp: receipt.embedding_model_fp(),
        pending_stages: receipt
            .queued_stages()
            .map(|stage| match stage {
                SpaceEncodeStage::Extractor => StageKind::Extractor,
                SpaceEncodeStage::AutoEdge => StageKind::AutoEdge,
                SpaceEncodeStage::TemporalEdge => StageKind::TemporalEdge,
            })
            .collect(),
        has_active_schema: receipt.has_active_schema(),
        trace: None,
    }
}

/// Digest of the stored operation, including its effective write identity.
/// Request IDs identify retries. Completion wait and transaction IDs affect
/// delivery and buffering without changing the stored operation.
fn encode_request_hash(
    req: &EncodeRequest,
    embedding_model_fp: [u8; 16],
    space: brain_core::SpaceId,
    subject: Option<brain_metadata::tables::memory::MemorySubject>,
    tier: brain_core::TrustTier,
) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(b"brain.encode.operation\0");
    hash.update(&(req.text.len() as u64).to_be_bytes());
    hash.update(req.text.as_bytes());
    hash.update(&req.session_id.to_be_bytes());
    hash.update(space.0.as_bytes());
    hash.update(&embedding_model_fp);
    hash.update(&[
        DEFAULT_KIND as u8,
        tier as u8,
        u8::from(req.allow_duplicates),
    ]);
    hash.update(&DEFAULT_SALIENCE.to_bits().to_be_bytes());
    match subject {
        Some(subject) => {
            hash.update(&[1]);
            hash.update(&subject.to_bytes());
        }
        None => {
            hash.update(&[0]);
        }
    }
    match req.occurred_at_unix_nanos {
        Some(time) => {
            hash.update(&[1]);
            hash.update(&time.to_be_bytes());
        }
        None => {
            hash.update(&[0]);
        }
    }
    *hash.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableTable;

    fn digest_request() -> EncodeRequest {
        EncodeRequest {
            text: "first observation".into(),
            session_id: 7,
            request_id: [1; 16],
            txn_id: None,
            occurred_at_unix_nanos: None,
            act_as: None,
            wait: brain_protocol::ops::memory::WaitMode::Ack,
            allow_duplicates: false,
        }
    }

    fn native_encode_caller(space: SpaceId, permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(space, [1; 16], [2; 16], "tenant".into(), permissions)
    }

    fn native_encode_identity(space: SpaceId) -> SpaceIdentity {
        SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([5; 16]),
            space,
            uuid::Uuid::from_bytes([6; 16]),
        )
        .unwrap()
    }

    #[test]
    fn space_ack_promises_every_derivation_stage() {
        use brain_storage::wal::payload::{EncodePayload, SpaceEncodePayload};

        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let namespace = NamespaceId::from(17);
        let memory_id = MemoryId::pack(namespace.raw(), 3, 1);
        let body = EncodePayload {
            memory_id,
            request_id: RequestId::from([9; 16]),
            space_id: space,
            namespace_id: namespace,
            session_id: SessionId::from(41),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [3; 16],
            sealed_text: vec![1; 48],
            text_len: 5,
            sealed_vector: vec![],
            vector_dims: 0,
            edges: vec![],
            request_hash: [4; 32],
            response_payload: vec![],
            deduplicate: false,
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 1_000,
            subject: None,
            tier: 1,
        };
        let record = SpaceEncodePayload::new(identity, RequestId::from([8; 16]), body).unwrap();
        let receipt = SpaceEncodeReceipt::from_payload(
            namespace,
            brain_storage::wal::Lsn(12),
            &SpaceEncodePayload::decode(&record.encode_to_bytes()).unwrap(),
        )
        .unwrap();
        let ack = encode_ack(&receipt);
        assert_eq!(
            ack.pending_stages,
            [
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor
            ]
        );
        assert_eq!(ack.memory_id, memory_id.raw());
        assert_eq!(ack.lsn, 12);
        assert!(!ack.was_deduplicated);
    }

    #[test]
    fn native_encode_prepared_request_authorizes_before_text_validation() {
        use brain_metadata::api_keys::bits::{ENCODE, RECALL};

        let mut request = digest_request();
        request.text.clear();
        let context = brain_planner::PlannerContext::default();
        let space = SpaceId::from([7; 16]);
        let mut unbound_namespace = native_encode_caller(space, ENCODE);
        unbound_namespace.namespace.clear();
        for caller in [
            native_encode_caller(space, RECALL),
            native_encode_caller(SpaceId::NIL, ENCODE),
            unbound_namespace,
        ] {
            assert!(matches!(
                ValidatedNativeEncode::new(request.clone(), &caller, &context),
                Err(OpError::Unauthorized(_))
            ));
        }
        let caller = native_encode_caller(space, ENCODE);
        assert!(matches!(
            ValidatedNativeEncode::new(request, &caller, &context),
            Err(error) if !matches!(error, OpError::Unauthorized(_))
        ));
    }

    #[test]
    fn native_encode_prepared_request_refuses_foreign_scope_and_invalid_allocated_ids() {
        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let namespace = NamespaceId::from(8);
        let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
        let context = brain_planner::PlannerContext::default();
        let selected = Arc::new(PreparationEmbedder([4; 16], Arc::default()));
        let validated = || ValidatedNativeEncode::new(digest_request(), &caller, &context).unwrap();

        assert!(matches!(
            validated().prepare(NamespaceId::SYSTEM, identity, selected.clone()),
            Err(OpError::Unauthorized(_))
        ));
        assert!(matches!(
            validated().prepare(
                namespace,
                native_encode_identity(SpaceId::from([9; 16])),
                selected.clone()
            ),
            Err(OpError::Unauthorized(_))
        ));
        let canonical = MemoryId::pack(namespace.raw(), 1, 1);
        for invalid in [
            MemoryId::pack(namespace.raw() + 1, 1, 1),
            MemoryId::pack(namespace.raw(), 1, 0),
            MemoryId::from_raw(canonical.raw() | 1),
        ] {
            let prepared = validated()
                .prepare(namespace, identity, selected.clone())
                .unwrap();
            assert!(matches!(
                prepared.into_write(invalid, [0.0; VECTOR_DIM], 100),
                Err(OpError::Internal(_))
            ));
        }
    }

    #[test]
    fn native_encode_prepared_request_retains_model_digest_and_owned_text() {
        use std::sync::atomic::Ordering;

        crate::test_support::run_in_glommio(|| async {
            let space = SpaceId::from([7; 16]);
            let identity = native_encode_identity(space);
            let namespace = NamespaceId::from(8);
            let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
            let mut request = digest_request();
            request.text = "écriture originale".into();
            request.occurred_at_unix_nanos = Some(72);
            request.wait = WaitMode::Derived;
            request.txn_id = Some([9; 16]);
            let text_address = request.text.as_ptr() as usize;
            let text_digest = *blake3::hash(request.text.as_bytes()).as_bytes();
            let request_id = RequestId::from(request.request_id);
            let session = SessionId::from(request.session_id);
            let selected_fp = [4; 16];
            let subject =
                MemorySubject::for_scope(namespace, space, caller.mention_subject()).unwrap();
            let digest =
                encode_request_hash(&request, selected_fp, space, subject, caller.trust_tier());
            let calls = Arc::default();
            let selected = Arc::new(PreparationEmbedder(selected_fp, Arc::clone(&calls)));
            let original_dispatcher = Arc::downgrade(&selected);
            let context = brain_planner::PlannerContext::default();
            let validated = ValidatedNativeEncode::new(request, &caller, &context).unwrap();
            assert_eq!(validated.namespace_name(), "tenant");
            assert_eq!(validated.space_id(), space);
            let prepared = validated.prepare(namespace, identity, selected).unwrap();
            assert!(original_dispatcher.upgrade().is_some());
            assert_eq!(prepared.identity(), identity);
            assert_eq!(prepared.namespace(), namespace);
            assert_eq!(prepared.request_id(), request_id);
            assert_eq!(prepared.request_digest(), &digest);
            assert_eq!(prepared.embedding_model_fp(), selected_fp);
            assert_eq!(prepared.txn_id(), Some([9; 16]));
            assert_eq!(prepared.wait(), WaitMode::Derived);
            assert!(prepared.deduplicate());
            assert_eq!(prepared.subject(), subject);
            let hit = prepared.content_hit_request().unwrap().unwrap();
            let vector = prepared.embed().await.unwrap();
            assert_eq!(calls.load(Ordering::Relaxed), 1);
            let memory = MemoryId::pack(namespace.raw(), 19, 7);
            let write = prepared.into_write(memory, vector, 100).unwrap();
            assert_eq!(write.namespace, namespace);
            assert_eq!(write.space_id, space);
            assert_eq!(write.write_id, WriteId::from_request(request_id, space));
            assert_eq!(write.request_hash, Some(digest));
            let expected_hit = ContentHitRequest::new(
                identity,
                namespace,
                request_id,
                write.request_hash.unwrap(),
                text_digest,
                session,
                subject,
            )
            .unwrap();
            assert_eq!(format!("{hit:?}"), format!("{expected_hit:?}"));
            let [Phase::UpsertMemory {
                id,
                text,
                vector: phase_vector,
                kind,
                session_id,
                subject: phase_subject,
                tier,
                created_at_unix_nanos,
                occurred_at_unix_nanos,
                arena_slot,
                embedding_model_fp,
                content_hash,
                deduplicate,
                ..
            }] = write.phases.as_slice()
            else {
                panic!("expected one memory upsert");
            };
            assert_eq!(*id, memory);
            assert_eq!(text, "écriture originale");
            assert_eq!(text.as_ptr() as usize, text_address);
            assert_eq!(phase_vector.as_ref(), &vector);
            assert_eq!(*kind, DEFAULT_KIND);
            assert_eq!(*session_id, session);
            assert_eq!(*phase_subject, subject);
            assert_eq!(*tier, TrustTier::Asserted);
            assert_eq!(*created_at_unix_nanos, 100);
            assert_eq!(*occurred_at_unix_nanos, Some(72));
            assert_eq!(*arena_slot, memory.slot());
            assert_eq!(*embedding_model_fp, selected_fp);
            assert_eq!(*content_hash, Some(text_digest));
            assert!(*deduplicate);
        });
    }

    #[test]
    fn native_txn_encode_buffer_value() {
        let namespace = NamespaceId::from(8);
        let space = SpaceId::from([7; 16]);
        let identity = native_encode_identity(space);
        let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE);
        let mut request = digest_request();
        request.text = "buffered exact-space text".into();
        request.occurred_at_unix_nanos = Some(72);
        request.txn_id = Some([9; 16]);
        let selected_fp = [4; 16];
        let subject = MemorySubject::for_scope(namespace, space, caller.mention_subject()).unwrap();
        let request_hash =
            encode_request_hash(&request, selected_fp, space, subject, caller.trust_tier());
        let prepared = ValidatedNativeEncode::new(
            request.clone(),
            &caller,
            &brain_planner::PlannerContext::default(),
        )
        .unwrap()
        .prepare(
            namespace,
            identity,
            Arc::new(PreparationEmbedder(selected_fp, Arc::default())),
        )
        .unwrap();
        let memory_id = MemoryId::pack(namespace.raw(), 19, 7);
        let vector = [0.25; VECTOR_DIM];
        let buffered = prepared
            .into_buffered_encode(memory_id, vector, 100)
            .unwrap();

        assert_eq!(buffered.memory_id, memory_id);
        assert_eq!(buffered.text, request.text);
        assert_eq!(buffered.vector, vector);
        assert_eq!(buffered.session_id, SessionId::from(request.session_id));
        assert_eq!(buffered.request_id, request.request_id);
        assert_eq!(buffered.request_hash, request_hash);
        assert_eq!(buffered.created_at_unix_nanos, 100);
        assert_eq!(buffered.occurred_at_unix_nanos, Some(72));
        assert_eq!(buffered.space_id, space);
        assert_eq!(buffered.subject, subject);
        assert_eq!(buffered.tier, caller.trust_tier());
        assert_eq!(buffered.fingerprint, selected_fp);
        assert_eq!(buffered.metadata.memory_id_bytes, memory_id.to_be_bytes());
        assert_eq!(buffered.metadata.namespace_id, namespace.raw());
        let space_bytes: [u8; 16] = space.into();
        assert_eq!(buffered.metadata.space_id_bytes, space_bytes);
        assert_eq!(buffered.metadata.session_id, request.session_id);
        assert_eq!(buffered.metadata.slot_id, memory_id.slot());
        assert_eq!(buffered.metadata.slot_version, memory_id.version());
        assert_eq!(
            buffered.metadata.subject_bytes,
            subject.map(MemorySubject::to_bytes)
        );
        assert_eq!(buffered.metadata.occurred_at_unix_nanos, Some(72));
        assert_eq!(buffered.metadata.text_size, request.text.len() as u32);

        let invalid = MemoryId::pack(namespace.raw() + 1, 19, 7);
        let prepared =
            ValidatedNativeEncode::new(request, &caller, &brain_planner::PlannerContext::default())
                .unwrap()
                .prepare(
                    namespace,
                    identity,
                    Arc::new(PreparationEmbedder(selected_fp, Arc::default())),
                )
                .unwrap();
        assert!(matches!(
            prepared.into_buffered_encode(invalid, vector, 100),
            Err(OpError::Internal(_))
        ));
    }

    #[test]
    fn native_encode_prepared_request_uses_effective_subject_and_opt_out() {
        let namespace = NamespaceId::from(8);
        let ordinary = SpaceId::from([7; 16]);
        let knowledge = SpaceId::from(brain_metadata::knowledge_space(namespace.raw()));
        let actor = SubjectId::from_bytes([4; 16]);
        let context = brain_planner::PlannerContext::default();
        let selected = Arc::new(PreparationEmbedder([4; 16], Arc::default()));

        for (space, effective_subject) in [(ordinary, Some(actor)), (knowledge, None)] {
            let caller = native_encode_caller(space, brain_metadata::api_keys::bits::ENCODE)
                .delegated(Some(actor));
            let mut request = digest_request();
            request.allow_duplicates = true;
            let prepared = ValidatedNativeEncode::new(request, &caller, &context)
                .unwrap()
                .prepare(namespace, native_encode_identity(space), selected.clone())
                .unwrap();
            assert_eq!(
                prepared.subject().map(MemorySubject::subject),
                effective_subject
            );
            assert!(!prepared.deduplicate());
            assert!(prepared.content_hit_request().unwrap().is_none());
            let write = prepared
                .into_write(
                    MemoryId::pack(namespace.raw(), 1, 1),
                    [0.0; VECTOR_DIM],
                    100,
                )
                .unwrap();
            assert!(matches!(
                write.phases.as_slice(),
                [Phase::UpsertMemory {
                    subject,
                    tier: TrustTier::Observed,
                    content_hash: None,
                    deduplicate: false,
                    ..
                }] if subject.map(MemorySubject::subject) == effective_subject
            ));
        }
    }

    fn request_digest(request: &EncodeRequest) -> [u8; 32] {
        encode_request_hash(
            request,
            [3; 16],
            brain_core::SpaceId::NIL,
            None,
            brain_core::TrustTier::Observed,
        )
    }

    #[test]
    fn native_encode_request_digest_tracks_each_stored_request_field() {
        let request = digest_request();
        let original = request_digest(&request);
        assert_eq!(original, request_digest(&request));
        let mut changed = request.clone();
        changed.text.push('!');
        assert_ne!(original, request_digest(&changed));
        changed = request.clone();
        changed.session_id += 1;
        assert_ne!(original, request_digest(&changed));
        changed = request.clone();
        changed.allow_duplicates = true;
        assert_ne!(original, request_digest(&changed));
        let mut times = std::collections::HashSet::from([original]);
        for time in [0, 1, u64::MAX] {
            changed = request.clone();
            changed.occurred_at_unix_nanos = Some(time);
            assert!(times.insert(request_digest(&changed)));
        }
        let mut texts = std::collections::HashSet::new();
        for text in ["", "\0", "a", "a\0", "é", "é\0"] {
            changed.text = text.into();
            assert!(texts.insert(request_digest(&changed)));
        }
    }

    #[test]
    fn native_encode_request_digest_binds_effective_scope_subject_tier_and_model() {
        let request = digest_request();
        let original = request_digest(&request);
        let space = brain_core::SpaceId::NIL;
        let tier = brain_core::TrustTier::Observed;
        assert_ne!(
            original,
            encode_request_hash(&request, [4; 16], space, None, tier)
        );
        assert_ne!(
            original,
            encode_request_hash(&request, [3; 16], brain_core::SpaceId::new(), None, tier)
        );
        let mut subjects = std::collections::HashSet::from([original]);
        for value in [1, 2] {
            let subject = brain_metadata::tables::memory::MemorySubject::new(
                brain_core::SubjectId::from_bytes([value; 16]),
            )
            .unwrap();
            assert!(subjects.insert(encode_request_hash(
                &request,
                [3; 16],
                space,
                Some(subject),
                tier
            )));
        }
        let mut tiers = std::collections::HashSet::new();
        for tier in [
            brain_core::TrustTier::Reported,
            brain_core::TrustTier::Observed,
            brain_core::TrustTier::Asserted,
            brain_core::TrustTier::Curated,
        ] {
            assert!(tiers.insert(encode_request_hash(&request, [3; 16], space, None, tier)));
        }
    }

    #[test]
    fn native_encode_request_digest_ignores_retry_and_observer_selection() {
        let request = digest_request();
        let original = request_digest(&request);
        let mut changed = request.clone();
        changed.request_id = [9; 16];
        assert_eq!(original, request_digest(&changed));
        changed.txn_id = Some([8; 16]);
        assert_eq!(original, request_digest(&changed));
        changed.wait = brain_protocol::ops::memory::WaitMode::Derived;
        assert_eq!(original, request_digest(&changed));
    }

    struct PreparationEmbedder([u8; 16], std::sync::Arc<std::sync::atomic::AtomicUsize>);

    impl brain_embed::Dispatcher for PreparationEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.1.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Box::pin(async { Ok([0.0; brain_embed::VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.1
                .fetch_add(texts.len(), std::sync::atomic::Ordering::Relaxed);
            Box::pin(async move { Ok(vec![[0.0; brain_embed::VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            self.0
        }
    }

    struct PreparationResolver {
        resolution: PreparationResolution,
        reactor: std::thread::ThreadId,
        calls: std::sync::Mutex<Vec<(String, [u8; 16])>>,
    }

    enum PreparationResolution {
        Selected(std::sync::Arc<dyn brain_embed::Dispatcher>),
        Missing,
        Fault,
    }

    impl std::fmt::Debug for PreparationResolver {
        fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter
                .debug_struct("PreparationResolver")
                .finish_non_exhaustive()
        }
    }

    impl crate::embed_credential::TenantEmbedderResolver for PreparationResolver {
        fn embedder_for(
            &self,
            namespace: &str,
            space: [u8; 16],
        ) -> Result<
            Option<std::sync::Arc<dyn brain_embed::Dispatcher>>,
            crate::embed_credential::TenantEmbedderResolutionError,
        > {
            assert_ne!(std::thread::current().id(), self.reactor);
            self.calls
                .lock()
                .unwrap()
                .push((namespace.to_owned(), space));
            match &self.resolution {
                PreparationResolution::Selected(dispatcher) => Ok(Some(dispatcher.clone())),
                PreparationResolution::Missing => Ok(None),
                PreparationResolution::Fault => {
                    Err(crate::embed_credential::TenantEmbedderResolutionError::CredentialChanged)
                }
            }
        }
    }

    #[test]
    fn native_encode_prepare_validation_reuses_text_and_budget_rules() {
        let mut request = digest_request();
        let context = brain_planner::PlannerContext::default();
        assert!(validate_encode_request(&request, &context).is_ok());
        for text in ["", " ", "\u{3000}"] {
            request.text = text.into();
            assert!(validate_encode_request(&request, &context).is_err());
        }
        request.text = "x".repeat(brain_planner::MAX_TEXT_BYTES + 1);
        assert!(validate_encode_request(&request, &context).is_err());
        request = digest_request();
        let context = brain_planner::PlannerContext {
            config: brain_planner::PlannerConfig {
                cost_budget_ms: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        assert!(validate_encode_request(&request, &context).is_err());
    }

    #[test]
    fn native_encode_prepare_retains_selected_provider_for_standalone_and_buffered_writes() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let base_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let selected_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let fixture = crate::test_support::keyed_ops_context_for_tests(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                directory.path(),
            );
            let resolver = Arc::new(PreparationResolver {
                resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                    [4; 16],
                    selected_calls.clone(),
                ))),
                reactor: std::thread::current().id(),
                calls: std::sync::Mutex::new(Vec::new()),
            });
            let context = fixture
                .ctx
                .with_tenant_embedder_resolver(Some(resolver.clone()));
            let space = brain_core::SpaceId::new();
            let caller = crate::RequestCaller::from_scope(
                space,
                [1; 16],
                [2; 16],
                "prepare-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let mut request = digest_request();
            let mut invalid = request.clone();
            invalid.text.clear();
            assert!(crate::dispatch::dispatch(
                RequestBody::Encode(invalid),
                caller.clone(),
                &context
            )
            .await
            .is_err());
            let mut invalid = request.clone();
            invalid.txn_id = Some([99; 16]);
            assert!(matches!(
                crate::dispatch::dispatch(RequestBody::Encode(invalid), caller.clone(), &context)
                    .await,
                Err(OpError::TxnNotFound)
            ));
            assert!(resolver.calls.lock().unwrap().is_empty());
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("encode response");
            };
            assert_eq!(response.embedding_model_fp, [4; 16]);
            let original_memory = response.memory_id;
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(repeated) = crate::test_support::single_body(response) else {
                panic!("encode retry response");
            };
            assert_eq!(repeated.memory_id, original_memory);
            assert_eq!(repeated.embedding_model_fp, [4; 16]);
            let txn = [7; 16];
            crate::dispatch::dispatch(
                RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                    txn_id: txn,
                    timeout_seconds: 30,
                    act_as: None,
                }),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            request.request_id = [8; 16];
            request.txn_id = Some(txn);
            let response = crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("buffered response");
            };
            assert_eq!(response.embedding_model_fp, [4; 16]);
            crate::dispatch::dispatch(
                RequestBody::Encode(request.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            context
                .txn_store
                .with_buffer(txn, caller.connection_id, |buffer| {
                    assert_eq!(buffer.ordered_operations().unwrap().len(), 1);
                    let encoded = &buffer.encodes[0];
                    assert_eq!(encoded.fingerprint, [4; 16]);
                    assert_eq!(encoded.metadata.embedding_model_fp, [4; 16]);
                    assert_eq!(
                        encoded.request_hash,
                        encode_request_hash(
                            &request,
                            [4; 16],
                            space,
                            Some(
                                brain_metadata::tables::memory::MemorySubject::new(
                                    brain_core::SubjectId::from_bytes([2; 16])
                                )
                                .unwrap()
                            ),
                            brain_core::TrustTier::Asserted
                        )
                    );
                    Ok(())
                })
                .unwrap();
            assert_eq!(base_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert_eq!(selected_calls.load(std::sync::atomic::Ordering::Relaxed), 2);
            let calls = resolver.calls.lock().unwrap();
            assert_eq!(calls.len(), 4);
            assert!(calls
                .iter()
                .all(|(namespace, selected_space)| namespace == "prepare-tenant"
                    && *selected_space == *space.0.as_bytes()));
        });
    }

    #[test]
    fn native_encode_prepare_applies_absence_policy_and_refuses_resolution_faults() {
        crate::test_support::run_in_glommio(|| async {
            use crate::embed_credential::NoEmbedCredentialPolicy::{
                FallbackToOperator, RefuseWrite,
            };
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::atomic::{AtomicUsize, Ordering};
            use std::sync::Arc;

            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let writer = Arc::new(
                crate::RealWriterHandle::new(stores.clone(), index_writer)
                    .with_wal_sink(sink.clone()),
            );
            let base_calls = Arc::new(AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                index,
                stores,
                writer,
            );
            let context = crate::test_support::ops_context_for_tests(executor, directory.path());
            let space = brain_core::SpaceId::new();
            let caller = crate::RequestCaller::from_scope(
                space,
                [1; 16],
                [2; 16],
                "embed-policy-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let txn_id = [7; 16];
            crate::dispatch::dispatch(
                RequestBody::TxnBegin(brain_protocol::TxnBeginRequest {
                    txn_id,
                    timeout_seconds: 30,
                    act_as: None,
                }),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let resolver = |resolution| {
                Arc::new(PreparationResolver {
                    resolution,
                    reactor: std::thread::current().id(),
                    calls: std::sync::Mutex::new(Vec::new()),
                })
            };
            for (resolution, policy) in [
                (PreparationResolution::Fault, FallbackToOperator),
                (PreparationResolution::Fault, RefuseWrite),
                (PreparationResolution::Missing, RefuseWrite),
            ] {
                let missing = matches!(&resolution, PreparationResolution::Missing);
                let resolver = resolver(resolution);
                let context = context
                    .clone()
                    .with_tenant_embedder_resolver(Some(resolver.clone()))
                    .with_no_embed_credential_policy(policy);
                for txn_id in [None, Some(txn_id)] {
                    let mut request = digest_request();
                    request.txn_id = txn_id;
                    let error = crate::dispatch::dispatch(
                        RequestBody::Encode(request),
                        caller.clone(),
                        &context,
                    )
                    .await
                    .unwrap_err();
                    if missing {
                        assert!(
                            matches!(error, OpError::LlmCredentialMissing { namespace, .. } if namespace == "embed-policy-tenant")
                        );
                    } else {
                        assert!(matches!(error, OpError::NamespaceStorageUnavailable { .. }));
                    }
                }
                assert_eq!(
                    *resolver.calls.lock().unwrap(),
                    vec![("embed-policy-tenant".to_owned(), space.into()); 2],
                );
            }
            context
                .txn_store
                .with_buffer(txn_id, caller.connection_id, |buffer| {
                    assert!(buffer.encodes.is_empty());
                    Ok(())
                })
                .unwrap();
            assert_eq!(base_calls.load(Ordering::Relaxed), 0);
            assert_eq!(sink.len(), 0);

            let context = context
                .with_tenant_embedder_resolver(Some(resolver(PreparationResolution::Missing)))
                .with_no_embed_credential_policy(FallbackToOperator);
            let response =
                crate::dispatch::dispatch(RequestBody::Encode(digest_request()), caller, &context)
                    .await
                    .unwrap();
            let ResponseBody::Encode(response) = crate::test_support::single_body(response) else {
                panic!("encode response");
            };
            assert_eq!(response.embedding_model_fp, [3; 16]);
            assert_eq!(base_calls.load(Ordering::Relaxed), 1);
            assert_eq!(sink.len(), 1);
        });
    }

    #[test]
    fn native_encode_prepare_refuses_selected_model_before_wal_or_memory_commit() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use redb::ReadableTableMetadata;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let mut writer = crate::RealWriterHandle::new(stores.clone(), index_writer)
                .with_wal_sink(sink.clone());
            writer.seed_embedding_model([3; 16]);
            let base_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let selected_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], base_calls.clone())),
                index,
                stores.clone(),
                Arc::new(writer),
            );
            let resolver = Arc::new(PreparationResolver {
                resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                    [4; 16],
                    selected_calls.clone(),
                ))),
                reactor: std::thread::current().id(),
                calls: std::sync::Mutex::new(Vec::new()),
            });
            let context = crate::test_support::ops_context_for_tests(executor, directory.path())
                .with_tenant_embedder_resolver(Some(resolver));
            let caller = crate::RequestCaller::from_scope(
                brain_core::SpaceId::new(),
                [1; 16],
                [2; 16],
                "model-gate-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let error =
                crate::dispatch::dispatch(RequestBody::Encode(digest_request()), caller, &context)
                    .await
                    .unwrap_err();
            assert!(
                matches!(error, OpError::ExecError(brain_planner::ExecError::WriterFailed(brain_planner::WriterError::InvalidRequest(ref detail))) if detail.contains("embedding model mismatch"))
            );
            assert_eq!(base_calls.load(std::sync::atomic::Ordering::Relaxed), 0);
            assert_eq!(selected_calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), 0);
            let tenant = crate::test_support::tenant_store_named(&context, "model-gate-tenant");
            let transaction = tenant.read_txn().unwrap();
            match transaction.open_table(brain_metadata::tables::memory::MEMORIES_TABLE) {
                Ok(table) => assert_eq!(table.len().unwrap(), 0),
                Err(redb::TableError::TableDoesNotExist(_)) => {}
                Err(error) => panic!("memory table: {error}"),
            };
        });
    }

    #[test]
    fn native_encode_prepare_dedup_reports_original_model_after_provider_change() {
        crate::test_support::run_in_glommio(|| async {
            use brain_protocol::envelope::request::RequestBody;
            use brain_protocol::envelope::response::ResponseBody;
            use std::sync::Arc;
            let directory = tempfile::tempdir().unwrap();
            let shard = Arc::new(
                brain_metadata::MetadataDb::open(directory.path().join("metadata.redb")).unwrap(),
            );
            let stores = crate::test_support::keyed_stores_for_tests(shard, directory.path());
            let (index, index_writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
            let sink = Arc::new(crate::writer::RecordingWalSink::new());
            let writer = crate::RealWriterHandle::new(stores.clone(), index_writer)
                .with_wal_sink(sink.clone());
            let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(PreparationEmbedder([3; 16], calls.clone())),
                index,
                stores,
                Arc::new(writer),
            );
            let resolver = |fingerprint| {
                Arc::new(PreparationResolver {
                    resolution: PreparationResolution::Selected(Arc::new(PreparationEmbedder(
                        fingerprint,
                        calls.clone(),
                    ))),
                    reactor: std::thread::current().id(),
                    calls: std::sync::Mutex::new(Vec::new()),
                })
            };
            let context = crate::test_support::ops_context_for_tests(executor, directory.path())
                .with_tenant_embedder_resolver(Some(resolver([4; 16])));
            let caller = crate::RequestCaller::from_scope(
                brain_core::SpaceId::new(),
                [1; 16],
                [2; 16],
                "dedup-model-tenant".into(),
                brain_metadata::api_keys::bits::FULL,
            );
            let original = digest_request();
            let outcome = crate::dispatch::dispatch(
                RequestBody::Encode(original.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(first) = crate::test_support::single_body(outcome) else {
                panic!("encode response");
            };
            let writes = sink.len();
            assert!(writes > 0);
            let context = context.with_tenant_embedder_resolver(Some(resolver([5; 16])));
            assert!(matches!(
                crate::dispatch::dispatch(
                    RequestBody::Encode(original.clone()),
                    caller.clone(),
                    &context
                )
                .await,
                Err(OpError::Conflict(_))
            ));
            let mut duplicate = original;
            duplicate.request_id = [6; 16];
            let outcome = crate::dispatch::dispatch(
                RequestBody::Encode(duplicate.clone()),
                caller.clone(),
                &context,
            )
            .await
            .unwrap();
            let ResponseBody::Encode(repeated) = crate::test_support::single_body(outcome) else {
                panic!("dedup response");
            };
            assert_eq!(repeated.memory_id, first.memory_id);
            assert!(repeated.was_deduplicated);
            assert_eq!(repeated.embedding_model_fp, [4; 16]);
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
            let tenant = crate::test_support::tenant_store_named(&context, "dedup-model-tenant");
            let transaction = tenant.write_txn().unwrap();
            {
                let mut table = transaction
                    .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .unwrap();
                let row = table
                    .get(&first.memory_id.to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                let other_id = MemoryId::pack(row.namespace_id, row.slot_id + 1, row.slot_version);
                let mismatched = MemoryMetadata::new_active(
                    other_id,
                    row.namespace(),
                    row.space_id(),
                    row.session(),
                    other_id.slot(),
                    other_id.version(),
                    row.subject()
                        .map(brain_metadata::tables::memory::MemorySubject::new)
                        .transpose()
                        .unwrap(),
                    row.tier().unwrap(),
                    row.kind().unwrap(),
                    row.embedding_model_fp,
                    row.salience_initial,
                    row.text_size,
                    row.created_at_unix_nanos,
                )
                .with_content_hash(row.content_hash.unwrap());
                table
                    .insert(&first.memory_id.to_be_bytes(), mismatched)
                    .unwrap();
            }
            transaction.commit().unwrap();
            duplicate.request_id = [7; 16];
            assert!(matches!(
                crate::dispatch::dispatch(
                    RequestBody::Encode(duplicate.clone()),
                    caller.clone(),
                    &context
                )
                .await,
                Err(OpError::ExecError(
                    brain_planner::ExecError::MetadataReadFailed(_)
                ))
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
            let transaction = tenant.write_txn().unwrap();
            transaction
                .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                .unwrap()
                .remove(&first.memory_id.to_be_bytes())
                .unwrap();
            transaction.commit().unwrap();
            duplicate.request_id = [8; 16];
            assert!(matches!(
                crate::dispatch::dispatch(RequestBody::Encode(duplicate), caller, &context).await,
                Err(OpError::ExecError(
                    brain_planner::ExecError::MetadataReadFailed(_)
                ))
            ));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1);
            assert_eq!(sink.len(), writes);
        });
    }
}

//! ENCODE handler — the write router.
//!
//! ENCODE stores the utterance and its optional source context separately.
//! The router assigns memory kind and salience and applies the dedup policy.
//!
//! Without `txn_id`: validate + dedup check + embed + reserve id +
//! build a single-phase Write (UpsertMemory) and submit.
//! With `txn_id`: validate + embed + reserve a `MemoryId`, push to
//! the buffer, return a preview response. Writes happen at TXN_COMMIT.

use std::sync::Arc;

use brain_core::nodes::SourceContext;
use brain_core::{MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId, SpaceId};
use brain_core::{SubjectId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::tantivy_shard::{normalize_speaker_name, MAX_SPEAKER_BYTES};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject};
use brain_metadata::{
    ContentHitRequest, SpaceEncodeReceipt, SpaceEncodeReceiptError, SpaceEncodeReplay,
};
use brain_protocol::envelope::request::EncodeRequest;
use brain_protocol::envelope::response::EncodeResponse;
use brain_protocol::{StageKind, WaitMode};
use brain_storage::SpaceIdentity;

use crate::context::OpsContext;
use crate::error::OpError;
use crate::txn::BufferedEncode;
use crate::write::{EncodeSource, Phase, Write, WriteId};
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

fn normalize_creator(creator: &str) -> Result<String, OpError> {
    let valid = |name: &str| {
        !name.is_empty() && name.len() <= MAX_SPEAKER_BYTES && !name.chars().any(char::is_control)
    };
    if valid(creator) {
        let normalized = normalize_speaker_name(creator);
        if valid(&normalized) {
            return Ok(normalized);
        }
    }
    Err(OpError::InvalidField {
        field: "source_context.creator".into(),
        expected: Some(format!(
            "1 to {MAX_SPEAKER_BYTES} UTF-8 bytes without control characters"
        )),
        actual: None,
        reason: "ENCODE creator is empty, too long, or contains a control character".into(),
    })
}

/// An owned ENCODE authorized for the effective caller's named space.
pub struct ValidatedNativeEncode {
    source_context: Option<SourceContext>,
    request_id: [u8; 16],
    request: EncodeRequest,
    dedup_creator: Option<String>,
    namespace_name: String,
    space: SpaceId,
    candidate_subject: Option<SubjectId>,
    tier: TrustTier,
    source: Option<EncodeSource>,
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
        let candidate_subject = caller.mention_subject();
        if caller.delegated && candidate_subject.is_none() {
            return Err(OpError::InvalidField {
                field: "act_as.subject".into(),
                expected: Some("non-empty subject".into()),
                actual: None,
                reason: "delegated ENCODE requires act_as.subject".into(),
            });
        }
        validate_encode_request(&request, context)?;
        let source_context = request
            .source_context
            .as_ref()
            .map(|source| source.validate(&request.text))
            .transpose()
            .map_err(|error| OpError::InvalidField {
                field: "source_context".into(),
                expected: None,
                actual: None,
                reason: error.to_string(),
            })?;
        let dedup_creator = source_context
            .as_ref()
            .and_then(SourceContext::creator)
            .map(|creator| normalize_creator(creator.name()))
            .transpose()?;
        Ok(Self {
            request_id: caller.operation_key()?,
            request,
            source_context,
            dedup_creator,
            namespace_name: caller.namespace.clone(),
            space: caller.space_id,
            candidate_subject,
            tier: caller.trust_tier(),
            source: caller
                .key_id()
                .map(|key_id| EncodeSource::new(caller.client_request_id().cloned(), key_id)),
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
        let dispatcher = crate::handlers::embed_credential::embedder_for(
            ctx,
            &self.namespace_name,
            self.space.into(),
            crate::handlers::embed_credential::EmbedUse::Write,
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
        let content_hash = (!self.request.allow_duplicates).then(|| {
            self.dedup_creator.as_deref().map_or_else(
                || *blake3::hash(self.request.text.as_bytes()).as_bytes(),
                |creator| {
                    let mut hash = blake3::Hasher::new_derive_key("brain encode speaker content");
                    hash.update(&(creator.len() as u64).to_be_bytes());
                    hash.update(creator.as_bytes());
                    hash.update(self.request.text.as_bytes());
                    *hash.finalize().as_bytes()
                },
            )
        });
        Ok(PreparedNativeEncode {
            request_id: self.request_id,
            request: self.request,
            source_context: self.source_context,
            identity,
            namespace,
            subject,
            tier: self.tier,
            source: self.source,
            dispatcher,
            embedding_model_fp,
            request_digest,
            content_hash,
        })
    }
}

/// Exact request facts retained through preflight, embedding and write assembly.
pub struct PreparedNativeEncode {
    source_context: Option<SourceContext>,
    request_id: [u8; 16],
    request: EncodeRequest,
    identity: SpaceIdentity,
    namespace: NamespaceId,
    subject: Option<MemorySubject>,
    tier: TrustTier,
    source: Option<EncodeSource>,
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
        RequestId::from(self.request_id)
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

    /// Embed this write's meaning through the shard's window, whose pass
    /// sends its hedge as `hedge` says: the text paired with its speaker's
    /// name ([`SourceContext::meaning_text`]); the stored text is unchanged.
    pub async fn embed(&self, hedge: crate::WriteEmbedHedge) -> Result<[f32; VECTOR_DIM], OpError> {
        let meaning = self.source_context.as_ref().map_or(
            std::borrow::Cow::Borrowed(self.request.text.as_str()),
            |source| source.meaning_text(&self.request.text),
        );
        crate::embedding::embed_batched_reactor_safe(&self.dispatcher, &meaning, hedge)
            .await
            .map_err(|error| OpError::ExecError(brain_planner::ExecError::EmbedFailed(error)))
    }

    /// Assemble a single write using the ID reserved by the owning
    /// generation. The write carries no vector: the memory waits in the
    /// generation's embedding queue after its acknowledgement.
    pub fn into_write(self, memory_id: MemoryId, ingested_at: u64) -> Result<Write, OpError> {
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
            source_context: self.source_context,
            id: memory_id,
            text: self.request.text,
            vector: None,
            kind: DEFAULT_KIND,
            salience: Salience::new(DEFAULT_SALIENCE),
            session_id: SessionId::from(self.request.session_id),
            subject: self.subject,
            tier: self.tier,
            ingested_at,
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
        ingested_at: u64,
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
            ingested_at,
        );

        Ok(BufferedEncode {
            source_context: self.source_context,
            source: self.source,
            memory_id,
            metadata,
            text: self.request.text,
            vector,
            edges: Vec::new(),
            kind: DEFAULT_KIND,
            session_id,
            salience_initial: DEFAULT_SALIENCE,
            fingerprint: self.embedding_model_fp,
            request_id: self.request_id,
            request_hash: self.request_digest,
            space_id,
            subject: self.subject,
            tier: self.tier,
        })
    }
}

/// Project the acknowledgment of a newly committed exact-space request: it
/// lists every stage the write queued.
pub fn encode_ack(receipt: &SpaceEncodeReceipt) -> EncodeResponse {
    project_ack(receipt, receipt.queued_stages())
}

/// Project the acknowledgment of a request answered by an already committed
/// memory: a repeated request or a content hit. The durable facts are the
/// committed receipt's; `pending_stages` lists only the memory's stages still
/// outstanding when the request was answered.
pub fn encode_replay_ack(replay: &SpaceEncodeReplay) -> EncodeResponse {
    project_ack(
        replay.receipt(),
        replay.outstanding_stages().iter().copied(),
    )
}

fn project_ack(
    receipt: &SpaceEncodeReceipt,
    pending: impl Iterator<Item = brain_storage::wal::payload::SpaceEncodeStage>,
) -> EncodeResponse {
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
        ingested_at: receipt.ingested_at(),
        edges_out_count: 0,
        embedding_model_fp: receipt.embedding_model_fp(),
        pending_stages: pending
            .map(|stage| match stage {
                SpaceEncodeStage::Extractor => StageKind::Extractor,
                SpaceEncodeStage::AutoEdge => StageKind::AutoEdge,
                SpaceEncodeStage::TemporalEdge => StageKind::TemporalEdge,
                SpaceEncodeStage::Embedding => StageKind::Embedding,
            })
            .collect(),
        has_active_schema: receipt.has_active_schema(),
        trace: None,
        processing_lag: 0,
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
    serde_json::to_writer(&mut hash, &req.source_context)
        .expect("checked source context serializes to the request digest");
    *hash.finalize().as_bytes()
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::nodes::source_context::SourceIdentity;
    use brain_core::nodes::{Attachment, AudienceMember, CreatedAt, Source, SourceContextParts};
    use brain_core::time::{CivilDateTime, TimePoint, TimePrecision};

    fn digest_request() -> EncodeRequest {
        EncodeRequest {
            text: "first observation".into(),
            session_id: 7,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::ops::memory::WaitMode::Ack,
            allow_duplicates: false,
        }
    }

    fn civil_source_context(creator: Option<SourceIdentity>) -> SourceContext {
        SourceContext::new(
            SourceContextParts {
                created_at: Some(
                    CreatedAt::new(
                        TimePoint::Civil(CivilDateTime::new(2022, 11, 11, 0, 6, 0, 0).unwrap()),
                        TimePrecision::Minute,
                        None,
                    )
                    .unwrap(),
                ),
                creator,
                submitter: Some(SourceIdentity::new("Record collector".into()).unwrap()),
                audience: vec![AudienceMember {
                    agent: SourceIdentity::new("Joanna".into()).unwrap(),
                    primary: true,
                }],
                source: Some(Source {
                    id: Some("entry-7".into()),
                    title: Some("Observation".into()),
                    part_of: Some("series-3".into()),
                }),
                attachments: vec![Attachment {
                    media_type: "image/png".into(),
                    text: "source caption".into(),
                }],
                lang: Some("en".into()),
                region: Some("AU".into()),
                segments: Vec::new(),
            },
            "",
        )
        .unwrap()
    }

    fn native_encode_caller(space: SpaceId, permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(space, [1; 16], [2; 16], "tenant".into(), permissions)
            .with_operation_key([1; 16])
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
            sealed_source_context: Vec::new(),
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
                StageKind::Embedding,
                StageKind::AutoEdge,
                StageKind::TemporalEdge,
                StageKind::Extractor
            ]
        );
        assert_eq!(ack.memory_id, memory_id.raw());
        assert_eq!(ack.lsn, 12);
        assert_eq!(ack.ingested_at, 1_000);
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
                prepared.into_write(invalid, 100),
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
            request.source_context = Some((&civil_source_context(None)).into());
            request.wait = WaitMode::Derived;
            request.txn_id = Some([9; 16]);
            let text_address = request.text.as_ptr() as usize;
            let text_digest = *blake3::hash(request.text.as_bytes()).as_bytes();
            let request_id = RequestId::from(caller.operation_key().unwrap());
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
            assert_eq!(
                calls.load(Ordering::Relaxed),
                0,
                "preparing a write embeds nothing"
            );
            let memory = MemoryId::pack(namespace.raw(), 19, 7);
            let write = prepared.into_write(memory, 100).unwrap();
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
                ingested_at,
                source_context,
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
            assert_eq!(phase_vector, &None, "the memory is embedded after its ack");
            assert_eq!(*kind, DEFAULT_KIND);
            assert_eq!(*session_id, session);
            assert_eq!(*phase_subject, subject);
            assert_eq!(*tier, TrustTier::Asserted);
            assert_eq!(*ingested_at, 100);
            assert_eq!(source_context.as_ref(), Some(&civil_source_context(None)));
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
        request.source_context =
            Some((&civil_source_context(Some(SourceIdentity::new("Nate".into()).unwrap()))).into());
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
        assert_eq!(buffered.request_id, caller.operation_key().unwrap());
        assert_eq!(buffered.request_hash, request_hash);
        assert_eq!(buffered.ingested_at(), 100);
        assert_eq!(
            buffered
                .source_context
                .as_ref()
                .map(brain_protocol::ops::assertion_read::SourceContextView::from),
            request.source_context
        );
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
                .into_write(MemoryId::pack(namespace.raw(), 1, 1), 100)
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
            let context = SourceContext::new(
                SourceContextParts {
                    created_at: Some(
                        CreatedAt::new(
                            TimePoint::Instant(i128::from(time)),
                            TimePrecision::Nanos,
                            None,
                        )
                        .unwrap(),
                    ),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                &changed.text,
            )
            .unwrap();
            changed.source_context = Some((&context).into());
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
}

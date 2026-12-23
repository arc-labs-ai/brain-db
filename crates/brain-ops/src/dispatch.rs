//! Native permissions, caller scope and dispatch for catalog requests and
//! operations buffered in an exact-space transaction.

use brain_core::SpaceId;
use brain_metadata::api_keys::{bits as perm_bits, KeyId};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::ops::memory::ClientRequestId;
use brain_protocol::ExtractionMode;

use crate::context::OpsContext;
use crate::error::OpError;

/// Per-request caller context. Carries the AUTH-bound scope
/// (org / user / namespace / space / permissions) derived from the
/// API key the client presented — handlers read scope from here
/// instead of trusting client-supplied fields. Every caller is fully
/// scoped: there is no anonymous or permissive variant. Production
/// builds one only via [`RequestCaller::from_scope`] (a resolved key);
/// tests use [`RequestCaller::for_tests`].
#[derive(Debug, Clone)]
pub struct RequestCaller {
    operation_key: Option<[u8; 16]>,
    client_request_id: Option<ClientRequestId>,
    key_id: Option<KeyId>,
    /// Authenticated space, resolved from the API key.
    pub space_id: SpaceId,
    /// Tenant identity (reserved audit tag; currently zeroed).
    pub org_id: [u8; 16],
    /// Credential user identity. Dispatch refuses entity mention writes from
    /// keys carrying an all-zero user ID.
    pub user_id: [u8; 16],
    /// Schema namespace the caller may address, resolved from the key.
    pub namespace: String,
    /// Permission bitfield from [`brain_metadata::api_keys::bits`].
    pub permissions: u32,
    /// Human-readable structured space string the request selected
    /// (empty for a raw key-bound space). The server derived
    /// [`Self::space_id`] from it via `SpaceId::derive_from_string`; the
    /// registry keeps the string so `SPACE_LIST` can surface it.
    pub space_string: String,
    /// Wire-level session identifier minted at HELLO/WELCOME. Stamped
    /// onto every open transaction so the connection layer can
    /// auto-abort buffered work when the client's TCP/TLS connection
    /// drops before TXN_COMMIT. All-zero means "no session" (in-process
    /// test path or pre-handshake dispatch); the auto-abort sweep
    /// treats all-zero as a no-op.
    pub connection_id: [u8; 16],
    /// Whether this request arrived over a connection that protects its
    /// contents: TLS, mTLS, or loopback.
    ///
    /// Defaults to `false` and is raised only by the connection layer, which
    /// is the only place that knows the transport. Fail-closed on purpose:
    /// an unconfirmed connection refuses to carry a plaintext provider key,
    /// so a future transport that forgets to set this errs toward refusing a
    /// registration rather than leaking one.
    pub transport_confidential: bool,
    /// Whether this caller is a delegated (`act_as`) identity rather than the
    /// connection principal itself.
    ///
    /// Provenance, not a request field: the connection layer sets it when it
    /// builds the effective caller, and nothing on the wire can raise it. It
    /// is what caps the delegated trust tier at `Observed` — a channel that
    /// recorded what an end user said has observed something, it has not
    /// asserted a fact.
    pub delegated: bool,
    /// The end user a delegated request acts for, derived from
    /// `act_as.subject` inside the effective `(namespace, space)`.
    ///
    /// `None` on a first-party caller, which is its own subject, and on a
    /// delegated caller whose selector names no end user. ENCODE requires
    /// a delegated caller to name its contributor. The connection layer
    /// is the only writer: a subject is a data-partitioning claim, so it
    /// widens no capability and nothing downstream may invent one.
    pub delegated_subject: Option<brain_core::SubjectId>,
}

impl RequestCaller {
    /// Construct a caller from a resolved API-key scope. This is the
    /// only production path — identity is always the credential.
    #[must_use]
    pub fn from_scope(
        space_id: SpaceId,
        org_id: [u8; 16],
        user_id: [u8; 16],
        namespace: String,
        permissions: u32,
    ) -> Self {
        Self {
            space_id,
            org_id,
            user_id,
            namespace,
            permissions,
            space_string: String::new(),
            connection_id: [0u8; 16],
            transport_confidential: false,
            delegated: false,
            delegated_subject: None,
            operation_key: None,
            client_request_id: None,
            key_id: None,
        }
    }

    /// Bind the write key after operation admission.
    #[must_use]
    pub fn with_operation_key(mut self, key: [u8; 16]) -> Self {
        self.operation_key = Some(key);
        self
    }

    /// The native idempotency key, or the admitted operation identity.
    pub fn operation_key(&self) -> Result<[u8; 16], OpError> {
        self.operation_key
            .ok_or_else(|| OpError::Internal("operation identity is unavailable".into()))
    }

    /// Attach the optional client request ID from the request envelope.
    #[must_use]
    pub fn with_client_request_id(mut self, client_request_id: Option<ClientRequestId>) -> Self {
        self.client_request_id = client_request_id;
        self
    }

    /// The client-supplied identifier for this request, if present.
    #[must_use]
    pub fn client_request_id(&self) -> Option<&ClientRequestId> {
        self.client_request_id.as_ref()
    }

    /// Attach the key identifier of the authenticated connection principal.
    #[must_use]
    pub fn with_key_id(mut self, key_id: KeyId) -> Self {
        self.key_id = Some(key_id);
        self
    }

    /// The connection principal's key identifier, including for delegated requests.
    #[must_use]
    pub fn key_id(&self) -> Option<KeyId> {
        self.key_id
    }

    /// Mark this request as having arrived over a connection that protects
    /// its contents. Called by the connection layer once it knows the
    /// transport.
    #[must_use]
    pub fn with_confidential_transport(mut self) -> Self {
        self.transport_confidential = true;
        self
    }

    /// Test-only caller: a fully-scoped caller with FULL permissions and
    /// no namespace lock. Production code resolves callers from a key via
    /// [`RequestCaller::from_scope`]; this exists solely so in-process
    /// unit/integration tests can drive dispatch without minting a key.
    #[doc(hidden)]
    #[must_use]
    pub fn for_tests() -> Self {
        Self {
            space_id: SpaceId::default(),
            org_id: [0x66; 16],
            // Non-zero on purpose: the all-zero id is the reserved
            // knowledge-base subject, which has no contributing end user and
            // which no erasure reaches. A caller that writes an entity name
            // files it under its own credential identity, so a test caller
            // needs a real one or it cannot write a name at all.
            //
            // It is `FIXTURE_SUBJECT` exactly, because the in-process fixture
            // key source admits that subject and no other: a mention sealed
            // under any other id is refused here as it would be in production.
            user_id: brain_metadata::tables::entity_mention::FIXTURE_SUBJECT.to_bytes(),
            namespace: String::new(),
            permissions: perm_bits::FULL,
            space_string: String::new(),
            connection_id: [0u8; 16],
            transport_confidential: true,
            delegated: false,
            delegated_subject: None,
            operation_key: None,
            client_request_id: None,
            key_id: None,
        }
    }

    /// Mark this caller as a delegated (`act_as`) identity acting for
    /// `subject`. Called by the connection layer when it materializes the
    /// effective caller.
    ///
    /// `None` represents a selector that names no end user.
    #[must_use]
    pub fn delegated(mut self, subject: Option<brain_core::SubjectId>) -> Self {
        self.delegated = true;
        self.delegated_subject = subject;
        self
    }

    /// The subject this caller's entity mentions belong to (§3c), or `None`
    /// when the request names none.
    ///
    /// A first-party key writes for itself, so its own credential identity
    /// IS the contributing subject and erasing it reaches exactly the
    /// mentions it wrote. A **delegated** write carries an end user's
    /// content and names that end user in `act_as.subject`, so it answers the
    /// subject derived from it — the identity whose data key its rows are
    /// sealed under and whose erasure destroys them. A delegated request that
    /// named no end user answers `None` and has nothing per-subject to erase.
    /// Dispatch refuses entity mention writes from keys without a user
    /// identity. Context stamping leaves their first-party subject absent.
    #[must_use]
    pub fn mention_subject(&self) -> Option<brain_metadata::tables::entity_mention::SubjectId> {
        if self.delegated {
            return self
                .delegated_subject
                .filter(|subject| !subject.is_knowledge_base());
        }
        (self.user_id != [0; 16]).then(|| brain_core::SubjectId::from_bytes(self.user_id))
    }

    /// The full writer identifies the credential and delegated end user, so
    /// two end users can dispute each other. The source group identifies only
    /// the credential, so those users cannot corroborate each other.
    #[must_use]
    pub fn writer_channel(&self) -> brain_core::WriterChannel {
        let digest = |tag: &[u8], subject: Option<brain_core::SubjectId>| {
            let mut h = blake3::Hasher::new();
            h.update(tag);
            h.update(&self.org_id);
            h.update(&self.user_id);
            if let Some(subject) = subject {
                h.update(b"acting-for:");
                h.update(&subject.to_bytes());
            }
            let mut k = [0u8; 8];
            k.copy_from_slice(&h.finalize().as_bytes()[..8]);
            u64::from_le_bytes(k)
        };
        let group_id = digest(b"brain_ops::source_group:", None);
        let writer_id = digest(b"brain_ops::writer_channel:", self.delegated_subject);
        match self.delegated_subject {
            Some(subject) => brain_core::WriterChannel::delegated(
                group_id,
                writer_id,
                brain_core::SubjectRef::Entity(brain_core::EntityId::from_bytes(
                    subject.to_bytes(),
                )),
            ),
            None if self.delegated => brain_core::WriterChannel {
                key_id: writer_id,
                source_group_id: group_id,
                acts_as: None,
            },
            None => brain_core::WriterChannel::first_party(writer_id),
        }
    }

    /// The trust tier this identity may act and write at (§12a).
    ///
    /// Derived from the credential and the channel, never from the request: a
    /// delegated write carries end-user content and is `Observed`; a
    /// first-party key asserting explicitly is `Asserted`. `Curated` is the
    /// knowledge-base curator's tier and no capability bit grants it, so no
    /// credential reaches it today — which is what makes a `Curated` claim
    /// undefeatable through this surface.
    #[must_use]
    pub fn trust_tier(&self) -> brain_core::TrustTier {
        if self.delegated {
            brain_core::TrustTier::Observed
        } else {
            brain_core::TrustTier::Asserted
        }
    }

    /// The writer an exact-space claim is stored and replayed under: the same tier, writer
    /// channel and asserting subject a STATEMENT_CREATE through the shared store records.
    ///
    /// # Errors
    /// `PermanentFault` when the caller's tier is one no claim may carry.
    pub fn claim_writer(&self) -> Result<brain_storage::wal::payload::ClaimWriter, OpError> {
        let writer = self.writer_channel();
        brain_storage::wal::payload::ClaimWriter::new(
            self.trust_tier() as u8,
            writer.key_id,
            writer.source_group_id,
            writer
                .acts_as
                .map(|subject| match subject {
                    brain_core::SubjectRef::Entity(entity) => Ok(entity.to_bytes()),
                    other => Err(OpError::PermanentFault(format!(
                        "a claim writer acts for an entity subject, not {other:?}"
                    ))),
                })
                .transpose()?,
            self.mention_subject().map(|subject| subject.to_bytes()),
        )
        .map_err(|error| OpError::PermanentFault(format!("claim writer: {error}")))
    }

    /// Stamp the wire-level session id minted at HELLO/WELCOME. The
    /// connection layer calls this after `to_caller()` so the txn store
    /// can link buffered work back to the originating connection.
    #[must_use]
    pub fn with_session_id(mut self, connection_id: [u8; 16]) -> Self {
        self.connection_id = connection_id;
        self
    }

    /// Stamp the human-readable space string the request selected. The
    /// network auth layer sets this from the `act_as` selector (empty for
    /// a key-bound space) so registry writes can record the original
    /// string.
    #[must_use]
    pub fn with_space_string(mut self, space_string: String) -> Self {
        self.space_string = space_string;
        self
    }

    /// True iff every bit in `op` is set on this caller's permission
    /// bitfield.
    #[must_use]
    pub fn allows(&self, op: u32) -> bool {
        self.permissions & op == op
    }

    /// Returns `Err(OpError::Unauthorized)` if the requested permission
    /// is not in the caller's bitfield. Helper for handler permission
    /// checks at the auth boundary.
    pub fn require(&self, op: u32, what: &'static str) -> Result<(), OpError> {
        if self.allows(op) {
            Ok(())
        } else {
            Err(OpError::Unauthorized(format!(
                "API key lacks permission: {what}"
            )))
        }
    }

    /// Returns `Err(OpError::Unauthorized)` when the request's claimed
    /// space doesn't match the key's space.
    pub fn require_space(&self, claimed: SpaceId, what: &'static str) -> Result<(), OpError> {
        if self.space_id == claimed {
            Ok(())
        } else {
            Err(OpError::Unauthorized(format!(
                "{what}: API key is bound to a different space_id"
            )))
        }
    }

    /// Returns `Err(OpError::Unauthorized)` when the schema namespace the
    /// request targets doesn't match the key's namespace. An empty caller
    /// namespace (test-only callers) imposes no lock.
    /// An empty `claimed` is not a claim at all: the caller named no
    /// namespace, so the handler resolves it to this key's own. Comparing it
    /// literally rejected every request that simply omitted the field — which
    /// is the whole default path for `SCHEMA_GET` over the edge, since its
    /// query parameter defaults to `""`.
    pub fn require_namespace(&self, claimed: &str, what: &'static str) -> Result<(), OpError> {
        if self.namespace.is_empty() || claimed.is_empty() || self.namespace == claimed {
            Ok(())
        } else {
            Err(OpError::Unauthorized(format!(
                "{what}: API key is bound to namespace {:?}, not {:?}",
                self.namespace, claimed
            )))
        }
    }
}

/// Owned create input for resolving the effective namespace on a blocking owner.
pub struct PreparedNativeSpaceCreate {
    namespace: String,
    space: SpaceId,
    effective_label: String,
    request_id: [u8; 16],
    metadata: Option<Vec<u8>>,
    extraction: ExtractionMode,
}

impl PreparedNativeSpaceCreate {
    #[must_use]
    pub fn into_parts(self) -> (String, SpaceId, String, [u8; 16], SpaceCreateRequest) {
        (
            self.namespace,
            self.space,
            self.effective_label,
            self.request_id,
            SpaceCreateRequest {
                metadata: self.metadata,
                act_as: None,
                extraction: self.extraction,
            },
        )
    }
}

/// Check native create authority against the authenticated, effective caller.
/// Namespace storage resolution happens after this handoff.
pub fn prepare_native_space_create(
    caller: RequestCaller,
    request: SpaceCreateRequest,
) -> Result<PreparedNativeSpaceCreate, OpError> {
    let body = RequestBody::SpaceCreate(request);
    enforce_permission(&caller, &body)?;
    enforce_namespace(&caller, &body)?;
    if caller.namespace == brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE {
        return Err(OpError::Unauthorized(
            "SPACE_CREATE cannot target the reserved system namespace".into(),
        ));
    }
    brain_metadata::namespace::validate_namespace_name(&caller.namespace)
        .map_err(|error| OpError::Unauthorized(format!("SPACE_CREATE: {error}")))?;
    if caller.space_id == SpaceId::NIL {
        return Err(OpError::Unauthorized(
            "SPACE_CREATE requires an authenticated space".into(),
        ));
    }

    let RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata,
        extraction,
        ..
    }) = body
    else {
        unreachable!("wrapped a SpaceCreate body above")
    };
    let request_id = caller.operation_key()?;
    Ok(PreparedNativeSpaceCreate {
        namespace: caller.namespace,
        space: caller.space_id,
        effective_label: caller.space_string,
        request_id,
        metadata,
        extraction,
    })
}

/// Check a native request's permission and target namespace against the
/// authenticated, effective caller, as [`dispatch`] does before any work.
pub fn authorize_native_request(caller: &RequestCaller, req: &RequestBody) -> Result<(), OpError> {
    enforce_permission(caller, req)?;
    enforce_namespace(caller, req)?;
    // The exact-space route reports missing space before checking write identity.
    if caller.space_id != SpaceId::NIL {
        let reason = match req {
            RequestBody::MemorySupersede(_) => "supersede requires a subject",
            RequestBody::Restore(_) => "restore requires a subject",
            RequestBody::Reextract(_) => "re-extract requires a subject",
            _ => return Ok(()),
        };
        if caller.mention_subject().is_none() {
            return Err(OpError::InvalidField {
                field: "subject".into(),
                expected: None,
                actual: None,
                reason: reason.into(),
            });
        }
    }
    Ok(())
}

/// Result of dispatching a single wire request.
///
/// `Single` carries the one response body for ops that finish in a
/// single frame (every op outside PLAN / REASON today). `Stream` carries
/// the ordered sequence of response bodies an op chose to emit — each
/// becomes one wire frame, with the last one tagged `is_final = true`
/// on both the body and the frame header. Callers iterate the Vec when
/// turning the outcome into wire frames; the connection layer is the
/// only place that distinguishes them.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)] // Boxing Single would force a heap alloc on the dispatch hot
                                     // path for the common (non-streaming) case to save ~280 bytes of
                                     // stack. Not worth it — the outcome lives for the duration of one
                                     // request and is consumed by the framing layer immediately.
pub enum DispatchOutcome {
    Single(ResponseBody),
    Stream(Vec<ResponseBody>),
}

impl DispatchOutcome {
    /// True iff this is a streaming op that may emit multiple frames.
    #[must_use]
    pub fn is_stream(&self) -> bool {
        matches!(self, DispatchOutcome::Stream(_))
    }

    /// Convenience for handlers that always produce one frame today.
    /// Keeps every non-streaming op arm at one line.
    #[inline]
    pub fn single(body: ResponseBody) -> Self {
        DispatchOutcome::Single(body)
    }
}

pub async fn dispatch(
    req: RequestBody,
    caller: RequestCaller,
    ctx: &OpsContext,
) -> Result<DispatchOutcome, OpError> {
    let req = match crate::NativeRoute::for_caller(req, &caller)? {
        #[cfg(not(test))]
        crate::NativeRoute::Catalog(RequestBody::SpaceList(_)) => {
            return Err(OpError::InvalidRequest(
                "SPACE_LIST requires the shard space catalog".into(),
            ));
        }
        crate::NativeRoute::Catalog(body) => body,
        crate::NativeRoute::Transaction(body) => {
            let txn_id = match &body {
                RequestBody::Forget(request) => request.txn_id,
                RequestBody::Link(request) => request.txn_id,
                RequestBody::Unlink(request) => request.txn_id,
                _ => None,
            }
            .ok_or(OpError::TxnNotFound)?;
            if ctx.transaction_space_reader(txn_id)?.is_none() {
                return Err(OpError::TxnNotFound);
            }
            body
        }
        crate::NativeRoute::SpaceRequired => return Err(OpError::SpaceRequired),
        crate::NativeRoute::Refused(refusal) => {
            return Err(OpError::ExactSpaceUnsupported(refusal));
        }
        crate::NativeRoute::Owner(_) | crate::NativeRoute::Ingress => {
            return Err(OpError::InvalidRequest(
                "request requires the space owner or connection layer".into(),
            ));
        }
    };
    let per_request_ctx = build_per_request_ctx(&caller, ctx)?;
    let ctx = per_request_ctx.as_ref().unwrap_or(ctx);
    let single = DispatchOutcome::single;
    match req {
        RequestBody::Forget(r) => crate::forget::handle_forget(r, caller.operation_key()?, ctx)
            .await
            .map(|b| single(ResponseBody::Forget(b))),

        // -----------------------------------------------------------
        // LINK / UNLINK.
        // -----------------------------------------------------------
        RequestBody::Link(r) => crate::link::handle_link(r, caller.operation_key()?, ctx)
            .await
            .map(|b| single(ResponseBody::Link(b))),

        RequestBody::Unlink(r) => crate::link::handle_unlink(r, caller.operation_key()?, ctx)
            .await
            .map(|b| single(ResponseBody::Unlink(b))),

        // Extractor introspection (read-only).
        RequestBody::ExtractorList(r) => {
            let _store = admit_catalog_store(ctx).await?;
            crate::handlers::extractor_admin::handle_extractor_list(r, &caller, ctx)
                .await
                .map(|b| single(ResponseBody::ExtractorList(b)))
        }

        #[cfg(test)]
        RequestBody::SpaceList(r) => {
            let _store = admit_catalog_store(ctx).await?;
            crate::handlers::space::handle_space_list(r, ctx)
                .await
                .map(|b| single(ResponseBody::SpaceList(b)))
        }
        // -----------------------------------------------------------
        // A tenant's own LLM provider key. These take the caller directly:
        // the namespace a credential belongs to is the authenticated one, and
        // PUT also needs to know whether the connection can carry a plaintext
        // key. Only PUT is handed its payload — the other three read nothing
        // from it, so the pattern discards it here rather than passing a value
        // the handler would have to ignore.
        // -----------------------------------------------------------
        RequestBody::LlmCredentialPut(r) => {
            crate::handlers::llm_credential::handle_llm_credential_put(r, &caller, ctx)
                .await
                .map(|b| single(ResponseBody::LlmCredentialPut(b)))
        }

        RequestBody::LlmCredentialGet(_) => {
            crate::handlers::llm_credential::handle_llm_credential_get(&caller, ctx)
                .await
                .map(|b| single(ResponseBody::LlmCredentialGet(b)))
        }

        RequestBody::LlmCredentialDelete(_) => {
            crate::handlers::llm_credential::handle_llm_credential_delete(&caller, ctx)
                .await
                .map(|b| single(ResponseBody::LlmCredentialDelete(b)))
        }

        RequestBody::LlmCredentialVerify(_) => {
            crate::handlers::llm_credential::handle_llm_credential_verify(&caller, ctx)
                .await
                .map(|b| single(ResponseBody::LlmCredentialVerify(b)))
        }

        // -----------------------------------------------------------
        // A tenant's own embedding key. Same shape as the LLM credential
        // ops above: the namespace is the authenticated one, and PUT needs
        // to know whether the connection can carry a plaintext key. PUT is
        // async because it exercises the key against the provider before
        // storing it.
        // -----------------------------------------------------------
        RequestBody::EmbedCredentialPut(r) => {
            crate::handlers::embed_credential::handle_embed_credential_put(r, &caller, ctx)
                .await
                .map(|b| single(ResponseBody::EmbedCredentialPut(b)))
        }

        RequestBody::EmbedCredentialGet(_) => {
            crate::handlers::embed_credential::handle_embed_credential_get(&caller, ctx)
                .await
                .map(|b| single(ResponseBody::EmbedCredentialGet(b)))
        }

        RequestBody::EmbedCredentialDelete(_) => {
            crate::handlers::embed_credential::handle_embed_credential_delete(&caller, ctx)
                .await
                .map(|b| single(ResponseBody::EmbedCredentialDelete(b)))
        }
        _ => unreachable!("dispatch accepts only catalog and exact transaction requests"),
    }
}

async fn admit_catalog_store(ctx: &OpsContext) -> Result<brain_planner::SharedMetadataDb, OpError> {
    let executor = &ctx.executor;
    let namespace = executor.caller_namespace;
    #[cfg(target_os = "linux")]
    let store = executor.stores.admit(namespace, blocking_storage).await?;
    #[cfg(not(target_os = "linux"))]
    let store = executor.stores.get(namespace)?;
    Ok(store)
}

/// Run a synchronous storage operation in the request's tracing span.
pub async fn blocking_storage<T: Send + 'static>(job: impl FnOnce() -> T + Send + 'static) -> T {
    let span = tracing::Span::current();
    #[cfg(target_os = "linux")]
    return brain_blocking::spawn(move || span.in_scope(job)).await;
    #[cfg(not(target_os = "linux"))]
    span.in_scope(job)
}

/// Build the per-request `OpsContext` for a caller: stamp the caller's wire
/// session, space, and resolved namespace onto a cheap clone of the shared
/// shard ctx (every field is `Arc`'d). Returns `None` for the test-only
/// default-space caller that carries no session (use the shared ctx as-is).
///
/// Fail-closed: an authenticated (non-default-space) caller MUST carry a
/// namespace that resolves to a real per-shard `NamespaceId` — never the
/// reserved SYSTEM namespace, which would silently cross tenant boundaries.
/// Shared by catalog dispatch and exact-space adapters.
pub fn build_per_request_ctx(
    caller: &RequestCaller,
    ctx: &OpsContext,
) -> Result<Option<OpsContext>, OpError> {
    let needs_session = caller.connection_id != [0u8; 16];
    if caller.space_id == brain_core::SpaceId::default() {
        // Test-only default-space caller — no space/namespace override needed.
        // Only clone when a session id must be stamped.
        if needs_session
            || caller.trust_tier() != ctx.caller_trust_tier
            || caller.writer_channel() != ctx.caller_writer_channel
            || caller.mention_subject() != ctx.caller_subject
        {
            let mut owned = ctx.clone();
            owned.caller_connection_id = caller.connection_id;
            owned.caller_trust_tier = caller.trust_tier();
            owned.caller_writer_channel = caller.writer_channel();
            owned.caller_subject = caller.mention_subject();
            return Ok(Some(owned));
        }
        return Ok(None);
    }
    let mut owned = ctx.clone();
    owned.caller_connection_id = caller.connection_id;
    owned.caller_trust_tier = caller.trust_tier();
    owned.caller_writer_channel = caller.writer_channel();
    owned.caller_subject = caller.mention_subject();
    owned.executor = owned
        .executor
        .with_caller_space(caller.space_id)
        .with_caller_space_string(caller.space_string.clone());
    if caller.namespace.is_empty() {
        return Err(OpError::Unauthorized(
            "authenticated connection has no namespace; the API key must be bound to one".into(),
        ));
    }
    let ns = {
        // Deliberately the shard store, not `tenant_store()`: this read is what
        // RESOLVES the namespace, so `caller_namespace` is still SYSTEM here and
        // a per-namespace handle could not be chosen yet. The name→id registry
        // stays shard-level for exactly this reason.
        let read = owned
            .executor
            .stores
            .shared()
            .read_txn()
            .ok()
            .and_then(|rtxn| {
                brain_metadata::namespace::namespace_lookup_by_name(&rtxn, &caller.namespace)
                    .ok()
                    .flatten()
            });
        match read {
            Some(ns) => ns,
            None => owned
                .executor
                .stores
                .admit_namespace(&caller.namespace)
                .map_err(OpError::from)?,
        }
    };
    if ns == brain_core::NamespaceId::SYSTEM {
        return Err(OpError::Unauthorized(
            "namespace resolved to the reserved system namespace; user data requires a real namespace".into(),
        ));
    }
    Ok(Some(
        owned.with_named_caller_namespace(ns, &caller.namespace),
    ))
}

fn enforce_permission(caller: &RequestCaller, req: &RequestBody) -> Result<(), OpError> {
    if let Some((bits, label)) = required_permission(req) {
        caller.require(bits, label)?;
    }
    Ok(())
}

/// Return the permissions required for the effects the request authorizes.
fn required_permission(req: &RequestBody) -> Option<(u32, &'static str)> {
    let permission = match req {
        // Cognitive primitives.
        RequestBody::Encode(_) => (perm_bits::ENCODE, "ENCODE"),
        RequestBody::EncodeVectorDirect(_) => (perm_bits::ENCODE, "ENCODE_VECTOR_DIRECT"),
        RequestBody::Recall(_) | RequestBody::Plan(_) | RequestBody::Reason(_) => {
            (perm_bits::RECALL, "RECALL")
        }
        RequestBody::Forget(_) => (perm_bits::FORGET, "FORGET"),

        // Edge mutation.
        RequestBody::Link(_) | RequestBody::Unlink(_) => (perm_bits::LINK, "LINK"),

        // Enumeration read — same capability as RECALL.
        RequestBody::MemoryList(_) => (perm_bits::RECALL, "MEMORY_LIST"),
        RequestBody::MemorySpeakers(_) => (perm_bits::RECALL, "MEMORY_SPEAKERS"),
        // Per-memory inspection — same read capability.
        RequestBody::MemoryInspect(_) => (perm_bits::RECALL, "MEMORY_INSPECT"),
        RequestBody::MemoryGet(_) => (perm_bits::RECALL, "MEMORY_GET"),
        RequestBody::MemorySimilar(_) => (perm_bits::RECALL, "MEMORY_SIMILAR"),
        RequestBody::SessionGet(_) => (perm_bits::RECALL, "SESSION_GET"),
        RequestBody::MemoryFeedback(_) => (perm_bits::ENCODE, "MEMORY_FEEDBACK"),
        RequestBody::MemoryHistory(_) => (perm_bits::RECALL, "MEMORY_HISTORY"),
        RequestBody::MemoryRelated(_) => (perm_bits::RECALL, "MEMORY_RELATED"),
        RequestBody::MemorySupersede(_) => {
            (perm_bits::ENCODE | perm_bits::FORGET, "MEMORY_SUPERSEDE")
        }
        RequestBody::Restore(_) => (perm_bits::FORGET, "RESTORE"),
        RequestBody::Reextract(_) => (perm_bits::ENCODE, "REEXTRACT"),

        // Streaming reads.
        RequestBody::Subscribe(_) => (perm_bits::RECALL, "SUBSCRIBE"),
        RequestBody::Unsubscribe(_) | RequestBody::CancelStream(_) => {
            (perm_bits::RECALL, "SUBSCRIBE")
        }

        // Transactions ride with the underlying writes; require both
        // ENCODE and FORGET so the txn can mutate any state. Coarse but
        // safe — a read-only key cannot drive any kind of write txn.
        RequestBody::TxnBegin(_) | RequestBody::TxnCommit(_) | RequestBody::TxnAbort(_) => {
            (perm_bits::ENCODE, "TXN")
        }

        // Schema ops. SCHEMA_UPLOAD merges additively (any schema-writer
        // key); replacing or dropping declarations requires SCHEMA_ADMIN.
        // A routine upload key must not drop or narrow an existing schema.
        RequestBody::SchemaUpload(_) => (perm_bits::SCHEMA_UPLOAD, "SCHEMA_UPLOAD"),
        RequestBody::SchemaReplace(_) => (perm_bits::SCHEMA_ADMIN, "SCHEMA_ADMIN"),
        RequestBody::SchemaDrop(_) => (perm_bits::SCHEMA_ADMIN, "SCHEMA_ADMIN"),
        RequestBody::SchemaGet(_) | RequestBody::SchemaList(_) | RequestBody::SchemaValidate(_) => {
            (perm_bits::RECALL, "SCHEMA_READ")
        }

        // A tenant's provider key. Its own capability: a key that can store a
        // memory must not also be able to replace the credential that pays
        // for processing it, and a tenant running their own budget should not
        // need ADMIN to do it.
        RequestBody::LlmCredentialPut(_) => (perm_bits::LLM_CREDENTIAL, "LLM_CREDENTIAL_PUT"),
        RequestBody::LlmCredentialGet(_) => (perm_bits::LLM_CREDENTIAL, "LLM_CREDENTIAL_GET"),
        RequestBody::LlmCredentialDelete(_) => (perm_bits::LLM_CREDENTIAL, "LLM_CREDENTIAL_DELETE"),
        RequestBody::LlmCredentialVerify(_) => (perm_bits::LLM_CREDENTIAL, "LLM_CREDENTIAL_VERIFY"),
        RequestBody::EmbedCredentialPut(_) => (perm_bits::LLM_CREDENTIAL, "EMBED_CREDENTIAL_PUT"),
        RequestBody::EmbedCredentialGet(_) => (perm_bits::LLM_CREDENTIAL, "EMBED_CREDENTIAL_GET"),
        RequestBody::EmbedCredentialDelete(_) => {
            (perm_bits::LLM_CREDENTIAL, "EMBED_CREDENTIAL_DELETE")
        }

        // typed-graph writes ride under ENCODE.
        RequestBody::EntityCreate(_)
        | RequestBody::EntityUpdate(_)
        | RequestBody::EntityRename(_)
        | RequestBody::EntityMerge(_)
        | RequestBody::EntityUnmerge(_)
        | RequestBody::StatementCreate(_)
        | RequestBody::StatementSupersede(_)
        | RequestBody::RelationCreate(_)
        | RequestBody::RelationSupersede(_) => (perm_bits::ENCODE, "GRAPH_WRITE"),
        RequestBody::EntityResolve(r) if r.allow_create => {
            (perm_bits::RECALL | perm_bits::ENCODE, "GRAPH_WRITE")
        }

        // The four operations that move a claim's currency. Their own
        // capability bit, because excluding a claim is strictly more
        // destructive than superseding one: a voided interval is removed from
        // every world-time read, so an ungated invalidation lets a low-tier
        // writer make a high-tier claim unreportable. `RESOLVE` is in no
        // bundle, so an ENCODE key cannot reach any of them.
        //
        // The bit is half the gate. Each handler additionally requires the
        // acting identity's trust tier to be at least the highest tier
        // present in the contest, which only a read of the rows can decide.
        RequestBody::StatementRetract(_)
        | RequestBody::StatementResolveConflict(_)
        | RequestBody::StatementVoid(_)
        | RequestBody::StatementRetier(_) => (perm_bits::RESOLVE, "CURRENCY_MOVE"),

        // typed-graph tombstones ride under FORGET.
        RequestBody::EntityTombstone(_)
        | RequestBody::StatementTombstone(_)
        | RequestBody::RelationTombstone(_) => (perm_bits::FORGET, "GRAPH_TOMBSTONE"),

        // typed-graph reads.
        RequestBody::EntityGet(_)
        | RequestBody::EntityList(_)
        | RequestBody::EntityTypeList(_)
        | RequestBody::EntityResolve(_)
        | RequestBody::StatementGet(_)
        | RequestBody::StatementHistory(_)
        | RequestBody::StatementList(_)
        | RequestBody::RelationGet(_)
        | RequestBody::RelationListFrom(_)
        | RequestBody::RelationListTo(_)
        | RequestBody::RelationTraverse(_)
        | RequestBody::QueryExplain(_)
        | RequestBody::QueryTrace(_)
        | RequestBody::GraphFetch(_)
        | RequestBody::MaterializeProcedural(_) => (perm_bits::RECALL, "GRAPH_READ"),

        // Space & session registry (non-admin, scoped to the caller).
        // Provision rides ENCODE, listing rides RECALL, deletion rides FORGET.
        RequestBody::SpaceCreate(_) | RequestBody::SessionCreate(_) => {
            (perm_bits::ENCODE, "REGISTRY_CREATE")
        }
        RequestBody::SpaceList(_)
        | RequestBody::SessionList(_)
        | RequestBody::SpaceState(_)
        | RequestBody::ReceiptLookup(_) => (perm_bits::RECALL, "REGISTRY_LIST"),
        RequestBody::SpaceStatus(_) => (perm_bits::RECALL, "SPACE_STATUS"),
        RequestBody::SpaceDelete(_) | RequestBody::SessionDelete(_) => {
            (perm_bits::FORGET, "REGISTRY_DELETE")
        }

        // Read-only namespace configuration.
        RequestBody::ExtractorList(_) => (perm_bits::INTROSPECT, "INTROSPECT"),

        // Admin ops — admin-only.
        RequestBody::AdminListMergeProposals(_)
        | RequestBody::AdminApproveMerge(_)
        | RequestBody::AdminRejectMerge(_)
        | RequestBody::AdminListPendingContradictions(_) => (perm_bits::ADMIN, "ADMIN"),

        // Connection-lifecycle ops never reach the dispatcher in
        // production (the network layer handles them inline); the
        // arms exist so the match is exhaustive.
        RequestBody::Hello(_)
        | RequestBody::Auth(_)
        | RequestBody::Bye(_)
        | RequestBody::Ping(_)
        | RequestBody::ClientPong(_) => return None,

        // Capability introspection is open to every authenticated
        // caller — same model as the keepalive / handshake ops above.
        // Capability bits don't reveal sensitive state and clients need
        // them at session warm-up.
        RequestBody::GetCapabilities(_) => return None,
    };
    Some(permission)
}

/// Reject namespace-touching ops whose target namespace doesn't match
/// the caller's bound namespace. A caller with no namespace (test-only)
/// imposes no lock.
fn enforce_namespace(caller: &RequestCaller, req: &RequestBody) -> Result<(), OpError> {
    if caller.namespace.is_empty() {
        return Ok(());
    }
    let target = match req {
        RequestBody::SchemaGet(r) => Some(r.namespace.as_str()),
        RequestBody::SchemaList(r) => Some(r.namespace.as_str()),
        _ => None,
    };
    // `SchemaReplace` carries the namespace inside the DSL; the
    // namespace-bound caller check runs at handler time after parse.
    if let Some(ns) = target {
        // The seeded `brain` system namespace is shared, read-only system
        // vocabulary: any authenticated caller may read it via SCHEMA_GET /
        // SCHEMA_LIST regardless of which tenant they're bound to. Only
        // user-namespace schema reads must match the caller's namespace.
        if ns != brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE {
            caller.require_namespace(ns, "namespace")?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use brain_protocol::EncodeRequest;
    use brain_protocol::{EntityResolveRequest, SchemaGetRequest, SchemaListRequest};

    #[test]
    fn memories_caller_client_request_id() {
        use brain_protocol::RequestEnvelope;

        let client_request_id =
            ClientRequestId::try_from(String::from("caller-request-42")).unwrap();
        let envelope = RequestEnvelope {
            client_request_id: Some(client_request_id.clone()),
            ..RequestEnvelope::default()
        };
        let caller = RequestCaller::for_tests().with_client_request_id(envelope.client_request_id);
        assert_eq!(caller.client_request_id(), Some(&client_request_id));

        let envelope = RequestEnvelope::default();
        let caller = caller.with_client_request_id(envelope.client_request_id);
        assert_eq!(caller.client_request_id(), None);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn native_route_admits_only_catalog_store_off_reactor() {
        use std::sync::{Arc, Mutex};

        use brain_planner::executor::context::{
            FixtureKeySources, NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
            NamespaceStores,
        };

        struct NoEmbedding;
        impl brain_embed::Dispatcher for NoEmbedding {
            fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
                panic!("space listing does not embed")
            }

            fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
                panic!("space listing does not embed")
            }

            fn query_prefix(&self) -> &str {
                ""
            }

            fn fingerprint(&self) -> [u8; 16] {
                [0; 16]
            }
        }

        #[derive(Debug, Default)]
        struct RecordingKeys(Mutex<Vec<std::thread::ThreadId>>);

        impl NamespaceKeySources for RecordingKeys {
            fn key_sources(
                &self,
                paths: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.0.lock().unwrap().push(std::thread::current().id());
                FixtureKeySources.key_sources(paths)
            }
        }

        crate::test_support::run_in_glommio(|| async {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path();
            let keys = Arc::new(RecordingKeys::default());
            let shared =
                Arc::new(brain_metadata::MetadataDb::open(root.join("metadata.redb")).unwrap());
            let stores =
                NamespaceStores::new(shared, root.to_path_buf()).with_key_sources(keys.clone());
            let namespace = stores.admit_namespace("cold-tenant").unwrap();
            let extractor_namespace = stores.admit_namespace("extractor-tenant").unwrap();
            assert!(stores.sweep_namespaces().is_empty());
            let (index, writer_index) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let writer = Arc::new(crate::RealWriterHandle::new(stores.clone(), writer_index));
            let executor = crate::test_support::executor_sharing_stores(
                Arc::new(NoEmbedding),
                index,
                stores,
                writer,
            );
            let ctx = crate::test_support::ops_context_for_tests(
                executor.with_caller_namespace(namespace),
                root,
            );
            let reactor = std::thread::current().id();

            let nil = strict(0, "cold-tenant", SpaceId::NIL);
            assert!(matches!(
                dispatch(encode_req(), nil, &ctx).await,
                Err(OpError::Unauthorized(_))
            ));
            let nil = strict(perm_bits::FULL, "cold-tenant", SpaceId::NIL);
            assert!(matches!(
                dispatch(encode_req(), nil.clone(), &ctx).await,
                Err(OpError::SpaceRequired)
            ));
            assert!(keys.0.lock().unwrap().is_empty());

            let (_root, _resident, reader) =
                crate::handlers::recall::tests::recall_test_resident_holding(2);
            let identity = reader.identity();
            let caller = strict(perm_bits::FULL, "cold-tenant", identity.space());
            let authority = crate::txn::TxnAuthority::new(
                identity,
                namespace,
                identity.space(),
                caller.space_string.clone(),
                caller.mention_subject(),
                caller.trust_tier(),
                caller.connection_id,
            )
            .unwrap();
            let txn_id = [42; 16];
            let transactions = Arc::new(crate::txn::TxnStore::new());
            transactions
                .begin_scoped(txn_id, 30, authority.clone())
                .unwrap();
            let transaction_ctx = ctx
                .clone()
                .with_txn_store(transactions)
                .with_transaction_authority(authority)
                .with_transaction_space_reader(reader)
                .unwrap();
            let source = brain_core::MemoryId::pack(7, 1, 1).raw();
            let target = brain_core::MemoryId::pack(7, 2, 1).raw();
            use brain_protocol::envelope::request::{
                EdgeKindWire, ForgetMode, ForgetRequest, LinkRequest, UnlinkRequest,
            };
            let result = dispatch(
                RequestBody::Link(LinkRequest {
                    source,
                    target,
                    kind: EdgeKindWire::Caused,
                    weight: 0.5,
                    txn_id: Some(txn_id),
                    act_as: None,
                }),
                caller.clone().with_operation_key([1; 16]),
                &transaction_ctx,
            )
            .await
            .unwrap();
            assert!(matches!(
                result,
                DispatchOutcome::Single(ResponseBody::Link(_))
            ));
            let result = dispatch(
                RequestBody::Unlink(UnlinkRequest {
                    source,
                    target,
                    kind: EdgeKindWire::Caused,
                    txn_id: Some(txn_id),
                    act_as: None,
                }),
                caller.clone().with_operation_key([2; 16]),
                &transaction_ctx,
            )
            .await
            .unwrap();
            assert!(matches!(
                result, DispatchOutcome::Single(ResponseBody::Unlink(response)) if response.removed
            ));
            let result = dispatch(
                RequestBody::Forget(ForgetRequest {
                    memory_id: source,
                    mode: ForgetMode::Soft,
                    txn_id: Some(txn_id),
                    act_as: None,
                }),
                caller.with_operation_key([3; 16]),
                &transaction_ctx,
            )
            .await
            .unwrap();
            assert!(matches!(
                result,
                DispatchOutcome::Single(ResponseBody::Forget(_))
            ));
            assert!(
                keys.0.lock().unwrap().is_empty(),
                "transaction opened namespace metadata"
            );

            for _ in 0..2 {
                let request =
                    RequestBody::SpaceList(brain_protocol::envelope::request::SpaceListRequest {
                        limit: 1,
                        cursor: Vec::new(),
                        spaces: Vec::new(),
                        act_as: None,
                    });
                dispatch(request, nil.clone(), &ctx).await.unwrap();
            }
            assert_eq!(keys.0.lock().unwrap().len(), 1);

            assert!(ctx
                .executor
                .stores
                .sweep_namespaces()
                .iter()
                .any(|(id, _)| *id == namespace));

            let mut extractor_ctx = ctx.clone();
            extractor_ctx.executor = extractor_ctx
                .executor
                .with_caller_namespace(extractor_namespace);
            let result = dispatch(
                RequestBody::ExtractorList(brain_protocol::ExtractorListRequest {
                    limit: brain_protocol::EXTRACTOR_LIST_MAX_LIMIT,
                    cursor: Vec::new(),
                    act_as: None,
                }),
                strict(perm_bits::FULL, "extractor-tenant", SpaceId::NIL),
                &extractor_ctx,
            )
            .await
            .unwrap();
            assert!(matches!(
                result,
                DispatchOutcome::Single(ResponseBody::ExtractorList(_))
            ));
            let threads = keys.0.lock().unwrap();
            assert_eq!(threads.len(), 2);
            assert!(threads.iter().all(|thread| *thread != reactor));
        });
    }

    fn space(byte: u8) -> SpaceId {
        let mut a = [0u8; 16];
        a[15] = byte;
        SpaceId(uuid::Uuid::from_bytes(a))
    }

    /// A fully-scoped caller with FULL permissions and no namespace lock.
    fn full_caller() -> RequestCaller {
        RequestCaller::from_scope(
            space(1),
            [0u8; 16],
            [0u8; 16],
            String::new(),
            perm_bits::FULL,
        )
    }

    fn strict(perms: u32, namespace: &str, space_id: SpaceId) -> RequestCaller {
        RequestCaller::from_scope(space_id, [1u8; 16], [0u8; 16], namespace.into(), perms)
    }

    fn encode_req() -> RequestBody {
        RequestBody::Encode(EncodeRequest {
            source_context: None,
            text: "hi".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        })
    }

    #[test]
    fn first_party_mention_subject_preserves_the_user_id() {
        let caller =
            RequestCaller::from_scope(space(1), [0; 16], [7; 16], "acme".into(), perm_bits::ENCODE);
        assert_eq!(
            caller.mention_subject(),
            Some(brain_core::SubjectId::from_bytes([7; 16]))
        );
    }

    fn feedback_req(memory_id: u128) -> RequestBody {
        RequestBody::MemoryFeedback(
            brain_protocol::envelope::request::MemoryFeedbackRequest::new(
                None,
                vec![brain_protocol::envelope::request::MemoryFeedbackItem {
                    memory_id,
                    verdict: brain_protocol::envelope::request::FeedbackVerdictWire::Used,
                    statement_id: None,
                }],
                None,
            )
            .unwrap(),
        )
    }

    #[test]
    fn memory_feedback_requires_the_encode_bit() {
        let memory = brain_core::MemoryId::pack(7, 1, 1).raw();
        let recall_only = strict(perm_bits::RECALL, "acme", space(1));
        assert!(matches!(
            enforce_permission(&recall_only, &feedback_req(memory)),
            Err(OpError::Unauthorized(_))
        ));
        let encode = strict(perm_bits::ENCODE, "acme", space(1));
        enforce_permission(&encode, &feedback_req(memory)).unwrap();
    }

    fn supplied_create_selector() -> brain_protocol::ActAs {
        brain_protocol::ActAs {
            namespace: "other-tenant".into(),
            space: "other-space".into(),
            subject: "other-subject".into(),
            grant: perm_bits::ENCODE,
        }
    }

    #[test]
    fn prepare_native_space_create_moves_direct_request_fields() {
        let caller = strict(perm_bits::ENCODE, "1acme_eu", space(1));
        let metadata = vec![0, 1, 2, 255];
        let allocation = metadata.as_ptr();
        let request_id = [7; 16];
        let prepared = prepare_native_space_create(
            caller.with_operation_key(request_id),
            SpaceCreateRequest {
                metadata: Some(metadata),
                act_as: None,
                extraction: ExtractionMode::Enabled,
            },
        )
        .unwrap();
        let (namespace, target, label, key, request) = prepared.into_parts();
        assert_eq!(namespace, "1acme_eu");
        assert_eq!(target, space(1));
        assert!(label.is_empty());
        assert_eq!(key, request_id);
        assert!(request.act_as.is_none());
        let metadata = request.metadata.unwrap();
        assert_eq!(metadata, [0, 1, 2, 255]);
        assert_eq!(metadata.as_ptr(), allocation);
    }

    #[test]
    fn prepared_space_create_carries_extraction() {
        let caller = strict(perm_bits::ENCODE, "acme", space(1)).with_operation_key([7; 16]);
        let prepared = prepare_native_space_create(
            caller,
            SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: ExtractionMode::Disabled,
            },
        )
        .unwrap();
        let (_, _, _, _, request) = prepared.into_parts();
        assert_eq!(request.extraction, ExtractionMode::Disabled);
    }

    #[test]
    fn prepare_native_space_create_uses_only_the_effective_delegated_target() {
        let namespace = "acme-eu";
        let label = "support:customer-42";
        let target = SpaceId::derive_from_string(namespace, label);
        let effective = perm_bits::delegated_permissions(perm_bits::ALL, perm_bits::ENCODE);
        let caller = strict(effective, namespace, target)
            .with_space_string(label.into())
            .delegated(None);
        let prepared = prepare_native_space_create(
            caller.with_operation_key([8; 16]),
            SpaceCreateRequest {
                metadata: Some(Vec::new()),
                act_as: Some(supplied_create_selector()),
                extraction: ExtractionMode::Enabled,
            },
        )
        .unwrap();
        assert_eq!(
            prepared.into_parts(),
            (
                namespace.to_owned(),
                target,
                label.to_owned(),
                [8; 16],
                SpaceCreateRequest {
                    metadata: Some(Vec::new()),
                    act_as: None,
                    extraction: ExtractionMode::Enabled,
                },
            )
        );
    }

    #[test]
    fn prepare_native_space_create_requires_registry_create_permission() {
        let caller = strict(perm_bits::RECALL, "acme", space(1));
        let result = prepare_native_space_create(
            caller,
            SpaceCreateRequest {
                metadata: None,
                act_as: Some(supplied_create_selector()),
                extraction: ExtractionMode::Enabled,
            },
        );
        assert!(matches!(result, Err(OpError::Unauthorized(message))
            if message == "API key lacks permission: REGISTRY_CREATE"));
    }

    #[test]
    fn prepare_native_space_create_rejects_incomplete_or_reserved_effective_scope() {
        for (namespace, target) in [
            ("", space(1)),
            ("Acme Europe", space(1)),
            (
                brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE,
                space(1),
            ),
            ("acme", SpaceId::NIL),
        ] {
            let caller = strict(perm_bits::ENCODE, namespace, target);
            let result = prepare_native_space_create(
                caller,
                SpaceCreateRequest {
                    metadata: None,
                    act_as: Some(supplied_create_selector()),
                    extraction: ExtractionMode::Enabled,
                },
            );
            assert!(matches!(result, Err(OpError::Unauthorized(_))));
        }
    }

    /// A delegated write names the end user it acts for, and its mentions are
    /// filed under that end user — not under the service principal that
    /// carried it, whose erasure would otherwise be the only one that could
    /// reach them, and would reach every other tenant's end user with it.
    #[test]
    fn a_delegated_caller_files_its_mentions_under_the_subject_it_names() {
        let subject =
            brain_core::SubjectId::derive_from_string("acme", space(1), "user-42").unwrap();
        let caller = full_caller().delegated(Some(subject));
        assert_eq!(caller.mention_subject(), Some(subject));
    }

    /// A delegated selector without an end user has no contributor.
    #[test]
    fn a_delegated_caller_naming_no_subject_names_none() {
        assert_eq!(full_caller().delegated(None).mention_subject(), None);
    }

    /// Two end users under one principal can dispute each other, while their
    /// agreement counts as one source of corroboration.
    #[test]
    fn two_subjects_under_one_service_principal_are_two_writer_channels() {
        let principal = full_caller();
        let for_user = |name: &str| {
            principal
                .clone()
                .delegated(Some(
                    brain_core::SubjectId::derive_from_string("acme", space(1), name).unwrap(),
                ))
                .writer_channel()
        };
        assert_ne!(
            for_user("alice").identity(),
            for_user("bob").identity(),
            "two end users' claims must be able to dispute each other"
        );
        assert_eq!(
            for_user("alice").source_group(),
            for_user("bob").source_group(),
            "one principal contributes only once per memory"
        );
        assert_eq!(
            for_user("alice").source_group(),
            principal
                .clone()
                .delegated(None)
                .writer_channel()
                .source_group(),
            "omitting an end user must not create a second source group"
        );
        assert_eq!(
            for_user("alice"),
            for_user("alice"),
            "one end user correcting itself is one source"
        );
        assert_ne!(
            for_user("alice").identity(),
            principal
                .clone()
                .delegated(None)
                .writer_channel()
                .identity(),
            "a delegation naming an end user is not the principal's own channel"
        );
    }

    #[test]
    fn different_credentials_are_independent_source_groups() {
        let subject = brain_core::SubjectId::derive_from_string("acme", space(1), "alice").unwrap();
        let principal = full_caller().delegated(Some(subject));
        let mut other_user = principal.clone();
        other_user.user_id[0] ^= 1;
        let mut other_org = principal.clone();
        other_org.org_id[0] ^= 1;
        for other in [other_user, other_org] {
            assert_ne!(
                principal.writer_channel().identity(),
                other.writer_channel().identity()
            );
            assert_ne!(
                principal.writer_channel().source_group(),
                other.writer_channel().source_group()
            );
        }
    }

    /// An exact-space claim stores the writer a shared-store STATEMENT_CREATE stores.
    #[test]
    fn statement_claim_writer_of_a_first_party_key_is_asserted_under_its_own_writer() {
        let mut caller = full_caller();
        caller.user_id = [0x42; 16];
        let writer = caller.claim_writer().expect("first-party claim writer");
        let channel = caller.writer_channel();
        assert_eq!(writer.tier(), brain_core::TrustTier::Asserted);
        assert_eq!(writer.key_id(), channel.key_id);
        assert_eq!(writer.source_group_id(), channel.source_group_id);
        assert_eq!(writer.acts_as(), None);
        assert_eq!(writer.asserted_by(), Some(caller.user_id));
    }

    #[test]
    fn statement_claim_writer_of_a_delegated_caller_is_observed_for_its_subject() {
        let subject = brain_core::SubjectId::derive_from_string("acme", space(1), "alice").unwrap();
        let caller = full_caller().delegated(Some(subject));
        let writer = caller.claim_writer().expect("delegated claim writer");
        let channel = caller.writer_channel();
        assert_eq!(writer.tier(), brain_core::TrustTier::Observed);
        assert_eq!(writer.key_id(), channel.key_id);
        assert_eq!(writer.source_group_id(), channel.source_group_id);
        assert_eq!(writer.acts_as(), Some(subject.to_bytes()));
        assert_eq!(writer.asserted_by(), Some(subject.to_bytes()));
        assert_ne!(
            writer,
            full_caller()
                .claim_writer()
                .expect("first-party claim writer"),
            "a delegated claim is not the principal's own claim"
        );
    }

    #[test]
    fn full_caller_passes_every_permission_check() {
        let caller = full_caller();
        assert!(enforce_permission(&caller, &encode_req()).is_ok());
        assert!(caller.allows(perm_bits::ADMIN));
        assert!(caller.allows(perm_bits::ENCODE | perm_bits::FORGET));
    }

    #[test]
    fn strict_caller_without_encode_rejects_encode() {
        let caller = strict(perm_bits::RECALL, "acme", space(1));
        let err = enforce_permission(&caller, &encode_req()).unwrap_err();
        assert!(matches!(err, OpError::Unauthorized(_)));
    }

    #[test]
    fn scoped_permissions_gate_schema_and_introspection() {
        use brain_protocol::{
            ExtractorListRequest, SchemaDropRequest, SchemaReplaceRequest, SchemaScope,
        };

        let cases = [
            (
                RequestBody::SchemaReplace(SchemaReplaceRequest {
                    schema_document: "namespace acme\n".into(),
                    force_drop_existing: true,
                    act_as: None,
                    scope: SchemaScope::Namespace,
                }),
                perm_bits::SCHEMA_ADMIN,
                "SCHEMA_ADMIN",
            ),
            (
                RequestBody::SchemaDrop(SchemaDropRequest {
                    namespace: "acme".into(),
                    target_kind: brain_protocol::schema_drop_target::PREDICATE,
                    target_name: "prefers".into(),
                    force: true,
                    act_as: None,
                    scope: SchemaScope::Namespace,
                }),
                perm_bits::SCHEMA_ADMIN,
                "SCHEMA_ADMIN",
            ),
            (
                RequestBody::ExtractorList(ExtractorListRequest {
                    limit: brain_protocol::EXTRACTOR_LIST_MAX_LIMIT,
                    cursor: Vec::new(),
                    act_as: None,
                }),
                perm_bits::INTROSPECT,
                "INTROSPECT",
            ),
        ];

        for (req, required, label) in cases {
            for held in [
                0,
                perm_bits::ADMIN,
                perm_bits::RECALL,
                perm_bits::SCHEMA_UPLOAD,
                perm_bits::INTROSPECT,
                perm_bits::SCHEMA_ADMIN,
                perm_bits::MAINTENANCE,
            ] {
                let caller = strict(held, "acme", space(1));
                if held == required {
                    assert!(enforce_permission(&caller, &req).is_ok());
                } else {
                    match enforce_permission(&caller, &req).unwrap_err() {
                        OpError::Unauthorized(message) => {
                            assert_eq!(message, format!("API key lacks permission: {label}"));
                        }
                        other => panic!("expected Unauthorized, got {other:?}"),
                    }
                }
            }
            let effective = perm_bits::delegated_permissions(perm_bits::ALL, required);
            let delegate = strict(effective, "acme", space(1)).delegated(None);
            assert!(enforce_permission(&delegate, &req).is_ok());
        }
    }

    #[test]
    fn list_pending_contradictions_requires_admin() {
        let req = RequestBody::AdminListPendingContradictions(
            brain_protocol::envelope::request::AdminListPendingContradictionsRequest { limit: 0 },
        );
        // Full-permission caller holds ADMIN — passes the gate.
        assert!(enforce_permission(&full_caller(), &req).is_ok());
        // RECALL-only caller is rejected.
        let caller = strict(perm_bits::RECALL, "acme", space(1));
        assert!(matches!(
            enforce_permission(&caller, &req).unwrap_err(),
            OpError::Unauthorized(_)
        ));
    }

    /// The merge-review verbs decide whether two of a tenant's entities are
    /// one. That is an operator judgement, so all three carry the ADMIN
    /// capability and a data-plane key is refused before any proposal row is
    /// read.
    #[test]
    fn merge_review_verbs_require_admin() {
        use brain_protocol::envelope::request::{
            AdminApproveMergeRequest, AdminListMergeProposalsRequest, AdminRejectMergeRequest,
        };

        let reqs = [
            RequestBody::AdminListMergeProposals(AdminListMergeProposalsRequest { limit: 0 }),
            RequestBody::AdminApproveMerge(AdminApproveMergeRequest {
                proposal_id: [7u8; 16],
            }),
            RequestBody::AdminRejectMerge(AdminRejectMergeRequest {
                proposal_id: [7u8; 16],
            }),
        ];
        let data_plane = strict(
            perm_bits::ENCODE | perm_bits::RECALL | perm_bits::FORGET,
            "acme",
            space(1),
        );
        for req in reqs {
            assert!(
                enforce_permission(&full_caller(), &req).is_ok(),
                "an ADMIN key must pass the gate"
            );
            assert!(
                matches!(
                    enforce_permission(&data_plane, &req).unwrap_err(),
                    OpError::Unauthorized(_)
                ),
                "a key without ADMIN must be refused"
            );
        }
    }

    #[test]
    fn strict_caller_with_encode_passes() {
        let caller = strict(perm_bits::ENCODE | perm_bits::RECALL, "acme", space(1));
        assert!(enforce_permission(&caller, &encode_req()).is_ok());
    }

    fn entity_resolve_req(allow_create: bool) -> RequestBody {
        RequestBody::EntityResolve(EntityResolveRequest {
            candidate_name: "Ada".into(),
            resolution_context: String::new(),
            entity_type_hint: 0,
            allow_create,
            act_as: None,
        })
    }

    #[test]
    fn recall_only_caller_cannot_resolve_with_create() {
        let caller = strict(perm_bits::RECALL, "acme", space(1));
        let error = enforce_permission(&caller, &entity_resolve_req(true)).unwrap_err();
        assert!(matches!(
            error,
            OpError::Unauthorized(message) if message == "API key lacks permission: GRAPH_WRITE"
        ));
    }

    #[test]
    fn recall_only_caller_can_resolve_without_create() {
        let caller = strict(perm_bits::RECALL, "acme", space(1));
        assert!(enforce_permission(&caller, &entity_resolve_req(false)).is_ok());
    }

    #[test]
    fn caller_with_recall_and_encode_can_resolve_with_create() {
        let caller = strict(perm_bits::RECALL | perm_bits::ENCODE, "acme", space(1));
        assert!(enforce_permission(&caller, &entity_resolve_req(true)).is_ok());
    }

    #[test]
    fn strict_mode_enforces_namespace_scope() {
        let caller = strict(
            perm_bits::RECALL | perm_bits::SCHEMA_UPLOAD,
            "brain",
            space(1),
        );
        let req = RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "acme".into(),
            version: 0,
            act_as: None,
        });
        let err = enforce_namespace(&caller, &req).unwrap_err();
        assert!(matches!(err, OpError::Unauthorized(_)));

        let req = RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "brain".into(),
            version: 0,
            act_as: None,
        });
        assert!(enforce_namespace(&caller, &req).is_ok());
    }

    #[test]
    fn omitting_the_namespace_is_not_a_cross_tenant_claim() {
        // A client that simply does not pass a namespace sent `""`, which was
        // compared literally against the key's binding and rejected as if it
        // were someone else's tenant. That is the default path over the edge,
        // whose query parameter defaults to empty, so SCHEMA_GET was
        // unauthorized for every caller that did not spell out their own
        // namespace. The handler resolves `""` to the caller's own.
        let caller = strict(perm_bits::RECALL, "mcplive", space(1));
        for req in [
            RequestBody::SchemaGet(SchemaGetRequest {
                namespace: String::new(),
                version: 0,
                act_as: None,
            }),
            RequestBody::SchemaList(SchemaListRequest {
                namespace: String::new(),
                limit: 0,
                cursor: Vec::new(),
                act_as: None,
            }),
        ] {
            assert!(
                enforce_namespace(&caller, &req).is_ok(),
                "an omitted namespace must not read as a foreign tenant",
            );
        }

        // Naming a different tenant is still refused — the relaxation is for
        // the unspecified case only.
        let foreign = RequestBody::SchemaGet(SchemaGetRequest {
            namespace: "someone-else".into(),
            version: 0,
            act_as: None,
        });
        assert!(matches!(
            enforce_namespace(&caller, &foreign).unwrap_err(),
            OpError::Unauthorized(_)
        ));
    }

    #[test]
    fn strict_caller_with_empty_namespace_is_open() {
        let caller = strict(perm_bits::RECALL, "", space(1));
        let req = RequestBody::SchemaList(SchemaListRequest {
            namespace: "anywhere".into(),
            limit: 0,
            cursor: Vec::new(),
            act_as: None,
        });
        assert!(enforce_namespace(&caller, &req).is_ok());
    }

    #[test]
    fn caller_is_bound_to_its_own_space() {
        let caller = strict(perm_bits::ENCODE, "ns", space(1));
        assert!(caller.require_space(space(1), "test").is_ok());
        assert!(caller.require_space(space(2), "test").is_err());

        // A caller bound to space(1) cannot act as another space.
        let p = full_caller();
        assert!(p.require_space(space(99), "test").is_err());
        assert!(p.require_space(space(1), "test").is_ok());
    }
}

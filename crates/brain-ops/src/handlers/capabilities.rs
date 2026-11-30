//! Handler for the `GET_CAPABILITIES` wire op.
//!
//! Reads the per-shard `OpsContext` slots that gate behaviour and
//! projects them onto a wire `Capabilities` snapshot. The op is
//! intentionally cheap — no embedder calls, no HNSW reads — so a
//! client can warm-up its session without paying for one.
//!
//! Capability bits are derived as follows:
//!
//! * `rerank` — `OpsContext.cross_encoder` is `Enabled`. Reflects
//!   the operator's `[rerank] enabled = true/false` config plus the
//!   model-load outcome at shard spawn (a failed load is a spawn
//!   error, so by the time we get here `Enabled` means a working
//!   encoder).
//! * `pattern_extractor` / `classifier_extractor` / `llm_extractor` —
//!   the registry holds at least one enabled extractor of that kind.
//!   Extraction is always-on; there is no per-tier operator gate. The
//!   LLM bit additionally requires the row to be *wired*: a degraded
//!   row (no API key, unknown model) stays registered for diagnostics
//!   but reports `false`, which tells the client the tier is mute.
//! * `schema_namespaces` — the namespaces with an active schema version in
//!   the CALLER'S OWN store, so the result is `[]` or
//!   `[caller_namespace]`. A shared shard hosts many tenants, and listing
//!   every tenant that has declared schema would leak the tenant roster to
//!   any authenticated caller — which this cannot now do however the caller
//!   is scoped, because a store holds one tenant's declarations. Under
//!   `act_as` the caller is the effective (delegated) identity, so a gateway
//!   sees exactly the tenant it is acting for. Excludes the always-on
//!   `brain` system namespace and empty-string entries.
//! * `vector_dim` — the embedder's output dimensionality. Carried
//!   as a constant here so the wire response stays accurate even when
//!   the dispatcher is a per-shard stub (tests).

use brain_core::ExtractorKind;
use brain_metadata::schema::store::schema_namespaces;
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_protocol::envelope::response::{
    Capabilities, GetCapabilitiesRequest, GetCapabilitiesResponse,
};

use crate::context::{CrossEncoderSlot, OpsContext};
use crate::error::OpError;

/// Embedder output dimensionality, mirroring `brain_embed::VECTOR_DIM`.
/// Part of Brain's substrate contract: a client reads it to size the
/// vectors it sends on the `ENCODE_VECTOR_DIRECT` path.
const VECTOR_DIM_U16: u16 = brain_core::VECTOR_DIM as u16;

/// `caller_namespace` is the AUTH-bound (or, under `act_as`, effective)
/// namespace from the `RequestCaller`, carried for the log line only: the
/// list is bounded by which STORE the caller resolves, not by a name
/// comparison, so a caller that carries no namespace lock sees its own
/// store's declarations and not an unfiltered roster.
pub async fn handle_get_capabilities(
    _req: GetCapabilitiesRequest,
    ctx: &OpsContext,
    caller_namespace: &str,
) -> Result<GetCapabilitiesResponse, OpError> {
    let _ = caller_namespace;
    let rerank = matches!(ctx.cross_encoder, CrossEncoderSlot::Enabled(_));

    // Snapshot the registry under one read lock — three booleans
    // out, no need to hold the lock for the I/O steps below.
    // Extraction is always-on (C0): the bits report whether an extractor of
    // each tier is present (and, for LLM, actually wired). There is no per-tier
    // enable/disable gate.
    let (pattern_extractor, classifier_extractor, llm_extractor) = {
        let registry = ctx.extractor_registry.read();
        let mut pattern = false;
        let mut classifier = false;
        let mut llm = false;
        for ext in registry.iter_enabled() {
            match ext.kind() {
                ExtractorKind::Pattern => pattern = true,
                ExtractorKind::Classifier => classifier = true,
                ExtractorKind::Llm => {
                    // Only wired LLM extractors count — a degraded
                    // row (no API key, unknown model) is registered
                    // for diagnostics but can't produce statements.
                    if ext.is_wired() {
                        llm = true;
                    }
                }
            }
        }
        (pattern, classifier, llm)
    };

    // The CALLER'S OWN schema namespaces, read from the caller's own
    // namespace store (`ns.meta`, where schema lives — a space store holds
    // none). A store holds one tenant's declarations, so this list cannot span
    // namespaces however the caller is scoped — and a capability list that
    // did would be a cross-tenant disclosure from a discovery call
    // (I5: scope comes from the key, never from the request).
    //
    // A failure here downgrades to "no schemas" rather than killing the
    // handler — capability discovery shouldn't poison a session when redb is
    // briefly busy.
    let schema_namespaces: Vec<String> = {
        let rtxn = ctx
            .executor
            .namespace_store()?
            .read_txn()
            .map_err(|e| OpError::Internal(format!("metadata read_txn: {e}")))?;
        match schema_namespaces(&rtxn) {
            Ok(list) => list
                .into_iter()
                .filter(|n| !n.is_empty() && n != SYSTEM_SCHEMA_NAMESPACE)
                .collect(),
            Err(err) => {
                tracing::warn!(
                    target: "brain_ops::capabilities",
                    error = %err,
                    "schema_namespaces read failed; reporting empty list",
                );
                Vec::new()
            }
        }
    };

    Ok(GetCapabilitiesResponse {
        capabilities: Capabilities {
            rerank,
            llm_extractor,
            classifier_extractor,
            pattern_extractor,
            schema_namespaces,
            vector_dim: VECTOR_DIM_U16,
        },
    })
}

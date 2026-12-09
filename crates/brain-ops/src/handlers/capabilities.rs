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
//! * `schema_namespaces` — for a caller with a space, the namespaces its
//!   space's active schema declares names under, which is `[]` or
//!   `[caller_namespace]`, and `[]` for a space that was never created. For
//!   a caller without a space, the namespaces with an active schema version
//!   in the caller's own store. Either way the list never names another
//!   tenant: a space schema declares only its own namespace, and a store
//!   holds one tenant's declarations. Under `act_as` the caller is the
//!   effective (delegated) identity, so a gateway sees exactly the tenant
//!   and space it is acting for. Excludes the always-on `brain` system
//!   namespace and empty-string entries.
//! * `vector_dim` — the embedder's output dimensionality. Carried
//!   as a constant here so the wire response stays accurate even when
//!   the dispatcher is a per-shard stub (tests).

use std::collections::BTreeSet;

use brain_core::ExtractorKind;
use brain_metadata::schema::store::schema_namespaces;
use brain_metadata::space_schema::ActiveSpaceSchema;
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

/// The capabilities of a caller without a space, whose schema namespaces
/// are its own store's.
///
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
    // The CALLER'S OWN schema namespaces, read from the caller's own store.
    // A store holds one tenant's declarations, so this list cannot span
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
            .tenant_store()?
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
    Ok(capabilities(ctx, schema_namespaces))
}

/// The namespaces `schema` declares names under, in order; none for a space
/// without a schema.
#[must_use]
pub fn space_schema_namespaces(schema: Option<&ActiveSpaceSchema>) -> Vec<String> {
    let Some(schema) = schema else {
        return Vec::new();
    };
    let decls = schema.decls();
    let names = decls
        .entity_types()
        .chain(decls.predicates().map(|decl| decl.name()))
        .chain(decls.relation_types().map(|decl| decl.name()));
    names
        .filter_map(|name| {
            name.as_str()
                .split_once(':')
                .map(|(namespace, _)| namespace)
        })
        .filter(|namespace| !namespace.is_empty() && *namespace != SYSTEM_SCHEMA_NAMESPACE)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// The capability snapshot for a caller whose schema namespaces are
/// `schema_namespaces`.
#[must_use]
pub fn capabilities(ctx: &OpsContext, schema_namespaces: Vec<String>) -> GetCapabilitiesResponse {
    let rerank = matches!(ctx.cross_encoder, CrossEncoderSlot::Enabled(_));

    // Snapshot the registry under one read lock — three booleans out.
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

    GetCapabilitiesResponse {
        capabilities: Capabilities {
            rerank,
            llm_extractor,
            classifier_extractor,
            pattern_extractor,
            schema_namespaces,
            vector_dim: VECTOR_DIM_U16,
        },
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{NamespaceId, RequestId, SpaceId};
    use brain_metadata::space_schema::{
        commit_space_schema, read_space_schema, PredicateCardinality, PredicateDecl, QualifiedName,
        SpaceSchemaDecls, SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaRequest,
    };
    use brain_metadata::{MetadataDb, RowScope};
    use brain_storage::wal::Lsn;
    use brain_storage::{NamespaceUuid, SpaceIdentity};

    use super::space_schema_namespaces;

    fn commit(db: &MetadataDb, identity: SpaceIdentity, mode: SpaceSchemaMode, version: u32) {
        let origin = SpaceSchemaOrigin {
            identity,
            namespace: NamespaceId::from(7),
            request_id: RequestId::new(),
            request_digest: [version as u8; 32],
            at_unix_nanos: 1,
        };
        let request = SpaceSchemaRequest::new(origin, mode, version).unwrap();
        commit_space_schema(db.write_txn().unwrap(), &request, Lsn(u64::from(version))).unwrap();
    }

    /// A space reports the namespaces its active schema declares names
    /// under, and none before it declares any or once it declares nothing.
    #[test]
    fn a_space_reports_its_own_schema_namespaces() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let space = SpaceId::new();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(NamespaceId::from(7), space);
        let namespaces = || {
            let rtxn = db.read_txn().unwrap();
            space_schema_namespaces(read_space_schema(&rtxn, scope).unwrap().as_ref())
        };
        assert!(namespaces().is_empty());

        let role = QualifiedName::new("acme:role").unwrap();
        let decls = SpaceSchemaDecls::new(
            vec![
                QualifiedName::new("acme:person").unwrap(),
                QualifiedName::new("crm:account").unwrap(),
            ],
            vec![
                PredicateDecl::new(role.clone(), PredicateCardinality::Single, false, None)
                    .unwrap(),
            ],
            Vec::new(),
        )
        .unwrap();
        commit(&db, identity, SpaceSchemaMode::Merge(decls), 1);
        assert_eq!(namespaces(), ["acme", "crm"]);

        commit(
            &db,
            identity,
            SpaceSchemaMode::Replace(SpaceSchemaDecls::default()),
            2,
        );
        assert!(namespaces().is_empty());
    }
}

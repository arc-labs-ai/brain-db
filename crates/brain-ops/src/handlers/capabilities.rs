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
//! * `schema_namespaces` — the declared namespaces in the caller's active
//!   space overlay. The system namespace is excluded.
//! * `vector_dim` — the embedder's output dimensionality. Carried
//!   as a constant here so the wire response stays accurate even when
//!   the dispatcher is a per-shard stub (tests).

use std::collections::BTreeSet;

use brain_core::ExtractorKind;
use brain_metadata::space_schema::ActiveSpaceSchema;
use brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE;
use brain_protocol::envelope::response::{Capabilities, GetCapabilitiesResponse};

use crate::context::OpsContext;

/// Embedder output dimensionality, mirroring `brain_embed::VECTOR_DIM`.
/// Part of Brain's substrate contract: a client reads it to size the
/// vectors it sends on the `ENCODE_VECTOR_DIRECT` path.
const VECTOR_DIM_U16: u16 = brain_core::VECTOR_DIM as u16;

/// The namespaces `schema` declares names under, in order; none for a space
/// without a schema.
#[must_use]
pub fn space_schema_namespaces(schema: Option<&ActiveSpaceSchema>) -> Vec<String> {
    let Some(schema) = schema else {
        return Vec::new();
    };
    let decls = schema.decls();
    decls
        .entity_types()
        .chain(decls.label_groups().map(|(name, _)| name))
        .chain(decls.predicates().map(|decl| decl.name()))
        .chain(decls.relation_types().map(|decl| decl.name()))
        .map(|name| name.namespace())
        .filter(|namespace| *namespace != SYSTEM_SCHEMA_NAMESPACE)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(str::to_owned)
        .collect()
}

/// The capability snapshot for a caller whose schema namespaces are
/// `schema_namespaces`.
#[must_use]
pub fn capabilities(ctx: &OpsContext, schema_namespaces: Vec<String>) -> GetCapabilitiesResponse {
    let rerank = ctx.cross_encoder.is_enabled();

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
        commit_space_schema, read_space_schema, SpaceSchemaDecls, SpaceSchemaMode,
        SpaceSchemaOrigin, SpaceSchemaRequest,
    };
    use brain_metadata::{MetadataDb, RowScope};
    use brain_protocol::schema::{parse_schema, validate};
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
        commit_space_schema(
            db.statement_write_txn().unwrap(),
            &request,
            Lsn(u64::from(version)),
        )
        .unwrap();
    }

    /// Make `identity` the records owner of `db` with `scope` registered,
    /// on the system baseline schema, as a published space's store is.
    fn publish(db: &MetadataDb, identity: SpaceIdentity, scope: RowScope) {
        use brain_metadata::space_schema::materialize_space_schema_tables;
        use brain_metadata::system_schema::system_declarations;
        use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};

        let baseline = system_declarations()
            .unwrap()
            .baseline()
            .initial(identity)
            .unwrap();
        let wtxn = db.write_txn().unwrap();
        materialize_space_schema_tables(&wtxn).unwrap();
        let mut owner = [0; 64];
        owner[..16].copy_from_slice(identity.namespace().as_bytes());
        owner[16..32].copy_from_slice(identity.space().0.as_bytes());
        owner[32..48].copy_from_slice(identity.generation().as_bytes());
        wtxn.open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
            .unwrap()
            .insert("generation", owner.as_slice())
            .unwrap();
        wtxn.open_table(SPACES_TABLE)
            .unwrap()
            .insert(
                space_key(scope.namespace_id, scope.space_id_bytes),
                SpaceMetadata::new(1, "org:fixture".into(), None),
            )
            .unwrap();
        wtxn.open_table(MetadataDb::SPACE_SCHEMA_GENERATION_TABLE)
            .unwrap()
            .insert(
                (),
                (
                    baseline.effective_epoch(),
                    *baseline.generation_id().as_bytes(),
                ),
            )
            .unwrap();
        wtxn.commit().unwrap();
    }

    /// A space reports the namespace its active schema overlay declares
    /// names under, once however many names it declares, and none before it
    /// declares any or once it declares nothing.
    #[test]
    fn a_space_reports_its_own_schema_namespaces() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
        let space = SpaceId::new();
        let identity =
            SpaceIdentity::new(NamespaceUuid::allocate(), space, uuid::Uuid::now_v7()).unwrap();
        let scope = RowScope::new(NamespaceId::from(7), space);
        publish(&db, identity, scope);
        let namespaces = || {
            let rtxn = db.read_txn().unwrap();
            space_schema_namespaces(read_space_schema(&rtxn, scope).unwrap().as_ref())
        };
        assert!(namespaces().is_empty());

        let acme = parse_schema(
            r#"
            namespace acme
            define entity_type Person { attributes {} }
            define predicate role { kind: Any object: Any stateful: true }
            define label_group quantities { kind: Quantity labels: [capacity: "capacity"] }
            "#,
        )
        .unwrap();
        let decls = SpaceSchemaDecls::from_schema(validate(&acme).unwrap()).unwrap();
        commit(&db, identity, SpaceSchemaMode::Merge(decls), 1);
        assert_eq!(namespaces(), ["acme"]);

        commit(
            &db,
            identity,
            SpaceSchemaMode::Replace(SpaceSchemaDecls::default()),
            2,
        );
        assert!(namespaces().is_empty());
    }
}

//! LLM-tier startup wiring for the per-shard executor: credential
//! resolution and the route to each space's `llm_cache.redb`.
//!
//! Builds the `MaterializeDeps` slots:
//!
//! - A [`StoreCredentialResolver`] over Brain's own credential store, which
//!   is how every namespace gets a serving credential. A deployment holds no
//!   key of its own, so there is nothing else to consult.
//! - The shard's space stores, each of which opened its own
//!   `<space>/llm_cache.redb` beside its rows; a stage finds a memory's cache
//!   through the memory's store.
//!
//! ## No key at boot
//!
//! Nothing here reads a provider key from configuration or the environment.
//! A shard starts with an empty credential store and serves writes
//! immediately; the model derivation stages report per write that the
//! namespace has no credential until a tenant registers one.

use std::sync::Arc;

use brain_extractors::{ClassifierModel, EntityDisambiguator, MaterializeDeps};
use brain_llm::LlmCredentialResolver;
use brain_workers::GlommioClassifierOffload;

use super::credential_resolver::StoreCredentialResolver;
use super::LlmSpawnConfig;

/// LLM-tier deps assembled at shard startup. Threaded into both
/// `MaterializeDeps` (so LLM-kind rows decode into wired
/// extractors) and `OpsContext.llm_cache` (so future ops can
/// reach the cache directly). The optional `disambiguator` slot
/// feeds the extractor worker so the resolver can second-opinion
/// ambiguous-band partial matches.
pub struct LlmDeps {
    /// Per-namespace credential resolution.
    ///
    /// Backed by Brain's own credential store. `None` when a shard is started
    /// without one, which degrades the model derivation stages with a
    /// per-write reason rather than failing the shard.
    pub resolver: Option<Arc<dyn LlmCredentialResolver>>,
    pub cache: Option<Arc<dyn brain_metadata::SpaceStoreOf>>,
    /// Optional partial-match disambiguator. Resolves its credential per
    /// namespace like every other model-backed stage, so the second-opinion
    /// call bills the tenant whose entities it is judging.
    pub disambiguator: Option<Arc<EntityDisambiguator>>,
    /// `[extractors.llm] max_tokens` — the LLM tier's output-token
    /// ceiling. `None` leaves the extractor on its own default.
    pub max_tokens: Option<u32>,
}

impl LlmDeps {
    /// Merge with the existing classifier model and the snapshotted
    /// entity-type qname list into a full [`MaterializeDeps`].
    /// The qname list is what the classifier passes as labels on
    /// every `predict()` call.
    ///
    /// The [`disambiguator`](Self::disambiguator) slot is intentionally
    /// dropped here: it's wired directly into the extractor worker, not
    /// through `MaterializeDeps`. Callers that need it must
    /// [`Arc::clone`] the field before invoking this consumer.
    #[must_use]
    pub fn into_materialize_deps(
        self,
        classifier_model: Option<Arc<dyn ClassifierModel>>,
        entity_type_qnames: Arc<Vec<String>>,
    ) -> MaterializeDeps {
        MaterializeDeps {
            classifier_model,
            entity_type_qnames,
            // A shard runs its workers on the same thread that answers its
            // requests, and the classifier's forward pass is 3.82 s of
            // uninterruptible CPU work per micro-batch. Left on that thread it
            // stalls every request on the shard for its full length — two
            // writes at 3.93 s and 3.86 s against a 1.80 ms median, one per
            // one-second tick — so the pass goes to glommio's blocking pool.
            classifier_offload: Some(Arc::new(GlommioClassifierOffload)),
            credential_resolver: self.resolver,
            llm_cache: self.cache,
            llm_max_tokens: self.max_tokens,
        }
    }
}

/// Build the LLM-tier deps from config + shard directory layout.
/// Always returns a value; a missing key / unopenable cache file
/// produces `None` slots.
///
/// No credential is read here. The resolver answers per namespace from
/// Brain's own store, and `[llm] model` (ferried in via [`LlmSpawnConfig`])
/// only names the model a tenant's extraction runs on when their registered
/// credential does not name one. The `BRAIN__LLM__MODEL` env override has
/// already folded into that config field at load time, so this module never
/// reads the environment directly.
pub fn build_llm_deps(
    stores: brain_planner::executor::context::NamespaceStores,
    llm_cfg: &LlmSpawnConfig,
) -> LlmDeps {
    let resolver = build_credential_resolver(llm_cfg);
    // The disambiguator resolves per namespace, so it exists exactly when
    // credential resolution does.
    let disambiguator = resolver
        .clone()
        .map(|r| Arc::new(EntityDisambiguator::new(r)));
    LlmDeps {
        resolver,
        cache: Some(Arc::new(stores)),
        disambiguator,
        max_tokens: llm_cfg.extractor_max_tokens,
    }
}

/// Build the resolver over Brain's own credential store.
///
/// Returns `None` when a shard is started without a store or without the
/// keys that open it — the shape a test harness uses when it never registers
/// a credential. A `None` resolver degrades the model derivation stages with
/// a per-write reason rather than failing the shard, because a tenant who has
/// not added a key yet should still be able to write.
fn build_credential_resolver(llm_cfg: &LlmSpawnConfig) -> Option<Arc<dyn LlmCredentialResolver>> {
    let credentials = llm_cfg.credentials.clone()?;
    tracing::info!(
        target: "brain_server::llm_setup",
        "resolving LLM credentials per namespace from Brain's credential store",
    );
    Some(Arc::new(StoreCredentialResolver::new(credentials)) as Arc<dyn LlmCredentialResolver>)
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shard_without_a_credential_store_resolves_nothing() {
        // Not an error: writes still land and the non-model derivation
        // stages still run. The model stages report per write that the
        // namespace has no credential.
        assert!(build_credential_resolver(&LlmSpawnConfig::default()).is_none());
    }

    #[test]
    fn into_materialize_deps_threads_resolver_cache_and_labels() {
        let dir = tempfile::tempdir().unwrap();
        let shard: brain_planner::SharedMetadataDb =
            Arc::new(brain_metadata::MetadataDb::open(dir.path().join("metadata.redb")).unwrap());
        let stores =
            brain_planner::executor::context::NamespaceStores::new(shard, dir.path().to_path_buf());
        let deps = LlmDeps {
            max_tokens: None,
            resolver: None,
            cache: Some(Arc::new(stores)),
            disambiguator: None,
        };
        let labels = Arc::new(vec!["brain:Person".to_string()]);
        let materialize = deps.into_materialize_deps(None, labels.clone());
        assert!(materialize.credential_resolver.is_none());
        assert!(materialize.llm_cache.is_some());
        assert!(materialize.classifier_model.is_none());
        assert_eq!(materialize.entity_type_qnames.as_slice(), labels.as_slice());
        assert!(
            materialize.classifier_offload.is_some(),
            "a shard must never leave the forward pass on the thread that \
             serves its requests",
        );
    }
}

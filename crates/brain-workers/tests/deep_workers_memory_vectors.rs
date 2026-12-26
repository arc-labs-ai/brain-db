//! Memory-vector embedding never mixes tenants in one provider call.
//!
//! Guarantees this file proves, through the public [`MemoryVectorTask`]:
//! - **One namespace per call:** two namespaces whose providers report the
//!   same credential identity (none: the operator embedder) and the same
//!   model fingerprint still get separate provider calls, even when both
//!   resolve to one shared dispatcher instance.
//! - **Own provider:** each space's texts go to the dispatcher its own
//!   namespace name resolves, and to no other.
//! - **Routing:** every stored vector is the one computed for that memory's
//!   own text, and is committed to that memory's own (namespace, space).
//! - **Sharing within a namespace:** spaces of one namespace still share a
//!   call, so the namespace wall does not split a tenant's own work.
//!
//! The oracle is what each fake provider received and what the fake owner
//! durably stored per target after the turn.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brain_core::{MemoryId, NamespaceId, SpaceId, VECTOR_DIM};
use brain_embed::{BatchLimits, Dispatcher, EmbedError};
use brain_workers::workers::space_memory_vectors::{
    EmbeddedMemory, MemoryEmbedJob, MemoryEmbedLoad, MemoryEmbedder, MemoryVectorReport,
    MemoryVectorTask, SpaceMemoryVectorPort,
};
use brain_workers::workers::{PortFuture, SpaceDerivationTarget};
use futures_util::FutureExt;

/// Embeds `memory <n> ...` as a vector whose first component is `n` and whose
/// second is this provider's marker; records every batch it receives.
struct RecordingProvider {
    marker: f32,
    batches: Mutex<Vec<Vec<String>>>,
}

impl RecordingProvider {
    fn new(marker: f32) -> Arc<Self> {
        Arc::new(Self {
            marker,
            batches: Mutex::new(Vec::new()),
        })
    }

    fn batches(&self) -> Vec<Vec<String>> {
        self.batches.lock().unwrap().clone()
    }
}

fn memory_number(text: &str) -> u64 {
    text.split_whitespace()
        .nth(1)
        .and_then(|number| number.parse().ok())
        .expect("fixture texts read `memory <n> ...`")
}

/// The namespace a fixture text names: `memory <n> ns<k>`.
fn text_namespace(text: &str) -> u32 {
    text.split_whitespace()
        .nth(2)
        .and_then(|tag| tag.strip_prefix("ns"))
        .and_then(|raw| raw.parse().ok())
        .expect("fixture texts read `memory <n> ns<k>`")
}

impl Dispatcher for RecordingProvider {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { unreachable!("memory vectors embed in batches") })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.batches
            .lock()
            .unwrap()
            .push(texts.iter().map(|text| (*text).to_owned()).collect());
        Box::pin(async move {
            Ok(texts
                .iter()
                .map(|text| {
                    let mut vector = [0.0_f32; VECTOR_DIM];
                    vector[0] = memory_number(text) as f32;
                    vector[1] = self.marker;
                    vector
                })
                .collect())
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }

    fn batch_limits(&self) -> BatchLimits {
        BatchLimits::new(
            NonZeroUsize::new(2048).unwrap(),
            std::num::NonZeroU64::new(300_000).unwrap(),
        )
    }

    /// Every tenant's provider reports the same model, as a shard-bound
    /// operator embedder does.
    fn fingerprint(&self) -> [u8; 16] {
        [7; 16]
    }

    /// No tenant credential: the operator embedder.
    fn credential_identity(&self) -> Option<[u8; 16]> {
        None
    }
}

type ProviderFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Arc<dyn Dispatcher>, EmbedError>> + 'a>>;

/// Resolves a provider from the namespace name the owner reported, and
/// records every resolution.
struct ByName {
    providers: BTreeMap<&'static str, Arc<RecordingProvider>>,
    asked: RefCell<Vec<(SpaceDerivationTarget, String)>>,
}

impl MemoryEmbedder for ByName {
    fn provider<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        namespace_name: &'a str,
    ) -> ProviderFuture<'a> {
        self.asked
            .borrow_mut()
            .push((target, namespace_name.to_owned()));
        let provider = self.providers.get(namespace_name).cloned();
        Box::pin(async move {
            let provider: Arc<dyn Dispatcher> =
                provider.expect("a provider is registered for every fixture namespace");
            Ok(provider)
        })
    }
}

/// Spaces' embedding queues, each with its namespace's name; a commit removes
/// what it settled and records each stored vector under its target.
#[derive(Default)]
struct Owner {
    queues: RefCell<BTreeMap<SpaceDerivationTarget, NamedQueue>>,
    stored: RefCell<BTreeMap<SpaceDerivationTarget, StoredVectors>>,
}

/// The vectors a space stored, each under its memory.
type StoredVectors = Vec<(MemoryId, [f32; 2])>;

/// A space's namespace name and its pending memories with their text.
type NamedQueue = (&'static str, Vec<(MemoryId, String)>);

impl SpaceMemoryVectorPort for Owner {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        let targets = self
            .queues
            .borrow()
            .iter()
            .filter(|(_, (_, queue))| !queue.is_empty())
            .map(|(target, _)| *target)
            .take(limit.get())
            .collect();
        Box::pin(async move { Ok(targets) })
    }

    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
        _deadline: Instant,
    ) -> PortFuture<'_, MemoryEmbedLoad> {
        let (name, jobs) = self
            .queues
            .borrow()
            .get(&target)
            .map(|(name, queue)| {
                (
                    *name,
                    queue
                        .iter()
                        .take(limit.get())
                        .map(|(memory, text)| MemoryEmbedJob::new(*memory, text.clone(), None))
                        .collect(),
                )
            })
            .unwrap_or(("", Vec::new()));
        Box::pin(async move { Ok(MemoryEmbedLoad::new(Arc::from(name), jobs, Vec::new())) })
    }

    fn commit(
        &self,
        target: SpaceDerivationTarget,
        _model_fp: [u8; 16],
        vectors: Vec<EmbeddedMemory>,
        _withdrawn: Vec<MemoryId>,
        _deadline: Instant,
    ) -> PortFuture<'_, usize> {
        if let Some((_, queue)) = self.queues.borrow_mut().get_mut(&target) {
            queue.retain(|(memory, _)| vectors.iter().all(|v| v.memory() != *memory));
        }
        let count = vectors.len();
        self.stored.borrow_mut().entry(target).or_default().extend(
            vectors
                .iter()
                .map(|v| (v.memory(), [v.vector()[0], v.vector()[1]])),
        );
        Box::pin(async move { Ok(count) })
    }
}

fn target(namespace: u32, space: u8) -> SpaceDerivationTarget {
    SpaceDerivationTarget::new(NamespaceId::from(namespace), SpaceId::from([space; 16]))
}

/// Queue `per_space` memories in `target`, numbered uniquely by
/// (namespace, space).
fn seed(owner: &Owner, namespace: u32, space: u8, name: &'static str, per_space: u64) {
    let target = target(namespace, space);
    let space = u64::from(space);
    let queue = (0..per_space)
        .map(|n| {
            let number = u64::from(namespace) * 100_000 + space * 1_000 + n;
            (
                MemoryId::pack(namespace, number, 1),
                format!("memory {number} ns{namespace}"),
            )
        })
        .collect();
    owner.queues.borrow_mut().insert(target, (name, queue));
}

/// Run one turn of a task over `owner` and `embedder`; answers the report's
/// provider call count.
fn one_turn(owner: Rc<Owner>, embedder: Rc<ByName>) -> usize {
    glommio::LocalExecutor::default().run(async move {
        let task = MemoryVectorTask::new(owner, embedder);
        let (_stop_tx, stop_rx) = flume::bounded::<()>(1);
        let stop = stop_rx.recv_async().shared();
        let report = RefCell::new(MemoryVectorReport::default());
        task.turn(&stop, &report).await;
        report.into_inner().calls()
    })
}

/// Every batch a provider received carries texts of exactly one namespace.
fn assert_single_namespace_batches(provider: &RecordingProvider) -> Vec<u32> {
    provider
        .batches()
        .iter()
        .map(|batch| {
            let first = text_namespace(&batch[0]);
            assert!(
                batch.iter().all(|text| text_namespace(text) == first),
                "one provider call mixed namespaces: {batch:?}"
            );
            first
        })
        .collect()
}

/// Every stored vector is its own memory's, lives under its own namespace's
/// target, and came from `marker_of(namespace)`.
fn assert_routed_home(owner: &Owner, marker_of: impl Fn(u32) -> f32) {
    for (target, stored) in owner.stored.borrow().iter() {
        for (memory, [first, marker]) in stored {
            assert_eq!(memory.namespace(), target.namespace(), "stored off-tenant");
            assert_eq!(*first, memory.slot() as f32, "memory got another's vector");
            assert_eq!(
                *marker,
                marker_of(target.namespace().raw()),
                "embedded through another namespace's provider"
            );
        }
    }
}

mod namespace_wall {
    use super::*;

    #[test]
    fn two_namespaces_sharing_one_dispatcher_and_model_get_separate_provider_calls() {
        let shared = RecordingProvider::new(1.0);
        let owner = Rc::new(Owner::default());
        seed(&owner, 1, 0xA1, "tenant-a", 5);
        seed(&owner, 2, 0xB2, "tenant-b", 5);
        let embedder = Rc::new(ByName {
            providers: BTreeMap::from([("tenant-a", shared.clone()), ("tenant-b", shared.clone())]),
            asked: RefCell::default(),
        });

        let calls = one_turn(owner.clone(), embedder);

        assert_eq!(calls, 2, "one call per namespace, even on one dispatcher");
        let mut namespaces = assert_single_namespace_batches(&shared);
        namespaces.sort_unstable();
        assert_eq!(namespaces, vec![1, 2]);
        assert_eq!(shared.batches().iter().map(Vec::len).sum::<usize>(), 10);
        let stored = owner.stored.borrow();
        assert_eq!(stored[&target(1, 0xA1)].len(), 5);
        assert_eq!(stored[&target(2, 0xB2)].len(), 5);
        drop(stored);
        assert_routed_home(&owner, |_| 1.0);
        assert!(owner.queues.borrow().values().all(|(_, q)| q.is_empty()));
    }

    #[test]
    fn each_namespace_is_embedded_only_through_the_provider_its_own_name_resolves() {
        let alpha = RecordingProvider::new(100.0);
        let bravo = RecordingProvider::new(200.0);
        let owner = Rc::new(Owner::default());
        seed(&owner, 1, 0xA1, "tenant-a", 4);
        seed(&owner, 2, 0xB2, "tenant-b", 6);
        let embedder = Rc::new(ByName {
            providers: BTreeMap::from([("tenant-a", alpha.clone()), ("tenant-b", bravo.clone())]),
            asked: RefCell::default(),
        });

        let calls = one_turn(owner.clone(), embedder.clone());

        assert_eq!(calls, 2);
        assert_eq!(assert_single_namespace_batches(&alpha), vec![1]);
        assert_eq!(assert_single_namespace_batches(&bravo), vec![2]);
        assert_eq!(alpha.batches()[0].len(), 4);
        assert_eq!(bravo.batches()[0].len(), 6);
        let mut asked = embedder.asked.borrow().clone();
        asked.sort();
        assert_eq!(
            asked,
            vec![
                (target(1, 0xA1), "tenant-a".to_owned()),
                (target(2, 0xB2), "tenant-b".to_owned()),
            ]
        );
        assert_routed_home(&owner, |namespace| match namespace {
            1 => 100.0,
            _ => 200.0,
        });
    }
}

mod sharing_within_a_namespace {
    use super::*;

    #[test]
    fn spaces_of_one_namespace_share_a_call_while_another_namespace_gets_its_own() {
        let shared = RecordingProvider::new(1.0);
        let owner = Rc::new(Owner::default());
        seed(&owner, 1, 0x01, "tenant-a", 3);
        seed(&owner, 1, 0x02, "tenant-a", 4);
        seed(&owner, 2, 0x01, "tenant-b", 5);
        let embedder = Rc::new(ByName {
            providers: BTreeMap::from([("tenant-a", shared.clone()), ("tenant-b", shared.clone())]),
            asked: RefCell::default(),
        });

        let calls = one_turn(owner.clone(), embedder);

        assert_eq!(calls, 2);
        let mut sizes: Vec<(u32, usize)> = shared
            .batches()
            .iter()
            .map(|batch| (text_namespace(&batch[0]), batch.len()))
            .collect();
        sizes.sort_unstable();
        assert_eq!(sizes, vec![(1, 7), (2, 5)]);
        assert_single_namespace_batches(&shared);
        let stored = owner.stored.borrow();
        assert_eq!(stored[&target(1, 0x01)].len(), 3);
        assert_eq!(stored[&target(1, 0x02)].len(), 4);
        assert_eq!(stored[&target(2, 0x01)].len(), 5);
        drop(stored);
        assert_routed_home(&owner, |_| 1.0);
    }
}

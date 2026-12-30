//! One space's publications apply in the order the WAL logged them.
//!
//! A space's publication frontier only advances: a record applied at a WAL
//! position at or below the frontier is refused. A write that publishes into
//! a space therefore holds that space's turn from before its WAL append until
//! its apply has committed or failed. Writes into different spaces never wait
//! on each other, and a write that publishes nothing takes no turn. A write
//! whose deadline passed while it waited is refused before it logs anything.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::Instant;

use brain_core::{NamespaceId, SpaceId};
use parking_lot::Mutex;

type SpaceKey = (NamespaceId, SpaceId);

/// The turns of every space with a publishing write in flight. A space's
/// entry lives only while a turn for it is held or awaited.
#[derive(Default)]
pub struct PublicationOrder {
    spaces: Arc<Mutex<HashMap<SpaceKey, Weak<tokio::sync::Mutex<()>>>>>,
}

impl PublicationOrder {
    /// Wait for `space`'s turn. Turns are granted first come, first served.
    ///
    /// # Errors
    /// [`TurnDeadline`] when the turn comes after `deadline`; the turn is
    /// passed on at once.
    pub async fn turn(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        deadline: Option<Instant>,
    ) -> Result<PublicationTurn, TurnDeadline> {
        let key = (namespace, space);
        let lock = {
            let mut spaces = self.spaces.lock();
            match spaces.get(&key).and_then(Weak::upgrade) {
                Some(lock) => lock,
                None => {
                    let lock = Arc::new(tokio::sync::Mutex::new(()));
                    spaces.insert(key, Arc::downgrade(&lock));
                    lock
                }
            }
        };
        let guard = lock.lock_owned().await;
        let turn = PublicationTurn {
            guard: Some(guard),
            spaces: Arc::clone(&self.spaces),
            key,
        };
        if deadline.is_some_and(|deadline| Instant::now() > deadline) {
            return Err(TurnDeadline);
        }
        Ok(turn)
    }

    #[cfg(test)]
    fn tracked(&self) -> usize {
        self.spaces.lock().len()
    }
}

/// A write's deadline passed before its space's turn came.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the space's publication turn came after the write's deadline")]
pub struct TurnDeadline;

/// A held turn; the next waiter in the space proceeds when it drops.
pub struct PublicationTurn {
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
    spaces: Arc<Mutex<HashMap<SpaceKey, Weak<tokio::sync::Mutex<()>>>>>,
    key: SpaceKey,
}

impl Drop for PublicationTurn {
    fn drop(&mut self) {
        drop(self.guard.take());
        let mut spaces = self.spaces.lock();
        if spaces
            .get(&self.key)
            .is_some_and(|lock| lock.strong_count() == 0)
        {
            spaces.remove(&self.key);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_turn_that_comes_after_the_writes_deadline_is_refused_and_passed_on() {
        let order = Arc::new(PublicationOrder::default());
        let (namespace, space) = (NamespaceId::SYSTEM, SpaceId::from([3; 16]));
        let first = order.turn(namespace, space, None).await.unwrap();
        let late = {
            let order = Arc::clone(&order);
            let deadline = Instant::now() + std::time::Duration::from_millis(5);
            tokio::spawn(async move { order.turn(namespace, space, Some(deadline)).await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        drop(first);
        assert_eq!(late.await.unwrap().err(), Some(TurnDeadline));
        let next = order
            .turn(
                namespace,
                space,
                Some(Instant::now() + std::time::Duration::from_secs(5)),
            )
            .await;
        assert!(next.is_ok(), "the refused waiter passed the turn on");
        drop(next);
        assert_eq!(order.tracked(), 0);
    }

    #[tokio::test]
    async fn a_space_grants_one_turn_at_a_time_in_arrival_order_and_forgets_idle_spaces() {
        let order = Arc::new(PublicationOrder::default());
        let (namespace, space) = (NamespaceId::SYSTEM, SpaceId::from([1; 16]));
        let first = order.turn(namespace, space, None).await.unwrap();
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut waiters = Vec::new();
        for n in 0..3 {
            let (order, log) = (Arc::clone(&order), Arc::clone(&log));
            waiters.push(tokio::spawn(async move {
                let _turn = order.turn(namespace, space, None).await.unwrap();
                log.lock().push(n);
            }));
            tokio::task::yield_now().await;
        }
        let other = order
            .turn(namespace, SpaceId::from([2; 16]), None)
            .await
            .unwrap();
        assert!(log.lock().is_empty(), "the space's turn is still held");
        drop(other);
        drop(first);
        for waiter in waiters {
            waiter.await.unwrap();
        }
        assert_eq!(*log.lock(), vec![0, 1, 2]);
        assert_eq!(order.tracked(), 0);
    }
}

#[cfg(all(test, not(miri)))]
mod writer_tests {
    use std::sync::Arc;

    use brain_core::{EntityAttributes, EntityId, EntityTypeId, NamespaceId, SessionId, SpaceId};
    use brain_crypto::{generate_kek, KeyRing, Keystore, LogSigner, MemoryReplica};
    use brain_metadata::entity::keys::KeystoreEntityKeys;
    use brain_metadata::{entity_lookup_by_name_tag, RowScope, SubjectId};
    use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};

    use crate::write::{Phase, Write, WriteId};
    use crate::writer::{RealWriterHandle, RecordingWalSink, WalSink};

    type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

    const AT: u64 = 1_700_000_000_000_000_000;

    fn writer_of() -> SubjectId {
        SubjectId::from_bytes([7; 16])
    }

    /// Key sources whose entity keys key exactly one space.
    struct OneSpaceKeys(Arc<Keys>);

    impl NamespaceKeySources for OneSpaceKeys {
        fn key_sources(
            &self,
            _namespace: &brain_storage::NamespacePaths,
        ) -> Result<NamespaceKeys, NamespaceKeyError> {
            Ok(NamespaceKeys {
                entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(self.0.clone())),
                space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
            })
        }
    }

    struct Fixture {
        _dir: tempfile::TempDir,
        writer: RealWriterHandle,
        wal: Arc<RecordingWalSink>,
        keys: Arc<Keys>,
        space: SpaceId,
        person: EntityTypeId,
    }

    /// A WAL whose acknowledgements reach their writers late and out of
    /// order: each append yields a varying number of times after logging.
    struct LateAckWal {
        log: Arc<RecordingWalSink>,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl LateAckWal {
        fn delay(&self) -> usize {
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
                .wrapping_mul(7)
                % 5
        }
    }

    impl WalSink for LateAckWal {
        fn append<'a>(
            &'a self,
            record: brain_storage::wal::WalRecord,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<brain_storage::wal::Lsn, crate::writer::WalSinkError>,
                    > + Send
                    + 'a,
            >,
        > {
            let delay = self.delay();
            Box::pin(async move {
                let lsn = self.log.append(record).await?;
                for _ in 0..delay {
                    tokio::task::yield_now().await;
                }
                Ok(lsn)
            })
        }

        fn append_many<'a>(
            &'a self,
            records: Vec<brain_storage::wal::WalRecord>,
        ) -> std::pin::Pin<
            Box<
                dyn std::future::Future<
                        Output = Result<Vec<brain_storage::wal::Lsn>, crate::writer::WalSinkError>,
                    > + Send
                    + 'a,
            >,
        > {
            let delay = self.delay();
            Box::pin(async move {
                let lsns = self.log.append_many(records).await?;
                for _ in 0..delay {
                    tokio::task::yield_now().await;
                }
                Ok(lsns)
            })
        }
    }

    impl Fixture {
        /// A fixture whose WAL acknowledges appends late and out of order.
        fn with_late_acks() -> Self {
            Self::logging_to(|log| {
                Arc::new(LateAckWal {
                    log,
                    calls: std::sync::atomic::AtomicUsize::new(0),
                }) as Arc<dyn WalSink>
            })
        }

        fn logging_to(sink: impl FnOnce(Arc<RecordingWalSink>) -> Arc<dyn WalSink>) -> Self {
            let dir = tempfile::tempdir().unwrap();
            let space = SpaceId::new();
            let signer = LogSigner::generate().unwrap();
            let keystore = Keystore::open(
                &dir.path().join("keystore"),
                Arc::new(MemoryReplica::new()),
                signer.verifier(),
            )
            .unwrap();
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let keys = Arc::new(KeystoreEntityKeys::for_space(
                keystore,
                ring,
                RowScope::new(NamespaceId::SYSTEM, space),
            ));
            keys.mint_space_key().unwrap();
            keys.mint_subject(writer_of()).unwrap();

            let db = brain_metadata::MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
            let (_, hnsw) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let mut writer = RealWriterHandle::for_tests(Arc::new(db), hnsw);
            writer.stores = writer
                .stores
                .clone()
                .with_key_sources(Arc::new(OneSpaceKeys(Arc::clone(&keys))));
            let wal = Arc::new(RecordingWalSink::new());
            let writer = writer.with_wal_sink(sink(Arc::clone(&wal)));
            let store = writer.store_for(NamespaceId::SYSTEM).unwrap();
            let [person, ..] = brain_metadata::test_support::declare_fixture_entity_types(
                store.db(),
                NamespaceId::SYSTEM.raw(),
            );
            Self {
                _dir: dir,
                writer,
                wal,
                keys,
                space,
                person,
            }
        }

        fn scope(&self) -> RowScope {
            RowScope::new(NamespaceId::SYSTEM, self.space)
        }

        fn create(&self, id: EntityId, name: &str) -> Write {
            Write::single(
                WriteId::new(),
                self.space,
                Phase::UpsertEntity {
                    id,
                    ty: self.person,
                    subject: Some(writer_of()),
                    session: SessionId::NONE,
                    canonical: name.into(),
                    attributes: EntityAttributes::default(),
                    created_at_unix_nanos: AT,
                },
            )
        }

        fn lookup(&self, name: &str) -> Option<EntityId> {
            let store = self.writer.store_for(NamespaceId::SYSTEM).unwrap();
            let rtxn = store.read_txn().unwrap();
            entity_lookup_by_name_tag(&rtxn, self.keys.as_ref(), self.scope(), self.person, name)
                .unwrap()
        }
    }

    #[tokio::test]
    async fn concurrent_writers_in_one_space_with_late_acknowledgements_all_apply_in_wal_order() {
        const EACH: usize = 16;
        let f = Fixture::with_late_acks();
        let writer = |writer: usize| {
            let f = &f;
            async move {
                let mut written = Vec::with_capacity(EACH);
                for n in 0..EACH {
                    let (id, name) = (EntityId::new(), format!("Writer {writer} person {n}"));
                    f.writer
                        .submit(f.create(id, &name))
                        .await
                        .unwrap_or_else(|error| panic!("{name} is written: {error}"));
                    written.push((id, name));
                    tokio::task::yield_now().await;
                }
                written
            }
        };
        let (a, b, c, d) = tokio::join!(writer(0), writer(1), writer(2), writer(3));
        for (id, name) in a.iter().chain(&b).chain(&c).chain(&d) {
            assert_eq!(f.lookup(name), Some(*id), "{name} is found");
        }
        let watermark = f.writer.redb_committed_watermark().load();
        assert!(
            f.wal
                .appended()
                .iter()
                .all(|record| watermark >= record.lsn.raw()),
            "every logged record applied, so the commit watermark covers the whole log"
        );
    }
}

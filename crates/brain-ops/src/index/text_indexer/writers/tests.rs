use std::thread;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_index::WriterPermits;
use tempfile::TempDir;

use super::{build_indexer_writer, scope_handle, LexicalIndexes, LexicalScope, OpenWriter};
use super::{SpaceAddress, SpaceWriters};
use std::sync::Arc;

#[test]
fn release_idle_gives_a_waiting_rebuild_its_writer() {
    let dir = TempDir::new().unwrap();
    let namespace = NamespaceId::SYSTEM;
    let space = SpaceAddress::new(namespace, SpaceId::from([0xA1; 16]));
    let scope = LexicalScope::MemoryText;
    let catalog = brain_storage::NamespaceCatalog::reconcile(
        dir.path(),
        &[(namespace.raw(), "brain".into())],
    )
    .unwrap();
    let keys = crate::test_support::lexical_generation_for_tests(&catalog, space);
    let dirs = crate::test_support::lexical_dirs_for_tests(catalog, [(namespace, keys)]);
    let permits = WriterPermits::new(1, Duration::from_secs(2));
    let indexes = Arc::new(LexicalIndexes::new(dirs, 1, permits.clone()));
    let mut holder = SpaceWriters::new(indexes.clone(), scope);
    let permit = permits.try_acquire().expect("the only writer permit");
    let lexical = indexes.get(space).unwrap();
    let writer = build_indexer_writer(&indexes, space, scope, &lexical).unwrap();
    holder.give_back(
        space,
        OpenWriter {
            writer,
            fields: (),
            commit_gen: scope_handle(&lexical, scope).commit_generation_counter(),
            lexical: Arc::downgrade(&lexical),
            last_used: 0,
            _permit: permit,
        },
    );
    assert_eq!(permits.available(), 0, "the idle writer holds the permit");

    let waiter = {
        let permits = permits.clone();
        thread::spawn(move || {
            let started = Instant::now();
            let acquired = permits.acquire_blocking();
            (acquired, started.elapsed())
        })
    };
    let deadline = Instant::now() + permits.release_bound();
    while !permits.release_requested() {
        assert!(Instant::now() < deadline, "the waiter must request release");
        thread::sleep(Duration::from_millis(1));
    }

    holder.release_idle();

    let (acquired, elapsed) = waiter.join().unwrap();
    let _rebuild_permit = acquired.expect("the idle writer serves the waiting rebuild");
    assert!(elapsed < permits.release_bound(), "waited {elapsed:?}");
}

//! A shard's entity index is rebuilt whole or not at all: a rebuild that
//! panics part-way leaves every entity the index held before still found,
//! and nothing of the unfinished rebuild becomes searchable.

use std::panic::{catch_unwind, AssertUnwindSafe};

use brain_core::EntityId;
use brain_index::{EntityHnswIndex, EntityHnswParams, VECTOR_DIM};

fn entity(n: u8) -> EntityId {
    let mut bytes = [0u8; 16];
    bytes[15] = n;
    bytes[0] = 1;
    EntityId::from_bytes(bytes)
}

fn direction(n: usize) -> [f32; VECTOR_DIM] {
    let mut v = [0.0; VECTOR_DIM];
    v[n % VECTOR_DIM] = 1.0;
    v
}

fn nearest(index: &EntityHnswIndex, n: usize) -> Option<EntityId> {
    index
        .search(&direction(n), 1)
        .unwrap()
        .first()
        .map(|(id, _)| *id)
}

#[test]
fn a_rebuild_that_panics_part_way_leaves_the_index_it_replaced() {
    let mut index = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
    for n in 0..8u8 {
        index.insert(entity(n), &direction(usize::from(n))).unwrap();
    }

    let replacement = (100..108u8).map(|n| {
        if n == 104 {
            panic!("rebuild input failed part-way");
        }
        (entity(n), direction(usize::from(n)))
    });
    let unwound = catch_unwind(AssertUnwindSafe(|| index.rebuild(replacement)));
    assert!(unwound.is_err(), "the rebuild must have panicked");

    assert_eq!(index.len(), 8, "the index keeps exactly what it held");
    for n in 0..8u8 {
        assert_eq!(nearest(&index, usize::from(n)), Some(entity(n)));
    }
    for n in 100..104u8 {
        assert_ne!(
            nearest(&index, usize::from(n)),
            Some(entity(n)),
            "an entity of the unfinished rebuild is not searchable"
        );
    }
}

#[test]
fn a_finished_rebuild_holds_exactly_its_input() {
    let mut index = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
    for n in 0..4u8 {
        index.insert(entity(n), &direction(usize::from(n))).unwrap();
    }
    let report = index
        .rebuild((10..14u8).map(|n| (entity(n), direction(usize::from(n)))))
        .unwrap();
    assert_eq!(report.inserted, 4);
    assert_eq!(index.len(), 4);
    for n in 10..14u8 {
        assert_eq!(nearest(&index, usize::from(n)), Some(entity(n)));
    }
    for n in 0..4u8 {
        assert_ne!(nearest(&index, usize::from(n)), Some(entity(n)));
    }
}

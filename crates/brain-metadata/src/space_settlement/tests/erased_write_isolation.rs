use brain_core::MemoryId;

use crate::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};

use super::*;

#[test]
fn settling_one_batch_member_keeps_the_other_forgotten_member_redacted() {
    let first = Ledger::new();
    let second_write = WriteKey::new(first.write.lsn(), 1);
    let first_id = MemoryId::pack(7, 1, 1);
    let second_id = MemoryId::pack(7, 1, 2);
    let txn = first.db.begin_write().unwrap();
    let scope = crate::RowScope::from_bytes(7, [2; 16]);
    txn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(
            space_key(scope.namespace_id, scope.space_id_bytes),
            SpaceMetadata::new(1, String::new(), None),
        )
        .unwrap();
    for (write, id) in [(first.write, first_id), (second_write, second_id)] {
        settlement_erased_release::accept(&txn, write, id, &[Stage::Embedding]);
        crate::test_support::write_memory(&txn, scope, id).unwrap();
        crate::test_support::hard_forget_memory(&txn, id);
        crate::space_derivation::remove_memory_write_identity(&txn, id).unwrap();
    }
    txn.commit().unwrap();

    let embedding =
        |write, id| crate::space_derivation::memory_obligation(write, id, Stage::Embedding);
    first.run(6, embedding(first.write, first_id));
    {
        let read = first.db.begin_read().unwrap();
        let erased = read.open_table(ERASED_MEMORIES).unwrap();
        let writes = read.open_table(ERASED_WRITES).unwrap();
        assert!(erased.get(first_id.to_be_bytes()).unwrap().is_none());
        assert!(writes.get(first.write.key()).unwrap().is_none());
        assert!(erased.get(second_id.to_be_bytes()).unwrap().is_some());
        assert_eq!(
            writes.get(second_write.key()).unwrap().unwrap().value(),
            second_id.to_be_bytes()
        );
    }

    let second = Ledger {
        db: first.db,
        write: second_write,
    };
    second.run(8, embedding(second_write, second_id));
    assert!(second.journal().iter().any(|item| matches!(
        item.event(),
        WriteEvent::Completed { obligation, .. }
            if obligation.stage() == Stage::Embedding
                && obligation.item() == MemoryId::NULL.to_be_bytes()
    )));
    let read = second.db.begin_read().unwrap();
    assert!(read
        .open_table(ERASED_MEMORIES)
        .unwrap()
        .is_empty()
        .unwrap());
    assert!(read.open_table(ERASED_WRITES).unwrap().is_empty().unwrap());
}

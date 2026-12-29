use std::error::Error;

use brain_metadata::tables::memory::{decode_memory_row, RAW_MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use redb::ReadableTable;

#[test]
fn corrupt_archive_reports_table_key_and_cause() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let key = [0xab; 16];
    let write = db.write_txn().unwrap();
    {
        let mut rows = write.open_table(RAW_MEMORIES_TABLE).unwrap();
        rows.insert(key, &[0xff][..]).unwrap();
    }
    write.commit().unwrap();

    let read = db.read_txn().unwrap();
    let rows = read.open_table(RAW_MEMORIES_TABLE).unwrap();
    let guard = rows.get(key).unwrap().unwrap();
    let refusal = decode_memory_row(key, guard.value()).unwrap_err();
    let message = refusal.to_string();
    assert!(message.contains("memories"));
    assert!(message.contains(&format!("{key:02x?}")));
    assert!(refusal.source().is_some());
}

//! Diagnostic: for each timeline index key, reconstruct the key from the
//! memory row's own fields (exactly as `encode_cursor` does) and report any
//! component that differs. A mismatch means a resume cursor minted from a
//! row will not equal that row's real index key — the descending-pagination
//! duplicate bug.
//!
//!   cargo run -p brain-metadata --example dump_timeline_diff -- <metadata.redb> [space_hex]

use brain_metadata::tables::memory::{
    space_timeline_created_at, space_timeline_key, space_timeline_memory_id,
    space_timeline_session_id, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    SPACE_TIMELINE_KEY_LEN,
};
use redb::{Database, ReadableDatabase, ReadableTable};

fn be64(b: &[u8]) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(b);
    u64::from_be_bytes(a)
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: <metadata.redb> [space_hex]");
    let space_filter: Option<[u8; 16]> = std::env::args().nth(2).map(|h| {
        let mut a = [0u8; 16];
        for (i, s) in a.iter_mut().enumerate() {
            *s = u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap();
        }
        a
    });

    let db = Database::open(&path).expect("open redb");
    let rtxn = db.begin_read().expect("read txn");
    let tt = rtxn
        .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
        .expect("timeline");
    let mt = rtxn.open_table(MEMORIES_TABLE).expect("memories");

    let mut checked = 0u64;
    let mut mism_created = 0u64;
    let mut mism_context = 0u64;
    let mut mism_memid = 0u64;
    let mut mism_ns = 0u64;
    let mut mism_space = 0u64;
    let mut examples = 0;

    for entry in tt.iter().expect("iter") {
        let (k, _) = entry.expect("row");
        let Ok(key) = <&[u8; SPACE_TIMELINE_KEY_LEN]>::try_from(k.value()) else {
            continue;
        };
        let mut space = [0u8; 16];
        space.copy_from_slice(&key[4..20]);
        if let Some(f) = space_filter {
            if space != f {
                continue;
            }
        }
        let id = space_timeline_memory_id(key);
        let Some(row) = mt.get(&id).expect("get").map(|g| g.value()) else {
            continue;
        };
        let recon = space_timeline_key(
            row.namespace_id,
            row.space_id_bytes,
            row.created_at_unix_nanos,
            row.session_id,
            row.memory_id_bytes,
        );
        checked += 1;
        if &recon != key {
            let key_ns = be64(&[0, 0, 0, 0, key[0], key[1], key[2], key[3]]);
            let key_created = space_timeline_created_at(key);
            let key_ctx = space_timeline_session_id(key);
            if recon[0..4] != key[0..4] {
                mism_ns += 1;
            }
            if recon[4..20] != key[4..20] {
                mism_space += 1;
            }
            if space_timeline_created_at(&recon) != key_created {
                mism_created += 1;
            }
            if space_timeline_session_id(&recon) != key_ctx {
                mism_context += 1;
            }
            if space_timeline_memory_id(&recon) != id {
                mism_memid += 1;
            }
            if examples < 5 {
                examples += 1;
                println!(
                    "MISMATCH: key(ns={key_ns} created={key_created} ctx={key_ctx}) vs row(ns={} created={} ctx={})",
                    row.namespace_id, row.created_at_unix_nanos, row.session_id
                );
            }
        }
    }

    println!("\n== checked {checked} rows ==");
    println!("mismatched: namespace={mism_ns} space={mism_space} created_at={mism_created} context={mism_context} memory_id={mism_memid}");
}

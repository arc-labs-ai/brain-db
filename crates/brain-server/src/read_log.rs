//! §12's read log, for operator reads: one hash-chained file per namespace,
//! `ns/<id>/read_log.redb`, beside that namespace's erasure receipt chain.
//!
//! Each entry carries `(when, acting principal, scope, operation, rows
//! returned, outcome)` and no content, and links to the one before it by
//! BLAKE3, so a removed or edited entry breaks every later link (§12:
//! "hash-chained … one chain per namespace"). A refused read is logged as
//! well as a served one.
//!
//! ponytail: the chain is not engine-signed and its head is not anchored to
//! write-once storage (§12's other two properties); add both when the
//! keystore signer reaches the shard's read path.

use std::path::Path;

use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};

/// The read log's file name, under the namespace's directory.
pub const READ_LOG_FILE: &str = "read_log.redb";

const ENTRIES: TableDefinition<'static, u64, &[u8]> = TableDefinition::new("read_log");

/// One logged read. No content: who, what scope, which operation, how many
/// rows, and whether it was served.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReadLogEntry {
    pub seq: u64,
    /// BLAKE3 of the previous entry's JSON, all zeros for the first.
    pub prev: String,
    pub at_unix_ms: u64,
    /// Who read: the admin token's identity, never the token itself.
    pub principal: String,
    pub namespace: u32,
    pub space_hex: String,
    pub operation: String,
    pub rows_returned: u64,
    /// `"served"`, or `"refused: <reason>"`.
    pub outcome: String,
}

/// Append one entry to `dir`'s read log, chained to its head.
///
/// # Errors
/// The log could not be opened or written.
#[allow(clippy::too_many_arguments)]
pub fn append(
    dir: &Path,
    principal: &str,
    namespace: u32,
    space: [u8; 16],
    operation: &str,
    rows_returned: u64,
    outcome: &str,
) -> Result<ReadLogEntry, String> {
    let db = Database::create(dir.join(READ_LOG_FILE)).map_err(|e| e.to_string())?;
    let txn = db.begin_write().map_err(|e| e.to_string())?;
    let entry = {
        let mut table = txn.open_table(ENTRIES).map_err(|e| e.to_string())?;
        let (seq, prev) = match table.last().map_err(|e| e.to_string())? {
            Some((k, v)) => (k.value() + 1, blake3::hash(v.value()).to_hex().to_string()),
            None => (1, "0".repeat(64)),
        };
        let entry = ReadLogEntry {
            seq,
            prev,
            at_unix_ms: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                .unwrap_or(0),
            principal: principal.to_owned(),
            namespace,
            space_hex: space.iter().map(|b| format!("{b:02x}")).collect(),
            operation: operation.to_owned(),
            rows_returned,
            outcome: outcome.to_owned(),
        };
        let json = serde_json::to_vec(&entry).map_err(|e| e.to_string())?;
        table
            .insert(seq, json.as_slice())
            .map_err(|e| e.to_string())?;
        entry
    };
    txn.commit().map_err(|e| e.to_string())?;
    Ok(entry)
}

/// Every entry of `dir`'s read log, after checking each link.
///
/// # Errors
/// The log could not be read, or a link does not match.
pub fn read_verified(dir: &Path) -> Result<Vec<ReadLogEntry>, String> {
    let path = dir.join(READ_LOG_FILE);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let db = Database::open(path).map_err(|e| e.to_string())?;
    let txn = db.begin_read().map_err(|e| e.to_string())?;
    let table = txn.open_table(ENTRIES).map_err(|e| e.to_string())?;
    let mut prev = "0".repeat(64);
    let mut out = Vec::new();
    for item in table.iter().map_err(|e| e.to_string())? {
        let (_, v) = item.map_err(|e| e.to_string())?;
        let entry: ReadLogEntry = serde_json::from_slice(v.value()).map_err(|e| e.to_string())?;
        if entry.prev != prev {
            return Err(format!("read log broken at entry {}", entry.seq));
        }
        prev = blake3::hash(v.value()).to_hex().to_string();
        out.push(entry);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Entries chain, and editing one breaks the chain from there on.
    #[test]
    fn entries_chain_and_an_edit_is_detected() {
        let dir = tempfile::tempdir().unwrap();
        append(
            dir.path(),
            "admin:ab",
            1,
            [2; 16],
            "space-archive",
            5,
            "served",
        )
        .unwrap();
        append(
            dir.path(),
            "admin:ab",
            1,
            [2; 16],
            "space-archive",
            0,
            "refused: x",
        )
        .unwrap();
        let entries = read_verified(dir.path()).unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(
            entries[1].prev,
            blake3::hash(&serde_json::to_vec(&entries[0]).unwrap())
                .to_hex()
                .to_string()
        );

        let db = Database::open(dir.path().join(READ_LOG_FILE)).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut t = txn.open_table(ENTRIES).unwrap();
            let mut forged = entries[0].clone();
            forged.rows_returned = 999;
            let json = serde_json::to_vec(&forged).unwrap();
            t.insert(1u64, json.as_slice()).unwrap();
        }
        txn.commit().unwrap();
        drop(db);
        assert!(
            read_verified(dir.path()).is_err(),
            "an edited entry breaks the chain"
        );
    }
}

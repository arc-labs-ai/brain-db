//! How the shard names snapshot directories and assembles a snapshot's
//! manifest. Private to `shard`: a snapshot is created only by the shard that
//! takes it.

#![cfg(target_os = "linux")]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use super::snapshot_manifest::FileDigest;

/// The id of a completed snapshot directory, whose name is its id in
/// decimal digits only. Any other name is not a snapshot.
pub fn parse_snapshot_id(name: &str) -> Option<u64> {
    if !name.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    name.parse().ok()
}

/// The directory a snapshot is written into before it is renamed onto
/// `final_dir`.
pub fn staging_dir(final_dir: &Path) -> PathBuf {
    final_dir.with_extension("tmp")
}

/// The id of a snapshot still in its staging directory.
pub fn parse_staging_snapshot_id(name: &str) -> Option<u64> {
    parse_snapshot_id(name.strip_suffix(".tmp")?)
}

/// Builds a manifest for a bundle the shard has just written.
pub trait NewSnapshotManifest {
    fn new(
        snapshot_lsn: u64,
        checkpoint_id: u64,
        shard_uuid: String,
        taken_at_unix_nanos: u64,
        files: BTreeMap<String, FileDigest>,
        memory_graph_present: bool,
    ) -> Self;
}

//! Snapshot membership for files relative to one namespace's directory.

use std::path::{Component, Path, PathBuf};

use crate::layout::{
    AIDS_CACHE_FILE, ENTITY_HNSW_FILE, ENTITY_KEYSTORE_FILE, KEYSTORE_DIR, LLM_CACHE_DB_FILE,
    MEMORY_TEXT_TANTIVY_DIR, METADATA_DB_FILE, REGISTRY_SPACES_KEYSTORE_FILE, SPACES_KEYSTORE_FILE,
    SPACE_DERIVED_DIR, STATEMENTS_TANTIVY_DIR, STATEMENT_HNSW_FILE,
};

/// Why a path is in a snapshot or out of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Membership {
    /// Authoritative: an answer depends on it and nothing rebuilds it.
    Included,
    /// Authoritative database whose plaintext vectors require a producer's purge proof.
    IncludedPlaintextBearing,
    /// Reconstructible from what is included.
    ExcludedDerived,
    /// Plaintext content that remains readable after key destruction.
    ExcludedPlaintext,
    /// Key material that would make a snapshot of sealed rows readable.
    ExcludedKeyMaterial,
}

/// A producer's attestation that one snapshot database's entity-vector table is purged.
///
/// This module does not inspect database contents. The producer must commit the
/// purge of `ENTITY_VECTORS_TABLE` before constructing this proof and prevent
/// further writes to the snapshot database. The proof covers only the exact
/// path supplied, using the same namespace-relative spelling as the snapshot.
#[derive(Debug, PartialEq, Eq)]
pub struct EntityVectorsPurged {
    database: PathBuf,
}

impl EntityVectorsPurged {
    /// Attest that the producer has purged entity vectors from this snapshot database.
    ///
    /// Call only after the purge is committed to the bytes being snapshotted;
    /// writes after the purge invalidate the attestation.
    #[must_use]
    pub fn after_purge(database: impl Into<PathBuf>) -> Self {
        Self {
            database: database.into(),
        }
    }
}

/// Classify one path inside a namespace directory.
///
/// Excluded directories exclude their entire subtree, including names added
/// by future writers. Plaintext vectors and retrieval aids are excluded at
/// every depth. Key material takes precedence over plaintext content, which
/// takes precedence over derived membership.
///
/// Unrecognised paths are included. Authoritative databases remain included
/// and require a producer's purge proof for a no-plaintext-index claim.
///
/// The `entity_vectors/` exclusion anticipates the planned move of entity
/// vectors into per-space frames in
/// `crates/brain-metadata/src/entity/vector_frames.rs`. It matches no current
/// layout path: entity vectors currently reside in a metadata database table.
#[must_use]
pub fn classify(relative: &Path) -> Membership {
    if relative.components().any(|component| {
        matches!(component, Component::Normal(name)
            if name == KEYSTORE_DIR
                || name == ENTITY_KEYSTORE_FILE
                || name == SPACES_KEYSTORE_FILE
                || name == REGISTRY_SPACES_KEYSTORE_FILE)
    }) {
        return Membership::ExcludedKeyMaterial;
    }

    if relative.components().any(|component| {
        matches!(component, Component::Normal(name)
            if name == "entity_vectors" || name == AIDS_CACHE_FILE)
    }) {
        return Membership::ExcludedPlaintext;
    }

    if relative.components().any(|component| {
        matches!(component, Component::Normal(name)
            if name == SPACE_DERIVED_DIR
                || name == STATEMENTS_TANTIVY_DIR
                || name == MEMORY_TEXT_TANTIVY_DIR
                || name == ENTITY_HNSW_FILE
                || name == STATEMENT_HNSW_FILE
                || name == LLM_CACHE_DB_FILE)
    }) {
        return Membership::ExcludedDerived;
    }

    if relative
        .file_name()
        .is_some_and(|name| name == "rows.redb" || name == METADATA_DB_FILE)
    {
        return Membership::IncludedPlaintextBearing;
    }

    Membership::Included
}

/// Partition namespace files without losing duplicates or input order.
#[must_use]
pub fn partition<'p>(
    paths: impl IntoIterator<Item = &'p Path>,
) -> (Vec<&'p Path>, Vec<(&'p Path, Membership)>) {
    let mut included = Vec::new();
    let mut excluded = Vec::new();
    for path in paths {
        match classify(path) {
            Membership::Included | Membership::IncludedPlaintextBearing => included.push(path),
            membership => excluded.push((path, membership)),
        }
    }
    (included, excluded)
}

/// Refuse the first excluded path or database without a matching purge proof.
///
/// A path set cannot establish whether an authoritative database contains
/// plaintext vectors. Acceptance of a database relies on the producer's
/// attestation for those snapshot bytes. Proofs never admit excluded content,
/// derived indexes or key material. Unknown paths retain included membership;
/// acceptance is not a content inspection of those files.
pub fn holds_no_plaintext_index<'p>(
    included: impl IntoIterator<Item = &'p Path>,
    purged: &[EntityVectorsPurged],
) -> Result<(), &'p Path> {
    for path in included {
        match classify(path) {
            Membership::Included => {}
            Membership::IncludedPlaintextBearing
                if purged.iter().any(|proof| proof.database.as_path() == path) => {}
            _ => return Err(path),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{NamespacePaths, SpacePaths};
    use crate::namespace_catalog::NamespaceUuid;

    fn namespace_paths() -> NamespacePaths {
        NamespacePaths::at("snapshot-shard", NamespaceUuid::allocate())
    }

    fn space_paths() -> SpacePaths {
        SpacePaths::at("", brain_core::SpaceId(uuid::Uuid::nil()))
    }

    fn relative(namespace: &NamespacePaths, path: PathBuf) -> PathBuf {
        path.strip_prefix(namespace.root()).unwrap().to_path_buf()
    }

    #[test]
    fn space_tip_and_sealed_vectors_are_authoritative() {
        let space = space_paths();
        for path in [space.tip(), space.vector_segment(0)] {
            assert_eq!(classify(&path), Membership::Included, "{path:?}");
        }
    }

    #[test]
    fn authoritative_databases_are_plaintext_bearing() {
        let namespace = namespace_paths();
        for path in [
            space_paths().root().join("rows.redb"),
            relative(&namespace, namespace.metadata_db()),
        ] {
            assert_eq!(classify(&path), Membership::IncludedPlaintextBearing);
        }
    }

    #[test]
    fn derived_subtrees_exclude_names_unknown_to_the_classifier() {
        let derived = space_paths().derived();
        for path in [
            derived.clone(),
            derived.join("something-new.idx"),
            derived.join("future-index").join("nested").join("postings"),
        ] {
            assert_eq!(classify(&path), Membership::ExcludedDerived, "{path:?}");
        }
    }

    #[test]
    fn aids_are_excluded_at_every_depth() {
        let namespace = namespace_paths();
        for path in [
            relative(&namespace, namespace.aids_cache()),
            space_paths().root().join(AIDS_CACHE_FILE),
        ] {
            assert_eq!(classify(&path), Membership::ExcludedPlaintext, "{path:?}");
        }
    }

    #[test]
    fn anticipated_entity_vector_directory_is_excluded_at_every_depth() {
        for path in [
            space_paths().root().join("entity_vectors/0000000000.vec"),
            PathBuf::from("entity_vectors/0000000000.vec"),
            PathBuf::from("another-directory/entity_vectors/0000000000.vec"),
            space_paths()
                .derived()
                .join("entity_vectors/0000000000.vec"),
        ] {
            assert_eq!(classify(&path), Membership::ExcludedPlaintext, "{path:?}");
        }
    }

    #[test]
    fn namespace_keys_and_future_keystore_files_are_excluded() {
        let namespace = namespace_paths();
        for path in [
            namespace.spaces_keystore(),
            namespace.registry_spaces_keystore(),
            namespace.entity_keystore(),
            namespace.keystore_dir().join("future.keys"),
        ] {
            let path = relative(&namespace, path);
            assert_eq!(classify(&path), Membership::ExcludedKeyMaterial);
        }
        assert_eq!(
            classify(Path::new(REGISTRY_SPACES_KEYSTORE_FILE)),
            Membership::ExcludedKeyMaterial
        );
        let nested = space_paths()
            .derived()
            .join(KEYSTORE_DIR)
            .join(ENTITY_KEYSTORE_FILE);
        assert_eq!(classify(&nested), Membership::ExcludedKeyMaterial);
    }

    #[test]
    fn namespace_indexes_are_derived_and_arena_is_authoritative() {
        let namespace = namespace_paths();
        for directory in [
            namespace.statements_tantivy(),
            namespace.memory_text_tantivy(),
        ] {
            let directory = relative(&namespace, directory);
            assert_eq!(classify(&directory), Membership::ExcludedDerived);
            assert_eq!(
                classify(&directory.join("new-segment/postings")),
                Membership::ExcludedDerived,
            );
        }
        for file in [
            namespace.entity_hnsw(),
            namespace.statement_hnsw(),
            namespace.llm_cache_db(),
        ] {
            assert_eq!(
                classify(&relative(&namespace, file)),
                Membership::ExcludedDerived
            );
        }
        // The snapshot includes the checksum-verified arena and its bound embedding model.
        let arena = relative(&namespace, namespace.arena());
        assert_eq!(classify(&arena), Membership::Included);
        assert_eq!(holds_no_plaintext_index([arena.as_path()], &[]), Ok(()));
    }

    #[test]
    fn unknown_root_files_are_included() {
        assert_eq!(
            classify(Path::new("new-authoritative-file.bin")),
            Membership::Included,
        );
        assert_eq!(classify(Path::new("")), Membership::Included);
    }

    #[test]
    fn component_boundaries_do_not_exclude_similarly_named_authoritative_paths() {
        for path in [
            PathBuf::from("aids.cache.sealed"),
            PathBuf::from("entity_vectors.sealed/0000000000.vec"),
            PathBuf::from("keystore-manifest"),
            space_paths().root().join("derived-manifest"),
        ] {
            assert_eq!(classify(&path), Membership::Included, "{path:?}");
        }
    }

    #[test]
    fn snapshot_guard_refuses_rows_without_proof_and_accepts_the_same_set_with_proof() {
        let space = space_paths();
        let tip = space.tip();
        let vectors = space.vector_segment(0);
        let rows = space.root().join("rows.redb");
        let paths = [tip.as_path(), vectors.as_path(), rows.as_path()];
        assert_eq!(holds_no_plaintext_index(paths, &[]), Err(rows.as_path()),);
        let proof = EntityVectorsPurged::after_purge(&rows);
        assert_eq!(holds_no_plaintext_index(paths, &[proof]), Ok(()));
    }

    #[test]
    fn purge_proofs_cover_only_the_named_database() {
        let namespace = namespace_paths();
        let metadata = relative(&namespace, namespace.metadata_db());
        let rows = space_paths().root().join("rows.redb");
        let paths = [rows.as_path(), metadata.as_path()];
        assert_eq!(
            holds_no_plaintext_index([metadata.as_path()], &[]),
            Err(metadata.as_path()),
        );
        assert_eq!(
            holds_no_plaintext_index(paths, &[EntityVectorsPurged::after_purge(&rows)]),
            Err(metadata.as_path()),
        );
        assert_eq!(
            holds_no_plaintext_index(paths, &[EntityVectorsPurged::after_purge(&metadata)]),
            Err(rows.as_path()),
        );
        assert_eq!(
            holds_no_plaintext_index(
                paths,
                &[
                    EntityVectorsPurged::after_purge(&rows),
                    EntityVectorsPurged::after_purge(&metadata),
                ]
            ),
            Ok(()),
        );
    }

    #[test]
    fn snapshot_guard_accepts_sealed_paths_and_names_the_first_plaintext_refusal() {
        let space = space_paths();
        let tip = space.tip();
        let vectors = space.vector_segment(0);
        let rows = space.root().join("rows.redb");
        let namespace = namespace_paths();
        let aids = relative(&namespace, namespace.aids_cache());
        assert_eq!(
            holds_no_plaintext_index([tip.as_path(), vectors.as_path()], &[]),
            Ok(()),
        );
        assert_eq!(
            holds_no_plaintext_index([tip.as_path(), aids.as_path(), rows.as_path()], &[]),
            Err(aids.as_path()),
        );
        assert_eq!(
            holds_no_plaintext_index([rows.as_path(), aids.as_path()], &[]),
            Err(rows.as_path()),
        );
        assert_eq!(
            holds_no_plaintext_index(std::iter::empty::<&Path>(), &[]),
            Ok(())
        );
    }

    #[test]
    fn purge_proofs_do_not_admit_excluded_paths() {
        let namespace = namespace_paths();
        for path in [
            space_paths().derived().join("something-new.idx"),
            relative(&namespace, namespace.spaces_keystore()),
            relative(&namespace, namespace.aids_cache()),
        ] {
            assert_eq!(
                holds_no_plaintext_index([path.as_path()], &[]),
                Err(path.as_path()),
            );
            assert_eq!(
                holds_no_plaintext_index(
                    [path.as_path()],
                    &[EntityVectorsPurged::after_purge(&path)],
                ),
                Err(path.as_path()),
            );
        }
    }

    #[test]
    fn partition_preserves_every_path_its_reason_and_duplicates() {
        let space = space_paths();
        let namespace = namespace_paths();
        let tip = space.tip();
        let vectors = space.vector_segment(0);
        let rows = space.root().join("rows.redb");
        let metadata = relative(&namespace, namespace.metadata_db());
        let derived = space.derived().join("something-new.idx");
        let aids = relative(&namespace, namespace.aids_cache());
        let keys = relative(&namespace, namespace.spaces_keystore());
        let paths = [
            tip.as_path(),
            derived.as_path(),
            aids.as_path(),
            vectors.as_path(),
            rows.as_path(),
            metadata.as_path(),
            keys.as_path(),
            tip.as_path(),
            rows.as_path(),
        ];
        let (included, excluded) = partition(paths);

        assert_eq!(
            included.len().checked_add(excluded.len()),
            Some(paths.len())
        );
        assert_eq!(
            included,
            [
                tip.as_path(),
                vectors.as_path(),
                rows.as_path(),
                metadata.as_path(),
                tip.as_path(),
                rows.as_path(),
            ]
        );
        assert_eq!(
            excluded,
            [
                (derived.as_path(), Membership::ExcludedDerived),
                (aids.as_path(), Membership::ExcludedPlaintext),
                (keys.as_path(), Membership::ExcludedKeyMaterial),
            ],
        );
        assert_eq!(
            holds_no_plaintext_index(included.iter().copied(), &[]),
            Err(rows.as_path())
        );
        assert_eq!(
            holds_no_plaintext_index(
                included,
                &[
                    EntityVectorsPurged::after_purge(&rows),
                    EntityVectorsPurged::after_purge(&metadata),
                ]
            ),
            Ok(()),
        );
    }

    #[test]
    fn empty_partition_has_no_files_or_exclusions() {
        let (included, excluded) = partition(std::iter::empty::<&Path>());
        assert_eq!(included, Vec::<&Path>::new());
        assert_eq!(excluded, Vec::<(&Path, Membership)>::new());
    }
}

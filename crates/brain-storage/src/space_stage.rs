//! Write-once authority to initialize the records file of a newly owned stage.
//!
//! The caller holds the winning reservation and runs creation, engine work and
//! final close on a blocking owner. Dropping a partial stage preserves artifacts
//! for explicit reconciliation; it never grants a retry new-file authority.

use std::fs::File;

use crate::space_generation_io::ExclusiveStageDirectory;
use crate::{
    GenerationFileIdentity, GenerationIoError, PinnedSpaceGeneration, SpaceGenerationPaths,
    SpaceIdentity,
};

#[derive(Debug)]
pub struct NewSpaceStage {
    directory: ExclusiveStageDirectory,
    records: File,
}

impl NewSpaceStage {
    pub fn create(paths: &SpaceGenerationPaths) -> Result<Self, GenerationIoError> {
        let (directory, records) = ExclusiveStageDirectory::create(paths)?;
        Ok(Self { directory, records })
    }

    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.directory.identity()
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.directory.file_identity()
    }

    /// Consume the sole new-file capability after verifying its unchanged stage.
    pub fn into_parts(self) -> Result<(SpaceStage, NewSpaceRecords), GenerationIoError> {
        self.directory.verify_new(&self.records)?;
        let records = NewSpaceRecords {
            paths: self.directory.paths().clone(),
            file_identity: self.file_identity(),
            file: self.records,
        };
        Ok((
            SpaceStage {
                directory: self.directory,
            },
            records,
        ))
    }
}

/// Only a successful exclusive stage creation can construct this capability.
#[derive(Debug)]
pub struct NewSpaceRecords {
    paths: SpaceGenerationPaths,
    file_identity: GenerationFileIdentity,
    file: File,
}

impl NewSpaceRecords {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.paths.identity()
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.file_identity
    }

    /// Transfer the same exclusively created descriptor only to its immutable
    /// staged locator. Refusal preserves on-disk artifacts for reconciliation.
    pub fn into_file(self, paths: &SpaceGenerationPaths) -> Result<File, GenerationIoError> {
        if self.identity() != paths.identity() || self.paths.staged_root() != paths.staged_root() {
            return Err(GenerationIoError::StageLocatorMismatch);
        }
        Ok(self.file)
    }
}

/// Keeps stage and an independently opened records pin alive during engine work.
#[derive(Debug)]
pub struct SpaceStage {
    directory: ExclusiveStageDirectory,
}

impl SpaceStage {
    #[must_use]
    pub fn identity(&self) -> SpaceIdentity {
        self.directory.identity()
    }

    #[must_use]
    pub fn file_identity(&self) -> GenerationFileIdentity {
        self.directory.file_identity()
    }

    /// Call only after the initializing engine has closed. Empty/incomplete or
    /// changed artifacts refuse; success provides file evidence, not publication.
    pub fn sync_and_pin(self) -> Result<PinnedSpaceGeneration, GenerationIoError> {
        self.directory.sync_and_pin()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        publish_space_generation, GenerationPublication, NamespacePaths, NamespaceUuid,
        SpacePublicationRecord,
    };
    use brain_core::SpaceId;
    use std::fs;
    use std::io::Write;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::{symlink, MetadataExt};
    use std::path::Path;
    use uuid::Uuid;

    fn paths(root: &Path, namespace: u8, generation: u8) -> SpaceGenerationPaths {
        let identity = SpaceIdentity::new(
            NamespaceUuid::from_bytes([namespace; 16]),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([generation; 16]),
        )
        .unwrap();
        SpaceGenerationPaths::new(
            root,
            &NamespacePaths::at(root, identity.namespace()),
            identity,
        )
        .unwrap()
    }

    fn admitted(root: &Path, namespace: u8, generation: u8) -> SpaceGenerationPaths {
        let paths = paths(root, namespace, generation);
        fs::create_dir_all(paths.namespace_root()).unwrap();
        paths
    }

    #[test]
    fn creates_only_below_an_existing_namespace_and_hands_off_empty_exact_descriptor() {
        let dir = tempfile::tempdir().unwrap();
        let paths = admitted(dir.path(), 1, 3);
        let new = NewSpaceStage::create(&paths).unwrap();
        let expected = new.file_identity();
        assert_eq!(new.identity(), paths.identity());
        let (stage, records) = new.into_parts().unwrap();
        assert_eq!(records.identity(), paths.identity());
        assert_eq!(records.file_identity(), expected);
        let mut file = records.into_file(&paths).unwrap();
        assert_eq!(file.metadata().unwrap().len(), 0);
        assert_eq!(file.metadata().unwrap().dev(), expected.device());
        assert_eq!(file.metadata().unwrap().ino(), expected.inode());
        assert!(!paths.root().exists());
        assert!(paths.staged_vectors().is_dir());
        let record = fs::read(paths.staged_publication_record()).unwrap();
        assert_eq!(
            SpacePublicationRecord::from_bytes(&record, paths.identity())
                .unwrap()
                .identity(),
            paths.identity()
        );
        file.write_all(b"simulated closed engine records").unwrap();
        drop(file);
        let pin = stage.sync_and_pin().unwrap();
        assert_eq!(pin.file_identity(), expected);
        drop(pin);
        assert!(matches!(
            publish_space_generation(&paths, expected).unwrap(),
            GenerationPublication::Published(_)
        ));
    }

    #[test]
    fn same_generation_from_a_foreign_root_cannot_transfer_its_descriptor() {
        let local_root = tempfile::tempdir().unwrap();
        let foreign_root = tempfile::tempdir().unwrap();
        let local = admitted(local_root.path(), 1, 3);
        let foreign = admitted(foreign_root.path(), 1, 3);
        assert_eq!(local.identity(), foreign.identity());
        let (local_stage, local_records) =
            NewSpaceStage::create(&local).unwrap().into_parts().unwrap();
        let (foreign_stage, foreign_records) = NewSpaceStage::create(&foreign)
            .unwrap()
            .into_parts()
            .unwrap();
        let local_manifest = fs::read(local.staged_publication_record()).unwrap();
        let foreign_manifest = fs::read(foreign.staged_publication_record()).unwrap();
        assert!(matches!(
            foreign_records.into_file(&local),
            Err(GenerationIoError::StageLocatorMismatch)
        ));
        for (paths, manifest) in [(&local, local_manifest), (&foreign, foreign_manifest)] {
            assert_eq!(fs::read(paths.staged_records()).unwrap(), b"");
            assert_eq!(
                fs::read(paths.staged_publication_record()).unwrap(),
                manifest
            );
            assert!(!paths.root().exists());
        }
        let expected = local_records.file_identity();
        let file = local_records.into_file(&local).unwrap();
        assert_eq!(file.metadata().unwrap().dev(), expected.device());
        assert_eq!(file.metadata().unwrap().ino(), expected.inode());
        drop(file);
        drop(local_stage);
        drop(foreign_stage);
    }

    #[test]
    fn namespace_absence_never_creates_a_policy_root() {
        let dir = tempfile::tempdir().unwrap();
        let paths = paths(dir.path(), 1, 3);
        assert!(matches!(
            NewSpaceStage::create(&paths),
            Err(GenerationIoError::Missing)
        ));
        assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
    }

    #[test]
    fn stage_collision_and_retry_preserve_existing_artifacts() {
        let dir = tempfile::tempdir().unwrap();
        let paths = admitted(dir.path(), 1, 3);
        let original = NewSpaceStage::create(&paths).unwrap();
        let manifest = fs::read(paths.staged_publication_record()).unwrap();
        fs::write(paths.staged_records(), b"existing data").unwrap();
        assert!(matches!(
            NewSpaceStage::create(&paths),
            Err(GenerationIoError::Conflict)
        ));
        drop(original);
        assert!(matches!(
            NewSpaceStage::create(&paths),
            Err(GenerationIoError::Conflict)
        ));
        assert_eq!(fs::read(paths.staged_records()).unwrap(), b"existing data");
        assert_eq!(
            fs::read(paths.staged_publication_record()).unwrap(),
            manifest
        );
    }

    #[test]
    fn incomplete_stage_refuses_new_authority_and_is_not_admitted() {
        let dir = tempfile::tempdir().unwrap();
        let paths = admitted(dir.path(), 1, 3);
        fs::create_dir_all(paths.staged_root()).unwrap();
        fs::create_dir_all(paths.root().parent().unwrap()).unwrap();
        fs::write(paths.staged_records(), b"partial fixture bytes").unwrap();
        assert!(matches!(
            NewSpaceStage::create(&paths),
            Err(GenerationIoError::Conflict)
        ));
        assert!(PinnedSpaceGeneration::open_staged(&paths).is_err());
        assert_eq!(
            fs::read(paths.staged_records()).unwrap(),
            b"partial fixture bytes"
        );
    }

    #[test]
    fn empty_stage_cannot_be_completed_without_engine_initialization() {
        let dir = tempfile::tempdir().unwrap();
        let paths = admitted(dir.path(), 1, 3);
        let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
        drop(records);
        assert!(matches!(
            stage.sync_and_pin(),
            Err(GenerationIoError::EmptyRecords)
        ));
        assert_eq!(fs::metadata(paths.staged_records()).unwrap().len(), 0);
        assert!(paths.staged_publication_record().exists());
        assert!(!paths.root().exists());
    }

    #[test]
    fn stage_file_swap_or_extra_member_refuses_before_create_handoff() {
        for mode in ["replace", "extra", "symlink", "hardlink"] {
            let dir = tempfile::tempdir().unwrap();
            let paths = admitted(dir.path(), 1, 3);
            let new = NewSpaceStage::create(&paths).unwrap();
            match mode {
                "replace" | "symlink" => {
                    fs::rename(paths.staged_records(), dir.path().join("original")).unwrap();
                    if mode == "replace" {
                        fs::write(paths.staged_records(), b"replacement bytes").unwrap();
                    } else {
                        symlink(dir.path().join("original"), paths.staged_records()).unwrap();
                    }
                }
                "hardlink" => {
                    fs::hard_link(paths.staged_records(), dir.path().join("alias")).unwrap()
                }
                _ => fs::write(paths.staged_root().join("foreign"), b"retained").unwrap(),
            }
            assert!(new.into_parts().is_err(), "{mode}");
            assert!(paths.staged_root().exists());
            assert!(!paths.root().exists());
            if mode == "replace" {
                assert_eq!(
                    fs::read(paths.staged_records()).unwrap(),
                    b"replacement bytes"
                );
            }
        }
    }

    #[test]
    fn wrong_manifest_scope_is_not_create_authority() {
        let dir = tempfile::tempdir().unwrap();
        let foreign = paths(dir.path(), 4, 3);
        let paths = admitted(dir.path(), 1, 3);
        let new = NewSpaceStage::create(&paths).unwrap();
        let bytes = SpacePublicationRecord::new(foreign.identity())
            .to_bytes()
            .unwrap();
        fs::write(paths.staged_publication_record(), &bytes).unwrap();
        assert!(matches!(
            new.into_parts(),
            Err(GenerationIoError::Publication(
                crate::SpaceCatalogError::OwnerMismatch
            ))
        ));
        assert_eq!(fs::read(paths.staged_publication_record()).unwrap(), bytes);
    }

    #[test]
    fn parent_file_or_symlink_failure_preserves_foreign_bytes() {
        for linked in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let paths = admitted(dir.path(), 1, 3);
            let spaces = paths.namespace_root().join("spaces");
            let foreign = dir.path().join("foreign");
            fs::write(&foreign, b"foreign bytes").unwrap();
            if linked {
                symlink(&foreign, &spaces).unwrap();
            } else {
                fs::write(&spaces, b"occupied parent").unwrap();
            }
            assert!(matches!(
                NewSpaceStage::create(&paths),
                Err(GenerationIoError::UnsafeMember)
            ));
            assert_eq!(fs::read(&foreign).unwrap(), b"foreign bytes");
            if !linked {
                assert_eq!(fs::read(spaces).unwrap(), b"occupied parent");
            }
        }
    }

    #[test]
    fn committed_and_sibling_generations_are_never_reinitialized() {
        let dir = tempfile::tempdir().unwrap();
        let one = admitted(dir.path(), 1, 3);
        let sibling = admitted(dir.path(), 4, 3);
        let (stage, new) = NewSpaceStage::create(&one).unwrap().into_parts().unwrap();
        let mut file = new.into_file(&one).unwrap();
        file.write_all(b"committed bytes").unwrap();
        drop(file);
        let expected = stage.sync_and_pin().unwrap().file_identity();
        publish_space_generation(&one, expected).unwrap();
        let sibling_new = NewSpaceStage::create(&sibling).unwrap();
        assert!(matches!(
            NewSpaceStage::create(&one),
            Err(GenerationIoError::Conflict)
        ));
        assert_eq!(fs::read(one.records()).unwrap(), b"committed bytes");
        assert_eq!(fs::metadata(sibling.staged_records()).unwrap().len(), 0);
        sibling_new.into_parts().unwrap();
    }

    #[test]
    fn independent_stage_pin_does_not_extend_engine_file_lock() {
        let dir = tempfile::tempdir().unwrap();
        let paths = admitted(dir.path(), 1, 3);
        let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
        let file = records.into_file(&paths).unwrap();
        // SAFETY: flock only acts on this owned fixture descriptor; no pointers.
        assert_eq!(
            unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        drop(file);
        let reopened = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(paths.staged_records())
            .unwrap();
        // SAFETY: this separately opened fixture descriptor is live for the call.
        assert_eq!(
            unsafe { libc::flock(reopened.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );
        drop(reopened);
        drop(stage);
    }
}

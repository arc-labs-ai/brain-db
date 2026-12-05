//! Namespace authority governs the sealed-payload stamp of each space file.
//!
//! A file's emptiness permits its first stamp; it does not establish the
//! namespace's format. Existing seals without a stamp have an unknown format
//! even when the namespace declares a version.

/// What one file says about its own sealed-payload format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileStamp {
    /// Stamped with this format version.
    Stamped(u32),
    /// No stamp and no seal: a file that has never been written.
    Fresh,
    /// Holds seals without a stamp; their format is unknown.
    Unstamped,
}

/// The namespace's authority over the sealed-payload format of its space files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NamespaceAuthority {
    /// The namespace declares this format version.
    Declared(u32),
    /// The namespace has never been written either.
    Undeclared,
}

/// Whether a space file may be opened, and what must be written first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StampVerdict {
    /// Open the file after stamping it with this version.
    StampThen(u32),
    /// Open the file; its stamp agrees with the namespace authority.
    Open,
    /// Refuse a stamp that disagrees with the namespace authority.
    ///
    /// An undeclared namespace is reported as `namespace: 0`. This also
    /// refuses a file stamped with zero: absence of authority never agrees
    /// with a file's stamp.
    Conflict { file: u32, namespace: u32 },
    /// Refuse existing seals whose format no file stamp establishes.
    UnknownFormat,
    /// Refuse a file stamped newer than this build writes.
    FromNewerBuild { file: u32, this_build: u32 },
}

/// The sealed-payload format version this build writes.
pub const SPACE_STAMP_VERSION: u32 = super::CURRENT_SEALED_FORMAT;

/// Decide whether a space file's stamp permits opening it.
///
/// | File | Namespace authority | Verdict |
/// | --- | --- | --- |
/// | `Fresh` | `Declared(v)` | `StampThen(v)` |
/// | `Fresh` | `Undeclared` | `StampThen(this_build)` |
/// | `Stamped(v)` | `Declared(v)` | `Open` |
/// | `Stamped(a)` | `Declared(b)`, `a != b` | `Conflict { file: a, namespace: b }` |
/// | `Stamped(v)` | `Undeclared` | `Conflict { file: v, namespace: 0 }` |
/// | `Unstamped` | Either authority | `UnknownFormat` |
///
/// Before comparing authority, any `Stamped(v)` with `v > this_build`
/// yields `FromNewerBuild { file: v, this_build }` instead of the table's
/// verdict. The namespace governs the first stamp of a fresh file; it never
/// establishes the format of seals already present without a stamp.
///
/// A stamped file under an undeclared namespace indicates lost authority.
/// Its conflict names the absent declaration as zero so the file's stamp
/// cannot become a substitute authority, even when that stamp is also zero.
#[must_use]
pub fn verdict(file: FileStamp, authority: NamespaceAuthority, this_build: u32) -> StampVerdict {
    match file {
        FileStamp::Unstamped => StampVerdict::UnknownFormat,
        FileStamp::Fresh => match authority {
            NamespaceAuthority::Declared(version) => StampVerdict::StampThen(version),
            NamespaceAuthority::Undeclared => StampVerdict::StampThen(this_build),
        },
        FileStamp::Stamped(version) if version > this_build => StampVerdict::FromNewerBuild {
            file: version,
            this_build,
        },
        FileStamp::Stamped(version) => match authority {
            NamespaceAuthority::Declared(namespace) if version == namespace => StampVerdict::Open,
            NamespaceAuthority::Declared(namespace) => StampVerdict::Conflict {
                file: version,
                namespace,
            },
            NamespaceAuthority::Undeclared => StampVerdict::Conflict {
                file: version,
                namespace: 0,
            },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{verdict, FileStamp, NamespaceAuthority, StampVerdict};

    #[test]
    fn fresh_file_inherits_namespace_format_instead_of_this_build() {
        let found = verdict(FileStamp::Fresh, NamespaceAuthority::Declared(2), 3);

        assert_eq!(found, StampVerdict::StampThen(2));
        assert_ne!(found, StampVerdict::StampThen(3));
    }

    #[test]
    fn fresh_file_in_undeclared_namespace_uses_this_build() {
        assert_eq!(
            verdict(FileStamp::Fresh, NamespaceAuthority::Undeclared, 3),
            StampVerdict::StampThen(3),
        );
    }

    #[test]
    fn matching_file_and_namespace_stamps_open() {
        assert_eq!(
            verdict(FileStamp::Stamped(2), NamespaceAuthority::Declared(2), 3),
            StampVerdict::Open,
        );
    }

    #[test]
    fn differing_file_and_namespace_stamps_conflict() {
        assert_eq!(
            verdict(FileStamp::Stamped(2), NamespaceAuthority::Declared(3), 3),
            StampVerdict::Conflict {
                file: 2,
                namespace: 3,
            },
        );
    }

    #[test]
    fn stamped_file_without_namespace_authority_conflicts() {
        assert_eq!(
            verdict(FileStamp::Stamped(2), NamespaceAuthority::Undeclared, 3),
            StampVerdict::Conflict {
                file: 2,
                namespace: 0,
            },
        );
    }

    #[test]
    fn unstamped_seals_refuse_even_when_authority_matches_this_build() {
        assert_eq!(
            verdict(FileStamp::Unstamped, NamespaceAuthority::Declared(3), 3),
            StampVerdict::UnknownFormat,
        );
    }

    #[test]
    fn unstamped_seals_without_namespace_authority_refuse() {
        assert_eq!(
            verdict(FileStamp::Unstamped, NamespaceAuthority::Undeclared, 3),
            StampVerdict::UnknownFormat,
        );
    }

    #[test]
    fn unstamped_seals_remain_unknown_under_newer_namespace_authority() {
        assert_eq!(
            verdict(FileStamp::Unstamped, NamespaceAuthority::Declared(4), 3),
            StampVerdict::UnknownFormat,
        );
    }

    #[test]
    fn newer_file_refuses_even_when_namespace_agrees() {
        assert_eq!(
            verdict(FileStamp::Stamped(4), NamespaceAuthority::Declared(4), 3),
            StampVerdict::FromNewerBuild {
                file: 4,
                this_build: 3,
            },
        );
    }

    #[test]
    fn newer_build_diagnosis_takes_precedence_over_conflict() {
        assert_eq!(
            verdict(FileStamp::Stamped(4), NamespaceAuthority::Declared(2), 3),
            StampVerdict::FromNewerBuild {
                file: 4,
                this_build: 3,
            },
        );
    }

    #[test]
    fn newer_build_diagnosis_takes_precedence_over_lost_authority() {
        assert_eq!(
            verdict(FileStamp::Stamped(4), NamespaceAuthority::Undeclared, 3),
            StampVerdict::FromNewerBuild {
                file: 4,
                this_build: 3,
            },
        );
    }

    #[test]
    fn zero_file_stamp_cannot_replace_missing_authority() {
        assert_eq!(
            verdict(FileStamp::Stamped(0), NamespaceAuthority::Undeclared, 0),
            StampVerdict::Conflict {
                file: 0,
                namespace: 0,
            },
        );
    }

    #[test]
    fn maximum_version_opens_when_build_and_authority_agree() {
        assert_eq!(
            verdict(
                FileStamp::Stamped(u32::MAX),
                NamespaceAuthority::Declared(u32::MAX),
                u32::MAX,
            ),
            StampVerdict::Open,
        );
    }
}

//! Per-space lexical index locations and read scope plans.
//!
//! A space's derived indexes contain only its own postings. Named reads also
//! include the namespace's knowledge space; namespace-wide reads require the
//! caller to enumerate every space it owns.

use std::path::PathBuf;

use brain_storage::layout::{SpacePaths, MEMORY_TEXT_TANTIVY_DIR, STATEMENTS_TANTIVY_DIR};

/// Which lexical index a read or a write means.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TextIndex {
    MemoryText,
    StatementText,
}

impl TextIndex {
    /// The directory name this index occupies inside a space's `derived/`.
    #[must_use]
    pub fn dir_name(self) -> &'static str {
        match self {
            Self::MemoryText => MEMORY_TEXT_TANTIVY_DIR,
            Self::StatementText => STATEMENTS_TANTIVY_DIR,
        }
    }
}

/// Where one index lives for one space.
#[must_use]
pub fn index_dir(space: &SpacePaths, index: TextIndex) -> PathBuf {
    space.derived().join(index.dir_name())
}

/// How a query must be served, given which spaces it names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexicalPlan {
    /// Scan one space's index. Every posting is already in scope.
    Single { space: [u8; 16] },
    /// Scan each named space's index and merge the hits. Plans returned by
    /// `plan` carry at least two spaces, sorted and without duplicates.
    Fanout { spaces: Vec<[u8; 16]> },
    /// Enumerate every space the namespace owns. A caller that cannot
    /// enumerate them must refuse the read rather than select one space.
    NamespaceWide,
}

/// Plan from the spaces a request named and the knowledge space fused into
/// every read. An empty named scope remains namespace-wide; it never narrows
/// to the knowledge space alone. Named scopes are sorted and deduplicated.
#[must_use]
pub fn plan(named: &[[u8; 16]], knowledge_space: [u8; 16]) -> LexicalPlan {
    if named.is_empty() {
        return LexicalPlan::NamespaceWide;
    }

    let mut spaces = named.to_vec();
    spaces.push(knowledge_space);
    spaces.sort_unstable();
    spaces.dedup();

    match spaces.as_slice() {
        [space] => LexicalPlan::Single { space: *space },
        _ => LexicalPlan::Fanout { spaces },
    }
}

/// Whether hits need a scope filter. Single-space and fanout reads select
/// their scope by index location; namespace-wide reads retain the scope gate.
#[must_use]
pub fn needs_scope_filter(plan: &LexicalPlan) -> bool {
    matches!(plan, LexicalPlan::NamespaceWide)
}

/// Both lexical indexes must be rebuilt after a space's `derived/` is dropped.
#[must_use]
pub fn rebuild_set() -> [TextIndex; 2] {
    [TextIndex::MemoryText, TextIndex::StatementText]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_named_space_also_reads_the_knowledge_space() {
        assert_eq!(
            plan(&[[1; 16]], [2; 16]),
            LexicalPlan::Fanout {
                spaces: vec![[1; 16], [2; 16]],
            },
        );
    }

    #[test]
    fn naming_only_the_knowledge_space_reads_it_once() {
        assert_eq!(
            plan(&[[2; 16]], [2; 16]),
            LexicalPlan::Single { space: [2; 16] },
        );
    }

    #[test]
    fn repeated_named_spaces_are_scanned_once() {
        assert_eq!(
            plan(&[[1; 16], [1; 16]], [2; 16]),
            LexicalPlan::Fanout {
                spaces: vec![[1; 16], [2; 16]],
            },
        );
        assert_eq!(
            plan(&[[2; 16], [2; 16]], [2; 16]),
            LexicalPlan::Single { space: [2; 16] },
        );
    }

    #[test]
    fn an_unnamed_scope_requires_namespace_enumeration() {
        assert_eq!(plan(&[], [2; 16]), LexicalPlan::NamespaceWide);
    }

    #[test]
    fn fanout_is_sorted_and_independent_of_request_order() {
        let forward = plan(&[[0; 16], [255; 16]], [2; 16]);
        let reverse = plan(&[[255; 16], [0; 16]], [2; 16]);

        assert_eq!(
            forward,
            LexicalPlan::Fanout {
                spaces: vec![[0; 16], [2; 16], [255; 16]],
            },
        );
        assert_eq!(forward, reverse);
    }

    #[test]
    fn naming_the_knowledge_space_in_a_fanout_does_not_repeat_it() {
        assert_eq!(
            plan(&[[3; 16], [2; 16], [1; 16], [2; 16]], [2; 16]),
            LexicalPlan::Fanout {
                spaces: vec![[1; 16], [2; 16], [3; 16]],
            },
        );
    }

    #[test]
    fn only_namespace_wide_reads_need_a_scope_filter() {
        assert!(!needs_scope_filter(&LexicalPlan::Single { space: [1; 16] }));
        assert!(!needs_scope_filter(&LexicalPlan::Fanout {
            spaces: vec![[1; 16], [2; 16]],
        }));
        assert!(needs_scope_filter(&LexicalPlan::NamespaceWide));
    }

    #[test]
    fn both_indexes_occupy_distinct_directories_under_derived() {
        let space = SpacePaths::at(
            "namespace",
            brain_core::SpaceId(uuid::Uuid::from_bytes([1; 16])),
        );
        let memory = index_dir(&space, TextIndex::MemoryText);
        let statements = index_dir(&space, TextIndex::StatementText);
        let derived = space.derived();

        assert_eq!(memory, derived.join(MEMORY_TEXT_TANTIVY_DIR));
        assert_eq!(statements, derived.join(STATEMENTS_TANTIVY_DIR));
        assert_eq!(memory.parent(), Some(derived.as_path()));
        assert_eq!(statements.parent(), Some(derived.as_path()));
        assert_ne!(memory, statements);
    }

    #[test]
    fn different_spaces_have_disjoint_index_directories() {
        let one = SpacePaths::at(
            "namespace",
            brain_core::SpaceId(uuid::Uuid::from_bytes([1; 16])),
        );
        let two = SpacePaths::at(
            "namespace",
            brain_core::SpaceId(uuid::Uuid::from_bytes([2; 16])),
        );

        for index in [TextIndex::MemoryText, TextIndex::StatementText] {
            assert_ne!(index_dir(&one, index), index_dir(&two, index));
        }
    }

    #[test]
    fn each_variant_has_its_own_stable_layout_name() {
        assert_eq!(TextIndex::MemoryText.dir_name(), MEMORY_TEXT_TANTIVY_DIR);
        assert_eq!(TextIndex::StatementText.dir_name(), STATEMENTS_TANTIVY_DIR);
        assert_ne!(
            TextIndex::MemoryText.dir_name(),
            TextIndex::StatementText.dir_name(),
        );
    }

    #[test]
    fn dropping_derived_requires_both_indexes_to_be_rebuilt() {
        assert_eq!(
            rebuild_set(),
            [TextIndex::MemoryText, TextIndex::StatementText],
        );
    }
}

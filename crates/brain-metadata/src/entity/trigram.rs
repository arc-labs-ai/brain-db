//! Trigram extraction, Jaccard similarity, and the `entity_trigrams`
//! index ops.
//!
//! Implements the tier-2 fuzzy-resolution primitives. Free functions
//! over redb transactions; matches the `entity_ops` precedent so
//! callers can compose multi-table writes within one transaction.
//!
//! ## Trigram extraction style
//!
//! pg_trgm convention: split the normalized name into whitespace-
//! separated words, pad each word as `"  " + word + " "` (two
//! leading spaces, one trailing), then extract every 3-byte window.
//! Operates on **bytes**, not Unicode code points — the same
//! convention pg_trgm uses; Unicode multi-byte sequences may be
//! sliced by a 3-byte window. Acceptable as long as both write and
//! read paths extract the same way.

use std::collections::{HashMap, HashSet};

use brain_core::{Entity, EntityId, EntityTypeId};
use redb::{ReadTransaction, ReadableTable, WriteTransaction};

use super::ops::normalize_name;
use crate::tables::entity::ENTITY_TRIGRAMS_TABLE;
use crate::tables::scope::RowScope;

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum TrigramOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
}

// ---------------------------------------------------------------------------
// Extraction + similarity — re-exported from brain-core.
//
// The pure trigram functions live in brain-core so the resolver (in
// brain-core) can use them without taking a dep on brain-metadata. The
// redb integration stays here; the pure functions are re-exported for
// compatibility with existing callers.
// ---------------------------------------------------------------------------

pub use brain_core::resolution::trigrams::{extract_trigrams, jaccard};

/// Union of trigrams across an entity's `canonical_name` and every
/// alias. Normalizes each component internally. An unnamed entity
/// contributes only its aliases.
#[must_use]
pub fn trigrams_of_entity(entity: &Entity) -> HashSet<[u8; 3]> {
    let mut out = HashSet::new();
    if let Some(name) = entity.canonical_name.as_deref() {
        out.extend(extract_trigrams(&normalize_name(name)));
    }
    for alias in &entity.aliases {
        out.extend(extract_trigrams(&normalize_name(alias)));
    }
    out
}

// ---------------------------------------------------------------------------
// redb writes.
// ---------------------------------------------------------------------------

/// Insert one `entity_trigrams` row per trigram in `trigrams`, under the
/// owning `(namespace, space)` scope.
pub fn index_entity_trigrams(
    wtxn: &WriteTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    entity_id: EntityId,
    trigrams: &HashSet<[u8; 3]>,
) -> Result<(), TrigramOpError> {
    if trigrams.is_empty() {
        return Ok(());
    }
    let mut t = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    let id_bytes = entity_id.to_bytes();
    for tg in trigrams {
        t.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                type_id.raw(),
                *tg,
                id_bytes,
            ),
            &(),
        )?;
    }
    Ok(())
}

/// Remove one `entity_trigrams` row per trigram in `trigrams`. No-op
/// if a row is already absent (redb's `remove` returns `Ok(None)` in
/// that case).
pub fn remove_entity_trigrams(
    wtxn: &WriteTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    entity_id: EntityId,
    trigrams: &HashSet<[u8; 3]>,
) -> Result<(), TrigramOpError> {
    if trigrams.is_empty() {
        return Ok(());
    }
    let mut t = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    let id_bytes = entity_id.to_bytes();
    for tg in trigrams {
        t.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            type_id.raw(),
            *tg,
            id_bytes,
        ))?;
    }
    Ok(())
}

/// Remove **every** `entity_trigrams` row for one entity under
/// `(scope, type_id)`, without needing to know which trigrams it had.
///
/// The trigram set is derived from the entity's mentions, so once no
/// mention is readable there is nothing left to derive it from and the
/// set cannot be reconstructed to subtract. Name-derived structure at
/// space scope is removed by rebuilding it away, never by a key — an
/// index cannot be both encrypted and searchable.
pub fn remove_all_entity_trigrams(
    wtxn: &WriteTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    entity_id: EntityId,
) -> Result<(), TrigramOpError> {
    let mut t = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    let id_bytes = entity_id.to_bytes();
    let lo = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        [0u8; 3],
        [0u8; 16],
    );
    let hi = (
        scope.namespace_id,
        scope.space_id_bytes,
        type_id.raw(),
        [0xFFu8; 3],
        [0xFFu8; 16],
    );
    for entry in t.extract_if(lo..=hi, |key, _| key.4 == id_bytes)? {
        entry?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// redb reads.
// ---------------------------------------------------------------------------

/// The caps on one trigram candidate search. Every search reads at most
/// `query_trigrams × (postings_per_trigram + 1)` index rows and returns at
/// most `candidates` entities, whatever the size of the space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrigramBounds {
    query_trigrams: usize,
    postings_per_trigram: usize,
    candidates: usize,
}

impl TrigramBounds {
    /// 64 query trigrams (a name is at most 64 bytes), 128 postings per
    /// trigram, 16 candidates.
    pub const DEFAULT: Self = Self {
        query_trigrams: 64,
        postings_per_trigram: 128,
        candidates: 16,
    };

    /// Caps for one search. A zero cap is raised to one.
    #[must_use]
    pub const fn new(
        query_trigrams: usize,
        postings_per_trigram: usize,
        candidates: usize,
    ) -> Self {
        Self {
            query_trigrams: if query_trigrams == 0 {
                1
            } else {
                query_trigrams
            },
            postings_per_trigram: if postings_per_trigram == 0 {
                1
            } else {
                postings_per_trigram
            },
            candidates: if candidates == 0 { 1 } else { candidates },
        }
    }

    /// Most query trigrams probed; the rest of a longer query is ignored.
    #[must_use]
    pub const fn query_trigrams(&self) -> usize {
        self.query_trigrams
    }

    /// Most postings one trigram may hold and still be probed. A trigram
    /// with more is a stop-trigram and contributes nothing.
    #[must_use]
    pub const fn postings_per_trigram(&self) -> usize {
        self.postings_per_trigram
    }

    /// Most candidates returned.
    #[must_use]
    pub const fn candidates(&self) -> usize {
        self.candidates
    }
}

impl Default for TrigramBounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// The result of one bounded trigram search, with the work it did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrigramCandidates {
    candidates: Vec<(EntityId, u16)>,
    query_trigrams: usize,
    postings_read: usize,
    stop_trigrams: usize,
    truncated: bool,
}

impl TrigramCandidates {
    /// The candidates and how many query trigrams each matched, most
    /// matches first, then by id.
    #[must_use]
    pub fn candidates(&self) -> &[(EntityId, u16)] {
        &self.candidates
    }

    /// How many query trigrams the search considered.
    #[must_use]
    pub const fn query_trigrams(&self) -> usize {
        self.query_trigrams
    }

    /// Index rows read, stop-trigram rows included.
    #[must_use]
    pub const fn postings_read(&self) -> usize {
        self.postings_read
    }

    /// Query trigrams skipped because their posting list exceeded the cap.
    #[must_use]
    pub const fn stop_trigrams(&self) -> usize {
        self.stop_trigrams
    }

    /// Whether more entities qualified than the candidate cap kept, so the
    /// returned set is not every qualifying entity.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Bounded tier-2 candidate search under `(scope, type_id)`.
///
/// Probes at most [`TrigramBounds::query_trigrams`] trigrams of
/// `query_normalized`, in byte order. A trigram whose posting list holds
/// more than [`TrigramBounds::postings_per_trigram`] entities is a
/// stop-trigram: reading stops one row past the cap and it contributes no
/// candidate. An entity qualifies when it matches at least half of the
/// query's trigrams (stop-trigrams count in the denominator), which every
/// entity at trigram-Jaccard ≥ 0.5 does. At most
/// [`TrigramBounds::candidates`] qualifiers are returned, most matches
/// first, then by id.
pub fn bounded_candidates(
    rtxn: &ReadTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    query_normalized: &str,
    bounds: TrigramBounds,
) -> Result<TrigramCandidates, TrigramOpError> {
    let t = rtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    search(&t, scope, type_id, query_normalized, bounds)
}

/// [`bounded_candidates`] inside a write transaction, so a resolve and the
/// writes it leads to commit atomically. Same caps, same result.
pub fn bounded_candidates_wtxn(
    wtxn: &WriteTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    query_normalized: &str,
    bounds: TrigramBounds,
) -> Result<TrigramCandidates, TrigramOpError> {
    let t = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    search(&t, scope, type_id, query_normalized, bounds)
}

fn search<T>(
    t: &T,
    scope: RowScope,
    type_id: EntityTypeId,
    query_normalized: &str,
    bounds: TrigramBounds,
) -> Result<TrigramCandidates, TrigramOpError>
where
    T: ReadableTable<(u32, [u8; 16], u32, [u8; 3], [u8; 16]), ()>,
{
    let mut query: Vec<[u8; 3]> = extract_trigrams(query_normalized).into_iter().collect();
    query.sort_unstable();
    query.truncate(bounds.query_trigrams);
    let mut out = TrigramCandidates {
        query_trigrams: query.len(),
        ..TrigramCandidates::default()
    };
    if query.is_empty() {
        return Ok(out);
    }
    let mut matches: HashMap<EntityId, u16> = HashMap::new();
    let mut postings: Vec<EntityId> = Vec::with_capacity(bounds.postings_per_trigram + 1);
    for tg in query {
        let lo = (
            scope.namespace_id,
            scope.space_id_bytes,
            type_id.raw(),
            tg,
            [0u8; 16],
        );
        let hi = (
            scope.namespace_id,
            scope.space_id_bytes,
            type_id.raw(),
            tg,
            [0xFFu8; 16],
        );
        postings.clear();
        for entry in t.range(lo..=hi)?.take(bounds.postings_per_trigram + 1) {
            let (k, _) = entry?;
            out.postings_read += 1;
            postings.push(EntityId::from(k.value().4));
        }
        if postings.len() > bounds.postings_per_trigram {
            out.stop_trigrams += 1;
            continue;
        }
        for id in &postings {
            let count = matches.entry(*id).or_insert(0);
            *count = count.saturating_add(1);
        }
    }
    let mut qualified: Vec<(EntityId, u16)> = matches
        .into_iter()
        .filter(|(_, n)| usize::from(*n) * 2 >= out.query_trigrams)
        .collect();
    qualified.sort_unstable_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| a.0.to_bytes().cmp(&b.0.to_bytes()))
    });
    out.truncated = qualified.len() > bounds.candidates;
    qualified.truncate(bounds.candidates);
    out.candidates = qualified;
    Ok(out)
}

/// Tier-2 candidates for `query_normalized` under `(scope, type_id)`,
/// within [`TrigramBounds::DEFAULT`]: [`bounded_candidates`] without its
/// work counts.
///
/// The resolver feeds the result through Jaccard scoring + the
/// configured threshold. This function returns *candidates*, not
/// resolved matches.
pub fn candidates_for_query(
    rtxn: &ReadTransaction,
    scope: RowScope,
    type_id: EntityTypeId,
    query_normalized: &str,
) -> Result<HashSet<EntityId>, TrigramOpError> {
    let found = bounded_candidates(
        rtxn,
        scope,
        type_id,
        query_normalized,
        TrigramBounds::DEFAULT,
    )?;
    Ok(found.candidates.into_iter().map(|(id, _)| id).collect())
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::MetadataDb;
    use brain_core::EntityType;
    use std::path::PathBuf;
    use tempfile::TempDir;

    fn db_path(dir: &TempDir) -> PathBuf {
        dir.path().join("metadata.redb")
    }

    fn fresh_db(dir: &TempDir) -> MetadataDb {
        MetadataDb::open(db_path(dir)).expect("open")
    }

    fn test_scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    // ----- Extraction + Jaccard ----------------------------------------
    //
    // The pure functions live in brain-core::typed-graph::trigrams and are
    // tested there. One re-export sanity test here ensures the public
    // path through brain-metadata still works.

    #[test]
    fn re_export_extract_trigrams_works() {
        // Trigrams are opaque code-point buckets; assert the count + that the
        // leading "  p" window bucket is shared with another "p"-initial word.
        let t = extract_trigrams("priya");
        assert_eq!(t.len(), 6);
        assert!(!t.is_disjoint(&extract_trigrams("patel")));
    }

    #[test]
    fn trigrams_of_entity_unions_canonical_and_aliases() {
        let mut e = Entity::new_active(
            EntityId::new(),
            EntityType::PERSON_ID,
            "Priya".into(),
            "priya".into(),
            0,
        );
        let canonical_only = trigrams_of_entity(&e);
        e.aliases.push("Patel".into());
        let with_alias = trigrams_of_entity(&e);
        assert!(with_alias.len() > canonical_only.len());
        for tg in &canonical_only {
            assert!(
                with_alias.contains(tg),
                "alias union must include canonical"
            );
        }
        // The alias contributes trigrams the canonical name lacks: every
        // "patel"-only bucket is present with the alias and absent without.
        let patel_only: HashSet<[u8; 3]> = extract_trigrams("patel")
            .difference(&extract_trigrams("priya"))
            .copied()
            .collect();
        assert!(!patel_only.is_empty());
        assert!(patel_only.is_subset(&with_alias));
        assert!(patel_only.is_disjoint(&canonical_only));
    }

    #[test]
    fn re_export_jaccard_works() {
        let a = extract_trigrams("priya patel");
        let b = a.clone();
        assert!((jaccard(&a, &b) - 1.0).abs() < f32::EPSILON);
    }

    // ----- redb integration --------------------------------------------

    #[test]
    fn index_then_search_round_trips() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = EntityId::new();
        let trigrams = extract_trigrams("priya");

        let s = test_scope();
        let wtxn = db.write_txn().unwrap();
        index_entity_trigrams(&wtxn, s, EntityType::PERSON_ID, id, &trigrams).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let found = bounded_candidates(
            &rtxn,
            s,
            EntityType::PERSON_ID,
            "priya",
            TrigramBounds::DEFAULT,
        )
        .unwrap();
        let n = u16::try_from(trigrams.len()).unwrap();
        assert_eq!(found.candidates(), &[(id, n)]);
    }

    #[test]
    fn write_txn_search_matches_read_txn_search() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        seed(&db, 3, "priya nair");
        seed(&db, 2, "paris");
        let rtxn = db.read_txn().unwrap();
        let read = bounded_candidates(
            &rtxn,
            test_scope(),
            EntityType::PERSON_ID,
            "priya",
            TrigramBounds::DEFAULT,
        )
        .unwrap();
        drop(rtxn);
        let wtxn = db.write_txn().unwrap();
        let write = bounded_candidates_wtxn(
            &wtxn,
            test_scope(),
            EntityType::PERSON_ID,
            "priya",
            TrigramBounds::DEFAULT,
        )
        .unwrap();
        assert_eq!(read.candidates().len(), 3);
        assert_eq!(read, write);
    }

    #[test]
    fn remove_clears_index_rows() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let id = EntityId::new();
        let trigrams: HashSet<[u8; 3]> = [*b"pri", *b"riy"].into_iter().collect();

        let s = test_scope();
        let wtxn = db.write_txn().unwrap();
        index_entity_trigrams(&wtxn, s, EntityType::PERSON_ID, id, &trigrams).unwrap();
        wtxn.commit().unwrap();

        let wtxn = db.write_txn().unwrap();
        remove_entity_trigrams(&wtxn, s, EntityType::PERSON_ID, id, &trigrams).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_TRIGRAMS_TABLE).unwrap();
        assert!(t.iter().unwrap().next().is_none(), "every row removed");
    }

    #[test]
    fn candidates_for_query_keeps_entities_matching_half_the_trigrams() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        let alpha = EntityId::new();
        let beta = EntityId::new();

        let s = test_scope();
        let wtxn = db.write_txn().unwrap();
        index_entity_trigrams(
            &wtxn,
            s,
            EntityType::PERSON_ID,
            alpha,
            &extract_trigrams("priya nair"),
        )
        .unwrap();
        index_entity_trigrams(
            &wtxn,
            s,
            EntityType::PERSON_ID,
            beta,
            &extract_trigrams("paris"),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        // "priya nair" holds every trigram of "priya"; "paris" shares only
        // the leading window, under half of them.
        let cands = candidates_for_query(&rtxn, s, EntityType::PERSON_ID, "priya").unwrap();
        assert_eq!(cands, [alpha].into_iter().collect::<HashSet<_>>());
    }

    /// Index `n` entities under the trigrams of `name`, returning their ids.
    fn seed(db: &MetadataDb, n: usize, name: &str) -> Vec<EntityId> {
        let trigrams = extract_trigrams(name);
        let wtxn = db.write_txn().unwrap();
        let ids: Vec<EntityId> = (0..n).map(|_| EntityId::new()).collect();
        for id in &ids {
            index_entity_trigrams(&wtxn, test_scope(), EntityType::PERSON_ID, *id, &trigrams)
                .unwrap();
        }
        wtxn.commit().unwrap();
        ids
    }

    #[test]
    fn candidates_for_query_is_bounded() {
        let query = "priya";
        let q = extract_trigrams(query).len();
        let bounds = TrigramBounds::DEFAULT;

        // Under the posting cap every trigram is probed and the result is
        // capped at the candidate bound.
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);
        seed(&db, 40, query);
        let rtxn = db.read_txn().unwrap();
        let cands =
            candidates_for_query(&rtxn, test_scope(), EntityType::PERSON_ID, query).unwrap();
        assert_eq!(cands.len(), bounds.candidates());
        let found =
            bounded_candidates(&rtxn, test_scope(), EntityType::PERSON_ID, query, bounds).unwrap();
        assert!(found.truncated());
        assert_eq!(found.postings_read(), 40 * q);
        drop(rtxn);

        // Past the posting cap every trigram is a stop-trigram: the read
        // count is the same at two data sizes and nothing is returned.
        let mut reads = Vec::new();
        for n in [300, 3_000] {
            let dir = TempDir::new().unwrap();
            let db = fresh_db(&dir);
            seed(&db, n, query);
            let rtxn = db.read_txn().unwrap();
            assert!(
                candidates_for_query(&rtxn, test_scope(), EntityType::PERSON_ID, query)
                    .unwrap()
                    .is_empty()
            );
            let found =
                bounded_candidates(&rtxn, test_scope(), EntityType::PERSON_ID, query, bounds)
                    .unwrap();
            assert_eq!(found.stop_trigrams(), q);
            reads.push(found.postings_read());
        }
        assert_eq!(reads[0], reads[1], "reads must not grow with data held");
        assert_eq!(reads[0], q * (bounds.postings_per_trigram() + 1));
    }

    #[test]
    fn search_filters_by_type_id() {
        let dir = TempDir::new().unwrap();
        let db = fresh_db(&dir);

        // Seed a second entity type so the filter is meaningful.
        {
            use crate::tables::entity_type::{EntityTypeDefinition, ENTITY_TYPES_TABLE};
            let wtxn = db.write_txn().unwrap();
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
                let row = EntityTypeDefinition::new(
                    EntityTypeId(7),
                    brain_core::NamespaceId::SYSTEM.raw(),
                    "Project".into(),
                    Vec::new(),
                    0,
                );
                t.insert(&7u32, &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let person = EntityId::new();
        let project = EntityId::new();
        let trigrams = extract_trigrams("priya");

        let s = test_scope();
        let wtxn = db.write_txn().unwrap();
        index_entity_trigrams(&wtxn, s, EntityType::PERSON_ID, person, &trigrams).unwrap();
        index_entity_trigrams(&wtxn, s, EntityTypeId(7), project, &trigrams).unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let person_cands = candidates_for_query(&rtxn, s, EntityType::PERSON_ID, "priya").unwrap();
        assert_eq!(person_cands, [person].into_iter().collect::<HashSet<_>>());
        let project_cands = candidates_for_query(&rtxn, s, EntityTypeId(7), "priya").unwrap();
        assert_eq!(project_cands, [project].into_iter().collect::<HashSet<_>>());
    }
}

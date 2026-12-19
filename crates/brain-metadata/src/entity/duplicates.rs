//! Bounded duplicate detection for an extracted entity mention, and the
//! merge proposals it leaves behind.
//!
//! [`entity_fuzzy_candidates`] decides, for one `(type, surface)` an
//! extraction is about to resolve, whether the surface names an entity the
//! space already holds under a different spelling. It reads a bounded number
//! of index rows and renders at most [`TrigramBounds::candidates`] entities,
//! whatever the size of the space, and answers with a [`FuzzyVerdict`]:
//!
//! - [`FuzzyVerdict::Attach`]: record the surface as a mention of that
//!   entity. Given only for an exact identity tag, a unique alias, or a
//!   unique same-type candidate whose name or alias holds every token of the
//!   surface and which the same subject already mentions through a live
//!   citation. Never given for the untyped `Concept` type.
//! - [`FuzzyVerdict::Propose`]: resolve by tag as usual and record the
//!   candidates as merge proposals ([`merge_proposal_put`]).
//! - [`FuzzyVerdict::None`]: resolve by tag as usual.
//!
//! Proposals live in `__space_merge_proposals`, at most
//! [`MAX_PROPOSALS_PER_ENTITY`] per proposed entity, with a reverse index by
//! candidate so a merge or tombstone of either side removes its rows with
//! [`merge_proposals_remove_entity`]. A space edit's merge and tombstone call
//! it in the same transaction.

use std::collections::HashSet;

use brain_core::{EntityId, EntityTypeId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::ops::{
    entity_identity_get, entity_lookup_by_alias, entity_lookup_by_name_tag, entity_mention_views,
    normalize_name, rendered_name_from, resolve_survivor, EntityOpError, MentionResidency,
};
use super::trigram::{bounded_candidates, extract_trigrams, jaccard, TrigramBounds};
use crate::tables::entity::RenderedName;
use crate::tables::entity_mention::{EntityKeys, SubjectId};
use crate::tables::entity_type::ENTITY_TYPES_TABLE;
use crate::tables::scope::RowScope;

/// Registry name of the untyped entity type. A mention of this type only
/// ever proposes.
const UNTYPED_CONCEPT: &str = "Concept";

/// Scale of a proposal score: trigram-Jaccard in basis points, so `10_000`
/// is an identical trigram set.
pub const SCORE_SCALE: u16 = 10_000;

/// Least trigram-Jaccard, in basis points, at which a candidate that is not
/// a token-subset match is proposed.
const PROPOSE_JACCARD: u16 = 5_000;

/// Most merge proposals stored for one proposed entity.
pub const MAX_PROPOSALS_PER_ENTITY: usize = 8;

/// A pair of entity ids: `(new_entity, candidate)` in [`PROPOSALS`],
/// `(candidate, new_entity)` in [`PROPOSALS_BY_CANDIDATE`].
type PairKey = ([u8; 16], [u8; 16]);

/// `(score, rule, at_unix_nanos)`.
type ProposalValue = (u16, u8, u64);

/// `(new_entity, candidate) -> (score, rule, at_unix_nanos)`.
const PROPOSALS: TableDefinition<PairKey, ProposalValue> =
    TableDefinition::new("__space_merge_proposals");

/// `(candidate, new_entity) -> ()`: the reverse of [`PROPOSALS`].
const PROPOSALS_BY_CANDIDATE: TableDefinition<PairKey, ()> =
    TableDefinition::new("__space_merge_proposals_by_candidate");

/// The caps on one [`entity_fuzzy_candidates`] call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuzzyBounds {
    trigrams: TrigramBounds,
    proposals: usize,
}

impl FuzzyBounds {
    /// [`TrigramBounds::DEFAULT`] and at most four proposals.
    pub const DEFAULT: Self = Self {
        trigrams: TrigramBounds::DEFAULT,
        proposals: 4,
    };

    /// Caps for one call. A zero proposal cap is raised to one.
    #[must_use]
    pub const fn new(trigrams: TrigramBounds, proposals: usize) -> Self {
        Self {
            trigrams,
            proposals: if proposals == 0 { 1 } else { proposals },
        }
    }

    /// The trigram search caps; [`TrigramBounds::candidates`] is also the
    /// most entities rendered.
    #[must_use]
    pub const fn trigrams(&self) -> TrigramBounds {
        self.trigrams
    }

    /// Most candidates in a [`FuzzyVerdict::Propose`].
    #[must_use]
    pub const fn proposals(&self) -> usize {
        self.proposals
    }
}

impl Default for FuzzyBounds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// What an extraction does with one `(type, surface)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FuzzyVerdict {
    /// Record the surface as a mention of this live entity.
    Attach(EntityId),
    /// Resolve by tag, and propose merging the result with these live
    /// entities: `(candidate, score)`, score in basis points of
    /// [`SCORE_SCALE`], strongest first.
    Propose(Vec<(EntityId, u16)>),
    /// Resolve by tag; nothing in the space resembles the surface.
    None,
}

/// Why a merge proposal was recorded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProposalRule {
    /// The extraction-time fuzzy search ([`entity_fuzzy_candidates`]).
    Extraction = 1,
    ResolvedAlias = 2,
}

impl ProposalRule {
    fn from_byte(b: u8) -> Result<Self, MergeProposalError> {
        match b {
            1 => Ok(Self::Extraction),
            2 => Ok(Self::ResolvedAlias),
            other => Err(MergeProposalError::UnknownRule(other)),
        }
    }
}

/// Errors from the merge proposal table.
#[derive(thiserror::Error, Debug)]
pub enum MergeProposalError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    /// A stored row names a rule this build does not know.
    #[error("merge proposal row carries unknown rule {0}")]
    UnknownRule(u8),
}

/// One stored merge proposal of a proposed entity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeProposal {
    pub candidate: EntityId,
    /// Basis points of [`SCORE_SCALE`].
    pub score: u16,
    pub rule: ProposalRule,
    pub at_unix_nanos: u64,
}

/// What [`merge_proposal_put`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProposalPut {
    /// Stored, replacing any earlier row for the same pair.
    Stored,
    /// Stored, evicting the weakest of a full set.
    Evicted(EntityId),
    /// Not stored: the set is full of stronger proposals.
    Declined,
}

/// Decide whether `surface`, an extracted mention of `type_id` by `subject`
/// in `scope`, names an entity the space already holds.
///
/// In order:
/// 1. An exact identity tag attaches to its live entity; for the untyped
///    `Concept` type the answer is [`FuzzyVerdict::None`], since tag
///    resolution lands on the same entity.
/// 2. An exact alias attaches when exactly one live entity of a typed type
///    answers to it, and proposes every such entity otherwise.
/// 3. A [`bounded_candidates`] trigram search, then up to
///    [`TrigramBounds::candidates`] renders scored by trigram-Jaccard and a
///    whole-token subset test: the surface's tokens are a strict subset of
///    the candidate's name or one of its aliases.
/// 4. Attach when exactly one candidate passes the subset test, the search
///    was not truncated, the type is not `Concept`, and the candidate has a
///    live mention by `subject`.
/// 5. Otherwise propose, up to [`FuzzyBounds::proposals`], every candidate
///    that passed the subset test or scored Jaccard ≥ 0.5.
///
/// A candidate that is tombstoned, missing, unnamed, or whose survivor is in
/// another scope or of another type is skipped; a merged candidate stands
/// for its survivor.
pub fn entity_fuzzy_candidates(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
    surface: &str,
    subject: Option<SubjectId>,
    bounds: FuzzyBounds,
) -> Result<FuzzyVerdict, EntityOpError> {
    fuzzy_search(rtxn, keys, scope, type_id, surface, subject, bounds).map(|(verdict, _)| verdict)
}

/// The index and render work one search did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct FuzzyWork {
    postings_read: usize,
    stop_trigrams: usize,
    rendered: usize,
}

struct Scored {
    id: EntityId,
    score: u16,
    subset: bool,
    same_subject: bool,
}

fn fuzzy_search(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
    surface: &str,
    subject: Option<SubjectId>,
    bounds: FuzzyBounds,
) -> Result<(FuzzyVerdict, FuzzyWork), EntityOpError> {
    let mut work = FuzzyWork::default();
    let normalized = normalize_name(surface);
    if normalized.is_empty() {
        return Ok((FuzzyVerdict::None, work));
    }
    let untyped = is_untyped_concept(rtxn, type_id)?;
    let live = |id| live_in(rtxn, keys, scope, type_id, id);

    if let Some(id) = entity_lookup_by_name_tag(rtxn, keys, scope, type_id, surface)? {
        if let Some(survivor) = live(id)? {
            let verdict = if untyped {
                FuzzyVerdict::None
            } else {
                FuzzyVerdict::Attach(survivor)
            };
            return Ok((verdict, work));
        }
    }

    let mut aliased: Vec<EntityId> = Vec::new();
    for id in entity_lookup_by_alias(rtxn, keys, scope, type_id, surface)? {
        if let Some(survivor) = live(id)? {
            if !aliased.contains(&survivor) {
                aliased.push(survivor);
            }
        }
    }
    if !aliased.is_empty() {
        if aliased.len() == 1 && !untyped {
            return Ok((FuzzyVerdict::Attach(aliased[0]), work));
        }
        aliased.sort_unstable_by_key(|id| id.to_bytes());
        aliased.truncate(bounds.proposals);
        let proposals = aliased.into_iter().map(|id| (id, SCORE_SCALE)).collect();
        return Ok((FuzzyVerdict::Propose(proposals), work));
    }

    let found = bounded_candidates(rtxn, scope, type_id, &normalized, bounds.trigrams)?;
    work.postings_read = found.postings_read();
    work.stop_trigrams = found.stop_trigrams();
    let query_trigrams = extract_trigrams(&normalized);
    let query_tokens: HashSet<&str> = normalized.split_whitespace().collect();

    let mut scored: Vec<Scored> = Vec::new();
    for &(id, _) in found.candidates() {
        let Some(survivor) = live(id)? else {
            continue;
        };
        if scored.iter().any(|s| s.id == survivor) {
            continue;
        }
        work.rendered += 1;
        let views = entity_mention_views(rtxn, keys, survivor)?;
        let Some(name) = rendered_name_from(scope, keys, &views, MentionResidency::Live) else {
            continue;
        };
        let same_subject = views
            .iter()
            .any(|v| v.spelling().subject() == subject && v.has_live_citation());
        let (score, subset) = score_against(&query_trigrams, &query_tokens, &name);
        scored.push(Scored {
            id: survivor,
            score,
            subset,
            same_subject,
        });
    }

    let mut subsets = scored.iter().filter(|s| s.subset);
    if let (Some(only), None) = (subsets.next(), subsets.next()) {
        if !untyped && !found.truncated() && only.same_subject {
            return Ok((FuzzyVerdict::Attach(only.id), work));
        }
    }

    scored.retain(|s| s.subset || s.score >= PROPOSE_JACCARD);
    scored.sort_unstable_by(|a, b| {
        b.subset
            .cmp(&a.subset)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.id.to_bytes().cmp(&b.id.to_bytes()))
    });
    scored.truncate(bounds.proposals);
    if scored.is_empty() {
        return Ok((FuzzyVerdict::None, work));
    }
    let proposals = scored.into_iter().map(|s| (s.id, s.score)).collect();
    Ok((FuzzyVerdict::Propose(proposals), work))
}

/// Trigram-Jaccard of the surface against every rendered spelling, in basis
/// points, and whether the surface's tokens are a strict subset of the
/// tokens of the name or of one alias.
fn score_against(
    query_trigrams: &HashSet<[u8; 3]>,
    query_tokens: &HashSet<&str>,
    name: &RenderedName,
) -> (u16, bool) {
    let mut trigrams = HashSet::new();
    let mut subset = false;
    for spelling in std::iter::once(&name.canonical_name).chain(name.aliases.iter()) {
        let norm = normalize_name(spelling);
        trigrams.extend(extract_trigrams(&norm));
        let tokens: HashSet<&str> = norm.split_whitespace().collect();
        if query_tokens.len() < tokens.len() && query_tokens.is_subset(&tokens) {
            subset = true;
        }
    }
    let j = jaccard(query_trigrams, &trigrams).clamp(0.0, 1.0);
    // In [0, SCORE_SCALE] after the clamp, so the cast cannot truncate.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let score = (j * f32::from(SCORE_SCALE)).round() as u16;
    (score, subset)
}

/// The live survivor of `id` when it is an entity of `type_id` in `scope`.
fn live_in(
    rtxn: &ReadTransaction,
    keys: &dyn EntityKeys,
    scope: RowScope,
    type_id: EntityTypeId,
    id: EntityId,
) -> Result<Option<EntityId>, EntityOpError> {
    let survivor = match resolve_survivor(rtxn, keys, id) {
        Ok(survivor) => survivor,
        Err(EntityOpError::NotFound(_) | EntityOpError::Tombstoned(_)) => return Ok(None),
        Err(error) => return Err(error),
    };
    let Some(row) = entity_identity_get(rtxn, survivor)? else {
        return Ok(None);
    };
    Ok((row.scope() == scope && row.entity_type() == type_id).then_some(survivor))
}

fn is_untyped_concept(
    rtxn: &ReadTransaction,
    type_id: EntityTypeId,
) -> Result<bool, EntityOpError> {
    let types = rtxn.open_table(ENTITY_TYPES_TABLE)?;
    let row = types.get(&type_id.raw())?.map(|g| g.value());
    Ok(row.is_some_and(|row| row.name == UNTYPED_CONCEPT))
}

// ---------------------------------------------------------------------------
// Merge proposals.
// ---------------------------------------------------------------------------

/// Creates both proposal tables, so a read transaction finds them on a store
/// no proposal has reached yet.
pub fn materialize_merge_proposal_tables(wtxn: &WriteTransaction) -> Result<(), redb::TableError> {
    wtxn.open_table(PROPOSALS)?;
    wtxn.open_table(PROPOSALS_BY_CANDIDATE)?;
    Ok(())
}

/// Record that `new_entity` may duplicate `proposal.candidate`.
///
/// A pair already stored is replaced. A proposed entity holds at most
/// [`MAX_PROPOSALS_PER_ENTITY`] proposals: when full, the new one evicts the
/// weakest (lowest score, then highest candidate id) if it is stronger, and
/// is declined otherwise.
pub fn merge_proposal_put(
    wtxn: &WriteTransaction,
    new_entity: EntityId,
    proposal: MergeProposal,
) -> Result<ProposalPut, MergeProposalError> {
    let new_bytes = new_entity.to_bytes();
    let cand_bytes = proposal.candidate.to_bytes();
    let mut table = wtxn.open_table(PROPOSALS)?;
    let mut reverse = wtxn.open_table(PROPOSALS_BY_CANDIDATE)?;
    let value = (proposal.score, proposal.rule as u8, proposal.at_unix_nanos);
    if table.get(&(new_bytes, cand_bytes))?.is_some() {
        table.insert(&(new_bytes, cand_bytes), &value)?;
        return Ok(ProposalPut::Stored);
    }
    let mut held: Vec<(u16, [u8; 16])> = Vec::with_capacity(MAX_PROPOSALS_PER_ENTITY);
    for entry in table
        .range((new_bytes, [0u8; 16])..=(new_bytes, [0xFF; 16]))?
        .take(MAX_PROPOSALS_PER_ENTITY)
    {
        let (k, v) = entry?;
        held.push((v.value().0, k.value().1));
    }
    let mut outcome = ProposalPut::Stored;
    let weakest = held
        .iter()
        .copied()
        .min_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    if let (true, Some(weakest)) = (held.len() == MAX_PROPOSALS_PER_ENTITY, weakest) {
        let stronger =
            proposal.score > weakest.0 || (proposal.score == weakest.0 && cand_bytes < weakest.1);
        if !stronger {
            return Ok(ProposalPut::Declined);
        }
        table.remove(&(new_bytes, weakest.1))?;
        reverse.remove(&(weakest.1, new_bytes))?;
        outcome = ProposalPut::Evicted(EntityId::from(weakest.1));
    }
    table.insert(&(new_bytes, cand_bytes), &value)?;
    reverse.insert(&(cand_bytes, new_bytes), &())?;
    Ok(outcome)
}

/// The proposals stored for `new_entity`, by candidate id; at most
/// [`MAX_PROPOSALS_PER_ENTITY`].
pub fn merge_proposals_of(
    rtxn: &ReadTransaction,
    new_entity: EntityId,
) -> Result<Vec<MergeProposal>, MergeProposalError> {
    let table = rtxn.open_table(PROPOSALS)?;
    let new_bytes = new_entity.to_bytes();
    let mut out = Vec::new();
    for entry in table
        .range((new_bytes, [0u8; 16])..=(new_bytes, [0xFF; 16]))?
        .take(MAX_PROPOSALS_PER_ENTITY)
    {
        let (k, v) = entry?;
        let (score, rule, at_unix_nanos) = v.value();
        out.push(MergeProposal {
            candidate: EntityId::from(k.value().1),
            score,
            rule: ProposalRule::from_byte(rule)?,
            at_unix_nanos,
        });
    }
    Ok(out)
}

/// The entities paired with `entity` by a merge proposal, on either side:
/// first the candidates proposed for it, by candidate id, then the entities
/// proposed as duplicates of it, by their id. Distinct, at most `limit`, and
/// at most `limit` rows are read from each side.
pub fn merge_proposal_counterparts(
    rtxn: &ReadTransaction,
    entity: EntityId,
    limit: usize,
) -> Result<Vec<EntityId>, MergeProposalError> {
    let bytes = entity.to_bytes();
    let range = (bytes, [0u8; 16])..=(bytes, [0xFF; 16]);
    let mut out: Vec<EntityId> = Vec::with_capacity(limit);
    let table = rtxn.open_table(PROPOSALS)?;
    for entry in table.range(range.clone())?.take(limit) {
        out.push(EntityId::from(entry?.0.value().1));
    }
    let reverse = rtxn.open_table(PROPOSALS_BY_CANDIDATE)?;
    for entry in reverse.range(range)?.take(limit) {
        if out.len() == limit {
            break;
        }
        let other = EntityId::from(entry?.0.value().1);
        if !out.contains(&other) {
            out.push(other);
        }
    }
    Ok(out)
}

/// Remove one proposal. Returns whether it was stored.
pub fn merge_proposal_remove(
    wtxn: &WriteTransaction,
    new_entity: EntityId,
    candidate: EntityId,
) -> Result<bool, MergeProposalError> {
    let new_bytes = new_entity.to_bytes();
    let cand_bytes = candidate.to_bytes();
    let mut table = wtxn.open_table(PROPOSALS)?;
    let mut reverse = wtxn.open_table(PROPOSALS_BY_CANDIDATE)?;
    let removed = table.remove(&(new_bytes, cand_bytes))?.is_some();
    reverse.remove(&(cand_bytes, new_bytes))?;
    Ok(removed)
}

/// Remove every proposal naming `entity` on either side, as a merge or a
/// tombstone of it requires. Returns how many were removed. The work is the
/// proposals naming `entity`, never the table.
pub fn merge_proposals_remove_entity(
    wtxn: &WriteTransaction,
    entity: EntityId,
) -> Result<usize, MergeProposalError> {
    let bytes = entity.to_bytes();
    let mut table = wtxn.open_table(PROPOSALS)?;
    let mut reverse = wtxn.open_table(PROPOSALS_BY_CANDIDATE)?;
    let mut removed = 0;
    for entry in table.extract_if((bytes, [0u8; 16])..=(bytes, [0xFF; 16]), |_, _| true)? {
        let (k, _) = entry?;
        reverse.remove(&(k.value().1, bytes))?;
        removed += 1;
    }
    for entry in reverse.extract_if((bytes, [0u8; 16])..=(bytes, [0xFF; 16]), |_, _| true)? {
        let (k, _) = entry?;
        if table.remove(&(k.value().1, bytes))?.is_some() {
            removed += 1;
        }
    }
    Ok(removed)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::entity_put_named;
    use crate::entity::trigram::index_entity_trigrams;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::MetadataDb;
    use brain_core::{Entity, EntityType, MemoryId, SessionId};
    use tempfile::TempDir;

    const NOW: u64 = 1_700_000_000_000_000_000;
    const ALICE: SubjectId = SubjectId::from_bytes([0x11; 16]);
    const BOB: SubjectId = SubjectId::from_bytes([0x22; 16]);
    /// The seeded untyped type.
    const CONCEPT: EntityTypeId = EntityTypeId(6);

    fn scope() -> RowScope {
        RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
    }

    fn keys() -> InMemoryEntityKeys {
        let mut k = InMemoryEntityKeys::new([0x5A; 32]);
        k.admit_subject(ALICE, [0x11; 32]);
        k.admit_subject(BOB, [0x22; 32]);
        k
    }

    fn fresh() -> (TempDir, MetadataDb) {
        let dir = TempDir::new().unwrap();
        let db = crate::test_support::open_fixture_store(
            dir.path().join("metadata.redb"),
            scope().namespace_id,
        );
        (dir, db)
    }

    fn put(db: &MetadataDb, type_id: EntityTypeId, name: &str, subject: SubjectId) -> EntityId {
        let entity = Entity::new_active(
            EntityId::new(),
            type_id,
            name.to_owned(),
            normalize_name(name),
            NOW,
        );
        let wtxn = db.write_txn().unwrap();
        entity_put_named(
            &wtxn,
            &keys(),
            scope(),
            &entity,
            Some(subject),
            SessionId::DEFAULT,
            MemoryId::from_raw(1),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        entity.id
    }

    fn verdict(
        db: &MetadataDb,
        type_id: EntityTypeId,
        surface: &str,
        subject: SubjectId,
    ) -> FuzzyVerdict {
        let rtxn = db.read_txn().unwrap();
        entity_fuzzy_candidates(
            &rtxn,
            &keys(),
            scope(),
            type_id,
            surface,
            Some(subject),
            FuzzyBounds::DEFAULT,
        )
        .unwrap()
    }

    fn proposed(v: &FuzzyVerdict) -> Vec<EntityId> {
        match v {
            FuzzyVerdict::Propose(list) => list.iter().map(|(id, _)| *id).collect(),
            other => panic!("expected a proposal, got {other:?}"),
        }
    }

    #[test]
    fn priya_attaches_to_priya_nair_same_subject() {
        let (_dir, db) = fresh();
        let nair = put(&db, EntityType::PERSON_ID, "Priya Nair", ALICE);
        put(&db, EntityType::PERSON_ID, "Rahul Mehta", ALICE);
        assert_eq!(
            verdict(&db, EntityType::PERSON_ID, "Priya", ALICE),
            FuzzyVerdict::Attach(nair)
        );
        assert_eq!(
            verdict(&db, EntityType::PERSON_ID, "Priya Nair", ALICE),
            FuzzyVerdict::Attach(nair),
            "an exact identity tag attaches"
        );
        assert_eq!(
            verdict(&db, EntityType::PERSON_ID, "Zelda", ALICE),
            FuzzyVerdict::None
        );
    }

    #[test]
    fn two_priyas_propose_not_attach() {
        let (_dir, db) = fresh();
        let nair = put(&db, EntityType::PERSON_ID, "Priya Nair", ALICE);
        let shah = put(&db, EntityType::PERSON_ID, "Priya Shah", ALICE);
        let mut got = proposed(&verdict(&db, EntityType::PERSON_ID, "Priya", ALICE));
        got.sort_unstable_by_key(|id| id.to_bytes());
        let mut want = vec![nair, shah];
        want.sort_unstable_by_key(|id| id.to_bytes());
        assert_eq!(got, want);
    }

    #[test]
    fn cross_subject_proposes() {
        let (_dir, db) = fresh();
        let nair = put(&db, EntityType::PERSON_ID, "Priya Nair", BOB);
        assert_eq!(
            proposed(&verdict(&db, EntityType::PERSON_ID, "Priya", ALICE)),
            vec![nair]
        );
        assert_eq!(
            verdict(&db, EntityType::PERSON_ID, "Priya", BOB),
            FuzzyVerdict::Attach(nair)
        );
    }

    #[test]
    fn concept_never_attaches() {
        let (_dir, db) = fresh();
        let nair = put(&db, CONCEPT, "Priya Nair", ALICE);
        assert_eq!(proposed(&verdict(&db, CONCEPT, "Priya", ALICE)), vec![nair]);
        assert_eq!(
            verdict(&db, CONCEPT, "Priya Nair", ALICE),
            FuzzyVerdict::None,
            "an exact Concept tag is left to tag resolution"
        );
    }

    #[test]
    fn common_trigram_posting_is_skipped_and_bounded() {
        let mut query: Vec<[u8; 3]> = extract_trigrams("priya").into_iter().collect();
        query.sort_unstable();
        // Half the query's trigrams: an entity holding all of them would
        // qualify as a candidate if their postings were read.
        let flooded: HashSet<[u8; 3]> = query[..query.len() / 2].iter().copied().collect();
        let bounds = FuzzyBounds::DEFAULT;
        let per_trigram = bounds.trigrams().postings_per_trigram();

        let mut work = Vec::new();
        for n in [200, 2_000] {
            let (_dir, db) = fresh();
            let nair = put(&db, EntityType::PERSON_ID, "Priya Nair", ALICE);
            let wtxn = db.write_txn().unwrap();
            for _ in 0..n {
                index_entity_trigrams(
                    &wtxn,
                    scope(),
                    EntityType::PERSON_ID,
                    EntityId::new(),
                    &flooded,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();

            let rtxn = db.read_txn().unwrap();
            let (v, w) = fuzzy_search(
                &rtxn,
                &keys(),
                scope(),
                EntityType::PERSON_ID,
                "Priya",
                Some(ALICE),
                bounds,
            )
            .unwrap();
            assert_eq!(v, FuzzyVerdict::Attach(nair));
            assert_eq!(
                w.stop_trigrams,
                flooded.len(),
                "the flooded trigrams are skipped"
            );
            assert!(w.postings_read <= query.len() * (per_trigram + 1));
            assert!(w.rendered <= bounds.trigrams().candidates());
            work.push(w);
        }
        assert_eq!(work[0], work[1], "work must not grow with data held");
    }

    #[test]
    fn proposals_are_capped_and_removed_with_either_side() {
        let (_dir, db) = fresh();
        let new_entity = EntityId::new();
        let candidates: Vec<EntityId> = (0..9).map(|_| EntityId::new()).collect();
        let wtxn = db.write_txn().unwrap();
        let mut outcomes = Vec::new();
        for (i, candidate) in candidates.iter().enumerate() {
            let proposal = MergeProposal {
                candidate: *candidate,
                score: 1_000 + u16::try_from(i).unwrap(),
                rule: ProposalRule::Extraction,
                at_unix_nanos: NOW,
            };
            outcomes.push(merge_proposal_put(&wtxn, new_entity, proposal).unwrap());
        }
        let weak = MergeProposal {
            candidate: EntityId::new(),
            score: 1,
            rule: ProposalRule::Extraction,
            at_unix_nanos: NOW,
        };
        assert_eq!(
            merge_proposal_put(&wtxn, new_entity, weak).unwrap(),
            ProposalPut::Declined
        );
        wtxn.commit().unwrap();
        assert_eq!(outcomes[8], ProposalPut::Evicted(candidates[0]));

        let rtxn = db.read_txn().unwrap();
        let held = merge_proposals_of(&rtxn, new_entity).unwrap();
        assert_eq!(held.len(), MAX_PROPOSALS_PER_ENTITY);
        assert!(held.iter().all(|p| p.candidate != candidates[0]));
        drop(rtxn);

        let wtxn = db.write_txn().unwrap();
        assert!(merge_proposal_remove(&wtxn, new_entity, candidates[1]).unwrap());
        assert_eq!(
            merge_proposals_remove_entity(&wtxn, candidates[2]).unwrap(),
            1,
            "a candidate's removal reaches rows naming it"
        );
        assert_eq!(
            merge_proposals_remove_entity(&wtxn, new_entity).unwrap(),
            MAX_PROPOSALS_PER_ENTITY - 2
        );
        wtxn.commit().unwrap();
        let rtxn = db.read_txn().unwrap();
        assert!(merge_proposals_of(&rtxn, new_entity).unwrap().is_empty());
        let reverse = rtxn.open_table(PROPOSALS_BY_CANDIDATE).unwrap();
        assert_eq!(reverse.iter().unwrap().count(), 0);
    }
}

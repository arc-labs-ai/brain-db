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
//!
//! [`propose_reference_merges`] raises the review-queue proposal for a
//! spelling one entity holds as its own name while a memory cites it for
//! another entity ("the Tenant" for Priya Shah while Tenant is an entity of
//! its own). [`propose_short_form_merges`] raises the same proposal for a
//! one-word name that begins a declared individual's name ("Dan" and the
//! participant Daniela). Neither entity is merged or split here: an operator
//! approves the proposal, or the data states the two alike
//! ([`super::review::stated_alike`]).

use std::collections::HashSet;

use brain_core::{EntityId, EntityTypeId};
use redb::{ReadTransaction, ReadableTable, TableDefinition, WriteTransaction};

use super::ops::{
    entity_canonical_name_inside_wtxn, entity_identity_get, entity_identity_get_inside_wtxn,
    entity_lookup_by_alias, entity_lookup_by_name_tag, entity_mention_views, normalize_name,
    rendered_name_from, resolve_survivor, EntityOpError, MentionResidency, MERGE_REDIRECT_MAX_HOPS,
};
use super::rotation::TagSnapshot;
use super::subject_names::{
    subject_name_tag, subject_name_tag_normalized, SubjectNameKey, SUBJECT_NAMES_TABLE,
};
use super::trigram::{bounded_candidates, extract_trigrams, jaccard, TrigramBounds};
use crate::tables::entity::RenderedName;
use crate::tables::entity_mention::{EntityKeys, NameTag, SubjectId};
use crate::tables::entity_type::ENTITY_TYPES_TABLE;
use crate::tables::merge_review_queue::{
    proposal_tier, MergeReviewProposal, MERGE_REVIEW_BY_STATUS_TABLE, MERGE_REVIEW_QUEUE_TABLE,
};
use crate::tables::scope::RowScope;

/// Registry name of the untyped entity type. A mention of this type only
/// ever proposes.
const UNTYPED_CONCEPT: &str = "Concept"; // protocol-token: Brain's built-in untyped entity type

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
    wtxn.open_table(REFERENCE_SURFACES_TABLE)?;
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

// ---------------------------------------------------------------------------
// Reference-surface proposals.
// ---------------------------------------------------------------------------

/// `(namespace, space, words tag, entity) -> ()`: an entity a memory cited by
/// words that do not hold its name, keyed by the tag of those words and of
/// each run that ends them ("The Tenant", "tenant" → Priya Shah). The tag is
/// the type-free subject-name tag, so it is not invertible and compares with
/// [`SUBJECT_NAMES_TABLE`].
pub const REFERENCE_SURFACES_TABLE: TableDefinition<'static, SubjectNameKey, ()> =
    TableDefinition::new("__space_reference_surfaces");

/// Most entities read for one tag; a tag more entities hold raises no
/// proposal.
pub const MAX_REFERENCE_HOLDERS: usize = 8;

/// Longest cited words, in words, whose final runs are matched against names;
/// longer words are a description and only match whole.
pub const MAX_REFERENCE_WORDS: usize = 8;

/// Whether the words of `spelling` hold every word of `name` in order and
/// adjacent: the name written alone or inside a description of its holder
/// ("the Tenant" for Tenant, "Dr. Imani" for Imani). Words a memory cites for
/// an entity that do not hold its name ("The Tenant" for Priya Shah, "she")
/// refer to it by other words.
fn spells_own_name(spelling: &str, name: &str) -> bool {
    let spelling = normalize_name(spelling);
    let name = normalize_name(name);
    let words: Vec<&str> = spelling.split_whitespace().collect();
    let named: Vec<&str> = name.split_whitespace().collect();
    !named.is_empty() && words.windows(named.len()).any(|window| window == named)
}

/// The normalised words of `cited`, and every run that ends them when they
/// are at most [`MAX_REFERENCE_WORDS`] words: a description names what it
/// denotes by its last words ("The Tenant" → "tenant"), while the words before
/// them describe it, often by another entity ("Leah's bakery" never names
/// Leah).
fn word_runs(cited: &str) -> Vec<String> {
    let normalized = normalize_name(cited);
    let words: Vec<&str> = normalized.split_whitespace().collect();
    if words.is_empty() {
        return Vec::new();
    }
    if words.len() > MAX_REFERENCE_WORDS {
        return vec![normalized];
    }
    (0..words.len())
        .map(|start| words[start..].join(" "))
        .collect()
}

/// The live end of `id`'s merge chain inside `scope`.
pub fn live_survivor(
    wtxn: &WriteTransaction,
    scope: RowScope,
    id: EntityId,
) -> Result<Option<EntityId>, EntityOpError> {
    let mut current = id;
    for _ in 0..=MERGE_REDIRECT_MAX_HOPS {
        let Some(row) = entity_identity_get_inside_wtxn(wtxn, current)? else {
            return Ok(None);
        };
        if row.scope() != scope || row.is_tombstoned() {
            return Ok(None);
        }
        match row.merged_into() {
            Some(next) => current = next,
            None => return Ok(Some(current)),
        }
    }
    Ok(None)
}

/// The live entities of `scope` a `(namespace, space, tag, entity)` table
/// holds under `tag`; `None` when more than [`MAX_REFERENCE_HOLDERS`] do.
pub fn holders_of(
    wtxn: &WriteTransaction,
    table: TableDefinition<'static, SubjectNameKey, ()>,
    scope: RowScope,
    tag: NameTag,
) -> Result<Option<Vec<EntityId>>, EntityOpError> {
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut ids = Vec::new();
    {
        let rows = wtxn.open_table(table)?;
        for (index, entry) in rows
            .range((ns, space, tag, [0; 16])..=(ns, space, tag, [255; 16]))?
            .enumerate()
        {
            if index == MAX_REFERENCE_HOLDERS {
                return Ok(None);
            }
            ids.push(EntityId::from_bytes(entry?.0.value().3));
        }
    }
    let mut live = Vec::with_capacity(ids.len());
    for id in ids {
        if let Some(survivor) = live_survivor(wtxn, scope, id)? {
            if !live.contains(&survivor) {
                live.push(survivor);
            }
        }
    }
    Ok(Some(live))
}

/// The id of the review-queue proposal to merge `source` into `candidate`
/// because of shared words: one per ordered pair, so a pair once proposed,
/// approved or rejected is never proposed again.
pub fn reference_proposal_id(source: EntityId, candidate: EntityId) -> [u8; 16] {
    let mut hash = blake3::Hasher::new_derive_key("brain:reference-merge-proposal");
    hash.update(&source.to_bytes());
    hash.update(&candidate.to_bytes());
    let mut bytes = [0; 16];
    hash.finalize_xof().fill(&mut bytes);
    bytes
}

/// Parks a pending [`proposal_tier::REFERENCE`] proposal to merge `source`
/// into `candidate` unless the pair is already in the queue or `candidate`
/// is not eligible for `source`
/// ([`crate::entity::merge::candidate_holders`]): a pair review judged
/// distinct is never proposed again. Returns whether one was parked.
pub fn park_reference_proposal(
    wtxn: &WriteTransaction,
    scope: RowScope,
    source: EntityId,
    candidate: EntityId,
    at_unix_nanos: u64,
) -> Result<bool, EntityOpError> {
    if crate::entity::merge::candidate_holders(wtxn, scope, source, &[candidate])?.is_empty() {
        return Ok(false);
    }
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let id = reference_proposal_id(source, candidate);
    let mut queue = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    if queue.get(&(ns, space, id))?.is_some() {
        return Ok(false);
    }
    let proposal = MergeReviewProposal::new_pending(
        scope,
        id,
        source.to_bytes(),
        candidate.to_bytes(),
        1.0,
        proposal_tier::REFERENCE,
        at_unix_nanos,
    );
    queue.insert(&(ns, space, id), &proposal)?;
    wtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?
        .insert(&(proposal.status, ns, space, id), &())?;
    Ok(true)
}

/// Records that a memory cited `entity` by the words `cited`, and raises a
/// review-queue proposal ([`proposal_tier::REFERENCE`]) when those words make
/// one entity a reference to another:
///
/// - `cited` does not hold `entity`'s name ([`spells_own_name`]): the words
///   refer to it by other words. They are recorded in
///   [`REFERENCE_SURFACES_TABLE`], and each live entity whose spelling is the
///   words or a run that ends them, and whose name that spelling holds, is proposed
///   to merge into `entity`.
/// - `cited` holds `entity`'s name: each live entity an earlier memory cited
///   by `cited` or by `entity`'s name as other words is the candidate
///   `entity` is proposed to merge into.
///
/// - Lease: Tenant (cited as "the Tenant") and Priya Shah (cited as "The
///   Tenant") → Tenant into Priya Shah, whichever memory comes first.
/// - Chat: Ji (an entity of its own) and Jivara (cited as "Ji") → Ji into
///   Jivara.
/// - "she" cited for two people names no entity, and "Neria" cited for Neria
///   Chen and for Neria Lopez names neither: nothing is proposed.
///
/// Nothing is merged or split here; a pair already in the queue in any state
/// is not raised again, and a tag more than [`MAX_REFERENCE_HOLDERS`]
/// entities hold proposes nothing. Returns how many proposals were raised.
pub fn propose_reference_merges(
    wtxn: &WriteTransaction,
    keys: &dyn EntityKeys,
    entity: EntityId,
    cited: &str,
    at_unix_nanos: u64,
) -> Result<usize, EntityOpError> {
    let Some(row) = entity_identity_get_inside_wtxn(wtxn, entity)? else {
        return Ok(0);
    };
    if row.is_tombstoned() || row.merged_into().is_some() {
        return Ok(0);
    }
    let scope = row.scope();
    let generation = wtxn.tag_generation(scope)?;
    let name_of = |id| entity_canonical_name_inside_wtxn(wtxn, keys, id);
    let Some(name) = name_of(entity)? else {
        return Ok(0);
    };
    let mut raised = 0;
    if spells_own_name(cited, &name) {
        let mut referenced: Vec<EntityId> = Vec::new();
        for words in [cited, name.as_str()] {
            let Some(tag) = subject_name_tag(keys, generation, words)? else {
                continue;
            };
            for other in holders_of(wtxn, REFERENCE_SURFACES_TABLE, scope, tag)?.unwrap_or_default()
            {
                if other != entity && !referenced.contains(&other) {
                    referenced.push(other);
                }
            }
        }
        for candidate in referenced {
            raised += usize::from(park_reference_proposal(
                wtxn,
                scope,
                entity,
                candidate,
                at_unix_nanos,
            )?);
        }
        return Ok(raised);
    }
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let mut named: Vec<EntityId> = Vec::new();
    for run in word_runs(cited) {
        let Some(tag) = subject_name_tag_normalized(keys, generation, &run)? else {
            continue;
        };
        wtxn.open_table(REFERENCE_SURFACES_TABLE)?
            .insert((ns, space, tag, entity.to_bytes()), ())?;
        for other in holders_of(wtxn, SUBJECT_NAMES_TABLE, scope, tag)?.unwrap_or_default() {
            if other == entity || named.contains(&other) {
                continue;
            }
            if name_of(other)?.is_some_and(|other_name| spells_own_name(&run, &other_name)) {
                named.push(other);
            }
        }
    }
    for source in named {
        raised += usize::from(park_reference_proposal(
            wtxn,
            scope,
            source,
            entity,
            at_unix_nanos,
        )?);
    }
    Ok(raised)
}

/// Raises the review-queue proposal ([`proposal_tier::REFERENCE`]) to merge
/// an entity a memory cites by a short form into the one individual the
/// memory declares as taking part whose name the short form begins:
///
/// - the cited words are one word of at least two letters that strictly
///   begins a word of the name of exactly one declared individual ("Dan"
///   beside the participant Daniela, "健太" beside 健太郎);
/// - the words are no declared individual's whole name, the cited entity is
///   no declared individual, and the two entities' kinds agree when both
///   hold one.
///
/// Guarantee: spelling similarity alone never merges two referents. This
/// writes no merge and no alias; each entity stays its own until an operator
/// approves the proposal or the stored claims state the two alike
/// ([`super::review::stated_alike`]). A pair already in the queue in any state
/// is not raised again. Returns how many proposals were raised.
pub fn propose_short_form_merges<'a>(
    wtxn: &WriteTransaction,
    cited: impl IntoIterator<Item = (EntityId, &'a str)>,
    declared: &[(EntityId, &str)],
    at_unix_nanos: u64,
) -> Result<usize, EntityOpError> {
    let declared: Vec<(EntityId, String)> = declared
        .iter()
        .map(|&(id, name)| (id, normalize_name(name)))
        .filter(|(_, name)| !name.is_empty())
        .collect();
    if declared.is_empty() {
        return Ok(0);
    }
    let mut raised = 0;
    for (entity, words) in cited {
        let short = normalize_name(words);
        if short.contains(char::is_whitespace)
            || short.chars().filter(|ch| ch.is_alphabetic()).count() < 2
            || declared
                .iter()
                .any(|(id, name)| *id == entity || *name == short)
        {
            continue;
        }
        let mut begun: Vec<EntityId> = Vec::new();
        for (id, name) in &declared {
            let begins = name
                .split_whitespace()
                .any(|word| word.len() > short.len() && word.starts_with(&short));
            if begins && !begun.contains(id) {
                begun.push(*id);
            }
        }
        let [full] = begun[..] else {
            continue;
        };
        let Some(row) = entity_identity_get_inside_wtxn(wtxn, entity)? else {
            continue;
        };
        let scope = row.scope();
        let (Some(short_id), Some(full_id)) = (
            live_survivor(wtxn, scope, entity)?,
            live_survivor(wtxn, scope, full)?,
        ) else {
            continue;
        };
        if short_id == full_id {
            continue;
        }
        let kind_of = |id: EntityId| -> Result<_, EntityOpError> {
            Ok(entity_identity_get_inside_wtxn(wtxn, id)?.and_then(|row| row.kind()))
        };
        if let (Some(left), Some(right)) = (kind_of(short_id)?, kind_of(full_id)?) {
            if left != right {
                continue;
            }
        }
        raised += usize::from(park_reference_proposal(
            wtxn,
            scope,
            short_id,
            full_id,
            at_unix_nanos,
        )?);
    }
    Ok(raised)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::entity::ops::entity_put_named;
    use crate::entity::trigram::index_entity_trigrams;
    use crate::tables::entity_mention::InMemoryEntityKeys;
    use crate::test_support::FixtureGraphWrite;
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
        let wtxn = FixtureGraphWrite::begin(db, scope(), NOW);
        entity_put_named(
            &wtxn,
            &keys(),
            scope(),
            &entity,
            Some(subject),
            SessionId::NONE,
            MemoryId::from_raw(1),
            NOW,
        )
        .unwrap();
        wtxn.publish();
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
            verdict(&db, EntityType::PERSON_ID, "Vorda", ALICE),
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

    /// One name word in Latin, Cyrillic, kana or Han script.
    fn name_word() -> impl proptest::strategy::Strategy<Value = String> {
        proptest::string::string_regex(
            "([A-Z][a-z]{2,7}|[А-Я][а-я]{2,7}|[ぁ-ゖ]{3,6}|[一-龥]{3,5})",
        )
        .unwrap()
    }

    proptest::proptest! {
        #![proptest_config(proptest::prelude::ProptestConfig::with_cases(32))]

        /// Spelling similarity alone never merges two referents: for any
        /// declared name and any leading part of one of its words, the two
        /// entities stay unmerged, at most one review proposal names them,
        /// and the stored claims (none) never state them alike.
        #[test]
        fn spelling_similarity_alone_never_merges_two_referents(
            words in proptest::collection::vec(name_word(), 1..3),
            pick in 0usize..2,
            cut in 0usize..16,
            other in name_word(),
        ) {
            let word = &words[pick % words.len()];
            let chars: Vec<char> = word.chars().collect();
            let short: String = chars[..2 + cut % (chars.len() - 2)].iter().collect();
            let full = words.join(" ");
            let names = [normalize_name(&short), normalize_name(&full), normalize_name(&other)];
            proptest::prop_assume!(names[0] != names[1] && names[0] != names[2] && names[1] != names[2]);
            let (_dir, db) = fresh();
            let short_id = put(&db, CONCEPT, &short, ALICE);
            let full_id = put(&db, CONCEPT, &full, ALICE);
            let other_id = put(&db, CONCEPT, &other, ALICE);
            let wtxn = db.write_txn().unwrap();
            let raised = propose_short_form_merges(
                &wtxn,
                [(short_id, short.as_str())],
                &[(full_id, full.as_str()), (other_id, other.as_str())],
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();

            let rtxn = db.read_txn().unwrap();
            for id in [short_id, full_id, other_id] {
                let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
                proptest::prop_assert_eq!(row.merged_into(), None);
            }
            proptest::prop_assert!(raised <= 1);
            proptest::prop_assert!(!crate::entity::review::stated_alike(
                &rtxn,
                scope(),
                short_id,
                full_id
            )
            .unwrap());
        }
    }
}

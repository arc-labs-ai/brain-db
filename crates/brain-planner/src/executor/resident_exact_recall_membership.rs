//! Membership: the claims a cue's bound entities hold that the cue's topic
//! selects, as one operator of the recall plan (membership → order → page).
//!
//! When the cue binds at least one entity and the recall has a query vector,
//! membership reads every current claim holding a bound entity at either end,
//! at most [`MEMBERSHIP_CLAIMS_PER_END`] per end. Each claim's topic score is
//! the larger of the cue's cosine to the claim's statement vector and its
//! best cosine to a class of the claim's other end. A claim is a member when
//! its score lies above its entity's floor, the median of that entity's
//! scores plus [`MEMBERSHIP_OUTLIER_Z`] scaled median absolute deviations
//! (the robust-outlier convention: a score that far above the median is not
//! one of the entity's ordinary claims), or when its relation is one the
//! cue's relation slot binds. An entity holding fewer than
//! [`MEMBERSHIP_MIN_CLAIMS`] claims has no measurable spread, so each of its
//! claims is a member. The cue's event-time lower bound excludes members
//! dated before it, slot-bound and small-entity members included.
//!
//! The page then gives its first places to member memories, in the
//! recall's weighted order, and fills the rest from that order, so a page
//! never shrinks. Ranking never removes a member: every member memory is
//! weighed whatever its fused score. The members the reader can see as
//! affirmed claims are listed in full through the recall's sets.

use std::collections::{BTreeMap, HashMap, HashSet};

use brain_core::{
    ClaimModality, EntityId, EntityTypeId, MemoryId, PredicateId, StatementId, StatementKind,
    StatementObject, VECTOR_DIM,
};
use brain_index::RankedItemId;
use brain_metadata::query_access::{Candidate, ClaimEnd, CursorItem, IndexKey, ScopedReadError};
use brain_metadata::sets::{
    dated_at, occurrences_of, DatedCitation, ListedMember, MemberCurrency, MemberRole, Occurrence,
};
use brain_metadata::tables::entity_class::{
    classes_of_entity, ClassesByEntityKey, CLASSES_BY_ENTITY_TABLE,
};
use brain_metadata::tables::entity_type::{EntityTypeDefinition, ENTITY_TYPES_TABLE};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::ClassVectors;
use redb::ReadableTable;

use crate::executor::{
    quantize, reduce, MemberListing, QuantizedVector, ResidentStatementVectors,
    StatementVectorWidth,
};
use crate::plan::recall::RecallSlots;
use crate::retrieval::fusion::{FusedItem, DEFAULT_K};

use super::{ResidentRecallRead, ResidentSpaceRecordsError};

type RecordsResult<T> = Result<T, ResidentSpaceRecordsError>;

/// How many scaled median absolute deviations above its entity's median a
/// claim's topic score must lie to be a member: the robust-outlier
/// convention of two standard deviations under a normal model.
pub const MEMBERSHIP_OUTLIER_Z: f32 = 2.0;

/// The factor that makes the median absolute deviation a consistent
/// estimator of a normal population's standard deviation.
const MAD_NORMAL_SCALE: f32 = 1.4826;

/// The fewest claims an entity must hold for its topic scores to have a
/// measurable spread; an entity holding fewer has every claim a member.
pub const MEMBERSHIP_MIN_CLAIMS: usize = 8;

/// The most claim postings membership reads per bound entity at each end.
pub const MEMBERSHIP_CLAIMS_PER_END: usize = 512;

/// The most classes of a claim's other end its topic is scored against.
pub const MEMBERSHIP_CLASSES_PER_ENTITY: usize = 8;

/// The most distinct members one bound entity's listing carries.
pub const MEMBERSHIP_LISTED_MEMBERS: usize = 256;

/// One current claim holding a bound entity at one end, as membership judges
/// it.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldClaim {
    pub statement: StatementId,
    /// The bound entity the claim holds.
    pub holder: EntityId,
    /// `Object` when the holder is the claim's subject and the member is its
    /// object; `Subject` when the holder is its object.
    pub role: MemberRole,
    pub predicate: PredicateId,
    /// The claim's other end.
    pub value: StatementObject,
    pub kind: StatementKind,
    pub modality: ClaimModality,
    pub denied: bool,
    /// When the claim's own words date what it states.
    pub event_at_unix_nanos: Option<u64>,
    /// The admitted memories citing the claim, dated by when each happened.
    pub citations: Vec<DatedCitation>,
    /// The cue's topic score; `None` when neither the claim's statement nor
    /// any class of its other end has a vector the cue can be compared with.
    pub topic: Option<f32>,
}

/// One bound entity's claims as read.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldPopulation {
    pub entity: EntityId,
    pub claims: Vec<HeldClaim>,
    /// Whether the read stopped short: the per-end posting bound or the
    /// recall deadline left claims unread.
    pub truncated: bool,
}

/// What the cue's slots bind that membership applies exactly.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MembershipCue {
    relation: Vec<PredicateId>,
    event_from_unix_nanos: Option<u64>,
}

impl MembershipCue {
    /// The relation senses and event-time lower bound `slots` bind.
    #[must_use]
    pub fn of(slots: &RecallSlots) -> Self {
        Self::new(
            slots
                .relation()
                .map(|relation| relation.senses().to_vec())
                .unwrap_or_default(),
            slots
                .time()
                .resolved()
                .and_then(|time| time.event_from_unix_nanos),
        )
    }

    #[must_use]
    pub fn new(relation: Vec<PredicateId>, event_from_unix_nanos: Option<u64>) -> Self {
        Self {
            relation,
            event_from_unix_nanos,
        }
    }

    fn binds(&self, predicate: PredicateId) -> bool {
        self.relation.contains(&predicate)
    }

    /// A claim the cue's event-time lower bound admits: any claim without a
    /// bound, else a claim dated at or after it.
    fn in_window(&self, event_at: Option<u64>) -> bool {
        self.event_from_unix_nanos
            .is_none_or(|from| event_at.is_some_and(|at| at >= from))
    }
}

/// The topic score a claim must exceed to be a member of its entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopicFloor(f32);

impl TopicFloor {
    /// The median of `scores` plus [`MEMBERSHIP_OUTLIER_Z`] times their
    /// median absolute deviation scaled to a normal standard deviation;
    /// `None` without a finite score.
    #[must_use]
    pub fn of(scores: impl IntoIterator<Item = f32>) -> Option<Self> {
        let mut scores: Vec<f32> = scores.into_iter().filter(|s| s.is_finite()).collect();
        let median = median_of(&mut scores)?;
        let mut deviations: Vec<f32> = scores.iter().map(|s| (s - median).abs()).collect();
        let deviation = median_of(&mut deviations)?;
        Some(Self(
            median + MEMBERSHIP_OUTLIER_Z * MAD_NORMAL_SCALE * deviation,
        ))
    }

    #[must_use]
    pub const fn value(self) -> f32 {
        self.0
    }

    fn admits(self, topic: f32) -> bool {
        topic > self.0
    }
}

fn median_of(values: &mut [f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f32::total_cmp);
    let middle = values.len() / 2;
    Some(if values.len().is_multiple_of(2) {
        (values[middle - 1] + values[middle]) / 2.0
    } else {
        values[middle]
    })
}

/// Why a claim is a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MembershipAdmission {
    AboveFloor,
    SlotBound,
    SmallEntity,
}

/// Why a claim is not a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MembershipExclusion {
    BelowFloor,
    Unscored,
    OutsideTime,
}

/// What one recall's membership read and decided, for its trace.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MembershipAccount {
    entities: Vec<EntityId>,
    floors: Vec<Option<f32>>,
    truncated: Vec<EntityId>,
    candidates: u64,
    members: u64,
    above_floor: u64,
    slot_bound: u64,
    small_entity: u64,
    below_floor: u64,
    unscored: u64,
    outside_time: u64,
}

impl MembershipAccount {
    /// The bound entities read, in cue order.
    #[must_use]
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    /// Each entity's topic floor, in entity order; `None` for an entity
    /// below [`MEMBERSHIP_MIN_CLAIMS`] or with no scored claim.
    #[must_use]
    pub fn floors(&self) -> &[Option<f32>] {
        &self.floors
    }

    /// The entities whose claims the read left partly unread.
    #[must_use]
    pub fn truncated(&self) -> &[EntityId] {
        &self.truncated
    }

    /// Current claims read across every entity.
    #[must_use]
    pub const fn candidates(&self) -> u64 {
        self.candidates
    }

    /// Distinct member claims.
    #[must_use]
    pub const fn members(&self) -> u64 {
        self.members
    }

    /// Judgements by reason, one per claim per entity it holds.
    #[must_use]
    pub const fn admitted(&self, reason: MembershipAdmission) -> u64 {
        match reason {
            MembershipAdmission::AboveFloor => self.above_floor,
            MembershipAdmission::SlotBound => self.slot_bound,
            MembershipAdmission::SmallEntity => self.small_entity,
        }
    }

    #[must_use]
    pub const fn excluded(&self, reason: MembershipExclusion) -> u64 {
        match reason {
            MembershipExclusion::BelowFloor => self.below_floor,
            MembershipExclusion::Unscored => self.unscored,
            MembershipExclusion::OutsideTime => self.outside_time,
        }
    }

    fn judged(&mut self, judgement: Result<MembershipAdmission, MembershipExclusion>) {
        let tally = match judgement {
            Ok(MembershipAdmission::AboveFloor) => &mut self.above_floor,
            Ok(MembershipAdmission::SlotBound) => &mut self.slot_bound,
            Ok(MembershipAdmission::SmallEntity) => &mut self.small_entity,
            Err(MembershipExclusion::BelowFloor) => &mut self.below_floor,
            Err(MembershipExclusion::Unscored) => &mut self.unscored,
            Err(MembershipExclusion::OutsideTime) => &mut self.outside_time,
        };
        *tally = tally.saturating_add(1);
    }
}

/// The member claims of one recall, in read order, and their memories.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Membership {
    members: Vec<HeldClaim>,
    memories: Vec<MemoryId>,
    account: MembershipAccount,
}

impl Membership {
    /// Judges every claim of each population under `cue`. A claim holding
    /// two bound entities is a member once when either admits it.
    #[must_use]
    pub fn judge(cue: &MembershipCue, populations: Vec<HeldPopulation>) -> Self {
        let mut account = MembershipAccount::default();
        let mut members: Vec<HeldClaim> = Vec::new();
        let mut admitted = HashSet::new();
        for population in populations {
            account.entities.push(population.entity);
            if population.truncated {
                account.truncated.push(population.entity);
            }
            account.candidates = account
                .candidates
                .saturating_add(population.claims.len() as u64);
            let small = population.claims.len() < MEMBERSHIP_MIN_CLAIMS;
            let floor = if small {
                None
            } else {
                TopicFloor::of(population.claims.iter().filter_map(|claim| claim.topic))
            };
            account.floors.push(floor.map(TopicFloor::value));
            for claim in population.claims {
                let judgement = judge_claim(cue, small, floor, &claim);
                account.judged(judgement);
                if judgement.is_ok() && admitted.insert(claim.statement) {
                    members.push(claim);
                }
            }
        }
        account.members = members.len() as u64;
        let mut seen = HashSet::new();
        let memories = members
            .iter()
            .flat_map(|claim| claim.citations.iter().map(|citation| citation.memory))
            .filter(|memory| seen.insert(*memory))
            .collect();
        Self {
            members,
            memories,
            account,
        }
    }

    #[must_use]
    pub fn members(&self) -> &[HeldClaim] {
        &self.members
    }

    /// Every member memory, once each, in member order.
    #[must_use]
    pub fn memories(&self) -> &[MemoryId] {
        &self.memories
    }

    #[must_use]
    pub fn account(&self) -> &MembershipAccount {
        &self.account
    }

    /// Adds each member memory `ranks` does not hold below every candidate
    /// in it, in member order, with no lane vote. Returns how many were added.
    pub fn admit(&self, ranks: &mut Vec<FusedItem>) -> usize {
        let held: HashSet<MemoryId> = ranks
            .iter()
            .filter_map(|item| match item.id {
                RankedItemId::Memory(id) => Some(id),
                _ => None,
            })
            .collect();
        let missing: Vec<MemoryId> = self
            .memories
            .iter()
            .copied()
            .filter(|memory| !held.contains(memory))
            .collect();
        let floor = ranks
            .iter()
            .map(|item| item.fused_score)
            .reduce(f64::min)
            .unwrap_or_else(|| 1.0 / (f64::from(DEFAULT_K) + 1.0));
        let count = missing.len();
        ranks.reserve(count);
        for (at, memory) in missing.into_iter().enumerate() {
            ranks.push(FusedItem {
                id: RankedItemId::Memory(memory),
                fused_score: floor * (count - at) as f64 / (count + 1) as f64,
                contributing: Vec::new(),
                rerank_score: None,
            });
        }
        count
    }

    /// Moves every member memory ahead of every other candidate, each group
    /// keeping its order in `ranks`.
    pub fn place(&self, ranks: &mut Vec<FusedItem>) {
        if self.memories.is_empty() {
            return;
        }
        let members: HashSet<MemoryId> = self.memories.iter().copied().collect();
        let (mut head, tail): (Vec<FusedItem>, Vec<FusedItem>) = ranks
            .drain(..)
            .partition(|item| matches!(item.id, RankedItemId::Memory(id) if members.contains(&id)));
        head.extend(tail);
        *ranks = head;
    }

    /// Each bound entity's affirmed members, one per distinct (role,
    /// relation, value) with every claim stating it grouped, at most
    /// [`MEMBERSHIP_LISTED_MEMBERS`] each. A listing is truncated when its
    /// entity's read stopped short.
    #[must_use]
    pub fn listings(&self) -> Vec<MemberListing> {
        let mut holders: Vec<(EntityId, Vec<ListedMember>)> = Vec::new();
        let mut index: HashMap<(EntityId, bool, PredicateId, Vec<u8>), usize> = HashMap::new();
        for claim in self.members.iter().filter(|claim| !claim.denied) {
            let at = match holders
                .iter()
                .position(|(holder, _)| *holder == claim.holder)
            {
                Some(at) => at,
                None => {
                    holders.push((claim.holder, Vec::new()));
                    holders.len() - 1
                }
            };
            let key = (
                claim.holder,
                claim.role == MemberRole::Subject,
                claim.predicate,
                brain_metadata::tables::statement::encode_object(&claim.value),
            );
            let listed = &mut holders[at].1;
            match index.get(&key) {
                Some(&member) => {
                    let member = &mut listed[member];
                    member.claims.push(claim.statement);
                    add_occurrences(&mut member.occurrences, claim);
                }
                None => {
                    index.insert(key, listed.len());
                    let mut occurrences = Vec::new();
                    add_occurrences(&mut occurrences, claim);
                    listed.push(ListedMember {
                        statement: claim.statement,
                        claims: vec![claim.statement],
                        predicate: claim.predicate,
                        value: claim.value.clone(),
                        role: claim.role,
                        kind: claim.kind,
                        modality: claim.modality,
                        currency: MemberCurrency::Current,
                        event_at_unix_nanos: claim.event_at_unix_nanos,
                        occurrences,
                        shared: false,
                    });
                }
            }
        }
        holders
            .into_iter()
            .map(|(holder, mut members)| {
                let total = u32::try_from(members.len()).unwrap_or(u32::MAX);
                members.truncate(MEMBERSHIP_LISTED_MEMBERS);
                MemberListing::new(
                    holder,
                    members,
                    total,
                    self.account.truncated.contains(&holder),
                )
            })
            .collect()
    }
}

fn judge_claim(
    cue: &MembershipCue,
    small: bool,
    floor: Option<TopicFloor>,
    claim: &HeldClaim,
) -> Result<MembershipAdmission, MembershipExclusion> {
    if !cue.in_window(claim.event_at_unix_nanos) {
        return Err(MembershipExclusion::OutsideTime);
    }
    if small {
        return Ok(MembershipAdmission::SmallEntity);
    }
    if cue.binds(claim.predicate) {
        return Ok(MembershipAdmission::SlotBound);
    }
    match (claim.topic, floor) {
        (Some(topic), Some(floor)) if floor.admits(topic) => Ok(MembershipAdmission::AboveFloor),
        (Some(_), _) => Err(MembershipExclusion::BelowFloor),
        (None, _) => Err(MembershipExclusion::Unscored),
    }
}

/// Merges `claim`'s distinct occurrences into `occurrences`, one per
/// memory, earliest first and undated last.
fn add_occurrences(occurrences: &mut Vec<Occurrence>, claim: &HeldClaim) {
    let mut merged: BTreeMap<MemoryId, Occurrence> = occurrences
        .drain(..)
        .map(|occurrence| (occurrence.memory, occurrence))
        .collect();
    let mut citations = claim.citations.clone();
    occurrences_of(&mut citations, claim.event_at_unix_nanos, &mut |told| {
        merged
            .entry(told.memory)
            .and_modify(|existing| {
                if let Some(at) = told.at_unix_nanos {
                    existing.at_unix_nanos =
                        Some(existing.at_unix_nanos.map_or(at, |current| current.min(at)));
                }
                existing.citations = existing.citations.max(told.citations);
            })
            .or_insert(told);
    });
    occurrences.extend(merged.into_values());
    occurrences.sort_unstable_by_key(|item| {
        (
            item.at_unix_nanos.is_none(),
            item.at_unix_nanos,
            item.memory,
        )
    });
}

/// The entities the cue's subject slots resolve, once each, in cue order.
#[must_use]
pub fn bound_entities(slots: &RecallSlots) -> Vec<EntityId> {
    let mut entities = Vec::new();
    for operand in slots.subjects() {
        if let Some(&entity) = operand.entity().resolved() {
            if !entities.contains(&entity) {
                entities.push(entity);
            }
        }
    }
    entities
}

/// Reads and judges the membership of `slots`' bound entities over
/// `recall`; `None` when the cue binds no entity or the cue's vector can be
/// compared with neither statement nor class vectors.
pub fn read(
    recall: &ResidentRecallRead<'_>,
    slots: &RecallSlots,
    query: ([u8; 16], &[f32; VECTOR_DIM]),
    statements: Option<(&ResidentStatementVectors, StatementVectorWidth)>,
) -> RecordsResult<Option<Membership>> {
    let entities = bound_entities(slots);
    if entities.is_empty() {
        return Ok(None);
    }
    let Some(mut topics) = TopicScorer::open(recall, query, statements)? else {
        return Ok(None);
    };
    let mut populations = Vec::with_capacity(entities.len());
    for entity in entities {
        let mut population = read_population(recall, entity)?;
        topics.score(&mut population.claims)?;
        populations.push(population);
    }
    Ok(Some(Membership::judge(
        &MembershipCue::of(slots),
        populations,
    )))
}

/// Every current claim holding `entity` at either end that cites an
/// admitted memory, at most [`MEMBERSHIP_CLAIMS_PER_END`] postings per end.
fn read_population(
    recall: &ResidentRecallRead<'_>,
    entity: EntityId,
) -> RecordsResult<HeldPopulation> {
    let scoped = recall.scoped();
    let mut claims = Vec::new();
    let mut seen: HashSet<StatementId> = HashSet::new();
    let mut truncated = false;
    'ends: for end in [ClaimEnd::Subject, ClaimEnd::Object] {
        let key = IndexKey::Endpoint {
            end,
            entity,
            predicate: None,
        };
        let mut visited = 0_usize;
        for entry in scoped.claim_candidates(key)? {
            let Candidate::Claim(id, stamp) = entry? else {
                continue;
            };
            if visited == MEMBERSHIP_CLAIMS_PER_END {
                truncated = true;
                break;
            }
            visited += 1;
            if seen.contains(&id) {
                continue;
            }
            let mut budget = recall.cursor_budget(usize::MAX, usize::MAX);
            let claim = match scoped.claim(key, id, stamp, &mut budget) {
                Ok(CursorItem::Claim(claim)) => claim,
                Ok(_) => continue,
                Err(ScopedReadError::Stopped(_)) => {
                    truncated = true;
                    break 'ends;
                }
                Err(error) => return Err(error.into()),
            };
            let statement = claim.statement()?;
            if MemberCurrency::of(&statement, recall.read_at()) != Some(MemberCurrency::Current) {
                continue;
            }
            let (role, value) = match end {
                ClaimEnd::Subject => (MemberRole::Object, statement.object.clone()),
                ClaimEnd::Object => match statement.subject.as_entity() {
                    Some(subject) => (MemberRole::Subject, StatementObject::Entity(subject)),
                    None => continue,
                },
            };
            let mut citations = Vec::with_capacity(claim.evidence().sample().len());
            for &memory in claim.evidence().sample() {
                match recall.source(memory) {
                    Ok(Some(row)) => citations.push(DatedCitation {
                        memory,
                        at_unix_nanos: row
                            .said_at_unix_nanos()
                            .and_then(|nanos| u64::try_from(nanos).ok()),
                    }),
                    Ok(None) => {}
                    Err(ScopedReadError::Stopped(_)) => {
                        truncated = true;
                        break 'ends;
                    }
                    Err(error) => return Err(error.into()),
                }
            }
            if citations.is_empty() {
                continue;
            }
            seen.insert(id);
            claims.push(HeldClaim {
                statement: id,
                holder: entity,
                role,
                predicate: statement.predicate,
                value,
                kind: statement.kind,
                modality: statement.modality,
                denied: statement.polarity.is_denied(),
                event_at_unix_nanos: dated_at(&statement),
                citations,
                topic: None,
            });
        }
    }
    Ok(HeldPopulation {
        entity,
        claims,
        truncated,
    })
}

/// The cue's vector against the vectors a claim's topic is scored by.
struct TopicScorer<'r> {
    model: [u8; 16],
    query: &'r [f32; VECTOR_DIM],
    statements: Option<(&'r ResidentStatementVectors, QuantizedVector)>,
    classes: Option<ClassReads>,
    by_entity: HashMap<EntityId, Option<f32>>,
}

/// The class tables and class vectors of the recall's snapshot.
struct ClassReads {
    vectors: ClassVectors,
    by_entity: redb::ReadOnlyTable<ClassesByEntityKey, ()>,
    types: redb::ReadOnlyTable<u32, EntityTypeDefinition>,
    scope: RowScope,
}

impl<'r> TopicScorer<'r> {
    /// `None` when the cue's vector can be compared with neither the
    /// resident statement vectors nor the space's class vectors.
    fn open(
        recall: &ResidentRecallRead<'_>,
        (model, query): ([u8; 16], &'r [f32; VECTOR_DIM]),
        statements: Option<(&'r ResidentStatementVectors, StatementVectorWidth)>,
    ) -> RecordsResult<Option<Self>> {
        let statements = statements
            .and_then(|(vectors, width)| Some((vectors, quantize(&reduce(query, width)?))));
        let txn = recall.transaction();
        let classes = match ClassVectors::open(txn, recall.scope()) {
            Ok(vectors) => Some(ClassReads {
                vectors,
                by_entity: txn.open_table(CLASSES_BY_ENTITY_TABLE)?,
                types: txn.open_table(ENTITY_TYPES_TABLE)?,
                scope: recall.scope(),
            }),
            Err(error) => {
                tracing::debug!(error = %error, "class vectors unreadable; topics scored by statements");
                None
            }
        };
        if statements.is_none() && classes.is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            model,
            query,
            statements,
            classes,
            by_entity: HashMap::new(),
        }))
    }

    /// Sets each claim's topic to the larger of its statement cosine and its
    /// other end's best class cosine.
    fn score(&mut self, claims: &mut [HeldClaim]) -> RecordsResult<()> {
        let statement_scores = match &self.statements {
            Some((vectors, cue)) => {
                let ids: Vec<StatementId> = claims.iter().map(|claim| claim.statement).collect();
                vectors.similarities(cue, self.model, &ids)
            }
            None => vec![None; claims.len()],
        };
        for (claim, statement) in claims.iter_mut().zip(statement_scores) {
            let class = match claim.value.as_entity() {
                Some(entity) => self.class_score(entity)?,
                None => None,
            };
            claim.topic = match (statement, class) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (one, other) => one.or(other),
            };
        }
        Ok(())
    }

    /// The cue's best cosine to a class of `entity` with a vector of the
    /// cue's model; read once per entity.
    fn class_score(&mut self, entity: EntityId) -> RecordsResult<Option<f32>> {
        if let Some(&score) = self.by_entity.get(&entity) {
            return Ok(score);
        }
        let Some(classes) = &self.classes else {
            return Ok(None);
        };
        let ids: Vec<EntityTypeId> = classes_of_entity(
            &classes.by_entity,
            classes.scope,
            entity,
            MEMBERSHIP_CLASSES_PER_ENTITY,
        )?;
        let mut names = Vec::with_capacity(ids.len());
        for id in ids {
            if let Some(definition) = classes.types.get(id.raw())? {
                names.push(definition.value().name);
            }
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let score = classes
            .vectors
            .get_many(&names)?
            .into_iter()
            .flatten()
            .filter(|vector| vector.model() == self.model)
            .filter_map(|vector| brain_index::cosine(self.query, vector.vector()))
            .reduce(f32::max);
        self.by_entity.insert(entity, score);
        Ok(score)
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_membership_tests.rs"]
mod tests;

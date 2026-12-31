//! Membership: the claims a cue's bound entities hold that the cue's topic
//! selects, as one operator of the recall plan (membership → order → page).
//!
//! When the cue binds at least one entity and the recall has a query vector,
//! membership reads every current claim a bound entity holds a role in, at
//! most [`MEMBERSHIP_CLAIMS_PER_END`] per reach. An entity holds a role in a
//! claim it is the subject of. It holds a role at a claim's object end only
//! when the cue's relation slot binds the claim's relation ("who did X give
//! the gift to"), so the object end is read only under each bound relation;
//! a claim that only names the entity at its object end is excluded as
//! [`MembershipExclusion::MentionOnly`], never admitted for the mention.
//! Each claim's topic score is
//! the larger of the cue's cosine to the claim's statement vector and its
//! best cosine to a class of the claim's other end. A claim is a member when
//! its score lies above its entity's floor, the median of that entity's
//! scores plus [`MEMBERSHIP_OUTLIER_Z`] scaled median absolute deviations
//! (the robust-outlier convention: a score that far above the median is not
//! one of the entity's ordinary claims), or when its relation is one the
//! cue's relation slot binds. An entity whose scores have no measurable
//! spread ([`TopicFloor::spread`]: no score of its own lies outside their
//! central band) separates none of its claims, so each claim it holds a
//! role in is a member, unseparated; the floor and its spread are taken over
//! those claims only. The cue's event-time lower bound excludes members
//! dated before it, slot-bound and unseparated members included.
//!
//! When the cue names a stored claim modality, membership is exactly the
//! claims of a named modality the entity holds a role in and the claims
//! whose relation the relation slot binds; every other claim is excluded
//! for its modality, whatever its
//! topic score or its entity's size. Such a cue also reads the claims each
//! bound entity stated, at most [`MEMBERSHIP_CLAIMS_PER_END`] of them, so
//! "what did X recommend" finds X's recommendations about others although X
//! stands at neither end; a claim the entity only stated is never a member
//! of a cue that names no modality, and is never listed among the entity's
//! holdings.
//!
//! Membership decides which claims are members; the recall's shape
//! ([`super::shape`]) decides which members and which memories the page
//! holds. Ranking never removes a member: every member memory is weighed
//! whatever its fused score.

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

use super::shape::above;

use crate::executor::{
    quantize, reduce, MemberListing, QuantizedVector, ResidentStatementVectors,
    StatementVectorWidth,
};
use crate::plan::recall::{claim_modality_label, ModalitySlot, RecallSlots};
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

/// The most claim postings membership reads per bound entity at each end,
/// and among the claims it stated.
pub const MEMBERSHIP_CLAIMS_PER_END: usize = 512;

/// The most classes of a claim's other end its topic is scored against.
pub const MEMBERSHIP_CLASSES_PER_ENTITY: usize = 8;

/// The most distinct members one bound entity's listing carries.
pub const MEMBERSHIP_LISTED_MEMBERS: usize = 256;

/// How a bound entity takes part in a claim membership read for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClaimStanding {
    /// The entity stands at one end of the claim.
    #[default]
    Held,
    /// The entity stated the claim and stands at neither end.
    Stated,
}

/// The role a bound entity holds in a claim read for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ClaimRole {
    /// The entity is the claim's subject: the party the claim is about.
    Subject,
    /// The entity is the claim's object, under a relation the cue binds.
    BoundObject,
    /// The entity stated the claim, and the cue names a modality.
    Stating,
}

/// One current claim holding a bound entity at one end, or stated by it, as
/// membership judges it.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldClaim {
    pub statement: StatementId,
    /// The bound entity the claim was read for.
    pub holder: EntityId,
    /// `Object` when the holder is the claim's subject and the member is its
    /// object; `Subject` when the holder is its object. A stated claim reads
    /// `Object`, its value the claim's object.
    pub role: MemberRole,
    /// Whether the holder stands at an end or only stated the claim.
    pub standing: ClaimStanding,
    /// The entity that stated the claim in its memory, if one is known.
    pub stated_by: Option<EntityId>,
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
    modality: ModalitySlot,
}

impl MembershipCue {
    /// The relation senses, event-time lower bound and modalities `slots`
    /// bind.
    #[must_use]
    pub fn of(slots: &RecallSlots) -> Self {
        let cue = Self::new(
            slots
                .relation()
                .map(|relation| relation.senses().to_vec())
                .unwrap_or_default(),
            slots
                .time()
                .resolved()
                .and_then(|time| time.event_from_unix_nanos),
        );
        cue.with_modality(slots.modality().clone())
    }

    #[must_use]
    pub fn new(relation: Vec<PredicateId>, event_from_unix_nanos: Option<u64>) -> Self {
        Self {
            relation,
            event_from_unix_nanos,
            modality: ModalitySlot::none(),
        }
    }

    /// This cue naming the modalities `modality` binds.
    #[must_use]
    pub fn with_modality(mut self, modality: ModalitySlot) -> Self {
        self.modality = modality;
        self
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

/// The robust-outlier floor of a score population: a score above it is not
/// one of the population's ordinary scores. Membership judges a claim's
/// topic score against its entity's floor; the recall's shape judges a
/// candidate's relevance against the rest of its candidates' floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopicFloor {
    floor: f32,
    spread: bool,
}

impl TopicFloor {
    /// The median of `scores` plus [`MEMBERSHIP_OUTLIER_Z`] times their
    /// median absolute deviation scaled to a normal standard deviation;
    /// `None` without a finite score. The median and the deviations are
    /// exact for scores of one magnitude, so scores equally far from the
    /// median compare equal.
    #[must_use]
    pub fn of(scores: impl IntoIterator<Item = f32>) -> Option<Self> {
        let mut scores: Vec<f64> = scores
            .into_iter()
            .filter(|s| s.is_finite())
            .map(f64::from)
            .collect();
        let median = median_of(&mut scores)?;
        let mut deviations: Vec<f64> = scores.iter().map(|s| (s - median).abs()).collect();
        let deviation = median_of(&mut deviations)?;
        let spread = scores
            .last()
            .is_some_and(|&top| above(top as f32, (median + deviation) as f32));
        let scale = f64::from(MEMBERSHIP_OUTLIER_Z) * f64::from(MAD_NORMAL_SCALE);
        Some(Self {
            floor: (median + scale * deviation) as f32,
            spread,
        })
    }

    #[must_use]
    pub const fn value(self) -> f32 {
        self.floor
    }

    /// Whether the population has a measurable spread: at least one of its
    /// own scores lies above its central band, the median plus or minus
    /// the median absolute deviation. The floor sets apart only scores above
    /// it, so only an upper tail measures it: a population whose every score
    /// lies within the band or below it (one value, two scores, scores
    /// evenly about the median, one value with weaker scores under it)
    /// separates no score. A score above the band by no more than
    /// computation precision lies within it: a spread made only of
    /// sub-precision differences is no spread.
    #[must_use]
    pub const fn spread(self) -> bool {
        self.spread
    }

    /// Whether `score` lies above the floor by more than computation
    /// precision.
    #[must_use]
    pub fn admits(self, score: f32) -> bool {
        above(score, self.floor)
    }
}

fn median_of(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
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
    /// The claim's relation is one the cue binds: a bound fact, whatever
    /// the size of its entity.
    SlotBound,
    /// The claim's entity has no measurable spread of topic scores, so its
    /// floor separates none of its claims.
    Unseparated,
    /// The claim's modality is one the cue names.
    ModalityBound,
}

/// Why a claim is not a member.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MembershipExclusion {
    BelowFloor,
    Unscored,
    OutsideTime,
    /// The cue names modalities and the claim's is none of them.
    OtherModality,
    /// The entity only stated the claim and the cue names no modality.
    StatedOnly,
    /// The entity stands only at the claim's object end, under a relation
    /// the cue does not bind.
    MentionOnly,
}

/// What one recall's membership read and decided, for its trace.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MembershipAccount {
    entities: Vec<EntityId>,
    modalities: Vec<ClaimModality>,
    floors: Vec<Option<f32>>,
    truncated: Vec<EntityId>,
    candidates: u64,
    members: u64,
    above_floor: u64,
    slot_bound: u64,
    unseparated: u64,
    modality_bound: u64,
    below_floor: u64,
    unscored: u64,
    outside_time: u64,
    other_modality: u64,
    stated_only: u64,
    mention_only: u64,
}

impl MembershipAccount {
    /// The bound entities read, in cue order.
    #[must_use]
    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    /// The modalities the cue named, in schema order; empty when it named
    /// none.
    #[must_use]
    pub fn modalities(&self) -> &[ClaimModality] {
        &self.modalities
    }

    /// The named modalities' schema labels joined by commas; empty when the
    /// cue named none.
    #[must_use]
    pub fn modality_labels(&self) -> String {
        self.modalities
            .iter()
            .map(|modality| claim_modality_label(*modality))
            .collect::<Vec<_>>()
            .join(",")
    }

    /// Each entity's topic floor, in entity order; `None` for an entity
    /// whose held claims' scores have no measurable spread, or no score.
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
            MembershipAdmission::Unseparated => self.unseparated,
            MembershipAdmission::ModalityBound => self.modality_bound,
        }
    }

    #[must_use]
    pub const fn excluded(&self, reason: MembershipExclusion) -> u64 {
        match reason {
            MembershipExclusion::BelowFloor => self.below_floor,
            MembershipExclusion::Unscored => self.unscored,
            MembershipExclusion::OutsideTime => self.outside_time,
            MembershipExclusion::OtherModality => self.other_modality,
            MembershipExclusion::StatedOnly => self.stated_only,
            MembershipExclusion::MentionOnly => self.mention_only,
        }
    }

    fn judged(&mut self, judgement: Result<MembershipAdmission, MembershipExclusion>) {
        let tally = match judgement {
            Ok(MembershipAdmission::AboveFloor) => &mut self.above_floor,
            Ok(MembershipAdmission::SlotBound) => &mut self.slot_bound,
            Ok(MembershipAdmission::Unseparated) => &mut self.unseparated,
            Ok(MembershipAdmission::ModalityBound) => &mut self.modality_bound,
            Err(MembershipExclusion::BelowFloor) => &mut self.below_floor,
            Err(MembershipExclusion::Unscored) => &mut self.unscored,
            Err(MembershipExclusion::OutsideTime) => &mut self.outside_time,
            Err(MembershipExclusion::OtherModality) => &mut self.other_modality,
            Err(MembershipExclusion::StatedOnly) => &mut self.stated_only,
            Err(MembershipExclusion::MentionOnly) => &mut self.mention_only,
        };
        *tally = tally.saturating_add(1);
    }
}

/// The member claims of one recall, in read order, each with why it is a
/// member, and their memories.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Membership {
    members: Vec<HeldClaim>,
    admissions: Vec<MembershipAdmission>,
    memories: Vec<MemoryId>,
    account: MembershipAccount,
}

impl Membership {
    /// Judges every claim of each population under `cue`. A claim holding
    /// two bound entities is a member once when either admits it. An
    /// entity's size and topic floor count only the claims it holds a role
    /// in.
    #[must_use]
    pub fn judge(cue: &MembershipCue, populations: Vec<HeldPopulation>) -> Self {
        let mut account = MembershipAccount {
            modalities: cue.modality.modalities().to_vec(),
            ..MembershipAccount::default()
        };
        let mut members: Vec<HeldClaim> = Vec::new();
        let mut admissions = Vec::new();
        let mut admitted = HashSet::new();
        for population in populations {
            account.entities.push(population.entity);
            if population.truncated {
                account.truncated.push(population.entity);
            }
            account.candidates = account
                .candidates
                .saturating_add(population.claims.len() as u64);
            let roles: Vec<Result<ClaimRole, MembershipExclusion>> = population
                .claims
                .iter()
                .map(|claim| role_of(cue, claim))
                .collect();
            let held = || {
                population
                    .claims
                    .iter()
                    .zip(&roles)
                    .filter(|(_, role)| role.is_ok())
                    .map(|(claim, _)| claim)
            };
            let floor = TopicFloor::of(held().filter_map(|claim| claim.topic))
                .filter(|floor| floor.spread());
            account.floors.push(floor.map(TopicFloor::value));
            for (claim, role) in population.claims.into_iter().zip(roles) {
                let judgement = judge_claim(cue, role, floor, &claim);
                account.judged(judgement);
                if let Ok(admission) = judgement {
                    if admitted.insert(claim.statement) {
                        members.push(claim);
                        admissions.push(admission);
                    }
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
            admissions,
            memories,
            account,
        }
    }

    /// Every member claim with why it is a member, in member order.
    pub fn admitted(&self) -> impl Iterator<Item = (&HeldClaim, MembershipAdmission)> + '_ {
        self.members.iter().zip(self.admissions.iter().copied())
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

    /// Each bound entity's affirmed members that `listed` keeps, one per
    /// distinct (role, relation, value) with every claim stating it grouped,
    /// at most [`MEMBERSHIP_LISTED_MEMBERS`] each. A listing is truncated
    /// when its entity's read stopped short.
    #[must_use]
    pub fn listings(&self, listed: impl Fn(&HeldClaim) -> bool) -> Vec<MemberListing> {
        let mut holders: Vec<(EntityId, Vec<ListedMember>)> = Vec::new();
        let mut index: HashMap<(EntityId, bool, PredicateId, Vec<u8>), usize> = HashMap::new();
        for claim in self
            .members
            .iter()
            .filter(|claim| !claim.denied && claim.standing == ClaimStanding::Held && listed(claim))
        {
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

/// The role `claim`'s bound entity holds in it under `cue`, read from the
/// claim's structure: the subject end always, the object end only under a
/// relation the cue binds, the stating party only under a named modality.
fn role_of(cue: &MembershipCue, claim: &HeldClaim) -> Result<ClaimRole, MembershipExclusion> {
    match (claim.standing, claim.role) {
        (ClaimStanding::Stated, _) if cue.modality.is_bound() => Ok(ClaimRole::Stating),
        (ClaimStanding::Stated, _) => Err(MembershipExclusion::StatedOnly),
        (ClaimStanding::Held, MemberRole::Object) => Ok(ClaimRole::Subject),
        (ClaimStanding::Held, MemberRole::Subject) if cue.binds(claim.predicate) => {
            Ok(ClaimRole::BoundObject)
        }
        (ClaimStanding::Held, MemberRole::Subject) => Err(MembershipExclusion::MentionOnly),
    }
}

fn judge_claim(
    cue: &MembershipCue,
    role: Result<ClaimRole, MembershipExclusion>,
    floor: Option<TopicFloor>,
    claim: &HeldClaim,
) -> Result<MembershipAdmission, MembershipExclusion> {
    if !cue.in_window(claim.event_at_unix_nanos) {
        return Err(MembershipExclusion::OutsideTime);
    }
    role?;
    if cue.modality.is_bound() {
        if cue.binds(claim.predicate) {
            return Ok(MembershipAdmission::SlotBound);
        }
        if cue.modality.names(claim.modality) {
            return Ok(MembershipAdmission::ModalityBound);
        }
        return Err(MembershipExclusion::OtherModality);
    }
    if cue.binds(claim.predicate) {
        return Ok(MembershipAdmission::SlotBound);
    }
    let Some(floor) = floor else {
        return Ok(MembershipAdmission::Unseparated);
    };
    match claim.topic {
        Some(topic) if floor.admits(topic) => Ok(MembershipAdmission::AboveFloor),
        Some(_) => Err(MembershipExclusion::BelowFloor),
        None => Err(MembershipExclusion::Unscored),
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
    let cue = MembershipCue::of(slots);
    let reaches = reaches_of(&cue);
    let mut populations = Vec::with_capacity(entities.len());
    for entity in entities {
        let mut population = read_population(recall, entity, &reaches)?;
        topics.score(&mut population.claims)?;
        populations.push(population);
    }
    Ok(Some(Membership::judge(&cue, populations)))
}

/// The reaches that find every claim a bound entity can hold a role in
/// under `cue`: its subject end; its object end under each relation the cue
/// binds, and not at all when it binds none; and the claims it stated when
/// the cue names a modality.
fn reaches_of(cue: &MembershipCue) -> Vec<Reach> {
    let mut reaches = vec![Reach::Subject];
    reaches.extend(cue.relation.iter().map(|&relation| Reach::Object(relation)));
    if cue.modality.is_bound() {
        reaches.push(Reach::Stated);
    }
    reaches
}

/// One index membership reads a bound entity's claims through.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reach {
    /// The claims the entity is the subject of.
    Subject,
    /// The claims holding the entity at their object end under this
    /// relation.
    Object(PredicateId),
    /// The claims the entity stated.
    Stated,
}

impl Reach {
    fn key(self, entity: EntityId) -> IndexKey {
        match self {
            Self::Subject => IndexKey::Endpoint {
                end: ClaimEnd::Subject,
                entity,
                predicate: None,
            },
            Self::Object(relation) => IndexKey::Endpoint {
                end: ClaimEnd::Object,
                entity,
                predicate: Some(relation),
            },
            Self::Stated => IndexKey::StatedBy {
                entity,
                predicate: None,
            },
        }
    }
}

/// Every current claim `reaches` find for `entity` that cites an admitted
/// memory, at most [`MEMBERSHIP_CLAIMS_PER_END`] postings per reach; a
/// claim found by two reaches is read once, by the first.
fn read_population(
    recall: &ResidentRecallRead<'_>,
    entity: EntityId,
    reaches: &[Reach],
) -> RecordsResult<HeldPopulation> {
    let scoped = recall.scoped();
    let mut claims = Vec::new();
    let mut seen: HashSet<StatementId> = HashSet::new();
    let mut truncated = false;
    'ends: for &reach in reaches {
        let key = reach.key(entity);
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
            let (role, value, standing) = match reach {
                Reach::Subject => (
                    MemberRole::Object,
                    statement.object.clone(),
                    ClaimStanding::Held,
                ),
                Reach::Object(_) => match statement.subject.as_entity() {
                    Some(subject) => (
                        MemberRole::Subject,
                        StatementObject::Entity(subject),
                        ClaimStanding::Held,
                    ),
                    None => continue,
                },
                Reach::Stated => (
                    MemberRole::Object,
                    statement.object.clone(),
                    ClaimStanding::Stated,
                ),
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
                standing,
                stated_by: statement.stated_by,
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

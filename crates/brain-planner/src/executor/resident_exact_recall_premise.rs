//! Whether a passage recall's evidence holds the cue's premise.
//!
//! The premise is what the cue presupposes about stored things, as the
//! recall's slots parse it: the entities it names, which of them hold what it
//! asks (the subject role), the things it puts beside them, and the relation
//! it asks. The cue's other words are never premise elements: a word the
//! slots do not place names nothing the check can look up.
//!
//! - The holders are the named entities in the subject role: by the asked
//!   relation's operand directions, else the ones the cue marks as
//!   possessors (`Nate's screenplay`). The named entities outside that role
//!   are the premise's things.
//! - A cue that places no named entity in the subject role asks about named
//!   entities someone unnamed holds (`my visit to MoMA and the Met`, `the
//!   routes I implemented`): the premise presupposes each of them is held. It
//!   is supported when every one is the subject or object of a bearing live
//!   claim, or is mentioned beside one, in an answering memory; the memories
//!   read are the strongest [`PREMISE_HITS`] and one more for each further
//!   named entity.
//! - A pending claim — an intent or an arrangement — never bears on a
//!   premise: "I'm trying to integrate the login module" holds no evidence
//!   that it was integrated. An actual claim and a norm in force (a duty or
//!   a permission) bear, each only against its own kind: a duty and an act
//!   never end or contest each other.
//! - A fact bears on a holder's premise when it is such a live claim of one
//!   of the strongest answering memories, of the asked relation when there
//!   is one, and about one of the premise's things when it has any.
//! - A bearing claim is ended by a bearing claim of its kind and the
//!   opposite polarity on the same element that holds from a later instant:
//!   the later one is what holds. An ended claim neither supports nor denies.
//! - Contested: an affirming and a denying bearing claim of one kind on one
//!   element (a holder, or a presupposed named entity) that nothing ends.
//!   Every memory holding one of them is a contested memory.
//! - Otherwise a holder's affirming bearing claim supports the premise, and
//!   so does a thing's own claim of the asked relation in a memory that
//!   mentions a holder (`Zane's firstborn arrived`). When the strongest
//!   answering memory supports it, nothing contradicts it.
//! - Contradiction needs corroboration: the named entities' denying bearing
//!   claims, in at least [`CORROBORATION`] memories, outnumber their
//!   supporting ones; or nothing supports a holder's premise and another
//!   subject, and no other, holds claims about exactly the premise's thing
//!   in at least [`CORROBORATION`] memories that mention no holder. One claim
//!   of another subject never contradicts, and neither do other subjects'
//!   claims when several subjects hold them or the premise names no thing
//!   or no holder.
//! - A premise the slots give nothing to check by is not judged: no named
//!   entity; a holder with neither an asked relation nor a thing; or one
//!   presupposed named entity, no asked relation, that the memories read
//!   hold as the subject of a claim — a holder whose asked thing the cue does
//!   not place (`Nate's snakes`).
//!
//! - The act holder: when the cue places one agent (a person or an
//!   organization) in the subject role and every one of at least
//!   [`CORROBORATION`] answering memories, among the strongest
//!   [`PREMISE_HITS`], answers the cue only through affirmed live claims of
//!   one other agent of the holder's kind, while the holder is the subject or
//!   object of no claim in those memories, the premise is contradicted, found
//!   that agent (`What movie did Joanna watch?` over Nate's watching). The
//!   holder in any role of those memories' claims — invited, given, met —
//!   leaves the judgement as it is, and so do several answering subjects, a
//!   subject of another kind, a subject the cue names, and memories that
//!   only rank as candidates without answering the cue.
//!
//! A possessive (`Joanna's turtles`, `Acme's main warehouse`) presupposes
//! the thing it names next is the possessor's, whatever relation the cue
//! asks; it is judged against every live claim of the space about the
//! thing, read up to [`THING_CLAIM_READS`]. A claim holds the thing for its
//! subject when the thing is the value of a property of that subject (`Nate
//! · pets · turtles`, `Nate · brain:holds · turtles`); a claim of any other
//! relation (loving, feeding, meeting, writing the thing) relates its
//! subject to the thing without holding it. Each current `brain:holds`
//! claim also counts the memories citing it. Only entities of the
//! possessor's recorded kind are its rivals: a story whose subject matter is
//! turtles keeps no one's pets.
//! - One rival the only holder contradicts the premise, found that rival,
//!   when the possessor has no claim about the thing, or when the possessor
//!   only relates to it and the rival's holding is cited by at least
//!   [`CORROBORATION`] memories.
//! - Anything else leaves the judgement as it is: the possessor holding the
//!   thing, several rival holders, a rival holding cited by one memory while
//!   the possessor relates to the thing, or only relating claims. A space
//!   storing no holding claim judges exactly as by property values alone.
//!   A contested judgement stays contested.

use brain_core::{EntityId, MemoryId, PredicateId};
use brain_metadata::attribution::{
    holds_claims, object_claims, type_is_person, HoldingClaim, MemoryClaim, MemoryClaims,
};
use brain_metadata::entity::ops::entity_identity_get;
use brain_metadata::facet::HoldsPredicate;
use brain_metadata::schema::predicate::{files_property, predicate_get, predicate_surface};
use brain_metadata::RowScope;
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};
use redb::ReadTransaction;

use crate::plan::recall::{RecallSlots, SpelledRelation, SubjectOperand, TraversalDirection};

/// How many of the strongest answering memories the judgement reads.
pub const PREMISE_HITS: usize = 3;

/// The fewest memories whose facts must agree before evidence contradicts a
/// premise.
pub const CORROBORATION: usize = 2;

/// The confidence at which a memory answers the cue; see the relevance judgement.
const ANSWERS_CUE: f32 = 0.5;

/// The judgement of a premise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PremiseState {
    /// A holder holds a live claim bearing on the premise and nothing
    /// outweighs it.
    Supported,
    /// Corroborated evidence conflicts with the premise: the holders' own
    /// claims deny it, or only another subject holds the premise's thing.
    Contradicted,
    /// The premise is checkable and no holder holds a claim bearing on it;
    /// a premise held only as an intent has no evidence.
    NoEvidence,
    /// Claims of one kind affirm and deny the premise on one element and
    /// nothing orders them in time.
    Contested,
}

/// The premise judgement with the entities it compared.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseCheck {
    state: PremiseState,
    asked: Vec<EntityId>,
    found: Vec<EntityId>,
    contested: Vec<MemoryId>,
}

/// The entities a cue's premise names, as the recall's slots resolved them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PremiseCue {
    asked: Vec<EntityId>,
}

impl PremiseCue {
    /// The premise of a cue whose slots are `slots`: its resolved entities,
    /// once each, in cue order.
    #[must_use]
    pub fn of(slots: &RecallSlots) -> Self {
        let mut asked: Vec<EntityId> = Vec::new();
        for subject in slots.subjects() {
            if let Some(entity) = subject.entity().resolved() {
                if !asked.contains(entity) {
                    asked.push(*entity);
                }
            }
        }
        Self { asked }
    }
}

/// What the space records about the cue's words, its predicates and its
/// entities, as the premise check reads them.
pub trait PremiseLexicon {
    /// Where the cue spells `predicate`, when it does.
    fn spelled(&self, predicate: PredicateId) -> Option<SpelledRelation>;

    /// Whether a claim of `predicate` states the value of a property of its
    /// subject.
    fn files_property(&self, predicate: PredicateId) -> bool;

    /// The coarse kind the space records for `entity` (a person, a place),
    /// when it records one.
    fn kind(&self, entity: EntityId) -> Option<String>;

    /// The space's live claims whose object is `thing`, at most `limit`.
    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<MemoryClaim>;

    /// The space's current `brain:holds` claims whose object is `thing`,
    /// with the memories citing each, reading at most `limit` rows.
    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim>;
}

/// The premise lexicon of a cue over one read transaction of the space
/// `scope`, with holdings in force at `read_at`. A read fault reads as nothing
/// recorded: no spelling, no property, no kind, no claim, no holding.
pub struct StoredLexicon<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    cue: &'a str,
    read_at: u64,
}

impl<'a> StoredLexicon<'a> {
    #[must_use]
    pub const fn new(
        txn: &'a ReadTransaction,
        scope: RowScope,
        cue: &'a str,
        read_at_unix_nanos: u64,
    ) -> Self {
        Self {
            txn,
            scope,
            cue,
            read_at: read_at_unix_nanos,
        }
    }
}

impl PremiseLexicon for StoredLexicon<'_> {
    fn spelled(&self, predicate: PredicateId) -> Option<SpelledRelation> {
        predicate_get(self.txn, predicate)
            .ok()
            .flatten()
            .and_then(|predicate| {
                SpelledRelation::find(self.cue, predicate_surface(&predicate.name))
            })
    }

    fn files_property(&self, predicate: PredicateId) -> bool {
        predicate_get(self.txn, predicate)
            .ok()
            .flatten()
            .is_some_and(|predicate| files_property(&predicate))
    }

    fn kind(&self, entity: EntityId) -> Option<String> {
        entity_identity_get(self.txn, entity)
            .ok()
            .flatten()
            .and_then(|row| row.kind)
    }

    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<MemoryClaim> {
        object_claims(self.txn, self.scope, thing, limit)
    }

    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim> {
        match HoldsPredicate::resolve(self.txn) {
            Ok(Some(holds)) => {
                holds_claims(self.txn, self.scope, thing, holds, self.read_at, limit)
            }
            _ => Vec::new(),
        }
    }
}

/// Whether the recorded `kind` is an agent's: one that acts and holds, a
/// person or an organization.
fn is_agent_kind(kind: &str) -> bool {
    type_is_person(kind) || kind.eq_ignore_ascii_case("organization")
}

/// One memory's evidence: the live claims it holds and the entities it
/// mentions.
struct Evidence {
    memory: MemoryId,
    claims: Vec<MemoryClaim>,
    mentions: Vec<EntityId>,
}

impl From<MemoryClaims> for Evidence {
    fn from(held: MemoryClaims) -> Self {
        Self {
            memory: held.memory,
            claims: held.claims,
            mentions: held.mentions,
        }
    }
}

impl Evidence {
    /// Whether the memory holds an affirming claim that is not pending:
    /// something it states as holding, beside which a mention is held.
    fn states_held(&self) -> bool {
        self.claims
            .iter()
            .any(|claim| !claim.modality.is_pending() && !claim.denied)
    }

    /// Whether a pending claim of the memory names `entity`: a mention of it
    /// may be only that intent.
    fn intends(&self, entity: EntityId) -> bool {
        self.claims.iter().any(|claim| {
            claim.modality.is_pending() && (claim.subject == entity || claim.object == Some(entity))
        })
    }
}

/// Whether `claim` can bear on a premise: it is not pending.
fn may_bear(claim: &MemoryClaim) -> bool {
    !claim.modality.is_pending()
}

/// One claim bearing on one element of a premise: the element, the
/// memory's place in the evidence, its polarity, whether it is actual or a
/// norm, and the instant it holds from.
#[derive(Clone, Copy)]
struct Bearing {
    element: EntityId,
    memory: usize,
    denied: bool,
    actual: bool,
    since: Option<u64>,
}

impl Bearing {
    /// Whether `other` is of this bearing's kind and polarity-opposed on its
    /// element.
    fn opposes(&self, other: &Self) -> bool {
        other.element == self.element && other.actual == self.actual && other.denied != self.denied
    }
}

/// The actual bearing claims of a premise, sorted by what ends what.
#[derive(Default)]
struct Bearings(Vec<Bearing>);

impl Bearings {
    fn add(&mut self, element: EntityId, memory: usize, claim: &MemoryClaim) {
        self.0.push(Bearing {
            element,
            memory,
            denied: claim.denied,
            actual: claim.modality.is_actual(),
            since: claim.since,
        });
    }

    /// The bearings no later bearing of the opposite polarity on the same
    /// element ends.
    fn standing(&self) -> Vec<Bearing> {
        self.0
            .iter()
            .filter(|bearing| {
                !self.0.iter().any(|later| {
                    bearing.opposes(later)
                        && matches!(
                            (bearing.since, later.since),
                            (Some(earlier), Some(after)) if after > earlier
                        )
                })
            })
            .copied()
            .collect()
    }
}

/// The elements on which standing bearings of one kind both affirm and
/// deny, in `order`, and the memories holding the opposed bearings, by their
/// place in the evidence, ascending.
fn contest(standing: &[Bearing], order: &[EntityId]) -> (Vec<EntityId>, Vec<usize>) {
    let opposed = |bearing: &Bearing| standing.iter().any(|other| bearing.opposes(other));
    let contested: Vec<EntityId> = order
        .iter()
        .filter(|element| {
            standing
                .iter()
                .any(|bearing| bearing.element == **element && opposed(bearing))
        })
        .copied()
        .collect();
    let mut memories: Vec<usize> = standing
        .iter()
        .filter(|bearing| opposed(bearing))
        .map(|bearing| bearing.memory)
        .collect();
    memories.sort_unstable();
    memories.dedup();
    (contested, memories)
}

/// Where the cue places its named entities.
enum Placement {
    /// Some named entities hold what the cue asks; the others are the things
    /// the premise puts beside them.
    Held {
        holders: Vec<EntityId>,
        things: Vec<EntityId>,
    },
    /// No named entity holds what the cue asks: each one is presupposed to be
    /// held by someone the cue does not name.
    Presupposed(Vec<EntityId>),
}

/// The most claims about a possessed thing its judgement reads.
pub const THING_CLAIM_READS: usize = 128;

/// Words a possessor's clitic may stand from the thing it possesses.
const POSSESSED_GAP: usize = 1;

/// An entity a live claim of the space ties to a possessed thing: whether
/// some claim holds the thing as the value of one of its properties, the
/// most memories citing one of its current holdings of the thing (none
/// when no holding claim is stored), and the kind the space records for it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Tie {
    entity: EntityId,
    holds: bool,
    sources: u32,
    kind: Option<String>,
}

impl Tie {
    /// Whether at least [`CORROBORATION`] memories cite the holding.
    fn corroborated(&self) -> bool {
        usize::try_from(self.sources).unwrap_or(usize::MAX) >= CORROBORATION
    }
}

/// A thing the cue presupposes is its possessor's: the named entity it
/// spells right after a possessor's clitic, at most one word between
/// (`Joanna's turtles`, `Nate's gaming room`, `Acme's main warehouse`), with
/// the kind the space records for the possessor and the entities the space's
/// affirming, non-pending claims about the thing tie to it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Possession {
    possessor: EntityId,
    kind: Option<String>,
    thing: EntityId,
    ties: Vec<Tie>,
}

impl Possession {
    /// The possessions the slots place, in cue order, read through
    /// `lexicon`.
    fn of(slots: &RecallSlots, lexicon: &impl PremiseLexicon) -> Vec<Self> {
        let operands = slots.subjects();
        let mut possessions: Vec<Self> = Vec::new();
        for possessor in operands.iter().filter(|operand| operand.is_possessor()) {
            let (Some(owner), Some(clitic)) = (possessor.entity().resolved(), possessor.tokens())
            else {
                continue;
            };
            let thing = operands.iter().find_map(|operand| {
                let starts = operand.tokens()?.start;
                (starts >= clitic.end && starts - clitic.end <= POSSESSED_GAP)
                    .then(|| operand.entity().resolved())
                    .flatten()
                    .filter(|thing| *thing != owner)
            });
            if let Some(thing) = thing {
                possessions.push(Self {
                    possessor: *owner,
                    kind: lexicon.kind(*owner),
                    thing: *thing,
                    ties: Self::ties(*thing, lexicon),
                });
            }
        }
        possessions
    }

    /// The entities the space's affirming, non-pending claims about `thing`
    /// tie to it, once each, in first-read order, then the holders of its
    /// affirming, non-pending holdings no such claim ties.
    fn ties(thing: EntityId, lexicon: &impl PremiseLexicon) -> Vec<Tie> {
        let mut ties: Vec<Tie> = Vec::new();
        for claim in lexicon.claims_about(thing, THING_CLAIM_READS) {
            if claim.subject == thing || claim.denied || !may_bear(&claim) {
                continue;
            }
            let holds = lexicon.files_property(claim.predicate);
            match ties.iter_mut().find(|tie| tie.entity == claim.subject) {
                Some(tie) => tie.holds |= holds,
                None => ties.push(Tie {
                    entity: claim.subject,
                    holds,
                    sources: 0,
                    kind: lexicon.kind(claim.subject),
                }),
            }
        }
        for holding in lexicon.holdings(thing, THING_CLAIM_READS) {
            if holding.holder == thing || holding.denied || holding.modality.is_pending() {
                continue;
            }
            match ties.iter_mut().find(|tie| tie.entity == holding.holder) {
                Some(tie) => {
                    tie.holds = true;
                    tie.sources = tie.sources.max(holding.sources);
                }
                None => ties.push(Tie {
                    entity: holding.holder,
                    holds: true,
                    sources: holding.sources,
                    kind: lexicon.kind(holding.holder),
                }),
            }
        }
        ties
    }

    /// The rival that alone holds the thing instead of the possessor: when
    /// the possessor has no claim about it, or only relates to it while at
    /// least [`CORROBORATION`] memories cite the rival's holding. `None`
    /// when the possessor holds it, when no rival or several rivals hold it,
    /// when only relating claims tie anyone to it, or when the possessor
    /// relates to it and the rival's holding is uncorroborated.
    fn held_by_rival(&self) -> Option<EntityId> {
        let mut tied = false;
        for tie in self.ties.iter().filter(|tie| tie.entity == self.possessor) {
            if tie.holds {
                return None;
            }
            tied = true;
        }
        let mut holders = self.ties.iter().filter(|tie| {
            tie.holds && tie.entity != self.possessor && tie.kind.is_some() && tie.kind == self.kind
        });
        match (holders.next(), holders.next()) {
            (Some(holder), None) if !tied || holder.corroborated() => Some(holder.entity),
            _ => None,
        }
    }
}

/// The one agent the cue places in the subject role, with its recorded
/// kind, and the recorded kinds of the subjects of the answering memories'
/// claims.
#[derive(Clone, Debug, Eq, PartialEq)]
struct ActHolder {
    holder: EntityId,
    kind: String,
    subjects: Vec<(EntityId, Option<String>)>,
}

impl ActHolder {
    /// The act holder of a cue placing `holders` in the subject role, whose
    /// answering memories are `evidence`: `None` unless exactly one holder
    /// is placed and the space records an agent kind for it.
    fn of(
        holders: &[EntityId],
        lexicon: &impl PremiseLexicon,
        evidence: &[Evidence],
    ) -> Option<Self> {
        let [holder] = holders else {
            return None;
        };
        let kind = lexicon.kind(*holder).filter(|kind| is_agent_kind(kind))?;
        let mut subjects: Vec<(EntityId, Option<String>)> = Vec::new();
        for claim in evidence
            .iter()
            .take(PREMISE_HITS)
            .flat_map(|evidence| &evidence.claims)
        {
            if claim.subject != *holder && !subjects.iter().any(|(seen, _)| *seen == claim.subject)
            {
                subjects.push((claim.subject, lexicon.kind(claim.subject)));
            }
        }
        Some(Self {
            holder: *holder,
            kind,
            subjects,
        })
    }

    /// The other agent that alone answers the premise in every one of the
    /// strongest answering memories, at least [`CORROBORATION`] of them,
    /// none of whose claims has the holder in any role. `asked` are the
    /// entities the cue names, none of which is a rival.
    fn rival(
        &self,
        premise: &HeldPremise<'_>,
        asked: &[EntityId],
        evidence: &[Evidence],
    ) -> Option<EntityId> {
        let read = &evidence[..evidence.len().min(PREMISE_HITS)];
        if read.len() < CORROBORATION {
            return None;
        }
        let mut rival: Option<EntityId> = None;
        for evidence in read {
            if evidence
                .claims
                .iter()
                .any(|claim| claim.subject == self.holder || claim.object == Some(self.holder))
            {
                return None;
            }
            let mut answers = false;
            for claim in evidence
                .claims
                .iter()
                .filter(|claim| may_bear(claim) && !claim.denied && premise.bears(claim))
            {
                answers = true;
                match rival {
                    None => rival = Some(claim.subject),
                    Some(subject) if subject == claim.subject => {}
                    Some(_) => return None,
                }
            }
            if !answers {
                return None;
            }
        }
        let rival = rival.filter(|rival| !asked.contains(rival))?;
        self.subjects
            .iter()
            .any(|(subject, kind)| *subject == rival && kind.as_deref() == Some(self.kind.as_str()))
            .then_some(rival)
    }
}

/// The checkable elements of a premise: where it places its named entities,
/// the relation it asks and the things it presupposes are their possessors'.
struct Elements {
    placement: Placement,
    relation: Vec<PredicateId>,
    possessions: Vec<Possession>,
    act: Option<ActHolder>,
}

impl Elements {
    /// The elements of `cue`, whose slots are `slots`, against `evidence`,
    /// memories that answer the cue when `answering`. `lexicon` gives where
    /// the cue spells a predicate the evidence holds, read when the cue's
    /// relation did not resolve, the space's claims about each possessed
    /// thing, and the kinds of the act holder and the answering subjects.
    fn of(
        cue: &PremiseCue,
        slots: &RecallSlots,
        lexicon: &impl PremiseLexicon,
        evidence: &[Evidence],
        answering: bool,
    ) -> Self {
        let (relation, spellings) = match slots.relation().resolved() {
            Some(relation) => (vec![*relation], Vec::new()),
            None => {
                let mut relation = Vec::new();
                let mut spellings = Vec::new();
                let mut read: Vec<PredicateId> = Vec::new();
                for claim in evidence.iter().flat_map(|evidence| &evidence.claims) {
                    if read.contains(&claim.predicate) {
                        continue;
                    }
                    read.push(claim.predicate);
                    if let Some(spelling) = lexicon.spelled(claim.predicate) {
                        relation.push(claim.predicate);
                        spellings.push(spelling);
                    }
                }
                (relation, spellings)
            }
        };
        let placement = match subject_role(slots, spellings.into_iter()) {
            Some(holders) => Placement::Held {
                things: cue
                    .asked
                    .iter()
                    .filter(|entity| !holders.contains(entity))
                    .copied()
                    .collect(),
                holders,
            },
            None => Placement::Presupposed(cue.asked.clone()),
        };
        let act = match &placement {
            Placement::Held { holders, .. } if answering => {
                ActHolder::of(holders, lexicon, evidence)
            }
            _ => None,
        };
        Self {
            placement,
            relation,
            possessions: Possession::of(slots, lexicon),
            act,
        }
    }

    /// `judged` as the premise's possessions leave it: a possessed thing a
    /// rival alone holds contradicts it, found that holder; any other
    /// possession leaves it as it is. A contested premise stays contested.
    fn possessed(&self, judged: Judged) -> Judged {
        if judged.0 == PremiseState::Contested {
            return judged;
        }
        let mut holders: Vec<EntityId> = Vec::new();
        for holder in self
            .possessions
            .iter()
            .filter_map(Possession::held_by_rival)
        {
            if !holders.contains(&holder) {
                holders.push(holder);
            }
        }
        if holders.is_empty() {
            judged
        } else {
            (PremiseState::Contradicted, holders, Vec::new())
        }
    }

    /// Whether the premise gives something beyond one name to check by: an
    /// asked relation, a thing beside its holders, several presupposed
    /// names, or one presupposed name no claim of `evidence` has as its
    /// subject — a thing someone unnamed holds rather than a holder whose
    /// asked thing the cue does not place.
    fn checkable(&self, evidence: &[Evidence]) -> bool {
        !self.relation.is_empty()
            || match &self.placement {
                Placement::Held { things, .. } => !things.is_empty(),
                Placement::Presupposed(named) => match named.as_slice() {
                    [] => false,
                    [one] => !evidence
                        .iter()
                        .flat_map(|evidence| &evidence.claims)
                        .any(|claim| claim.subject == *one),
                    _ => true,
                },
            }
    }

    /// How many answering memories the judgement reads.
    fn memories_read(&self) -> usize {
        match &self.placement {
            Placement::Held { .. } => PREMISE_HITS,
            Placement::Presupposed(named) => PREMISE_HITS + named.len().saturating_sub(1),
        }
    }

    /// Whether `claim` is of the asked relation, when the cue asks one.
    fn of_relation(&self, claim: &MemoryClaim) -> bool {
        self.relation.is_empty() || self.relation.contains(&claim.predicate)
    }
}

/// The holders, the things beside them and the asked relation of a premise
/// whose named entities are placed.
struct HeldPremise<'a> {
    holders: &'a [EntityId],
    things: &'a [EntityId],
    elements: &'a Elements,
}

impl HeldPremise<'_> {
    /// Whether `claim` is about one of the premise's things, when it has any.
    fn about_thing(&self, claim: &MemoryClaim) -> bool {
        self.things.is_empty()
            || claim
                .object
                .is_some_and(|object| object != claim.subject && self.things.contains(&object))
    }

    /// Whether `claim` bears on a holder's premise.
    fn bears(&self, claim: &MemoryClaim) -> bool {
        self.elements.of_relation(claim) && self.about_thing(claim)
    }

    /// Whether `claim` is a thing's own claim of the asked relation: the
    /// thing the premise puts beside its holders acts or is described.
    fn of_thing(&self, claim: &MemoryClaim) -> bool {
        self.things.contains(&claim.subject) && self.elements.of_relation(claim)
    }
}

/// The memories, by their place in the evidence, in which each subject holds
/// a bearing fact, in first-seen order.
#[derive(Default)]
struct Holdings(Vec<(EntityId, Vec<usize>)>);

impl Holdings {
    fn add(&mut self, subject: EntityId, memory: usize) {
        match self.0.iter_mut().find(|(held, _)| *held == subject) {
            Some((_, memories)) => {
                if !memories.contains(&memory) {
                    memories.push(memory);
                }
            }
            None => self.0.push((subject, vec![memory])),
        }
    }

    fn memories(&self) -> Vec<usize> {
        let mut memories: Vec<usize> = self
            .0
            .iter()
            .flat_map(|(_, memories)| memories.iter().copied())
            .collect();
        memories.sort_unstable();
        memories.dedup();
        memories
    }

    fn subjects(&self) -> Vec<EntityId> {
        self.0.iter().map(|(subject, _)| *subject).collect()
    }

    /// The one subject holding facts, when it holds them in at least
    /// [`CORROBORATION`] memories: a thing several subjects hold facts about
    /// names no holder.
    fn sole_corroborated(&self) -> Option<EntityId> {
        match self.0.as_slice() {
            [(subject, memories)] if memories.len() >= CORROBORATION => Some(*subject),
            _ => None,
        }
    }
}

impl PremiseCheck {
    #[must_use]
    pub const fn state(&self) -> PremiseState {
        self.state
    }

    /// The entities the cue names.
    #[must_use]
    pub fn asked(&self) -> &[EntityId] {
        &self.asked
    }

    /// The holders holding the supporting evidence when supported; the other
    /// subjects holding the premise's thing when contradicted by them, and
    /// none when the holders' own claims deny it; the elements both affirmed
    /// and denied when contested.
    #[must_use]
    pub fn found(&self) -> &[EntityId] {
        &self.found
    }

    /// The memories holding a claim of the unordered conflict when
    /// contested, in evidence order; empty otherwise.
    #[must_use]
    pub fn contested(&self) -> &[MemoryId] {
        &self.contested
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` against
    /// the strongest of `hits` that answer it, given in rank order with their
    /// confidence; `claims` reads the live claims a hit is evidence for.
    /// `lexicon` gives where the cue spells a predicate, read when the cue's
    /// relation did not resolve, which claims hold a property value and the
    /// entities' kinds. `None` when the premise gives nothing to check by.
    ///
    /// - "Did Caroline sign up for a pottery class?", Melanie's claims
    ///   `sign_up_for` the pottery class in two answering memories →
    ///   contradicted, found Melanie.
    /// - "What are Nate's plans for his screenplay?", Joanna's claims about
    ///   the screenplay in two answering memories, none of Nate's →
    ///   contradicted, found Joanna.
    /// - "On what date was Yara's child born?", the answering memories
    ///   holding claims of a firstborn only → not judged: the slots name no
    ///   thing and no relation.
    /// - "How many days passed between my visit to MoMA and the Met?", the
    ///   speaker's claims of visiting each museum in two answering memories →
    ///   supported, found both museums.
    /// - "How did I build the routes?", "I never wrote the routes" and "I
    ///   implemented the routes" on one day → contested, found the routes.
    /// - "How did I integrate the login module?", only "I'm trying to
    ///   integrate the login module" held → no evidence.
    /// - "What do Joanna's turtles eat?", Nate holding the turtles as his
    ///   pets and Joanna holding no claim about them → contradicted, found
    ///   Nate; Joanna loving them while Nate keeps them → judged as without
    ///   the possessive, unless two memories cite Nate's holding them →
    ///   contradicted, found Nate.
    /// - "What movie did Joanna watch?", Nate's claims of watching a movie
    ///   in each of two answering memories that place Joanna in no claim →
    ///   contradicted, found Nate; "Who invited Nate?" over Joanna's claims
    ///   of inviting Nate → judged as without the rule.
    #[must_use]
    pub fn of_slots<H>(
        cue: &PremiseCue,
        slots: &RecallSlots,
        lexicon: &impl PremiseLexicon,
        hits: impl IntoIterator<Item = (f32, H)>,
        claims: impl Fn(H) -> MemoryClaims,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let mut answering = hits
            .into_iter()
            .filter(|(confidence, _)| *confidence >= ANSWERS_CUE)
            .map(|(_, hit)| Evidence::from(claims(hit)));
        let mut evidence: Vec<Evidence> = answering.by_ref().take(PREMISE_HITS).collect();
        let elements = Elements::of(cue, slots, lexicon, &evidence, true);
        evidence.extend(answering.take(elements.memories_read().saturating_sub(PREMISE_HITS)));
        Self::judge(cue, &elements, &evidence)
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` when the
    /// recall found no memory that answers it. `claims` gives the live claims
    /// each of the strongest ranked candidates holds, in rank order before
    /// the cutoff; it is read only when the cue names a resolved entity.
    /// `None` when the premise gives nothing to check by.
    ///
    /// - "Did Caroline sign up for a pottery class?", Melanie's claims about
    ///   the pottery class in two candidates → contradicted, found Melanie.
    /// - "What did Caroline bake?", the same candidates → not judged.
    #[must_use]
    pub fn of_unanswered(
        cue: &PremiseCue,
        slots: &RecallSlots,
        lexicon: &impl PremiseLexicon,
        claims: impl FnOnce() -> Vec<MemoryClaims>,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let evidence: Vec<Evidence> = claims()
            .into_iter()
            .take(PREMISE_HITS)
            .map(Evidence::from)
            .collect();
        let elements = Elements::of(cue, slots, lexicon, &evidence, false);
        Self::judge(cue, &elements, &evidence)
    }

    /// Judges `cue` by `elements` against `evidence`, one entry per memory,
    /// strongest first.
    fn judge(cue: &PremiseCue, elements: &Elements, evidence: &[Evidence]) -> Option<Self> {
        if cue.asked.is_empty() || !elements.checkable(evidence) {
            return None;
        }
        let judged = match &elements.placement {
            Placement::Held { holders, things } => Self::judge_held(
                cue,
                &HeldPremise {
                    holders,
                    things,
                    elements,
                },
                evidence,
            ),
            Placement::Presupposed(named) => Self::judge_presupposed(named, elements, evidence),
        };
        let (state, found, contested) = elements.possessed(judged);
        Some(Self {
            state,
            asked: cue.asked.clone(),
            found,
            contested: contested
                .into_iter()
                .filter_map(|memory| evidence.get(memory).map(|evidence| evidence.memory))
                .collect(),
        })
    }

    /// The judgement of a premise whose holders the cue names. A fact held
    /// by a named entity that is not a holder supports only as a thing's own
    /// claim in a memory mentioning a holder; another subject's claims count
    /// against the premise in memories that mention no holder, or as the
    /// act holder's rival in memories whose claims never place the holder.
    fn judge_held(cue: &PremiseCue, premise: &HeldPremise<'_>, evidence: &[Evidence]) -> Judged {
        let mut bearings = Bearings::default();
        let mut others = Holdings::default();
        for (memory, evidence) in evidence.iter().take(PREMISE_HITS).enumerate() {
            let mentioned: Vec<EntityId> = premise
                .holders
                .iter()
                .filter(|holder| evidence.mentions.contains(holder))
                .copied()
                .collect();
            for claim in &evidence.claims {
                let subject = claim.subject;
                let bears = may_bear(claim);
                if premise.holders.contains(&subject) {
                    if bears && premise.bears(claim) {
                        bearings.add(subject, memory, claim);
                    }
                } else if premise.of_thing(claim) {
                    if bears && !claim.denied {
                        for holder in &mentioned {
                            bearings.add(*holder, memory, claim);
                        }
                    }
                } else if !cue.asked.contains(&subject)
                    && !claim.denied
                    && mentioned.is_empty()
                    && !premise.things.is_empty()
                    && premise.bears(claim)
                {
                    others.add(subject, memory);
                }
            }
        }
        let standing = bearings.standing();
        let (contested, memories) = contest(&standing, premise.holders);
        if !contested.is_empty() {
            return (PremiseState::Contested, contested, memories);
        }
        let mut support = Holdings::default();
        let mut denial = Holdings::default();
        for bearing in &standing {
            if bearing.denied {
                denial.add(bearing.element, bearing.memory);
            } else {
                support.add(bearing.element, bearing.memory);
            }
        }
        let supporting = support.memories();
        let denying = denial.memories().len();
        let strongest_supports = supporting.first() == Some(&0);
        if !strongest_supports && denying >= CORROBORATION && denying > supporting.len() {
            (PremiseState::Contradicted, Vec::new(), Vec::new())
        } else if !supporting.is_empty() {
            (PremiseState::Supported, support.subjects(), Vec::new())
        } else if let Some(holder) = others.sole_corroborated().or_else(|| {
            premise
                .elements
                .act
                .as_ref()
                .and_then(|act| act.rival(premise, &cue.asked, evidence))
        }) {
            (PremiseState::Contradicted, vec![holder], Vec::new())
        } else {
            (PremiseState::NoEvidence, Vec::new(), Vec::new())
        }
    }

    /// The judgement of a premise presupposing each of `named` is held. A
    /// named entity is held in a memory where it is the subject or object of
    /// an affirming bearing claim, or where the memory states something held,
    /// mentions it, intends nothing about it and denies nothing of the
    /// premise. A denying bearing claim bears on a named entity it has as
    /// its subject or object, of the asked relation when there is one; when
    /// the cue names several, a named subject's denial bears only when it is
    /// about another named entity. Supported names every named entity, in
    /// cue order; contested names each one both affirmed and denied.
    fn judge_presupposed(named: &[EntityId], elements: &Elements, evidence: &[Evidence]) -> Judged {
        let mut bearings = Bearings::default();
        for (memory, evidence) in evidence.iter().enumerate() {
            for claim in evidence.claims.iter().filter(|claim| may_bear(claim)) {
                let object = claim.object.filter(|object| *object != claim.subject);
                if claim.denied {
                    if !elements.of_relation(claim) {
                        continue;
                    }
                    let subject_named = named.contains(&claim.subject);
                    let object_named = object.filter(|object| named.contains(object));
                    if subject_named && (named.len() == 1 || object_named.is_some()) {
                        bearings.add(claim.subject, memory, claim);
                    }
                    if let Some(object) = object_named {
                        bearings.add(object, memory, claim);
                    }
                } else {
                    for entity in std::iter::once(claim.subject).chain(object) {
                        if named.contains(&entity) {
                            bearings.add(entity, memory, claim);
                        }
                    }
                }
            }
        }
        let standing = bearings.standing();
        let (contested, memories) = contest(&standing, named);
        if !contested.is_empty() {
            return (PremiseState::Contested, contested, memories);
        }
        let mut held: Vec<EntityId> = Vec::new();
        let mut holding: Vec<usize> = Vec::new();
        let mut denial = Holdings::default();
        let mut hold = |entity: EntityId, memory: usize| {
            if !held.contains(&entity) {
                held.push(entity);
            }
            if !holding.contains(&memory) {
                holding.push(memory);
            }
        };
        for bearing in &standing {
            if bearing.denied {
                denial.add(bearing.element, bearing.memory);
            } else {
                hold(bearing.element, bearing.memory);
            }
        }
        let denying_memories = denial.memories();
        for (memory, evidence) in evidence.iter().enumerate() {
            if denying_memories.contains(&memory) || !evidence.states_held() {
                continue;
            }
            for mention in &evidence.mentions {
                if named.contains(mention) && !evidence.intends(*mention) {
                    hold(*mention, memory);
                }
            }
        }
        holding.sort_unstable();
        let denying = denying_memories.len();
        let strongest_holds = holding.first() == Some(&0);
        if !strongest_holds && denying >= CORROBORATION && denying > holding.len() {
            (PremiseState::Contradicted, Vec::new(), Vec::new())
        } else if named.iter().all(|entity| held.contains(entity)) {
            (PremiseState::Supported, named.to_vec(), Vec::new())
        } else {
            (PremiseState::NoEvidence, Vec::new(), Vec::new())
        }
    }
}

/// A judgement: the state, the entities it found and the contested memories
/// by their place in the evidence.
type Judged = (PremiseState, Vec<EntityId>, Vec<usize>);

/// The named entities the cue puts in the subject role of the relation it
/// asks: by the resolved relation's operand directions, else by where the
/// cue spells each of `spelled`, else the operands it marks as possessors.
/// `None` when the cue puts none there.
fn subject_role(
    slots: &RecallSlots,
    spelled: impl Iterator<Item = SpelledRelation>,
) -> Option<Vec<EntityId>> {
    let mut holders: Vec<EntityId> = Vec::new();
    let mut hold = |direction: Option<TraversalDirection>, operand: &SubjectOperand| {
        if let Some(entity) = operand.entity().resolved() {
            if direction == Some(TraversalDirection::Outgoing) && !holders.contains(entity) {
                holders.push(*entity);
            }
        }
    };
    if slots.relation().resolved().is_some() {
        for operand in slots.subjects() {
            hold(operand.direction(), operand);
        }
    } else {
        for relation in spelled {
            for operand in slots.subjects() {
                hold(relation.direction(operand), operand);
            }
        }
    }
    if holders.is_empty() {
        for operand in slots
            .subjects()
            .iter()
            .filter(|operand| operand.is_possessor())
        {
            if let Some(entity) = operand.entity().resolved() {
                if !holders.contains(entity) {
                    holders.push(*entity);
                }
            }
        }
    }
    (!holders.is_empty()).then_some(holders)
}

impl From<&PremiseCheck> for PremiseWire {
    fn from(check: &PremiseCheck) -> Self {
        Self {
            state: match check.state {
                PremiseState::Supported => PremiseStateWire::Supported,
                PremiseState::Contradicted => PremiseStateWire::Contradicted,
                PremiseState::NoEvidence => PremiseStateWire::NoEvidence,
                PremiseState::Contested => PremiseStateWire::Contested,
            },
            asked: check.asked.iter().map(|id| id.to_bytes()).collect(),
            found: check.found.iter().map(|id| id.to_bytes()).collect(),
        }
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_premise_tests.rs"]
mod tests;

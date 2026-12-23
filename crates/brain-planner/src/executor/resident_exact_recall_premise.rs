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
//!   claim in an answering memory; the memories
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
//! - Otherwise a holder's affirming bearing claim supports the premise. A
//!   mention binds nobody: naming a holder in a memory is no claim of the
//!   holder's. When the strongest answering memory supports it, nothing
//!   contradicts it.
//! - Contradiction needs corroboration: the named entities' denying bearing
//!   claims, in at least [`CORROBORATION`] memories, outnumber their
//!   supporting ones; or nothing supports a holder's premise and another
//!   subject, and no other, holds claims about exactly the premise's thing
//!   in at least [`CORROBORATION`] memories. One claim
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
//! Whom a claim binds, and how:
//! - A claim is evidence only when its subject is an entity bound by a
//!   declared resolution (the source context names the agent: "I" by
//!   Alice), a composer resolution (model-derived: a name, a description, a
//!   pro-form the composer resolved), or a claim no assertion of the memory
//!   records a reference for. The verdict lists each claim it rests on with
//!   that basis, so a caller can require `declared`.
//! - A fact whose subject no reference resolved ("she adopted the dog",
//!   nothing naming her) is never evidence. When the memories read hold
//!   such a fact bearing on the premise and nothing bound decides it, the
//!   premise is unknown, not without evidence.
//! - "No evidence" needs memories whose extraction ended: when a memory read
//!   ranking above every settled one is pending, failed or unreadable, or no
//!   memory read is settled, the premise is unknown.
//! - Values are compared as typed values: an entity by id, a quantity by
//!   number. A holder's single-valued property (one value at a time) holding
//!   another entity or number than the cue places contradicts the premise by
//!   value. A literal is never compared by its words.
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

use brain_core::nodes::{DeclaredAgent, ReferenceLabel};
use brain_core::{ClaimModality, EntityId, MemoryId, PredicateId, StatementId};
use std::cell::OnceCell;

use brain_metadata::attribution::{
    holds_claims, object_claims, AgentKinds, ClaimBinding, ClaimValue, ExtractionState,
    HoldingClaim, MemoryEvidence, Quantity, SubjectBasis, UnresolvedRelation,
};
use brain_metadata::entity::ops::entity_identity_get;
use brain_metadata::facet::HoldsPredicate;
use brain_metadata::schema::predicate::{files_property, predicate_get, predicate_surface};
use brain_metadata::RowScope;
use brain_protocol::ops::assertion_read::{DeclaredAgentView, ReferenceLabelView};
use brain_protocol::ops::memory::{
    PremiseBasisWire, PremiseClaimWire, PremiseContradictionWire, PremiseExtractionWire,
    PremiseMemoryWire, PremiseStateWire, PremiseUnknownWire, PremiseWire,
};
use redb::ReadTransaction;

use crate::plan::recall::{RecallSlots, SpelledRelation, TraversalDirection};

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
    /// Evidence conflicts with the premise, in the way given.
    Contradicted(Contradiction),
    /// The premise is checkable, the memories read are settled, and no
    /// holder holds a claim bearing on it; a premise held only as an intent
    /// has no evidence.
    NoEvidence,
    /// Claims of one kind affirm and deny the premise on one element and
    /// nothing orders them in time.
    Contested,
    /// Nothing bound decides the premise and the memories read cannot show
    /// that nothing matches, for the reason given.
    Unknown(Unknown),
}

/// How evidence contradicts a premise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Contradiction {
    /// Another subject, and no holder, holds the premise's fact, in at
    /// least [`CORROBORATION`] memories, or as a possessed thing's sole
    /// holder.
    OtherSubject,
    /// A holder's single-valued property holds another value than the cue
    /// places.
    Value,
    /// The holders' own claims deny the premise in at least
    /// [`CORROBORATION`] memories.
    Denied,
}

/// Why a premise could not be judged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Unknown {
    /// A memory read states a fact bearing on the premise whose subject no
    /// reference resolved.
    Unresolved,
    /// A memory read ranking above every settled one has not finished
    /// extraction, or none read is settled.
    ExtractionPending,
    /// A memory read ranking above every settled one failed extraction.
    ExtractionFailed,
    /// A memory read ranking above every settled one could not be read.
    ReadFault,
}

/// How completely a memory's claims were read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Extraction {
    Settled,
    Pending,
    Failed,
    /// The memory's claims or assertions could not be read.
    ReadFault,
}

impl Extraction {
    const fn of(state: ExtractionState) -> Self {
        match state {
            ExtractionState::Settled => Self::Settled,
            ExtractionState::Pending => Self::Pending,
            ExtractionState::Failed => Self::Failed,
        }
    }

    /// Why a premise is unknown when this memory outranks every settled one.
    const fn unknown(self) -> Option<Unknown> {
        match self {
            Self::Settled => None,
            Self::Pending => Some(Unknown::ExtractionPending),
            Self::Failed => Some(Unknown::ExtractionFailed),
            Self::ReadFault => Some(Unknown::ReadFault),
        }
    }
}

/// A memory whose claims could not be read.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadFault(MemoryId);

impl ReadFault {
    #[must_use]
    pub const fn new(memory: MemoryId) -> Self {
        Self(memory)
    }
}

/// One memory's evidence as the premise reads it, or the fault reading it.
pub type EvidenceRead = Result<MemoryEvidence, ReadFault>;

/// One claim a premise judgement rests on: its statement, the memory
/// evidencing it, the entity it binds and how that subject was decided.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PremiseClaim {
    statement: StatementId,
    memory: MemoryId,
    subject: EntityId,
    basis: SubjectBasis,
}

impl PremiseClaim {
    #[must_use]
    pub const fn statement(&self) -> StatementId {
        self.statement
    }

    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn subject(&self) -> EntityId {
        self.subject
    }

    #[must_use]
    pub const fn basis(&self) -> SubjectBasis {
        self.basis
    }
}

/// One memory a premise judgement read: how completely, and how many of its
/// facts bearing on the premise have a subject no reference resolved.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PremiseMemory {
    memory: MemoryId,
    extraction: Extraction,
    unresolved: u32,
}

impl PremiseMemory {
    #[must_use]
    pub const fn memory(&self) -> MemoryId {
        self.memory
    }

    #[must_use]
    pub const fn extraction(&self) -> Extraction {
        self.extraction
    }

    #[must_use]
    pub const fn unresolved(&self) -> u32 {
        self.unresolved
    }
}

/// The premise judgement with the entities it compared, the claims it rests
/// on and the memories it read.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseCheck {
    state: PremiseState,
    asked: Vec<EntityId>,
    found: Vec<EntityId>,
    contested: Vec<MemoryId>,
    claims: Vec<PremiseClaim>,
    memories: Vec<PremiseMemory>,
}

/// The entities a cue's premise names, as the recall's slots resolved them,
/// and the numbers it places as values.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PremiseCue {
    asked: Vec<EntityId>,
    values: Vec<Quantity>,
}

impl PremiseCue {
    /// The premise of a cue whose slots are `slots`: its resolved entities,
    /// once each, in cue order, and each of its unbound words that is a
    /// number ("20" in "Is Maria's dose 20 mg?").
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
        let mut values: Vec<Quantity> = Vec::new();
        for term in slots.value_terms() {
            let value = match term.parse::<i64>() {
                Ok(count) => Some(Quantity::Integer(count)),
                Err(_) => term
                    .parse::<f64>()
                    .ok()
                    .filter(|measure| measure.is_finite())
                    .map(Quantity::Decimal),
            };
            if let Some(value) = value.filter(|value| !values.contains(value)) {
                values.push(value);
            }
        }
        Self { asked, values }
    }
}

/// What the space records about the cue's words, its predicates and its
/// entities, as the premise check reads them.
pub trait PremiseLexicon {
    /// Where the cue spells `predicate`, when it does.
    fn spelled(&self, predicate: PredicateId) -> Option<SpelledRelation>;

    /// Whether a claim of `predicate` states the value of a property of its
    /// subject, which holds one value at a time.
    fn files_property(&self, predicate: PredicateId) -> bool;

    /// Whether the cue spells the open predicate whose base form is `name`.
    fn spells(&self, name: &str) -> bool;

    /// The coarse kind the space records for `entity` (a person, a place),
    /// when it records one.
    fn kind(&self, entity: EntityId) -> Option<String>;

    /// Whether the space's schema marks the recorded `kind` as an agent's.
    fn names_agent(&self, kind: &str) -> bool;

    /// The space's live claims whose object is `thing`, at most `limit`.
    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim>;

    /// The space's current `brain:holds` claims whose object is `thing`,
    /// with the memories citing each, reading at most `limit` rows.
    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim>;
}

/// The premise lexicon of a cue over one read transaction of the space
/// `scope`, with holdings in force at `read_at`. A read fault reads as nothing
/// recorded: no spelling, no property, no kind, no agent kind, no claim, no
/// holding.
pub struct StoredLexicon<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    cue: &'a str,
    read_at: u64,
    agents: OnceCell<AgentKinds>,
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
            agents: OnceCell::new(),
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

    fn spells(&self, name: &str) -> bool {
        SpelledRelation::find(self.cue, predicate_surface(name)).is_some()
    }

    fn kind(&self, entity: EntityId) -> Option<String> {
        entity_identity_get(self.txn, entity)
            .ok()
            .flatten()
            .and_then(|row| row.kind)
    }

    fn names_agent(&self, kind: &str) -> bool {
        self.agents
            .get_or_init(|| AgentKinds::of_space(self.txn, self.scope).unwrap_or_default())
            .names_agent(kind)
    }

    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim> {
        object_claims(self.txn, self.scope, thing, limit)
            .map(|claims| {
                claims
                    .iter()
                    .filter_map(|claim| Claim::of(claim, SubjectBasis::Unrecorded))
                    .collect()
            })
            .unwrap_or_default()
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

/// A live claim whose subject is a bound entity: its statement, its
/// subject and how that subject was decided, its predicate, the entity it is
/// about when its value is one, its typed value, whether its predicate holds
/// one value at a time, whether it denies what it states, its modality, and
/// the instant it holds from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Claim {
    statement: StatementId,
    subject: EntityId,
    basis: SubjectBasis,
    predicate: PredicateId,
    object: Option<EntityId>,
    value: Value,
    single: bool,
    denied: bool,
    modality: ClaimModality,
    since: Option<u64>,
}

/// A claim's value as the premise compares it: an entity by id, a quantity
/// by number. Any other value is not compared.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Value {
    Entity(EntityId),
    Quantity(Quantity),
    Other,
}

impl Value {
    fn of(value: &ClaimValue) -> Self {
        match value {
            ClaimValue::Entity(id) => Self::Entity(*id),
            ClaimValue::Quantity(quantity) => Self::Quantity(*quantity),
            _ => Self::Other,
        }
    }
}

impl Claim {
    /// The claim `binding` makes about its subject, decided on `basis`;
    /// `None` when it binds no entity or its subject's reference is
    /// unresolved.
    fn of(binding: &ClaimBinding, basis: SubjectBasis) -> Option<Self> {
        if !basis.binds() {
            return None;
        }
        Some(Self {
            statement: binding.statement(),
            subject: binding.bound_entity()?,
            basis,
            predicate: binding.relation(),
            object: binding.value().entity(),
            value: Value::of(binding.value()),
            single: false,
            denied: binding.denied(),
            modality: binding.modality(),
            since: binding.since(),
        })
    }
}

/// A fact of a memory whose subject no reference resolved: the relation it
/// states when the premise can name it, and the entity it is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Unresolved {
    /// The fact's declared predicate; `None` for an open one.
    predicate: Option<PredicateId>,
    /// Whether the cue spells the fact's open predicate.
    spelled: bool,
    object: Option<EntityId>,
}

/// One memory's evidence: how completely its claims were read, the live
/// claims bound to an entity it holds, each once, and its facts whose
/// subject no reference resolved.
struct Evidence {
    memory: MemoryId,
    extraction: Extraction,
    claims: Vec<Claim>,
    unresolved: Vec<Unresolved>,
}

impl Evidence {
    /// The evidence `read` holds, with the predicates `lexicon` says hold one
    /// value at a time and the open predicates the cue spells.
    fn read(read: EvidenceRead, lexicon: &impl PremiseLexicon) -> Self {
        let held = match read {
            Ok(held) => held,
            Err(ReadFault(memory)) => {
                return Self {
                    memory,
                    extraction: Extraction::ReadFault,
                    claims: Vec::new(),
                    unresolved: Vec::new(),
                }
            }
        };
        let mut claims: Vec<Claim> = Vec::new();
        let mut single: Vec<(PredicateId, bool)> = Vec::new();
        for binding in held.bound() {
            let Some(mut claim) = Claim::of(binding, held.basis(binding.statement())) else {
                continue;
            };
            claim.single = match single.iter().find(|(seen, _)| *seen == claim.predicate) {
                Some((_, holds)) => *holds,
                None => {
                    let holds = lexicon.files_property(claim.predicate);
                    single.push((claim.predicate, holds));
                    holds
                }
            };
            if !claims.contains(&claim) {
                claims.push(claim);
            }
        }
        let unresolved = held
            .unresolved()
            .iter()
            .map(|fact| match fact.relation() {
                UnresolvedRelation::Declared(predicate) => Unresolved {
                    predicate: Some(*predicate),
                    spelled: false,
                    object: fact.object(),
                },
                UnresolvedRelation::Open(name) => Unresolved {
                    predicate: None,
                    spelled: lexicon.spells(name),
                    object: fact.object(),
                },
            })
            .collect();
        Self {
            memory: held.memory(),
            extraction: Extraction::of(held.extraction()),
            claims,
            unresolved,
        }
    }
}

/// Whether `claim` can bear on a premise: the source asserts it and it is
/// not pending. A modal claim (possible, advised, wanted) never supports or
/// contradicts a premise.
fn may_bear(claim: &Claim) -> bool {
    claim.modality.is_asserted() && !claim.modality.is_pending()
}

/// One claim bearing on one element of a premise: the element, the
/// memory's place in the evidence, its polarity, whether it is actual or a
/// norm, and the instant it holds from.
#[derive(Clone, Copy)]
struct Bearing {
    element: EntityId,
    memory: usize,
    claim: usize,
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
    fn add(&mut self, element: EntityId, (memory, at): (usize, usize), claim: &Claim) {
        self.0.push(Bearing {
            element,
            memory,
            claim: at,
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
        let kind = lexicon
            .kind(*holder)
            .filter(|kind| lexicon.names_agent(kind))?;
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
    /// none of whose claims has the holder in any role, with its answering
    /// claims by their memory's place and their place among its claims.
    /// `asked` are the entities the cue names, none of which is a rival.
    fn rival(
        &self,
        premise: &HeldPremise<'_>,
        asked: &[EntityId],
        evidence: &[Evidence],
    ) -> Option<(EntityId, Vec<(usize, usize)>)> {
        let read = &evidence[..evidence.len().min(PREMISE_HITS)];
        if read.len() < CORROBORATION {
            return None;
        }
        let mut rival: Option<EntityId> = None;
        let mut claims: Vec<(usize, usize)> = Vec::new();
        for (memory, evidence) in read.iter().enumerate() {
            if evidence
                .claims
                .iter()
                .any(|claim| claim.subject == self.holder || claim.object == Some(self.holder))
            {
                return None;
            }
            let mut answers = false;
            for (at, claim) in evidence
                .claims
                .iter()
                .enumerate()
                .filter(|(_, claim)| may_bear(claim) && !claim.denied && premise.bears(claim))
            {
                answers = true;
                claims.push((memory, at));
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
            .then_some((rival, claims))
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
        let (relation, spelled) = match slots.relation() {
            Some(relation) => (relation.senses().to_vec(), false),
            None => {
                let mut relation = Vec::new();
                let mut read: Vec<PredicateId> = Vec::new();
                for claim in evidence.iter().flat_map(|evidence| &evidence.claims) {
                    if read.contains(&claim.predicate) {
                        continue;
                    }
                    read.push(claim.predicate);
                    if lexicon.spelled(claim.predicate).is_some() {
                        relation.push(claim.predicate);
                    }
                }
                (relation, true)
            }
        };
        let spelled: &[PredicateId] = if spelled { &relation } else { &[] };
        let placement = match subject_role(slots, spelled, evidence) {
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
        if judged.state == PremiseState::Contested {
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
            Judged::found(
                PremiseState::Contradicted(Contradiction::OtherSubject),
                holders,
            )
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
    fn of_relation(&self, claim: &Claim) -> bool {
        self.relation.is_empty() || self.relation.contains(&claim.predicate)
    }

    /// Whether the unresolved fact `fact` is of the asked relation, when the
    /// cue asks one: its declared predicate is one the relation names, or
    /// the cue spells its open predicate.
    fn of_unresolved_relation(&self, fact: &Unresolved) -> bool {
        self.relation.is_empty()
            || fact.spelled
            || fact
                .predicate
                .is_some_and(|predicate| self.relation.contains(&predicate))
    }
}

/// The holders, the things beside them and the asked relation of a premise
/// whose named entities are placed.
struct HeldPremise<'a> {
    holders: &'a [EntityId],
    things: &'a [EntityId],
    values: &'a [Quantity],
    elements: &'a Elements,
}

impl HeldPremise<'_> {
    /// Whether `claim` is about one of the premise's things, when it has any.
    fn about_thing(&self, claim: &Claim) -> bool {
        self.things.is_empty()
            || claim
                .object
                .is_some_and(|object| object != claim.subject && self.things.contains(&object))
    }

    /// Whether `claim`'s value is one the cue places, when the claim's value
    /// is a quantity and the cue places numbers.
    fn of_value(&self, claim: &Claim) -> bool {
        match claim.value {
            Value::Quantity(quantity) if !self.values.is_empty() => self.values.contains(&quantity),
            _ => true,
        }
    }

    /// Whether `claim` bears on a holder's premise.
    fn bears(&self, claim: &Claim) -> bool {
        self.elements.of_relation(claim) && self.about_thing(claim) && self.of_value(claim)
    }

    /// Whether `claim` is a holder's single-valued property of the asked
    /// relation holding another value than the cue places: another entity
    /// than its things, or another number than its values.
    fn holds_other_value(&self, claim: &Claim) -> bool {
        if !claim.single || self.elements.relation.is_empty() || !self.elements.of_relation(claim) {
            return false;
        }
        match claim.value {
            Value::Entity(entity) => {
                !self.things.is_empty()
                    && !self.things.contains(&entity)
                    && !self.holders.contains(&entity)
            }
            Value::Quantity(quantity) => {
                !self.values.is_empty() && !self.values.contains(&quantity)
            }
            Value::Other => false,
        }
    }

    /// Whether the unresolved fact `fact` bears on the premise: of the asked
    /// relation, and about one of its things when it has any.
    fn bears_unresolved(&self, fact: &Unresolved) -> bool {
        self.elements.of_unresolved_relation(fact)
            && (self.things.is_empty()
                || fact
                    .object
                    .is_some_and(|object| self.things.contains(&object)))
    }

    /// Whether `claim` is a thing's own claim of the asked relation: the
    /// thing the premise puts beside its holders acts or is described.
    fn of_thing(&self, claim: &Claim) -> bool {
        self.things.contains(&claim.subject) && self.elements.of_relation(claim)
    }
}

/// The memories, by their place in the evidence, in which each subject holds
/// a bearing fact, in first-seen order, and those facts by their memory's
/// place and their place among its claims.
#[derive(Default)]
struct Holdings {
    subjects: Vec<(EntityId, Vec<usize>)>,
    claims: Vec<(usize, usize)>,
}

impl Holdings {
    fn add(&mut self, subject: EntityId, (memory, at): (usize, usize)) {
        match self.subjects.iter_mut().find(|(held, _)| *held == subject) {
            Some((_, memories)) => {
                if !memories.contains(&memory) {
                    memories.push(memory);
                }
            }
            None => self.subjects.push((subject, vec![memory])),
        }
        if !self.claims.contains(&(memory, at)) {
            self.claims.push((memory, at));
        }
    }

    fn memories(&self) -> Vec<usize> {
        let mut memories: Vec<usize> = self
            .subjects
            .iter()
            .flat_map(|(_, memories)| memories.iter().copied())
            .collect();
        memories.sort_unstable();
        memories.dedup();
        memories
    }

    fn subjects(&self) -> Vec<EntityId> {
        self.subjects.iter().map(|(subject, _)| *subject).collect()
    }

    fn claims(&self) -> Vec<(usize, usize)> {
        self.claims.clone()
    }

    /// The one subject holding facts, when it holds them in at least
    /// [`CORROBORATION`] memories: a thing several subjects hold facts about
    /// names no holder.
    fn sole_corroborated(&self) -> Option<EntityId> {
        match self.subjects.as_slice() {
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

    /// The claims the judgement rests on, each with how its subject was
    /// decided; empty when it has no evidence or is unknown.
    #[must_use]
    pub fn claims(&self) -> &[PremiseClaim] {
        &self.claims
    }

    /// Each memory the judgement read, strongest first.
    #[must_use]
    pub fn memories(&self) -> &[PremiseMemory] {
        &self.memories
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
        mut claims: impl FnMut(H) -> EvidenceRead,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let mut answering = hits
            .into_iter()
            .filter(|(confidence, _)| *confidence >= ANSWERS_CUE)
            .map(|(_, hit)| Evidence::read(claims(hit), lexicon));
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
        claims: impl FnOnce() -> Vec<EvidenceRead>,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let evidence: Vec<Evidence> = claims()
            .into_iter()
            .take(PREMISE_HITS)
            .map(|read| Evidence::read(read, lexicon))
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
        let read = match &elements.placement {
            Placement::Held { .. } => evidence.len().min(PREMISE_HITS),
            Placement::Presupposed(_) => evidence.len(),
        };
        let mut unresolved: Vec<u32> = vec![0; read];
        let judged = match &elements.placement {
            Placement::Held { holders, things } => {
                let premise = HeldPremise {
                    holders,
                    things,
                    values: &cue.values,
                    elements,
                };
                for (count, evidence) in unresolved.iter_mut().zip(evidence) {
                    *count =
                        bearing_count(&evidence.unresolved, |fact| premise.bears_unresolved(fact));
                }
                Self::judge_held(cue, &premise, evidence)
            }
            Placement::Presupposed(named) => {
                for (count, evidence) in unresolved.iter_mut().zip(evidence) {
                    *count = bearing_count(&evidence.unresolved, |fact| {
                        elements.of_unresolved_relation(fact)
                            && fact.object.is_some_and(|object| named.contains(&object))
                    });
                }
                Self::judge_presupposed(named, elements, evidence)
            }
        };
        let judged = elements.possessed(judged);
        let read = &evidence[..read];
        let state = match judged.state {
            PremiseState::NoEvidence => Self::unknown(read, &unresolved)
                .map_or(PremiseState::NoEvidence, PremiseState::Unknown),
            state => state,
        };
        let claims = match state {
            PremiseState::NoEvidence | PremiseState::Unknown(_) => Vec::new(),
            _ => judged
                .claims
                .iter()
                .filter_map(|(memory, at)| {
                    let held = evidence.get(*memory)?;
                    let claim = held.claims.get(*at)?;
                    Some(PremiseClaim {
                        statement: claim.statement,
                        memory: held.memory,
                        subject: claim.subject,
                        basis: claim.basis,
                    })
                })
                .collect(),
        };
        Some(Self {
            state,
            asked: cue.asked.clone(),
            found: match state {
                PremiseState::NoEvidence | PremiseState::Unknown(_) => Vec::new(),
                _ => judged.found,
            },
            contested: judged
                .contested
                .into_iter()
                .filter_map(|memory| evidence.get(memory).map(|evidence| evidence.memory))
                .collect(),
            claims,
            memories: read
                .iter()
                .zip(&unresolved)
                .map(|(evidence, unresolved)| PremiseMemory {
                    memory: evidence.memory,
                    extraction: evidence.extraction,
                    unresolved: *unresolved,
                })
                .collect(),
        })
    }

    /// Why a premise without bound evidence is unknown over the memories
    /// `read`, strongest first, of which `unresolved` counts each one's
    /// bearing facts no reference resolved: such a fact in any memory read;
    /// else the first memory not settled that ranks above every settled one,
    /// or that no settled memory follows. `None` when the settled memories
    /// read show that nothing matches.
    fn unknown(read: &[Evidence], unresolved: &[u32]) -> Option<Unknown> {
        if unresolved.iter().any(|count| *count > 0) {
            return Some(Unknown::Unresolved);
        }
        read.iter()
            .map(|evidence| evidence.extraction)
            .take_while(|extraction| *extraction != Extraction::Settled)
            .find_map(Extraction::unknown)
            .or_else(|| read.is_empty().then_some(Unknown::ExtractionPending))
    }

    /// The judgement of a premise whose holders the cue names. Only a
    /// holder's own claims bear on it; a thing's own claim binds no holder.
    /// Another subject's claims count against the premise, or as the act
    /// holder's rival. A holder's single-valued property holding another
    /// value contradicts it by value when nothing of the holder's supports it.
    fn judge_held(cue: &PremiseCue, premise: &HeldPremise<'_>, evidence: &[Evidence]) -> Judged {
        let mut bearings = Bearings::default();
        let mut others = Holdings::default();
        let mut other_values: Vec<(usize, usize)> = Vec::new();
        for (memory, evidence) in evidence.iter().take(PREMISE_HITS).enumerate() {
            for (at, claim) in evidence.claims.iter().enumerate() {
                let subject = claim.subject;
                if premise.holders.contains(&subject) {
                    if may_bear(claim) && premise.bears(claim) {
                        bearings.add(subject, (memory, at), claim);
                    } else if may_bear(claim)
                        && claim.modality.is_actual()
                        && !claim.denied
                        && premise.holds_other_value(claim)
                    {
                        other_values.push((memory, at));
                    }
                } else if !premise.of_thing(claim)
                    && !cue.asked.contains(&subject)
                    && !claim.denied
                    && !premise.things.is_empty()
                    && premise.bears(claim)
                {
                    others.add(subject, (memory, at));
                }
            }
        }
        let standing = bearings.standing();
        let (contested, memories) = contest(&standing, premise.holders);
        if !contested.is_empty() {
            let claims = standing
                .iter()
                .filter(|bearing| standing.iter().any(|other| bearing.opposes(other)))
                .map(|bearing| (bearing.memory, bearing.claim))
                .collect();
            return Judged {
                state: PremiseState::Contested,
                found: contested,
                contested: memories,
                claims,
            };
        }
        let mut support = Holdings::default();
        let mut denial = Holdings::default();
        for bearing in &standing {
            if bearing.denied {
                denial.add(bearing.element, (bearing.memory, bearing.claim));
            } else {
                support.add(bearing.element, (bearing.memory, bearing.claim));
            }
        }
        let supporting = support.memories();
        let denying = denial.memories().len();
        let strongest_supports = supporting.first() == Some(&0);
        if !strongest_supports && denying >= CORROBORATION && denying > supporting.len() {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::Denied),
                Vec::new(),
                denial.claims(),
            )
        } else if !supporting.is_empty() {
            Judged::rests_on(
                PremiseState::Supported,
                support.subjects(),
                support.claims(),
            )
        } else if !other_values.is_empty() {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::Value),
                Vec::new(),
                other_values,
            )
        } else if let Some(holder) = others.sole_corroborated() {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::OtherSubject),
                vec![holder],
                others.claims(),
            )
        } else if let Some((holder, claims)) = premise
            .elements
            .act
            .as_ref()
            .and_then(|act| act.rival(premise, &cue.asked, evidence))
        {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::OtherSubject),
                vec![holder],
                claims,
            )
        } else {
            Judged::found(PremiseState::NoEvidence, Vec::new())
        }
    }

    /// The judgement of a premise presupposing each of `named` is held. A
    /// named entity is held in a memory where it is the subject or object of
    /// an affirming bearing claim. A denying bearing claim bears on a named entity it has as
    /// its subject or object, of the asked relation when there is one; when
    /// the cue names several, a named subject's denial bears only when it is
    /// about another named entity. Supported names every named entity, in
    /// cue order; contested names each one both affirmed and denied.
    fn judge_presupposed(named: &[EntityId], elements: &Elements, evidence: &[Evidence]) -> Judged {
        let mut bearings = Bearings::default();
        for (memory, evidence) in evidence.iter().enumerate() {
            for (at, claim) in evidence
                .claims
                .iter()
                .enumerate()
                .filter(|(_, claim)| may_bear(claim))
            {
                let object = claim.object.filter(|object| *object != claim.subject);
                if claim.denied {
                    if !elements.of_relation(claim) {
                        continue;
                    }
                    let subject_named = named.contains(&claim.subject);
                    let object_named = object.filter(|object| named.contains(object));
                    if subject_named && (named.len() == 1 || object_named.is_some()) {
                        bearings.add(claim.subject, (memory, at), claim);
                    }
                    if let Some(object) = object_named {
                        bearings.add(object, (memory, at), claim);
                    }
                } else {
                    for entity in std::iter::once(claim.subject).chain(object) {
                        if named.contains(&entity) {
                            bearings.add(entity, (memory, at), claim);
                        }
                    }
                }
            }
        }
        let standing = bearings.standing();
        let (contested, memories) = contest(&standing, named);
        if !contested.is_empty() {
            let claims = standing
                .iter()
                .filter(|bearing| standing.iter().any(|other| bearing.opposes(other)))
                .map(|bearing| (bearing.memory, bearing.claim))
                .collect();
            return Judged {
                state: PremiseState::Contested,
                found: contested,
                contested: memories,
                claims,
            };
        }
        let mut held: Vec<EntityId> = Vec::new();
        let mut holding: Vec<usize> = Vec::new();
        let mut held_claims: Vec<(usize, usize)> = Vec::new();
        let mut denial = Holdings::default();
        for bearing in &standing {
            if bearing.denied {
                denial.add(bearing.element, (bearing.memory, bearing.claim));
            } else {
                if !held.contains(&bearing.element) {
                    held.push(bearing.element);
                }
                if !holding.contains(&bearing.memory) {
                    holding.push(bearing.memory);
                }
                if !held_claims.contains(&(bearing.memory, bearing.claim)) {
                    held_claims.push((bearing.memory, bearing.claim));
                }
            }
        }
        holding.sort_unstable();
        let denying = denial.memories().len();
        let strongest_holds = holding.first() == Some(&0);
        if !strongest_holds && denying >= CORROBORATION && denying > holding.len() {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::Denied),
                Vec::new(),
                denial.claims(),
            )
        } else if named.iter().all(|entity| held.contains(entity)) {
            Judged::rests_on(PremiseState::Supported, named.to_vec(), held_claims)
        } else {
            Judged::found(PremiseState::NoEvidence, Vec::new())
        }
    }
}

/// How many of `facts` `bears` accepts.
fn bearing_count(facts: &[Unresolved], bears: impl Fn(&Unresolved) -> bool) -> u32 {
    u32::try_from(facts.iter().filter(|fact| bears(fact)).count()).unwrap_or(u32::MAX)
}

/// A judgement: the state, the entities it found, the contested memories by
/// their place in the evidence, and the claims it rests on by their memory's
/// place in the evidence and their place among its claims.
struct Judged {
    state: PremiseState,
    found: Vec<EntityId>,
    contested: Vec<usize>,
    claims: Vec<(usize, usize)>,
}

impl Judged {
    const fn found(state: PremiseState, found: Vec<EntityId>) -> Self {
        Self {
            state,
            found,
            contested: Vec::new(),
            claims: Vec::new(),
        }
    }

    const fn rests_on(
        state: PremiseState,
        found: Vec<EntityId>,
        claims: Vec<(usize, usize)>,
    ) -> Self {
        Self {
            state,
            found,
            contested: Vec::new(),
            claims,
        }
    }
}

/// The named entities that hold the subject role of the relation the cue
/// asks, read from stored claims: the operands the resolved relation's
/// joining claims hold as subject (or at either end), else the operands
/// that are the subject of an evidence claim under a predicate the cue
/// spells (`spelled`), else the operands the cue marks as possessors.
/// `None` when none holds it.
fn subject_role(
    slots: &RecallSlots,
    spelled: &[PredicateId],
    evidence: &[Evidence],
) -> Option<Vec<EntityId>> {
    let mut holders: Vec<EntityId> = Vec::new();
    let hold = |holders: &mut Vec<EntityId>, entity: EntityId| {
        if !holders.contains(&entity) {
            holders.push(entity);
        }
    };
    let resolved = || {
        slots
            .subjects()
            .iter()
            .filter_map(|operand| operand.entity().resolved().map(|entity| (operand, *entity)))
    };
    if slots.relation().is_some() {
        for (operand, entity) in resolved() {
            if matches!(
                operand.direction(),
                Some(TraversalDirection::Outgoing | TraversalDirection::Both)
            ) {
                hold(&mut holders, entity);
            }
        }
    } else {
        let claims: Vec<&Claim> = evidence
            .iter()
            .flat_map(|evidence| &evidence.claims)
            .filter(|claim| spelled.contains(&claim.predicate))
            .collect();
        for (_, entity) in resolved() {
            if claims.iter().any(|claim| claim.subject == entity) {
                hold(&mut holders, entity);
            }
        }
    }
    if holders.is_empty() {
        for (operand, entity) in resolved() {
            if operand.is_possessor() {
                hold(&mut holders, entity);
            }
        }
    }
    (!holders.is_empty()).then_some(holders)
}

impl From<&PremiseCheck> for PremiseWire {
    fn from(check: &PremiseCheck) -> Self {
        let (state, contradiction, unknown) = match check.state {
            PremiseState::Supported => (PremiseStateWire::Supported, None, None),
            PremiseState::Contradicted(how) => (
                PremiseStateWire::Contradicted,
                Some(match how {
                    Contradiction::OtherSubject => PremiseContradictionWire::OtherSubject,
                    Contradiction::Value => PremiseContradictionWire::Value,
                    Contradiction::Denied => PremiseContradictionWire::Denied,
                }),
                None,
            ),
            PremiseState::NoEvidence => (PremiseStateWire::NoEvidence, None, None),
            PremiseState::Contested => (PremiseStateWire::Contested, None, None),
            PremiseState::Unknown(why) => (
                PremiseStateWire::Unknown,
                None,
                Some(match why {
                    Unknown::Unresolved => PremiseUnknownWire::Unresolved,
                    Unknown::ExtractionPending => PremiseUnknownWire::ExtractionPending,
                    Unknown::ExtractionFailed => PremiseUnknownWire::ExtractionFailed,
                    Unknown::ReadFault => PremiseUnknownWire::ReadFault,
                }),
            ),
        };
        Self {
            state,
            asked: check.asked.iter().map(|id| id.to_bytes()).collect(),
            found: check.found.iter().map(|id| id.to_bytes()).collect(),
            contradiction,
            unknown,
            claims: check
                .claims
                .iter()
                .filter_map(|claim| {
                    Some(PremiseClaimWire {
                        statement: claim.statement.to_bytes(),
                        memory: claim.memory.raw(),
                        subject: claim.subject.to_bytes(),
                        basis: basis_wire(claim.basis)?,
                    })
                })
                .collect(),
            memories: check
                .memories
                .iter()
                .map(|memory| PremiseMemoryWire {
                    memory: memory.memory.raw(),
                    extraction: match memory.extraction {
                        Extraction::Settled => PremiseExtractionWire::Settled,
                        Extraction::Pending => PremiseExtractionWire::Pending,
                        Extraction::Failed => PremiseExtractionWire::Failed,
                        Extraction::ReadFault => PremiseExtractionWire::ReadFault,
                    },
                    unresolved: memory.unresolved,
                })
                .collect(),
        }
    }
}

/// The wire form of a claim's subject basis; `None` for an unresolved
/// subject, which no premise claim carries.
fn basis_wire(basis: SubjectBasis) -> Option<PremiseBasisWire> {
    Some(match basis {
        SubjectBasis::Declared(agent) => PremiseBasisWire::Declared {
            agent: match agent {
                DeclaredAgent::Creator => DeclaredAgentView::Creator,
                DeclaredAgent::SegmentCreator => DeclaredAgentView::SegmentCreator,
                DeclaredAgent::Audience => DeclaredAgentView::Audience,
                DeclaredAgent::AudienceGroup => DeclaredAgentView::AudienceGroup,
                DeclaredAgent::Organization => DeclaredAgentView::Organization,
                DeclaredAgent::Source => DeclaredAgentView::Source,
            },
        },
        SubjectBasis::Composer(label) => PremiseBasisWire::Composer {
            label: label.map(|label| match label {
                ReferenceLabel::Speaker => ReferenceLabelView::Speaker,
                ReferenceLabel::Addressee => ReferenceLabelView::Addressee,
                ReferenceLabel::Reader => ReferenceLabelView::Reader,
                ReferenceLabel::SpeakerGroup => ReferenceLabelView::SpeakerGroup,
                ReferenceLabel::Narrator => ReferenceLabelView::Narrator,
                ReferenceLabel::Named => ReferenceLabelView::Named,
                ReferenceLabel::ProForm => ReferenceLabelView::ProForm,
                ReferenceLabel::Described => ReferenceLabelView::Described,
            }),
        },
        SubjectBasis::Unrecorded => PremiseBasisWire::Unrecorded,
        SubjectBasis::Unresolved => return None,
    })
}

#[cfg(test)]
#[path = "resident_exact_recall_premise_tests.rs"]
mod tests;

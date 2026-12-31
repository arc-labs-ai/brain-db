//! Whether a passage recall's evidence holds the cue's premise.
//!
//! The premise is what the cue presupposes about stored things, as the
//! recall's slots parse it: the entities it names, which of them hold what it
//! asks (the subject role), the things it puts beside them, and the relation
//! it asks. The cue's other words are never premise elements: a word the
//! slots do not place names nothing the check can look up.
//!
//! - The holders are the named entities in the subject role: by the asked
//!   relation's operand directions, else the possessors among them: the
//!   operands the space stores holding another bound operand
//!   ([`SubjectOperand::holds`](crate::plan::recall::SubjectOperand::holds)). The named entities outside that role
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
//! - A thing beside the holders is a named thing the asked relation cannot
//!   reach: no stored claim of the relation holds it at either end, and the
//!   relation's stored claims hold no entity opposite a bound operand, so no
//!   named entity can be the relation's other end ("When does Acme's
//!   warehouse open?" over "the warehouse opens at 6 am"). The premise
//!   presupposes each such thing linked to a holder, by a claim of any
//!   relation: a live claim with a holder at one end and the thing at the
//!   other, its subject either one, bears on the thing's premise ("Acme
//!   operates the warehouse", "the warehouse belongs to Acme"). Another
//!   subject's live claim about a holder, the subject of a beside thing's
//!   recorded kind or of none, is another holder of what the thing is
//!   presupposed to hold: without support the premise is unknown, found
//!   that subject, and contradicted only when the claim's relation is
//!   declared to hold for one subject per object.
//! - A bearing claim is ended by a bearing claim of its kind and the
//!   opposite polarity on the same element that holds from a later instant:
//!   the later one is what holds. An ended claim neither supports nor denies.
//!   For a bound property, opposite claims about distinct comparable values
//!   can stand together.
//! - Contested: an affirming and a denying bearing claim of one kind on one
//!   element (a holder, or a presupposed named entity) that nothing ends.
//!   Every memory holding one of them is a contested memory.
//! - Otherwise a holder's affirming bearing claim supports the premise. A
//!   mention binds nobody: naming a holder in a memory is no claim of the
//!   holder's. When the strongest answering memory supports it, nothing
//!   contradicts it.
//! - The guarantee, over any stored claims: a holder's premise is
//!   contradicted if and only if a stored claim excludes the holder — the
//!   holder's own denial outnumbering its support, a holder's single-valued
//!   property holding another value, or another subject's actual claim of a
//!   relation the schema declares to hold for one subject per object (a
//!   relation type of cardinality one-to-one or one-to-many) about the
//!   premise's thing. Otherwise, without the holder's support, the premise is
//!   unknown with every other subject holding a bearing claim found — of the
//!   asked relation, about the premise's thing when it has one, of a holder's
//!   recorded kind or of none — or without evidence when there is none.
//!   Absence of the holder's claims, however many memories others fill, is
//!   never a contradiction.
//! - A premise the slots give nothing to check by is not judged: no named
//!   entity; a holder with neither an asked relation nor a thing; or one
//!   presupposed named entity, no asked relation, that the memories read
//!   hold as the subject of a claim — a holder whose asked thing the cue does
//!   not place (`Ines's scanner`).
//!
//! Whom a claim binds, and how:
//! - A claim is evidence only when its subject is an entity bound by a
//!   declared resolution (the source context names the agent: "I" by
//!   Alice), a composer resolution (model-derived: a name, a description, a
//!   pro-form the composer resolved), or a claim no assertion of the memory
//!   records a reference for. The verdict lists each claim it rests on with
//!   that basis, so a caller can require `declared`.
//! - A fact whose subject no reference resolved ("she started warfarin",
//!   nothing naming her) is never evidence. When the memories read hold
//!   such a fact bearing on the premise and nothing bound decides it, the
//!   premise is unknown, not without evidence.
//! - A claim whose subject is an unresolved reference is such a fact: found
//!   but not known. Its subject is an Open entity (created from a name or
//!   description nothing matched) that the cue's subjects do not decide
//!   ([`crate::plan::recall::NamedEntity`]): an Open entity the cue reaches
//!   through a key exactly one entity holds is asked like a Confirmed one,
//!   and its claims are evidence. An unresolved subject's claim never
//!   supports, contradicts or contests a premise, its subject is never found
//!   or a possessor's rival, and a cue naming only unresolved entities asks
//!   about no entity, so its premise is not judged.
//! - A fact the write gate refused for its subject stays on its memory's
//!   receipt by its relation and its subject's words alone. It bears on a
//!   premise whose relation the cue binds to it, whatever things the
//!   premise names, so with nothing bound deciding the premise it is
//!   unknown, never without evidence. A cue that binds no relation of the
//!   refusal finds nothing in it.
//! - "No evidence" needs memories whose extraction ended: when a memory read
//!   ranking above every settled one is pending, failed or unreadable, or no
//!   memory read is settled, the premise is unknown.
//! - Values are compared as typed values: an entity by id, a quantity by
//!   number. A holder's single-valued property (one value at a time) holding
//!   another entity or number than the cue places contradicts the premise by
//!   value. A literal is never compared by its words.
//!
//! A possession is an operand the space stores holding another bound
//! operand, the thing, whatever words, word order or relation the cue asks
//! with (`Bob's infusion pump`, `la bomba de Bob`); it is judged against every live claim of the space about the
//! thing, read up to [`THING_CLAIM_READS`]. A claim holds the thing for its
//! subject when the thing is the value of a property of that subject (`Ana
//! · devices · pump`), a current `brain:holds` claim, or a relation the
//! schema declares to hold for one subject per object; a claim of any other
//! relation (cleaning, repairing, writing about the thing) relates its
//! subject to the thing without holding it. Only entities of the
//! possessor's recorded kind are its rivals: a manual whose subject matter
//! is the pump holds no one's device.
//! - A holding is many-valued unless the schema declares otherwise: a rival
//!   holding the thing never excludes the possessor. When the possessor
//!   holds nothing of it and the judgement found no support, the premise is
//!   unknown, found the rivals.
//! - A rival holding the thing under a relation the schema declares to hold
//!   for one subject per object contradicts the premise, found that rival,
//!   unless the possessor holds the thing too.
//! - The possessor holding the thing, or a supported or contradicted
//!   judgement, leaves the judgement as it is. A contested judgement stays
//!   contested.

use brain_core::nodes::{DeclaredAgent, ReferenceLabel};
use brain_core::{ClaimModality, EntityId, MemoryId, PredicateId, StatementId};
use std::cell::RefCell;

use brain_metadata::attribution::{
    ClaimBinding, ClaimValue as Value, ExtractionState, HoldingClaim, MemoryEvidence, Quantity,
    SubjectBasis, UnresolvedRelation,
};
use brain_metadata::entity::ops::entity_identity_get;
use brain_metadata::schema::predicate::{files_property, predicate_get, predicate_surface};
use brain_metadata::sets::HoldsPredicate;
use brain_metadata::{
    declared_vocabulary, DeclScope, DeclaredVocabulary, EntityStanding, RowScope,
};
use brain_protocol::ops::assertion_read::{DeclaredAgentView, ReferenceLabelView};
use brain_protocol::ops::memory::{
    PremiseBasisWire, PremiseClaimWire, PremiseContradictionWire, PremiseExtractionWire,
    PremiseMemoryWire, PremiseStateWire, PremiseUnknownWire, PremiseWire,
};
use redb::ReadTransaction;

use crate::plan::recall::{
    NamedEntity, Reach, RecallSlots, SpelledRelation, StoredValue, TraversalDirection,
};

#[path = "resident_exact_recall_premise_required.rs"]
mod required;
pub use required::{PremiseUncertainty, PremiseWitness, RequiredPremiseVerdict, RequiredPremises};

/// How many of the strongest answering memories the judgement reads.
pub const PREMISE_HITS: usize = 3;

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
    /// Another subject, and no holder, holds the premise's thing under a
    /// relation the schema declares to hold for one subject per object.
    OtherSubject,
    /// A holder's single-valued property holds another value than the cue
    /// places.
    Value,
    /// The holders' own claims deny the premise in more memories than
    /// support it.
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
    /// No holder holds a claim bearing on the premise and other subjects do,
    /// under no relation that excludes the holder.
    OtherHolder,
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
    /// number ("20" in "Is Neria's dose 20 mg?").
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

    /// The most answering memories a judgement of this premise reads: the
    /// strongest [`PREMISE_HITS`] and one more for each further named entity.
    #[must_use]
    pub fn memories_wanted(&self) -> usize {
        PREMISE_HITS + self.asked.len().saturating_sub(1)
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

    /// Whether a claim of `predicate` holds for at most one subject per
    /// object, as the schema declares it.
    fn one_subject_per_object(&self, predicate: PredicateId) -> bool;

    /// The coarse kind the space records for `entity` (a person, a place),
    /// when it records one.
    fn kind(&self, entity: EntityId) -> Option<String>;

    /// Whether `entity`'s identity is known: `Confirmed`, or `Open` when it
    /// was created from a name or description nothing matched and has not
    /// been resolved into the entity it refers to.
    fn standing(&self, entity: EntityId) -> EntityStanding;

    /// Whether the cue's subjects decide `entity`: it is one of the
    /// premise's asked entities ([`PremiseCue`]).
    fn asked(&self, entity: EntityId) -> bool;

    /// Whether `entity`'s claims may decide the premise: it is asked, or it
    /// is Confirmed. Any other Open entity, reached only as a claim's subject,
    /// is an unresolved reference: its claims are facts whose subject no
    /// reference resolved yet.
    fn known(&self, entity: EntityId) -> bool {
        self.asked(entity) || NamedEntity::new(entity, self.standing(entity)).decides(Reach::NoKey)
    }

    /// The space's live claims whose object is `thing`, at most `limit`.
    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim>;

    /// The space's current `brain:holds` claims whose object is `thing`,
    /// with the memories citing each, reading at most `limit` rows.
    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim>;
}

/// The premise lexicon of a cue over one read transaction of the space
/// `scope`, with holdings in force at `read_at`. A read fault reads as nothing
/// recorded: no spelling, no property, no exclusive relation, no kind, no
/// claim, no holding, and an entity whose identity is not known. Each
/// predicate's exclusivity and each namespace's declared vocabulary are read
/// once per lexicon.
pub struct StoredLexicon<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    cue: &'a str,
    premise: &'a PremiseCue,
    read: &'a super::ResidentRecallRead<'a>,
    exclusive: RefCell<Vec<(PredicateId, bool)>>,
    vocabularies: RefCell<Vec<(String, Option<DeclaredVocabulary>)>>,
}

impl<'a> StoredLexicon<'a> {
    /// The lexicon of the cue `cue`, whose premise is `premise`.
    #[must_use]
    pub fn new(
        read: &'a super::ResidentRecallRead<'a>,
        cue: &'a str,
        premise: &'a PremiseCue,
    ) -> Self {
        Self {
            txn: read.transaction(),
            scope: read.scope(),
            cue,
            premise,
            read,
            exclusive: RefCell::new(Vec::new()),
            vocabularies: RefCell::new(Vec::new()),
        }
    }

    /// Whether the vocabulary the space resolves for the predicate `predicate`
    /// declares it to hold for one subject per object.
    fn declares_one_subject_per_object(&self, predicate: PredicateId) -> bool {
        let Ok(Some(row)) = predicate_get(self.txn, predicate) else {
            return false;
        };
        let mut vocabularies = self.vocabularies.borrow_mut();
        let at = match vocabularies
            .iter()
            .position(|(namespace, _)| *namespace == row.namespace)
        {
            Some(at) => at,
            None => {
                let scope = DeclScope::space(&row.namespace, self.scope.space_id_bytes);
                let vocabulary = declared_vocabulary(self.txn, scope).ok().flatten();
                vocabularies.push((row.namespace.clone(), vocabulary));
                vocabularies.len() - 1
            }
        };
        vocabularies[at]
            .1
            .as_ref()
            .is_some_and(|vocabulary| vocabulary.one_subject_per_object(&row.name))
    }
}

impl super::ResidentRecallRead<'_> {
    /// A premise over a required proof reads the same admitted claim and source images.
    pub fn required_premise(
        &self,
        claim: brain_metadata::VersionId,
        source: brain_metadata::VersionId,
        budget: &mut impl brain_metadata::query_access::ReadBudget,
    ) -> Result<
        Option<brain_metadata::query_access::VisibleClaim>,
        crate::executor::RequiredResidentReadError,
    > {
        let Some(row) = self.reopen_source(source, budget)? else {
            return Ok(None);
        };
        self.reopen_claim(claim, Some(row.memory_id()), budget)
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

    fn one_subject_per_object(&self, predicate: PredicateId) -> bool {
        if let Some((_, exclusive)) = self
            .exclusive
            .borrow()
            .iter()
            .find(|(seen, _)| *seen == predicate)
        {
            return *exclusive;
        }
        let exclusive = self.declares_one_subject_per_object(predicate);
        self.exclusive.borrow_mut().push((predicate, exclusive));
        exclusive
    }

    fn kind(&self, entity: EntityId) -> Option<String> {
        entity_identity_get(self.txn, entity)
            .ok()
            .flatten()
            .and_then(|row| row.kind)
    }

    fn standing(&self, entity: EntityId) -> EntityStanding {
        entity_identity_get(self.txn, entity)
            .ok()
            .flatten()
            .map_or(EntityStanding::Open, |row| row.standing())
    }

    fn asked(&self, entity: EntityId) -> bool {
        self.premise.asked.contains(&entity)
    }

    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim> {
        let mut budget = self.read.cursor_budget(limit, usize::MAX);
        self.read
            .scoped()
            .claims_about(thing, None, &mut budget)
            .map(|claims| {
                claims
                    .into_iter()
                    .filter_map(|claim| Claim::of(claim, SubjectBasis::Unrecorded))
                    .collect()
            })
            .unwrap_or_default()
    }

    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim> {
        let Ok(Some(holds)) = HoldsPredicate::resolve(self.txn) else {
            return Vec::new();
        };
        let mut budget = self.read.cursor_budget(limit, usize::MAX);
        self.read
            .scoped()
            .holdings(thing, holds, &mut budget)
            .unwrap_or_default()
    }
}

/// A live claim whose subject is a bound entity: its statement, its
/// subject and how that subject was decided, its predicate, the entity it is
/// about when its value is one, its typed value, whether its predicate holds
/// one value at a time, whether it holds for one subject per object, whether
/// it denies what it states, its modality, and the instant it holds from.
#[derive(Clone, Debug, PartialEq)]
pub struct Claim {
    statement: StatementId,
    subject: EntityId,
    basis: SubjectBasis,
    predicate: PredicateId,
    object: Option<EntityId>,
    value: Value,
    single: bool,
    exclusive: bool,
    denied: bool,
    modality: ClaimModality,
    since: Option<u64>,
}

impl Claim {
    /// The claim `binding` makes about its subject, decided on `basis`;
    /// `None` when it binds no entity or its subject's reference is
    /// unresolved.
    fn of(binding: ClaimBinding, basis: SubjectBasis) -> Option<Self> {
        if !basis.binds() {
            return None;
        }
        Some(Self {
            statement: binding.statement(),
            subject: binding.bound_entity()?,
            basis,
            predicate: binding.relation(),
            object: binding.value().entity(),
            single: false,
            exclusive: false,
            denied: binding.denied(),
            modality: binding.modality(),
            since: binding.since(),
            value: binding.into_value(),
        })
    }
}

/// A fact of a memory whose subject no reference resolved: the relation it
/// states when the premise can name it, and what it is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Unresolved {
    /// The fact's declared predicate; `None` for an open one.
    predicate: Option<PredicateId>,
    /// Whether the cue spells the fact's open predicate.
    spelled: bool,
    about: UnresolvedAbout,
}

/// What an unresolved fact is about.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum UnresolvedAbout {
    /// A stored fact: the entity its object names, when it names one.
    Stored(Option<EntityId>),
    /// A fact the write gate refused for its subject: only its relation is
    /// on record, so it bears on any premise of that relation.
    Refused,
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
    /// value at a time or one subject per object, and the open predicates
    /// the cue spells.
    fn read(read: EvidenceRead, lexicon: &impl PremiseLexicon) -> Self {
        let mut held = match read {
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
        let mut open: Vec<Unresolved> = Vec::new();
        let mut declared: Vec<(PredicateId, bool, bool)> = Vec::new();
        for binding in held.take_claims() {
            let basis = held.basis(binding.statement());
            let Some(mut claim) = Claim::of(binding, basis) else {
                continue;
            };
            if !lexicon.known(claim.subject) {
                open.push(Unresolved {
                    predicate: Some(claim.predicate),
                    spelled: false,
                    about: UnresolvedAbout::Stored(claim.object),
                });
                continue;
            }
            (claim.single, claim.exclusive) =
                match declared.iter().find(|(seen, ..)| *seen == claim.predicate) {
                    Some((_, single, exclusive)) => (*single, *exclusive),
                    None => {
                        let single = lexicon.files_property(claim.predicate);
                        let exclusive = lexicon.one_subject_per_object(claim.predicate);
                        declared.push((claim.predicate, single, exclusive));
                        (single, exclusive)
                    }
                };
            if !claims.contains(&claim) {
                claims.push(claim);
            }
        }
        let unresolved = held
            .unresolved()
            .iter()
            .map(|fact| {
                let about = if fact.is_refused() {
                    UnresolvedAbout::Refused
                } else {
                    UnresolvedAbout::Stored(fact.object())
                };
                match fact.relation() {
                    UnresolvedRelation::Declared(predicate) => Unresolved {
                        predicate: Some(*predicate),
                        spelled: false,
                        about,
                    },
                    UnresolvedRelation::Open(name) => Unresolved {
                        predicate: None,
                        spelled: lexicon.spells(name),
                        about,
                    },
                }
            })
            .chain(open)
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
struct Bearing<'a> {
    element: EntityId,
    memory: usize,
    claim: usize,
    denied: bool,
    actual: bool,
    since: Option<u64>,
    property: Option<&'a Claim>,
}

impl Bearing<'_> {
    /// Whether `other` denies the same proposition that this bearing affirms,
    /// or affirms the same proposition that this bearing denies.
    fn opposes(&self, other: &Self) -> bool {
        self.same_element_and_kind(other)
            && other.denied != self.denied
            && !matches!((self.property, other.property), (Some(left), Some(right))
                if left.predicate != right.predicate)
            && !self.distinct_property_value(other)
    }

    fn same_element_and_kind(&self, other: &Self) -> bool {
        self.element == other.element && self.actual == other.actual
    }

    fn distinct_property_value(&self, other: &Self) -> bool {
        matches!((self.property, other.property), (Some(left), Some(right))
            if left.predicate == right.predicate
                && !matches!(left.value, Value::None)
                && !matches!(right.value, Value::None)
                && left.value != right.value)
    }
}

/// The actual bearing claims of a premise, sorted by what ends what.
#[derive(Default)]
struct Bearings<'a>(Vec<Bearing<'a>>);

impl<'a> Bearings<'a> {
    fn add(&mut self, element: EntityId, location: (usize, usize), claim: &Claim) {
        self.record(element, location, claim, None);
    }

    fn add_holder(&mut self, location: (usize, usize), claim: &'a Claim, relation_bound: bool) {
        let property = (claim.single && relation_bound).then_some(claim);
        self.record(claim.subject, location, claim, property);
    }

    fn record(
        &mut self,
        element: EntityId,
        (memory, at): (usize, usize),
        claim: &Claim,
        property: Option<&'a Claim>,
    ) {
        self.0.push(Bearing {
            element,
            memory,
            claim: at,
            denied: claim.denied,
            actual: claim.modality.is_actual(),
            since: claim.since,
            property,
        });
    }

    /// The bearings no later bearing of the opposite polarity on the same
    /// element ends.
    fn standing(&self) -> Vec<Bearing<'a>> {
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
fn contest(standing: &[Bearing<'_>], order: &[EntityId]) -> (Vec<EntityId>, Vec<usize>) {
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

/// An entity a live claim of the space ties to a possessed thing: whether
/// some claim holds the thing — as the value of one of its properties, as a
/// current holding, or under a relation held for one subject per object —
/// whether one such claim excludes every other holder, and the kind the
/// space records for it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Tie {
    entity: EntityId,
    holds: bool,
    exclusive: bool,
    kind: Option<String>,
}

/// A thing the cue presupposes is its possessor's: a bound operand the space
/// stores the possessor holding, with the kind the space records for the
/// possessor and the entities the space's affirming, non-pending claims
/// about the thing tie to it.
#[derive(Clone, Debug, Eq, PartialEq)]
struct Possession {
    possessor: EntityId,
    kind: Option<String>,
    thing: EntityId,
    ties: Vec<Tie>,
}

/// The entities of a possessor's kind holding its possessed thing instead
/// of it: those holding it under a relation held for one subject per object,
/// which exclude the possessor, and those whose holding leaves room for the
/// possessor's.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Rivals {
    excluding: Vec<EntityId>,
    holding: Vec<EntityId>,
}

impl Possession {
    /// The possessions the slots place, in cue order, read through
    /// `lexicon`.
    fn of(slots: &RecallSlots, lexicon: &impl PremiseLexicon) -> Vec<Self> {
        let operands = slots.subjects();
        let mut possessions: Vec<Self> = Vec::new();
        for possessor in operands.iter().filter(|operand| operand.is_possessor()) {
            let Some(owner) = possessor.entity().resolved() else {
                continue;
            };
            for thing in possessor.holds() {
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
    /// affirming, non-pending holdings no such claim ties. An actual claim
    /// of a relation `lexicon` declares to hold for one subject per object
    /// holds the thing exclusively.
    fn ties(thing: EntityId, lexicon: &impl PremiseLexicon) -> Vec<Tie> {
        let mut ties: Vec<Tie> = Vec::new();
        for claim in lexicon.claims_about(thing, THING_CLAIM_READS) {
            if claim.subject == thing
                || claim.denied
                || !may_bear(&claim)
                || !lexicon.known(claim.subject)
            {
                continue;
            }
            let exclusive =
                claim.modality.is_actual() && lexicon.one_subject_per_object(claim.predicate);
            let holds = exclusive || lexicon.files_property(claim.predicate);
            match ties.iter_mut().find(|tie| tie.entity == claim.subject) {
                Some(tie) => {
                    tie.holds |= holds;
                    tie.exclusive |= exclusive;
                }
                None => ties.push(Tie {
                    entity: claim.subject,
                    holds,
                    exclusive,
                    kind: lexicon.kind(claim.subject),
                }),
            }
        }
        for holding in lexicon.holdings(thing, THING_CLAIM_READS) {
            if holding.holder == thing
                || holding.denied
                || holding.modality.is_pending()
                || !lexicon.known(holding.holder)
            {
                continue;
            }
            match ties.iter_mut().find(|tie| tie.entity == holding.holder) {
                Some(tie) => tie.holds = true,
                None => ties.push(Tie {
                    entity: holding.holder,
                    holds: true,
                    exclusive: false,
                    kind: lexicon.kind(holding.holder),
                }),
            }
        }
        ties
    }

    /// The other entities of the possessor's recorded kind holding the
    /// thing; none when the possessor holds it.
    fn rivals(&self) -> Rivals {
        let mut rivals = Rivals::default();
        if self
            .ties
            .iter()
            .any(|tie| tie.entity == self.possessor && tie.holds)
        {
            return rivals;
        }
        for tie in self.ties.iter().filter(|tie| {
            tie.holds && tie.entity != self.possessor && tie.kind.is_some() && tie.kind == self.kind
        }) {
            if tie.exclusive {
                rivals.excluding.push(tie.entity);
            } else {
                rivals.holding.push(tie.entity);
            }
        }
        rivals
    }
}

/// The kinds the space records for a premise's holders and for the subjects
/// of the claims read.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Kinds(Vec<(EntityId, Option<String>)>);

impl Kinds {
    /// The kinds `lexicon` records for `entities`, each once.
    fn of(entities: impl IntoIterator<Item = EntityId>, lexicon: &impl PremiseLexicon) -> Self {
        let mut kinds: Vec<(EntityId, Option<String>)> = Vec::new();
        for entity in entities {
            if !kinds.iter().any(|(seen, _)| *seen == entity) {
                kinds.push((entity, lexicon.kind(entity)));
            }
        }
        Self(kinds)
    }

    fn kind(&self, entity: EntityId) -> Option<&str> {
        self.0
            .iter()
            .find(|(seen, _)| *seen == entity)
            .and_then(|(_, kind)| kind.as_deref())
    }

    /// Whether `other` may hold what one of `holders` is asked about: the
    /// space records no kind for one of them, or the same kind for both.
    fn rival(&self, holders: &[EntityId], other: EntityId) -> bool {
        let other = self.kind(other);
        holders
            .iter()
            .any(|holder| match (self.kind(*holder), other) {
                (Some(holder), Some(other)) => holder == other,
                _ => true,
            })
    }
}

/// The checkable elements of a premise: where it places its named entities,
/// the relation it asks, the things beside its holders the relation cannot
/// reach, the things it presupposes are their possessors' and the kinds of
/// its holders and of the subjects read.
struct Elements {
    placement: Placement,
    relation: Vec<PredicateId>,
    beside: Vec<EntityId>,
    possessions: Vec<Possession>,
    kinds: Kinds,
}

impl Elements {
    /// The elements of `cue`, whose slots are `slots`, against `evidence`.
    /// `lexicon` gives where the cue spells a predicate the evidence holds,
    /// read when the cue's relation did not resolve, the space's claims about
    /// each possessed thing, and the kinds of the holders and of the
    /// evidence's subjects.
    fn of(
        cue: &PremiseCue,
        slots: &RecallSlots,
        lexicon: &impl PremiseLexicon,
        evidence: &[Evidence],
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
        let beside = match &placement {
            Placement::Held { things, .. } => beside(slots, things),
            Placement::Presupposed(_) => Vec::new(),
        };
        let kinds = match &placement {
            Placement::Held { holders, .. } => Kinds::of(
                holders.iter().chain(&beside).copied().chain(
                    evidence
                        .iter()
                        .take(PREMISE_HITS)
                        .flat_map(|evidence| &evidence.claims)
                        .map(|claim| claim.subject),
                ),
                lexicon,
            ),
            Placement::Presupposed(_) => Kinds::default(),
        };
        Self {
            placement,
            relation,
            beside,
            possessions: Possession::of(slots, lexicon),
            kinds,
        }
    }

    /// `judged` as the premise's possessions leave it. A rival holding a
    /// possessed thing exclusively contradicts it, found those rivals; other
    /// rivals turn a judgement without support into unknown, found beside
    /// the other holders it found. A supported, contradicted or contested
    /// judgement stays as it is.
    fn possessed(&self, judged: Judged) -> Judged {
        if judged.state == PremiseState::Contested {
            return judged;
        }
        let mut rivals = Rivals::default();
        for found in self.possessions.iter().map(Possession::rivals) {
            for (into, from) in [
                (&mut rivals.excluding, found.excluding),
                (&mut rivals.holding, found.holding),
            ] {
                for rival in from {
                    if !into.contains(&rival) {
                        into.push(rival);
                    }
                }
            }
        }
        if !rivals.excluding.is_empty() {
            return Judged::found(
                PremiseState::Contradicted(Contradiction::OtherSubject),
                rivals.excluding,
            );
        }
        if rivals.holding.is_empty() {
            return judged;
        }
        match judged.state {
            PremiseState::NoEvidence => {
                Judged::found(PremiseState::Unknown(Unknown::OtherHolder), rivals.holding)
            }
            PremiseState::Unknown(Unknown::OtherHolder) => {
                let mut found = judged.found;
                for rival in rivals.holding {
                    if !found.contains(&rival) {
                        found.push(rival);
                    }
                }
                Judged { found, ..judged }
            }
            _ => judged,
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
    /// the cue spells its open predicate. A refused fact is of the asked
    /// relation only when the cue binds its relation that way.
    fn of_unresolved_relation(&self, fact: &Unresolved) -> bool {
        let binds = fact.spelled
            || fact
                .predicate
                .is_some_and(|predicate| self.relation.contains(&predicate));
        match fact.about {
            UnresolvedAbout::Stored(_) => self.relation.is_empty() || binds,
            UnresolvedAbout::Refused => binds,
        }
    }

    /// Whether the unresolved fact `fact` bears on a premise about the named
    /// entities `named`: of the asked relation, and about one of them unless
    /// it is refused, when what it is about is not on record.
    fn bears_unresolved_on(&self, fact: &Unresolved, named: &[EntityId]) -> bool {
        self.of_unresolved_relation(fact)
            && match fact.about {
                UnresolvedAbout::Stored(object) => {
                    object.is_some_and(|object| named.contains(&object))
                }
                UnresolvedAbout::Refused => true,
            }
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

    /// The thing beside the holders `claim` links to a holder, of any
    /// relation, whichever of the two is its subject; `None` when it links
    /// none.
    fn links(&self, claim: &Claim) -> Option<EntityId> {
        let object = claim.object.filter(|object| *object != claim.subject)?;
        let beside = &self.elements.beside;
        if self.holders.contains(&claim.subject) && beside.contains(&object) {
            Some(object)
        } else if beside.contains(&claim.subject) && self.holders.contains(&object) {
            Some(claim.subject)
        } else {
            None
        }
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
            _ => false,
        }
    }

    /// Whether the unresolved fact `fact` bears on the premise: of the asked
    /// relation, and about one of its things when it has any.
    fn bears_unresolved(&self, fact: &Unresolved) -> bool {
        if self.things.is_empty() {
            self.elements.of_unresolved_relation(fact)
        } else {
            self.elements.bears_unresolved_on(fact, self.things)
        }
    }

    /// Whether `claim` is a thing's own claim of the asked relation: the
    /// thing the premise puts beside its holders acts or is described.
    fn of_thing(&self, claim: &Claim) -> bool {
        self.things.contains(&claim.subject) && self.elements.of_relation(claim)
    }

    /// Whether `claim` is another subject's claim about a holder that may
    /// stand where a thing beside the holders is presupposed: its subject is
    /// no named entity, of a beside thing's recorded kind or of none, and
    /// its object is a holder.
    fn other_link(&self, claim: &Claim, asked: &[EntityId]) -> bool {
        !self.elements.beside.is_empty()
            && !asked.contains(&claim.subject)
            && claim
                .object
                .is_some_and(|object| self.holders.contains(&object))
            && self
                .elements
                .kinds
                .rival(&self.elements.beside, claim.subject)
    }

    /// Whether another subject's linking `claim` excludes every thing beside
    /// the holders: an actual claim of a relation held for one subject per
    /// object, about a holder.
    fn excludes_beside(claim: &Claim) -> bool {
        claim.exclusive && claim.modality.is_actual()
    }

    /// Whether another subject's bearing `claim` excludes every holder: an
    /// actual claim of a relation held for one subject per object, about one
    /// of the premise's things.
    fn excludes(&self, claim: &Claim) -> bool {
        claim.exclusive
            && claim.modality.is_actual()
            && claim
                .object
                .is_some_and(|object| self.things.contains(&object))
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
}

impl PremiseCheck {
    pub fn of_required(
        asked: Vec<EntityId>,
        state: PremiseState,
        witnesses: impl IntoIterator<Item = super::PremiseWitness>,
    ) -> Self {
        let mut found = Vec::new();
        let mut contested = Vec::new();
        let mut claims = Vec::new();
        let mut memories = Vec::new();
        for witness in witnesses {
            let coordinate = witness.coordinate();
            let Some(source) = coordinate.source() else {
                continue;
            };
            let memory = MemoryId::from_be_bytes(source.id);
            let subject = witness.subject();
            if state != PremiseState::Contradicted(Contradiction::Denied) {
                for entity in std::iter::once(subject).chain(witness.object_entity()) {
                    if !found.contains(&entity) {
                        found.push(entity);
                    }
                }
            }
            if state == PremiseState::Contested && !contested.contains(&memory) {
                contested.push(memory);
            }
            claims.push(PremiseClaim {
                statement: StatementId::from_bytes(coordinate.row().id),
                memory,
                subject,
                basis: witness.basis(),
            });
            if !memories
                .iter()
                .any(|row: &PremiseMemory| row.memory == memory)
            {
                memories.push(PremiseMemory {
                    memory,
                    extraction: Extraction::Settled,
                    unresolved: 0,
                });
            }
        }
        Self {
            state,
            asked,
            found,
            contested,
            claims,
            memories,
        }
    }

    #[must_use]
    pub const fn state(&self) -> PremiseState {
        self.state
    }

    /// The entities the cue names.
    #[must_use]
    pub fn asked(&self) -> &[EntityId] {
        &self.asked
    }

    /// The holders holding the supporting evidence, and the things beside
    /// them a supporting link names, when supported; the other
    /// subjects holding the premise's thing when contradicted by them, and
    /// none when the holders' own claims deny it; the elements both affirmed
    /// and denied when contested; the other subjects holding what the cue
    /// asks when unknown for that reason.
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
    /// decided; empty when it has no evidence or is unknown, except the
    /// other subjects' claims when unknown for that reason.
    #[must_use]
    pub fn claims(&self) -> &[PremiseClaim] {
        &self.claims
    }

    /// Each memory the judgement read, strongest first.
    #[must_use]
    pub fn memories(&self) -> &[PremiseMemory] {
        &self.memories
    }

    /// Whether a memory judged at `confidence` answers the cue, as
    /// [`Self::of_slots`] reads it.
    #[must_use]
    pub fn answers(confidence: f32) -> bool {
        confidence >= ANSWERS_CUE
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` against
    /// the strongest of `hits` that answer it, given in rank order with their
    /// confidence; `claims` reads the live claims a hit is evidence for.
    /// `lexicon` gives where the cue spells a predicate, read when the cue's
    /// relation did not resolve, which claims hold a property value and the
    /// entities' kinds. `None` when the premise gives nothing to check by.
    ///
    /// - "Which drug did Bob receive?", Alice's claims of receiving a drug in
    ///   every answering memory, none of Bob's → unknown, found Alice.
    /// - "Is Dr. Lee the primary physician of Bob?", Dr. Kim's claim of a
    ///   relation the schema declares one physician per patient → contradicted,
    ///   found Dr. Kim.
    /// - "Did Bob stop warfarin?", Bob's "I never stopped warfarin" →
    ///   contradicted by denial.
    /// - "On what date was Yara's child born?", the answering memories
    ///   holding claims of a firstborn only → not judged: the slots name no
    ///   thing and no relation.
    /// - "How did I build the routes?", "I never wrote the routes" and "I
    ///   implemented the routes" on one day → contested, found the routes.
    /// - "How did I integrate the login module?", only "I'm trying to
    ///   integrate the login module" held → no evidence.
    /// - "What firmware does Bob's infusion pump run?", Ward 3 holding the
    ///   pump as one of its devices and Bob holding no claim about it →
    ///   unknown, found Ward 3; held under a relation the schema declares one
    ///   holder per pump → contradicted, found Ward 3.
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
        let elements = Elements::of(cue, slots, lexicon, &evidence);
        evidence.extend(answering.take(elements.memories_read().saturating_sub(PREMISE_HITS)));
        Self::judge(cue, &elements, &evidence)
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` when the
    /// recall found no memory that answers it. `claims` gives the live claims
    /// each of the strongest ranked candidates holds, in rank order before
    /// the cutoff; it is read only when the cue names a resolved entity.
    /// `None` when the premise gives nothing to check by.
    ///
    /// - "Did Bob receive warfarin?", Alice's claims of receiving warfarin in
    ///   the candidates → unknown, found Alice.
    /// - "What did Bob bake?", the same candidates → not judged.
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
        let elements = Elements::of(cue, slots, lexicon, &evidence);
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
                        elements.bears_unresolved_on(fact, named)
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
        let rests_on = match state {
            PremiseState::NoEvidence => false,
            PremiseState::Unknown(why) => why == Unknown::OtherHolder,
            _ => true,
        };
        let claims = match rests_on {
            false => Vec::new(),
            true => judged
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
            found: if rests_on { judged.found } else { Vec::new() },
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
    /// holder's own claims bear on it, and a link of any relation between a
    /// holder and a thing beside it bears on that thing; a thing's own claim
    /// binds no holder.
    /// A holder's denial outnumbering its support contradicts it, and a
    /// holder's single-valued property holding another value contradicts it
    /// by value when nothing of the holder's supports it. Another subject's
    /// bearing claims contradict it only through a relation held for one
    /// subject per object; otherwise they leave it unknown, found those
    /// subjects.
    fn judge_held(cue: &PremiseCue, premise: &HeldPremise<'_>, evidence: &[Evidence]) -> Judged {
        let mut bearings = Bearings::default();
        let mut others = Holdings::default();
        let mut excluding = Holdings::default();
        let mut other_values: Vec<(usize, usize)> = Vec::new();
        for (memory, evidence) in evidence.iter().take(PREMISE_HITS).enumerate() {
            for (at, claim) in evidence.claims.iter().enumerate() {
                let subject = claim.subject;
                if let Some(thing) = premise.links(claim) {
                    if may_bear(claim) {
                        bearings.add(thing, (memory, at), claim);
                    }
                } else if premise.holders.contains(&subject) {
                    if may_bear(claim) && premise.bears(claim) {
                        bearings.add_holder(
                            (memory, at),
                            claim,
                            !premise.elements.relation.is_empty(),
                        );
                    } else if may_bear(claim)
                        && claim.modality.is_actual()
                        && !claim.denied
                        && premise.holds_other_value(claim)
                    {
                        other_values.push((memory, at));
                    }
                } else if may_bear(claim) && !claim.denied && premise.other_link(claim, &cue.asked)
                {
                    if HeldPremise::excludes_beside(claim) {
                        excluding.add(subject, (memory, at));
                    }
                    others.add(subject, (memory, at));
                } else if !premise.of_thing(claim)
                    && !cue.asked.contains(&subject)
                    && may_bear(claim)
                    && !claim.denied
                    && premise.bears(claim)
                    && premise.elements.kinds.rival(premise.holders, subject)
                {
                    if premise.excludes(claim) {
                        excluding.add(subject, (memory, at));
                    }
                    others.add(subject, (memory, at));
                }
            }
        }
        let standing = bearings.standing();
        let elements: Vec<EntityId> = premise
            .holders
            .iter()
            .chain(&premise.elements.beside)
            .copied()
            .collect();
        let (contested, memories) = contest(&standing, &elements);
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
                if !standing.iter().any(|other| {
                    !other.denied
                        && bearing.same_element_and_kind(other)
                        && bearing.distinct_property_value(other)
                }) {
                    denial.add(bearing.element, (bearing.memory, bearing.claim));
                }
            } else {
                support.add(bearing.element, (bearing.memory, bearing.claim));
            }
        }
        let supporting = support.memories();
        let denying = denial.memories().len();
        let strongest_supports = supporting.first() == Some(&0);
        if !strongest_supports && denying > supporting.len() {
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
        } else if !excluding.subjects.is_empty() {
            Judged::rests_on(
                PremiseState::Contradicted(Contradiction::OtherSubject),
                excluding.subjects(),
                excluding.claims(),
            )
        } else if !others.subjects.is_empty() {
            Judged::rests_on(
                PremiseState::Unknown(Unknown::OtherHolder),
                others.subjects(),
                others.claims(),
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
        if !strongest_holds && denying > holding.len() {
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
/// spells (`spelled`), else the operands the space stores holding another
/// operand.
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

/// The named things among `things` the relation the slots join cannot
/// reach; see [`unreached`].
fn beside(slots: &RecallSlots, things: &[EntityId]) -> Vec<EntityId> {
    let joined: Vec<EntityId> = slots
        .subjects()
        .iter()
        .filter(|operand| operand.direction().is_some())
        .filter_map(|operand| operand.entity().resolved().copied())
        .collect();
    unreached(
        things,
        slots.relation().is_some(),
        slots
            .answer()
            .stored_values()
            .iter()
            .any(|value| matches!(value, StoredValue::Entity(_))),
        &joined,
    )
}

/// The things among `things` a resolved relation (`resolved`) cannot reach:
/// each one no joining claim holds (not among `joined`), when the joining
/// claims hold no entity opposite a bound operand (`reaches_entity`). None
/// when the relation did not resolve, or when its claims reach an entity,
/// which a named thing may then be.
fn unreached(
    things: &[EntityId],
    resolved: bool,
    reaches_entity: bool,
    joined: &[EntityId],
) -> Vec<EntityId> {
    if !resolved || reaches_entity {
        return Vec::new();
    }
    things
        .iter()
        .filter(|thing| !joined.contains(thing))
        .copied()
        .collect()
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
                    Unknown::OtherHolder => PremiseUnknownWire::OtherHolder,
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

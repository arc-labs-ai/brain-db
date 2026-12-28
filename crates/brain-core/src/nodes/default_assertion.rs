//! Assertions keep a source-cited fact and its structure together. The active schema
//! specializes the fixed slots and supplies the declared predicate and entity vocabulary.

use crate::ids::{EntityId, PredicateId};
use crate::time::Span;

use super::assertion_derivation::{AssertionId, SchemaGenerationId};

mod known;
mod known_entities;
mod known_relations;
mod preceding;
mod property;
mod source;
mod time;
mod validate;
mod value;

pub use known::{KnownProperties, KnownProperty};
pub use known_entities::{KnownEntities, KnownEntity};
pub use known_relations::{KnownRelation, KnownRelations};
pub use preceding::{PrecedingTurn, PrecedingTurns};
pub use property::{PropertyError, PropertyValues, StateProperty};
pub use source::{
    derivation_text, Attachment, AudienceMember, CitationOrigin, CreatedAt, IngestedAt,
    ReferenceBasis, ReferenceTime, SegmentSource, Source, SourceContext, SourceContextError,
    SourceContextParts,
};
pub use source::{AgentKind, SourceKind, Utterance, UtteranceParts, MAX_PARTICIPANTS};
pub use time::{is_time_value, names_calendar_point, weekday_from_reference, year_from_reference};
pub use time::{
    AnchorOffset, AnchorRelation, AssertionTime, AssertionTimeAnchor, AssertionTimeAxis,
    AssertionTimeBound, AssertionTimeBounds, AssertionTimeError, ProjectedAssertionTime,
    TimeAnchor, TimeExplanationRef, YearSide, Zone,
};
pub use validate::AssertionError;
pub use value::{
    Alias, Citation, CitedValue, DeclaredAgent, Determination, Entity, EntityType,
    EntityTypeResolution, IdentityRule, Predicate, Quantity, QuantityBound, QuantityOf,
    QuantityParts, QuantityRef, QuantitySpans, QuantityUnit, QuantityValue, ReferenceLabel,
    ReferenceResolution, ReferentNumber, RoleReference, Value, ValueError,
};

/// A source-cited fact whose intrinsic shape and citations have been checked.
///
/// - Chat "Mia called" → `kind=event, text=Mia called, span=0..10`.
/// - Clinical note "No fever" → `kind=state, text=Patient has no fever, span=0..8`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Assertion {
    /// The validated envelope and structural fields of the fact.
    ///
    /// - Chat "Mia called" → `kind=event, text=Mia called, span=0..10`.
    /// - Clinical note "No fever" → `kind=state, text=Patient has no fever, span=0..8`.
    parts: AssertionParts,
}

/// The assertion fields supplied to construction with the original memory text.
///
/// - Chat "Mia called" → `kind=event, text=Mia called, span=0..10`.
/// - Clinical note "No fever" → `kind=state, text=Patient has no fever, span=0..8`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AssertionParts {
    /// The nonzero ID of this assertion within its memory's assertion set.
    ///
    /// - Chat "Mia called" → `id=1 in the chat assertion set`.
    /// - Ticket "Deploy failed; rollback passed" → `id=2 for the rollback row`.
    pub id: u32,

    /// The self-contained restatement of the cited fact.
    ///
    /// - Chat "She called" → `text=Mia called`.
    /// - Clinical note "Afebrile" → `text=Patient has no fever`.
    pub text: Box<str>,

    /// The nonempty half-open UTF-8 byte range grounding the restatement.
    ///
    /// - Chat "She called" → `span=0..10`.
    /// - Clinical note "Afebrile" → `span=0..8`.
    pub span: Span,

    /// Whether the proposition describes an event or a state.
    ///
    /// - Chat "Mia called" → `kind=event`.
    /// - Clinical note "No fever" → `kind=state`.
    pub kind: AssertionKind,

    /// The cited sense in a declared or open assertion. Unstructured records have no predicate.
    ///
    /// - Chat "Mia called" → `predicate.base_form=call`.
    /// - Ticket "FYI: Project Iris" → `predicate=absent`.
    pub predicate: Option<Predicate>,

    /// The ordered participant, content, and qualifier fillers of the assertion.
    ///
    /// - Chat "Mia called Ana" → `roles=[subject=Mia, recipient=Ana]`.
    /// - Transaction "Acme refunded Li" → `roles=[subject=Acme, recipient=Li]`.
    pub roles: Vec<Role>,

    /// The ordered context fillers qualifying the proposition.
    ///
    /// - Sensor "Flow hit 2 L/s at noon" → `circumstances=[quantity=2 L/s, time=noon]`.
    /// - Ticket "Reboot if latency rises" → `circumstances=[condition=latency rises]`.
    pub circumstances: Vec<Circumstance>,

    /// Whether the proposition with its circumstances is affirmed or negated.
    ///
    /// - Clinical note "No fever in May" → `polarity=negative`.
    /// - System event "Backup completed" → `polarity=positive`.
    pub polarity: Polarity,

    /// How the proposition relates to actuality, expectation, intention, or a rule.
    ///
    /// - Ticket "Deploy is booked for Friday" → `modality=scheduled`.
    /// - Legal filing "Submit notice within ten days" → `modality=required`.
    pub modality: Modality,

    /// Whether the assertion applies once or recurs.
    ///
    /// - Email "Mia sent one notice" → `recurrence=single`.
    /// - Sensor "Measure flow every minute" → `recurrence=recurring`.
    pub recurrence: Recurrence,

    /// The property of the subject whose value the object states, when the
    /// assertion states one. Only an assertion with a predicate carries it.
    ///
    /// - Sensor "T-12 now reads 36.1 C" → `property=temperature reading (one value)`.
    /// - Chat "Mia called" → `property=absent`.
    pub property: Option<StateProperty>,

    /// The evidence chain from the origin of the claim toward the memory creator.
    ///
    /// - Email "Ana says the inspector saw ice" → `attribution=[inspector:observed, Ana:reported]`.
    /// - Clinical note "Nurse relays that Li reports pain" → `attribution=[Li:reported, nurse:reported]`.
    pub attribution: Vec<Attribution>,

    /// The assertion's links to other scoped assertions.
    ///
    /// - Ticket "Rollback instead of retry" → `links=[instead_of(retry)]`.
    /// - Legal filing "The affidavit supports the claim" → `links=[supports(claim)]`.
    pub links: Vec<Link>,

    /// Whether this assertion is not asserted on its own: it is another assertion's content or
    /// condition, or a reason inside one.
    ///
    /// - Email "Mia says the gate failed" → `nested=true for gate failure`.
    /// - System event "Gate failed" → `nested=false for gate failure`.
    pub nested: bool,

    /// The active schema generation pinned during derivation.
    ///
    /// - Clinical note "Mia reports pain" → `schema_generation=active clinic snapshot`.
    /// - Transaction "Acme refunded $5" → `schema_generation=active ledger snapshot`.
    pub schema_generation: SchemaGenerationId,

    /// The admission level for the assertion's structure.
    ///
    /// - Ticket "Mia triaged it" → `fallback=open`.
    /// - Chat "Mia!" → `fallback=unstructured`.
    pub fallback: Fallback,
}

/// The distinction between an event and a state.
///
/// - Chat "Mia called" → `kind=event`.
/// - Clinical note "No fever" → `kind=state`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssertionKind {
    /// A happening that can be contained within an interval.
    ///
    /// - Chat "Mia called" → `kind=event`.
    /// - System event "Backup completed" → `kind=event`.
    Event,

    /// A condition, property, or relationship that holds during an interval.
    ///
    /// - Clinical note "No fever in May" → `kind=state`.
    /// - Legal filing "Mia owns Lot 4" → `kind=state`.
    State,
}

/// The result of resolving a predicate against the active schema.
///
/// - Clinical note "Mia reports pain" → `resolution=declared(clinic:reports)`.
/// - Ticket "Mia triaged it" → `resolution=open`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PredicateResolution {
    /// The predicate matches a declaration in the pinned active schema.
    ///
    /// - Clinical note "Mia reports pain" → `resolution=declared(clinic:reports)`.
    /// - Transaction "Acme refunded $5" → `resolution=declared(ledger:refund)`.
    Declared(
        /// The ID of the matched active predicate declaration.
        ///
        /// - Clinical note "Mia reports pain" → `predicate_id=clinic:reports`.
        /// - Transaction "Acme refunded $5" → `predicate_id=ledger:refund`.
        PredicateId,
    ),

    /// The cited relation sense remains available as generic structural data.
    ///
    /// - Ticket "Mia triaged it" → `resolution=open`.
    /// - Chat "Mia helped Ana" → `resolution=open`.
    Open,
}

/// The best supported level of structure retained for a cited fact.
///
/// - Clinical note "Mia reports pain" → `fallback=declared`.
/// - Chat "Mia!" → `fallback=unstructured`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Fallback {
    /// The assertion has a predicate matched to the pinned active schema.
    ///
    /// - Clinical note "Mia reports pain" → `fallback=declared`.
    /// - Transaction "Acme refunded $5" → `fallback=declared`.
    Declared,

    /// The assertion has a cited open predicate and its supported structural slots.
    ///
    /// - Ticket "Mia triaged it" → `fallback=open`.
    /// - Chat "Mia helped Ana" → `fallback=open`.
    Open,

    /// A cited fragment retained with literal content and any grounded topics.
    ///
    /// - Chat "Mia!" → `fallback=unstructured, about=[Mia]`.
    /// - Email "Agenda: Project Iris" → `fallback=unstructured, about=[Project Iris]`.
    Unstructured {
        /// The applicable source creation time when supplied.
        ///
        /// - Chat "Mia!" → `created_at=absent`.
        /// - Email "Agenda: Project Iris" → `created_at=2026-04-02 from message metadata`.
        created_at: Option<CreatedAt>,
    },
}

/// The qualifier label of the time a fact states as its value: "the standup
/// moves to 10:00 starting Monday" → `value` = `T10:00`, beside the fact's own
/// time (Monday), when that value holds.
// protocol-token: qualifier label of Brain's compose output schema
pub const STATED_TIME_VALUE: &str = "value";

/// The circumstance kinds the compose contract gives an amount that names no
/// property of its own ("37.5 C at 14:02" → kind `quantity`). An amount under
/// one of them measures nothing a holder has a value of.
pub const UNNAMED_QUANTITY_KINDS: [&str; 3] = ["quantity", "measurement", "derived_quantity"];

/// A cited participant, proposition, or qualifier in the structural assertion.
///
/// - Chat "Mia called Ana" → `roles=[subject=Mia, recipient=Ana]`.
/// - Transaction "Acme refunded Li" → `roles=[subject=Acme, recipient=Li]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Role {
    /// The actor, experiencer, possessor, or holder of the state.
    ///
    /// - Chat "Mia shipped it" → `subject=Mia`.
    /// - Transaction "Acme refunded $5" → `subject=Acme`.
    Subject(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia shipped it" → `subject=Mia`.
        /// - Transaction "Acme refunded $5" → `subject=Acme`.
        CitedValue,
    ),

    /// The entity, literal, quantity, or proposition affected or described.
    ///
    /// - Chat "Mia shipped the crate" → `object=the crate`.
    /// - Ticket "Status is flaky" → `object=flaky`.
    Object(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia shipped the crate" → `object=the crate`.
        /// - Ticket "Status is flaky" → `object=flaky`.
        CitedValue,
    ),

    /// The endpoint or beneficiary of a transfer, communication, or effect.
    ///
    /// - Email "Mia sent Ana the key" → `recipient=Ana`.
    /// - Transaction "Acme refunded Li" → `recipient=Li`.
    Recipient(
        /// The cited filler for this slot.
        ///
        /// - Email "Mia sent Ana the key" → `recipient=Ana`.
        /// - Transaction "Acme refunded Li" → `recipient=Li`.
        CitedValue,
    ),

    /// An accompanying or opposing participant.
    ///
    /// - Chat "Mia walked with Ana" → `participant=Ana`.
    /// - Legal filing "Acme filed against Vega" → `participant=Vega`.
    Participant(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia walked with Ana" → `participant=Ana`.
        /// - Legal filing "Acme filed against Vega" → `participant=Vega`.
        CitedValue,
    ),

    /// The proposition conveyed, believed, or asked about.
    ///
    /// - Email "Mia said the gate failed" → `content=gate failure`.
    /// - Legal filing "The claimant asks whether notice was filed" → `content=notice filing, question=whether`.
    Content {
        /// The cited proposition expressed as a literal or an assertion reference.
        ///
        /// - Email "Mia said the gate failed" → `content=gate failure`.
        /// - Legal filing "The claimant asks whether notice was filed" → `content=notice filing, question=whether`.
        value: CitedValue,

        /// The answer form when the content is a question.
        ///
        /// - Email "Mia asked where we met" → `question=which(location)`.
        /// - Legal filing "The claimant asks whether notice was filed" → `question=whether`.
        question: Option<Question>,
    },

    /// The starting location or value of a transition.
    ///
    /// - Chat "Mia moved from Lima" → `origin=Lima`.
    /// - Sensor "Pressure rose from 4 kPa" → `origin=4 kPa`.
    Origin(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia moved from Lima" → `origin=Lima`.
        /// - Sensor "Pressure rose from 4 kPa" → `origin=4 kPa`.
        CitedValue,
    ),

    /// The ending location or value of a transition.
    ///
    /// - Email "Mia shipped it to Lima" → `destination=Lima`.
    /// - Sensor "Pressure rose to 7 kPa" → `destination=7 kPa`.
    Destination(
        /// The cited filler for this slot.
        ///
        /// - Email "Mia shipped it to Lima" → `destination=Lima`.
        /// - Sensor "Pressure rose to 7 kPa" → `destination=7 kPa`.
        CitedValue,
    ),

    /// Labeled fillers outside the named structural roles.
    ///
    /// - Research note "Mia measured flow with probe A" → `qualifiers=[instrument=probe A]`.
    /// - Transaction "Acme settled by card" → `qualifiers=[payment_method=card]`.
    Qualifier {
        /// The qualifier's open label or unbound active schema role name.
        ///
        /// - Research note "Mia measured flow with probe A" → `label=instrument`.
        /// - Transaction "Acme settled by card" → `label=payment_method`.
        label: Box<str>,

        /// The cited filler of the labeled qualifier.
        ///
        /// - Research note "Mia measured flow with probe A" → `qualifiers=[instrument=probe A]`.
        /// - Transaction "Acme settled by card" → `qualifiers=[payment_method=card]`.
        value: CitedValue,
    },

    /// Cited entities mentioned by an unstructured record.
    ///
    /// - Chat "Mia!" → `about=[Mia]`.
    /// - Email "Agenda: Project Iris" → `about=[Project Iris]`.
    About(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia!" → `about=[Mia]`.
        /// - Email "Agenda: Project Iris" → `about=[Project Iris]`.
        CitedValue,
    ),
}

/// A cited contextual qualification on the whole proposition.
///
/// - Ticket "Reboot if latency rises" → `circumstances=[condition=latency rises]`.
/// - Sensor "Flow reached 2 L/s" → `circumstances=[quantity=2 L/s]`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Circumstance {
    /// Where the event happens or the state holds.
    ///
    /// - Chat "Mia jogged in Lima" → `location=Lima`.
    /// - Sensor "Leak detected in bay 2" → `location=bay 2`.
    Location(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia jogged in Lima" → `location=Lima`.
        /// - Sensor "Leak detected in bay 2" → `location=bay 2`.
        CitedValue,
    ),

    /// The interval containing an event or during which a state holds.
    ///
    /// - Ticket "Deploy on April 2, 2026" → `time.value=2026-04-02`.
    /// - Clinical note "No fever in May 2026" → `time.value=2026-05`.
    Time(
        /// The cited filler for this slot.
        ///
        /// - Ticket "Deploy on April 2, 2026" → `time.value=2026-04-02`.
        /// - Clinical note "No fever in May 2026" → `time.value=2026-05`.
        CitedValue,
    ),

    /// The cited cause, motive, or purpose.
    ///
    /// - Chat "Mia left due to rain" → `reason=rain`.
    /// - Ticket "Reboot to clear the queue" → `reason=clear the queue, purpose=true`.
    Reason {
        /// The cited reason as a literal or referenced assertion.
        ///
        /// - Chat "Mia left due to rain" → `reason=rain`.
        /// - Ticket "Reboot to clear the queue" → `reason=clear the queue, purpose=true`.
        value: CitedValue,

        /// When specified, true marks a purpose and false marks a cause or motive.
        ///
        /// - Ticket "Reboot to clear the queue" → `purpose=true`.
        /// - Chat "Mia left due to rain" → `purpose=false`.
        purpose: Option<bool>,
    },

    /// How the event or state is carried out or maintained.
    ///
    /// - Chat "Mia traveled by train" → `manner=by train`.
    /// - Legal filing "The form was filed electronically" → `manner=electronically`.
    Manner(
        /// The cited filler for this slot.
        ///
        /// - Chat "Mia traveled by train" → `manner=by train`.
        /// - Legal filing "The form was filed electronically" → `manner=electronically`.
        CitedValue,
    ),

    /// A condition under which the qualified proposition applies.
    ///
    /// - Ticket "Reopen if latency rises" → `condition=latency rises`.
    /// - Legal filing "Authorization ends unless renewed" → `condition=authorization is not renewed`.
    Condition(
        /// The cited filler for this slot.
        ///
        /// - Ticket "Reopen if latency rises" → `condition=latency rises`.
        /// - Legal filing "Authorization ends unless renewed" → `condition=authorization is not renewed`.
        CitedValue,
    ),

    /// A measurement or count qualifying the fact.
    ///
    /// - Sensor "Flow reached 2 L/s" → `quantity.value=2, quantity.unit.text=L/s`.
    /// - Transaction "Acme refunded $5" → `quantity.value=5, quantity.unit.text=$`.
    Quantity(
        /// The cited filler for this slot.
        ///
        /// - Sensor "Flow reached 2 L/s" → `quantity.value=2, quantity.unit.text=L/s`.
        /// - Transaction "Acme refunded $5" → `quantity.value=5, quantity.unit.text=$`.
        CitedValue,
    ),
}

/// The answer shape of interrogative content.
///
/// - Email "Did Mia sign?" → `question=whether`.
/// - Ticket "Where did the deploy fail?" → `question=which(location)`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Question {
    /// The question asks whether the proposition holds.
    ///
    /// - Email "Did Mia sign?" → `question=whether`.
    /// - Clinical note "Was the sample collected?" → `question=whether`.
    Whether,

    /// The question asks for the filler of one structural slot.
    ///
    /// - Ticket "Where did the deploy fail?" → `question=which(location)`.
    /// - Chat "Who called Ana?" → `question=which(subject)`.
    Which(
        /// The structural slot whose filler the question requests.
        ///
        /// - Ticket "Where did the deploy fail?" → `slot=location`.
        /// - Chat "Who called Ana?" → `slot=subject`.
        StructuralSlot,
    ),
}

/// A fixed slot that an active schema role can specialize within the envelope's limits.
///
/// - Clinical note "Mia gave Ana insulin" → `role=medication, slot=object`.
/// - Transaction "Acme refunded Li" → `role=merchant, slot=subject`.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum StructuralSlot {
    /// The actor, experiencer, possessor, or holder of the state.
    ///
    /// - Chat "Mia shipped it" → `slot=subject`.
    /// - Transaction "Acme refunded $5" → `slot=subject`.
    Subject,

    /// The entity, literal, quantity, or proposition affected or described.
    ///
    /// - Chat "Mia shipped the crate" → `slot=object`.
    /// - Ticket "Status is flaky" → `slot=object`.
    Object,

    /// The endpoint or beneficiary of a transfer, communication, or effect.
    ///
    /// - Email "Mia sent Ana the key" → `slot=recipient`.
    /// - Transaction "Acme refunded Li" → `slot=recipient`.
    Recipient,

    /// An accompanying or opposing participant.
    ///
    /// - Chat "Mia walked with Ana" → `slot=participant`.
    /// - Legal filing "Acme filed against Vega" → `slot=participant`.
    Participant,

    /// The proposition conveyed, believed, or asked about.
    ///
    /// - Email "Mia said the gate failed" → `slot=content`.
    /// - Legal filing "The claimant asks whether notice was filed" → `slot=content`.
    Content,

    /// The starting location or value of a transition.
    ///
    /// - Chat "Mia moved from Lima" → `slot=origin`.
    /// - Sensor "Pressure rose from 4 kPa" → `slot=origin`.
    Origin,

    /// The ending location or value of a transition.
    ///
    /// - Email "Mia shipped it to Lima" → `slot=destination`.
    /// - Sensor "Pressure rose to 7 kPa" → `slot=destination`.
    Destination,

    /// Labeled fillers outside the named structural roles.
    ///
    /// - Research note "Mia measured flow with probe A" → `slot=qualifiers`.
    /// - Transaction "Acme settled by card" → `slot=qualifiers`.
    Qualifiers,

    /// The reserved topic slot of unstructured assertions.
    ///
    /// - Chat "Mia!" → `slot=about`.
    /// - Email "Agenda: Project Iris" → `slot=about`.
    About,

    /// Where the event happens or the state holds.
    ///
    /// - Chat "Mia jogged in Lima" → `slot=location`.
    /// - Sensor "Leak detected in bay 2" → `slot=location`.
    Location,

    /// The interval containing an event or during which a state holds.
    ///
    /// - Ticket "Deploy on April 2, 2026" → `slot=time.value`.
    /// - Clinical note "No fever in May 2026" → `slot=time.value`.
    Time,

    /// The cited cause, motive, or purpose.
    ///
    /// - Chat "Mia left due to rain" → `slot=reason`.
    /// - Ticket "Reboot to clear the queue" → `slot=reason`.
    Reason,

    /// How the event or state is carried out or maintained.
    ///
    /// - Chat "Mia traveled by train" → `slot=manner`.
    /// - Legal filing "The form was filed electronically" → `slot=manner`.
    Manner,

    /// A condition under which the qualified proposition applies.
    ///
    /// - Ticket "Reopen if latency rises" → `slot=condition`.
    /// - Legal filing "Authorization ends unless renewed" → `slot=condition`.
    Condition,

    /// A measurement or count qualifying the fact.
    ///
    /// - Sensor "Flow reached 2 L/s" → `slot=quantity.value`.
    /// - Transaction "Acme refunded $5" → `slot=quantity.value`.
    Quantity,
}

/// The truth polarity of the proposition including its circumstances.
///
/// - Clinical note "No fever" → `polarity=negative`.
/// - System event "Backup completed" → `polarity=positive`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Polarity {
    /// The proposition is affirmed.
    ///
    /// - System event "Backup completed" → `polarity=positive`.
    /// - Legal filing "The court denied the motion" → `polarity=positive for denial`.
    Positive,

    /// The proposition is negated with its stated circumstances.
    ///
    /// - Clinical note "No fever in May" → `polarity=negative for fever in May`.
    /// - Ticket "No retries on this job" → `polarity=negative for job retries`.
    Negative,
}

/// The claim's status as actual or qualified by possibility, intent, or a rule.
///
/// - System event "Backup completed" → `modality=actual`.
/// - Legal filing "Serve notice within ten days" → `modality=required`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Modality {
    /// The source presents the proposition as actual. This is the default.
    ///
    /// - System event "Backup completed" → `modality=actual`.
    /// - Clinical note "The incision healed" → `modality=actual`.
    #[default]
    Actual,

    /// The proposition is presented as a possibility.
    ///
    /// - Chat "Mia might call" → `modality=possible`.
    /// - Ticket "The cache may be stale" → `modality=possible`.
    Possible,

    /// The proposition is presented as a forecast or likely outcome.
    ///
    /// - Email "I expect the courier at noon" → `modality=expected`.
    /// - Research note "We expect the cells to divide" → `modality=expected`.
    Expected,

    /// An agent intends to realize the proposition.
    ///
    /// - Chat "I intend to leave at dawn" → `modality=intended`.
    /// - Ticket "We plan to replace the queue" → `modality=intended`.
    Intended,

    /// The proposition has been arranged for a stated time.
    ///
    /// - Ticket "Cutover booked for Friday" → `modality=scheduled`.
    /// - Clinical note "Review booked for 10:00" → `modality=scheduled`.
    Scheduled,

    /// An agent wants the proposition to hold.
    ///
    /// - Chat "I hope Mia comes" → `modality=desired`.
    /// - Email "We would like a quieter venue" → `modality=desired`.
    Desired,

    /// A rule or duty requires the proposition.
    ///
    /// - Legal filing "Serve notice within ten days" → `modality=required`.
    /// - Ticket "You must rotate the key" → `modality=required`.
    Required,

    /// An authority or rule permits the proposition.
    ///
    /// - Legal filing "Tenants may sublet with consent" → `modality=permitted`.
    /// - Ticket "Read-only access is allowed" → `modality=permitted`.
    Permitted,

    /// The proposition holds under an antecedent contrary to the source account.
    ///
    /// - Chat "If I had gone, I would have seen it" → `modality=counterfactual`.
    /// - Research note "Without the clamp, the tube would have moved" → `modality=counterfactual`.
    Counterfactual,

    /// The source advises the proposition.
    ///
    /// - Ticket "We should retry the scan" → `modality=recommended`.
    /// - Clinical note "Consider a follow-up exam" → `modality=recommended`.
    Recommended,

    /// The source asks whether the proposition holds; it states nothing about it.
    ///
    /// - Chat "Did Neria start metformin?" → `modality=asked`.
    /// - Clinical note "¿Tomó la dosis?" → `modality=asked`.
    Asked,
}

impl Modality {
    /// Whether the proposition is a commitment: an intent, an arrangement, a duty or a
    /// permission that some agent has taken on or granted. Content a fact commits to stands
    /// as the source's claim with this modality; content that is only possible, expected,
    /// desired, advised, counterfactual or reported as actual does not.
    ///
    /// - Contract "Acme agreed to renew the contract" → renewal `intended`: a commitment.
    /// - Legal filing "The landlord agreed to accept 30 days notice" → acceptance `permitted`: a commitment.
    /// - Chat "Mia hopes the gate opens" → opening `desired`: not a commitment.
    #[must_use]
    pub const fn is_commitment(self) -> bool {
        matches!(
            self,
            Self::Intended | Self::Scheduled | Self::Required | Self::Permitted
        )
    }

    /// Whether the source asserts the proposition as holding: actual, or a
    /// commitment. Only an asserted fact files a statement; a possible,
    /// expected, desired, advised, counterfactual or asked one stays an assertion.
    ///
    /// - Lease "The tenant must give 60 days notice" → `required`: asserted.
    /// - Lease "If the landlord agrees, the tenant could give 30 days" → `possible`: not asserted.
    #[must_use]
    pub const fn is_asserted(self) -> bool {
        matches!(self, Self::Actual) || self.is_commitment()
    }
}

/// Whether the assertion applies to one instance or repeats.
///
/// - Chat "Mia called once" → `recurrence=single`.
/// - Sensor "Sample every minute" → `recurrence=recurring`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Recurrence {
    /// The assertion concerns a single instance. This is the default.
    ///
    /// - Chat "Mia called once" → `recurrence=single`.
    /// - Transaction "The fee was charged once" → `recurrence=single`.
    #[default]
    Single,

    /// The assertion concerns repeated instances or a standing pattern.
    ///
    /// - Sensor "Sample every minute" → `recurrence=recurring`.
    /// - Clinical note "Use oxygen each night" → `recurrence=recurring`.
    Recurring,
}

/// A directed relationship from this assertion to another scoped assertion.
///
/// - Ticket "Rollback instead of retry" → `kind=instead_of, target=retry`.
/// - Legal filing "The affidavit supports the claim" → `kind=supports, target=claim`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Link {
    /// The semantic relationship expressed by the link.
    ///
    /// - Ticket "Rollback instead of retry" → `kind=instead_of`.
    /// - Legal filing "The affidavit supports the claim" → `kind=supports`.
    pub kind: LinkKind,

    /// The scoped identity of the assertion the link points to.
    ///
    /// - Ticket "Rollback instead of retry" → `target=retry assertion`.
    /// - Legal filing "The affidavit supports the claim" → `target=claim assertion`.
    pub target: AssertionId,
}

/// The relationship expressed between the linked assertions.
///
/// - Ticket "Rollback instead of retry" → `link.kind=instead_of`.
/// - Legal filing "The affidavit supports the claim" → `link.kind=supports`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LinkKind {
    /// This assertion supersedes the referenced claim, which carries negative polarity.
    ///
    /// - Ticket "Correction: deploy passed" → `link.kind=corrects, target=claim deploy failed`.
    /// - Clinical note "Correction: left ankle" → `link.kind=corrects, target=right ankle claim`.
    Corrects,

    /// This assertion specifies an exception to the referenced proposition.
    ///
    /// - Legal filing "Except for emergency filings" → `link.kind=exception_to, target=filing deadline rule`.
    /// - Ticket "Skip the scan on recovery" → `link.kind=exception_to, target=scan rule`.
    ExceptionTo,

    /// This assertion supplies an alternative or substitution for the target.
    ///
    /// - Ticket "Rollback instead of retry" → `link.kind=instead_of, target=retry`.
    /// - Clinical note "Use saline instead of contrast" → `link.kind=instead_of, target=contrast administration`.
    InsteadOf,

    /// This assertion describes one constituent of the target event or state.
    ///
    /// - System event "Restore was one step in recovery" → `link.kind=part_of, target=recovery`.
    /// - Research note "Staining was part of the assay" → `link.kind=part_of, target=assay`.
    PartOf,

    /// This assertion supplies evidence for the target proposition.
    ///
    /// - Legal filing "The affidavit supports the claim" → `link.kind=supports, target=claim`.
    /// - Research note "The control result supports the estimate" → `link.kind=supports, target=estimate`.
    Supports,
}

impl LinkKind {
    /// Whether an affirmed source rules its target out: the target is the
    /// claim it corrects or the alternative it is chosen instead of, and so
    /// carries negative polarity.
    ///
    /// - Ticket "Rollback instead of retry" → the retry is not done.
    /// - Clinical note "Correction: left ankle" → the right-ankle claim is denied.
    #[must_use]
    pub const fn replaces_target(self) -> bool {
        matches!(self, Self::Corrects | Self::InsteadOf)
    }
}

/// One ordered step linking a claim to the agent and basis behind it.
///
/// - Email "Ana saw the spill" → `agent=Ana, basis=observed`.
/// - Clinical note "Li reports pain" → `agent=Li, basis=reported`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Attribution {
    /// The source holder, person, or descriptive agent at this step.
    ///
    /// - Email "Ana saw the spill" → `agent=Ana`.
    /// - Ticket "Per the incident report, no retry" → `agent=source`.
    pub agent: AttributionAgent,

    /// How this agent knows or presents the claim.
    ///
    /// - Email "Ana saw the spill" → `basis=observed`.
    /// - Clinical note "Li reports pain" → `basis=reported`.
    pub basis: AttributionBasis,

    /// The cited byte range of the attribution when the source expresses it.
    ///
    /// - Email "Ana saw the spill" → `span=0..7`.
    /// - Clinical note "Li reports pain" → `span=0..10`.
    pub span: Option<Span>,
}

/// The holder of a claim or evidence at an attribution step.
///
/// - Clinical note "Li reports pain" → `agent=entity(Li)`.
/// - Ticket "Per the incident report, no retry" → `agent=source`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum AttributionAgent {
    /// The holder has a grounded canonical entity identity.
    ///
    /// - Clinical note "Li reports pain" → `agent=entity(Li)`.
    /// - Email "Ana saw the spill" → `agent=entity(Ana)`.
    Entity(
        /// The canonical ID of the attribution holder.
        ///
        /// - Clinical note "Li reports pain" → `entity_id=Li's ID`.
        /// - Email "Ana saw the spill" → `entity_id=Ana's ID`.
        EntityId,
    ),

    /// The holder has a cited description without an entity identity.
    ///
    /// - Ticket "An anonymous caller reported a leak" → `agent=literal(anonymous caller)`.
    /// - Legal filing "An unnamed witness reported smoke" → `agent=literal(unnamed witness)`.
    Literal(
        /// The cited descriptive text for the holder.
        ///
        /// - Ticket "An anonymous caller reported a leak" → `text=anonymous caller`.
        /// - Legal filing "An unnamed witness reported smoke" → `text=unnamed witness`.
        Box<str>,
    ),

    /// The holder is the original creator of the memory content.
    ///
    /// - Chat "I saw Mia leave" → `agent=creator`.
    /// - Email "I confirm delivery" → `agent=creator`.
    Creator,

    /// The holder is an identifiable audience member supplied by the source context.
    ///
    /// - Email "As you said, it shipped" → `agent=audience`.
    /// - Ticket "As you reported, the disk is full" → `agent=audience`.
    Audience,

    /// The holder is the identified source record.
    ///
    /// - Ticket "Per the incident report, no retry" → `agent=source`.
    /// - Legal filing "The docket records the hearing" → `agent=source`.
    Source,

    /// The holder is the creator of the covering source segment.
    ///
    /// - Email "Forwarded: I saw the spill" → `agent=segment_creator`.
    /// - Legal filing "Transcript: I saw smoke" → `agent=segment_creator`.
    SegmentCreator,
}

/// How an attribution holder obtained or presents a claim.
///
/// - Email "Ana saw the spill" → `basis=observed`.
/// - Clinical note "Li reports pain" → `basis=reported`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AttributionBasis {
    /// The holder directly witnessed the fact.
    ///
    /// - Email "Ana saw the spill" → `basis=observed`.
    /// - Clinical note "Exam shows swelling" → `basis=observed`.
    Observed,

    /// The holder learned or relayed the fact through a report.
    ///
    /// - Clinical note "Li reports pain" → `basis=reported`.
    /// - Chat "Mia says it rained" → `basis=reported`.
    Reported,

    /// The fact is attributed to a record of it.
    ///
    /// - System event "Audit log records the retry" → `basis=recorded`.
    /// - Legal filing "The docket records the hearing" → `basis=recorded`.
    Recorded,

    /// The holder inferred the fact from other evidence.
    ///
    /// - Research note "The blank suggests contamination" → `basis=inferred`.
    /// - Ticket "The timing suggests a stalled worker" → `basis=inferred`.
    Inferred,

    /// The source states the claim directly.
    ///
    /// - Ticket "The daemon started" → `basis=stated`.
    /// - Chat "The bus is late" → `basis=stated`.
    Stated,

    /// The holder shared an attachment whose description shows the fact;
    /// the holder did not say it.
    ///
    /// - Chat "Look at this" by Velk with a photo described "a red bicycle"
    ///   → `agent=creator, basis=shared`.
    /// - Clinical message "Results attached" with a scan described "torn ACL"
    ///   → `agent=creator, basis=shared`.
    Shared,
}

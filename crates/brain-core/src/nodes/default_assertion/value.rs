use crate::ids::{EntityId, EntityTypeId};
use crate::nodes::assertion_derivation::AssertionId;
use crate::time::Span;

use super::{AssertionTime, PredicateResolution};

mod reference;
mod validate;

pub use reference::{
    DeclaredAgent, Determination, IdentityRule, ReferenceLabel, ReferenceResolution,
    ReferentNumber, RoleReference,
};
pub use validate::ValueError;

/// The cited relation sense and its resolution under the active schema.
///
/// - Chat "Mia jogged" → `base_form=jog, text=jogged`.
/// - Clinical note "Incision healed" → `base_form=heal, text=healed`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Predicate {
    /// The predicate head in base form in the language of the source.
    ///
    /// - Chat "Mia jogged" → `base_form=jog, text=jogged`.
    /// - Clinical note "Incision healed" → `base_form=heal, text=healed`.
    base_form: Box<str>,

    /// A short definition of the sense expressed by the predicate.
    ///
    /// - Chat "Mia jogged" → `definition=run at an easy pace`.
    /// - Clinical note "Incision healed" → `definition=return to healthy tissue`.
    definition: Box<str>,

    /// The original predicate wording when the source expresses it.
    ///
    /// - Chat "Mia jogged" → `text=jogged`.
    /// - Legal filing "Mia, sole trustee" → `text=absent`.
    text: Option<Box<str>>,

    /// The source byte range of the expressed predicate.
    ///
    /// - Chat "Mia jogged" → `span=4..10`.
    /// - Clinical note "Incision healed" → `span=9..15`.
    span: Option<Span>,

    /// The BCP 47 language tag of the predicate wording and base form.
    ///
    /// - Chat "Mia jogged" → `lang=en`.
    /// - Email "Mia corrió" → `lang=es`.
    lang: Box<str>,

    /// The match result for the active predicate vocabulary.
    ///
    /// - Clinical note "Mia reports pain" → `resolution=declared(clinic:reports)`.
    /// - Ticket "Mia triaged it" → `resolution=open`.
    resolution: PredicateResolution,

    /// Whether the relation holds the same with its two participants swapped,
    /// as the composer reads the sense.
    ///
    /// - Chat "Tom is Leah's friend" → `symmetric=true` (Leah is Tom's friend).
    /// - Org chart "Neria reports to David" → `symmetric=false`.
    symmetric: bool,
}

/// The semantic kind of a filled structural slot.
///
/// - Chat "Mia called" → `value=entity(Mia)`.
/// - Ticket "Status is flaky" → `value=literal(flaky)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Value {
    /// A reference to a canonically identified entity.
    ///
    /// - Chat "Mia called" → `value=entity(Mia)`.
    /// - Transaction "Acme refunded Li" → `value=entity(Acme)`.
    Entity {
        /// The canonical ID of the mentioned referent.
        ///
        /// - Chat "Mia called" → `entity_id=Mia's ID`.
        /// - Transaction "Acme refunded Li" → `entity_id=Acme's ID`.
        id: EntityId,

        /// The original mention text when available in the cited memory.
        ///
        /// - Email "M. Chen signed" → `text=M. Chen`.
        /// - Transaction "Acme refunded Li" → `text=Acme`.
        text: Option<Box<str>>,

        /// A cited entity's proposed type when the active schema supplies no match.
        /// - Chat "My neighbor Mia called" → `open_type=neighbor`.
        /// - Ticket "Restart the Aster rig" → `open_type=calibration rig`.
        open_type: Option<Box<EntityType>>,
    },

    /// A textual filler without entity identity.
    ///
    /// - Chat "It feels peaceful" → `value=literal(peaceful)`.
    /// - Ticket "Status is flaky" → `value=literal(flaky)`.
    Literal(
        /// The literal text of the filler.
        ///
        /// - Chat "It feels peaceful" → `text=peaceful`.
        /// - Ticket "Status is flaky" → `text=flaky`.
        Box<str>,
    ),

    /// A structured measurement or count.
    ///
    /// - Sensor "Flow 2 L/s" → `value=quantity(2 L/s)`.
    /// - Transaction "Fee $5" → `value=quantity(5 USD)`.
    Quantity(
        /// The measurement with its unit and cited parts.
        ///
        /// - Sensor "Flow 2 L/s" → `quantity.value=2, quantity.unit.text=L/s`.
        /// - Transaction "Fee $5" → `quantity.value=5, quantity.unit.text=$`.
        Box<Quantity>,
    ),

    /// The time of an event or state.
    ///
    /// - Ticket "Cutover on April 2, 2026" → `value=time(2026-04-02)`.
    /// - Clinical note "No fever in May 2026" → `value=time(2026-05)`.
    Time(
        /// The cited normalized or anchored assertion time.
        ///
        /// - Ticket "Cutover on April 2, 2026" → `time.value=2026-04-02`.
        /// - Clinical note "No fever in May 2026" → `time.value=2026-05`.
        Box<AssertionTime>,
    ),

    /// A reference to a proposition or eventuality represented by an assertion.
    ///
    /// - Email "Ana said the gate failed" → `value=assertion(gate failure)`.
    /// - Legal filing "Extend it if notice is filed" → `value=assertion(notice filing)`.
    Assertion(
        /// The scoped ID of the referenced assertion.
        ///
        /// - Email "Ana said the gate failed" → `assertion_id=gate failure row`.
        /// - Legal filing "Extend it if notice is filed" → `assertion_id=notice filing row`.
        AssertionId,
    ),
}

/// A slot filler with its single citation and any active role specialization.
///
/// - Chat "Mia called" → `value=entity(Mia), citation=span(0..3)`.
/// - Sensor "Flow 2 L/s" → `value=quantity(2 L/s), citation=span(5..10)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CitedValue {
    /// The kind and contents of the structural filler.
    ///
    /// - Chat "Mia called" → `value=entity(Mia)`.
    /// - Sensor "Flow 2 L/s" → `value=quantity(2 L/s)`.
    pub value: Value,

    /// The source evidence for the whole filler.
    ///
    /// - Chat "Mia called" → `citation=span(0..3)`.
    /// - Sensor "Flow 2 L/s" → `citation=span(5..10)`.
    pub citation: Citation,

    /// The active schema role name when a declaration specializes this slot.
    ///
    /// - Clinical note "Mia gave Kai insulin" → `schema_role=medication, slot=object`.
    /// - Transaction "Acme refunded Li" → `schema_role=merchant, slot=subject`.
    pub schema_role: Option<Box<str>>,

    /// The reference record of the filler's words, when the composer labels them.
    ///
    /// - Chat "I called" by Mia → `reference=speaker, declared(creator), span=0..1`.
    /// - Chat "he called", nobody named → `reference=pro_form, unresolved, value=literal(he)`.
    pub reference: Option<RoleReference>,
}

/// An identifiable referent, with its label and optional type evidence.
///
/// - Chat "Mia called" → `label=Mia, unnamed=false`.
/// - Clinical note "The attending signed" → `label=the attending, unnamed=true`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Entity {
    /// The canonical ID of the referent.
    ///
    /// - Chat "Mia called" → `id=entity assigned to Mia`.
    /// - Transaction "Acme credited $5" → `id=entity assigned to Acme`.
    id: EntityId,

    /// The canonical display label for the referent.
    ///
    /// - Chat "Mia called" → `label=Mia`.
    /// - Clinical note "The attending signed" → `label=the attending`.
    label: Box<str>,

    /// The BCP 47 tag for the label when its language is known.
    ///
    /// - Chat "Mia called" → `lang=en`.
    /// - Email "La remitente: Ana" → `lang=es`.
    lang: Option<Box<str>>,

    /// Cited alternate names that resolve to this same referent.
    ///
    /// - Email "M. Chen signed" → `aliases=[M. Chen]`.
    /// - Research note "Station Aster (A7)" → `aliases=[A7]`.
    aliases: Vec<Alias>,

    /// The declared or open type sense when a type can be supported.
    ///
    /// - Clinical note "Biopsy slide A7 cracked" → `type=declared(lab:slide)`.
    /// - Chat "Mia arrived" → `type=absent`.
    r#type: Option<EntityType>,

    /// Whether the source identifies the referent without a proper name.
    ///
    /// - Clinical note "The attending signed" → `unnamed=true`.
    /// - Transaction "Acme credited $5" → `unnamed=false`.
    unnamed: bool,
}

/// An alternate entity label carried by a cited mention.
///
/// - Email "M. Chen signed" → `text=M. Chen, span=0..7`.
/// - Research note "Station Aster (A7)" → `text=A7, span=15..17`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Alias {
    /// The alternate label as written.
    ///
    /// - Email "M. Chen signed" → `text=M. Chen`.
    /// - Research note "Station Aster (A7)" → `text=A7`.
    pub text: Box<str>,

    /// The source byte range of the alternate label.
    ///
    /// - Email "M. Chen signed" → `span=0..7`.
    /// - Research note "Station Aster (A7)" → `span=15..17`.
    pub span: Span,
}

/// The proposed kind of a referent and its active schema resolution.
///
/// - Clinical note "The biopsy slide cracked" → `base_form=slide, resolution=declared(lab:slide)`.
/// - Chat "My neighbor called" → `base_form=neighbor, resolution=open`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EntityType {
    /// The type head normalized in the mention's language.
    ///
    /// - Clinical note "The biopsy slide cracked" → `base_form=slide, resolution=declared(lab:slide)`.
    /// - Chat "My neighbor called" → `base_form=neighbor, resolution=open`.
    base_form: Box<str>,

    /// A short description of the kind of referent.
    ///
    /// - Clinical note "The biopsy slide cracked" → `definition=glass support holding a specimen`.
    /// - Chat "My neighbor called" → `definition=person living nearby`.
    definition: Box<str>,

    /// The active entity declaration match or an open type sense.
    ///
    /// - Clinical note "The biopsy slide cracked" → `base_form=slide, resolution=declared(lab:slide)`.
    /// - Chat "My neighbor called" → `base_form=neighbor, resolution=open`.
    resolution: EntityTypeResolution,
}

/// How a proposed entity type relates to the active schema.
///
/// - Clinical note "The biopsy slide cracked" → `base_form=slide, resolution=declared(lab:slide)`.
/// - Chat "My neighbor called" → `base_form=neighbor, resolution=open`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EntityTypeResolution {
    /// The pinned active schema declares the matched type.
    ///
    /// - Clinical note "The biopsy slide cracked" → `base_form=slide, resolution=declared(lab:slide)`.
    /// - Transaction "Merchant Acme" → `resolution=declared(ledger:merchant)`.
    Declared(
        /// The matched entity type ID in the active schema.
        ///
        /// - Clinical note "The biopsy slide cracked" → `type_id=lab:slide`.
        /// - Transaction "Merchant Acme" → `type_id=ledger:merchant`.
        EntityTypeId,
    ),

    /// The proposed type remains an open sense.
    ///
    /// - Chat "My neighbor called" → `base_form=neighbor, resolution=open`.
    /// - Research note "The calibration rig failed" → `resolution=open`.
    Open,
}

/// Exactly one source of evidence for a filled slot.
///
/// - Chat "Mia called" → `citation=span(0..3)`.
/// - Transaction "Balance after debits" → `citation=inferred`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Citation {
    /// The filler is grounded in the source text.
    ///
    /// - Chat "Mia called" → `citation=span(0..3)`.
    /// - Sensor "Flow 2 L/s" → `citation=span(5..10)`.
    Span(
        /// The half-open UTF-8 byte range of the filler.
        ///
        /// - Chat "Mia called" → `span=0..3`.
        /// - Sensor "Flow 2 L/s" → `span=5..10`.
        Span,
    ),

    /// The supplied creator resolves a first-person reference.
    ///
    /// - Chat "I called" → `citation=creator(Mia)`.
    /// - Email "I signed the quote" → `citation=creator(Ana)`.
    Creator,

    /// The unique applicable primary audience resolves an addressee.
    ///
    /// - Email "You have the key" → `citation=primary_audience(Ana)`.
    /// - Ticket "You own this alert" → `citation=primary_audience(assigned responder)`.
    PrimaryAudience,

    /// The filler is supported by inference without a direct citation.
    ///
    /// - Transaction "Balance after debits" → `citation=inferred`.
    /// - Research note "Cells divided in both wells" → `citation=inferred for total wells=2`.
    Inferred,
}

/// A structured quantity with measurement semantics and part-level evidence.
///
/// - Sensor "Flow 2.5 L/s" → `value=2.5, unit.text=L/s, property=flow`.
/// - Transaction "Fee $5–$7" → `range.low=5, range.high=7, property=fee`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Quantity {
    /// The validated measurement, its provenance, and its cited parts.
    ///
    /// - Sensor "Flow 2.5 L/s" → `parts.value=2.5, parts.spans.value=5..8`.
    /// - Transaction "Fee $5" → `parts.property=fee, parts.unit.text=$`.
    parts: QuantityParts,
}

/// The measurement and its provenance supplied for quantity validation.
///
/// - Sensor "Flow 2.5 L/s" → `value=2.5, unit.text=L/s, property=flow`.
/// - Transaction "Fee $5–$7" → `range.low=5, range.high=7, property=fee`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantityParts {
    /// One exact decimal or an ordered decimal range.
    ///
    /// - Sensor "Flow 2.5 L/s" → `value=2.5`.
    /// - Transaction "Fee $5–$7" → `range.low=5, range.high=7`.
    pub value: QuantityValue,

    /// The stated unit with an optional normalized unit code.
    ///
    /// - Sensor "Flow 2.5 L/s" → `unit.text=L/s, unit.code=L/s`.
    /// - Research note "Count: 8 trials" → `unit.text=trials, unit.code=absent`.
    pub unit: QuantityUnit,

    /// An open description of the measured property.
    ///
    /// - Sensor "Flow 2.5 L/s" → `property=flow`.
    /// - Transaction "Fee $5" → `property=fee`.
    pub property: Box<str>,

    /// The entity or role whose property is measured.
    ///
    /// - Clinical note "Gabriel's pulse is 80 bpm" → `of=entity(Gabriel)`.
    /// - Research note "Each subject received 4 mL" → `of=role(recipient)`.
    pub of: Option<QuantityOf>,

    /// How the stated amount bounds the measured value.
    ///
    /// - Research note "About 8 trials" → `bound=approximate`.
    /// - Lease "at least 60 days' notice" → `bound=at_least`.
    /// - Transaction "Fee $5" → `bound=exact`.
    pub bound: QuantityBound,

    /// The reference to a compatible total of which this quantity is a subset.
    ///
    /// - Clinical note "4 of 20 patients" → `subset_of=patient total 20`.
    /// - Research note "7 of 30 samples" → `subset_of=sample total 30`.
    pub subset_of: Option<QuantityRef>,

    /// Whether the source implies the quantity without stating it directly.
    ///
    /// - Chat "Both boxes arrived" → `inferred=true, value=2`.
    /// - Sensor "Flow 2.5 L/s" → `inferred=false`.
    pub inferred: bool,

    /// Whether the quantity was calculated from other values.
    ///
    /// - Transaction "$20 gross, $5 fee" → `derived=true, net.value=15`.
    /// - Sensor "Flow 2.5 L/s" → `derived=false`.
    pub derived: bool,

    /// The independently cited numeric expression, unit, and measured referent.
    ///
    /// - Sensor "Flow 2.5 L/s" → `spans.value=5..8, spans.unit=9..12`.
    /// - Clinical note "HR 80 for Ana" → `spans.value=3..5, spans.of=10..13`.
    pub spans: QuantitySpans,
}

/// How a stated amount bounds the value it measures. A lower or upper bound
/// states one endpoint, so it bounds a single decimal and never a range.
///
/// - Sensor "Flow 2.5 L/s" → `exact`.
/// - Research note "About 8 trials" → `approximate`.
/// - Lease "at least 60 days' notice" → `at_least`.
/// - Clinical note "no more than 4 g a day" → `at_most`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantityBound {
    /// The amount as stated.
    Exact,
    /// Roughly the stated amount.
    Approximate,
    /// The value is the stated amount or more.
    AtLeast,
    /// The value is the stated amount or less.
    AtMost,
}

impl QuantityBound {
    /// Whether this bound may qualify `value`: an endpoint bound qualifies
    /// a single decimal only.
    #[must_use]
    pub const fn admits(self, value: &QuantityValue) -> bool {
        !matches!(
            (self, value),
            (Self::AtLeast | Self::AtMost, QuantityValue::Range { .. })
        )
    }
}

/// The exclusive choice of a single decimal or an ordered range.
///
/// - Sensor "Flow 2.5 L/s" → `value=2.5`.
/// - Transaction "Fee $5–$7" → `range.low=5, range.high=7`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantityValue {
    /// One decimal measurement represented exactly.
    ///
    /// - Sensor "Flow 2.5 L/s" → `value=2.5`.
    /// - Transaction "Fee $5" → `value=5`.
    Value(
        /// The exact decimal digits and optional sign and scale.
        ///
        /// - Sensor "Flow 2.5 L/s" → `decimal=2.5`.
        /// - Transaction "Fee $5.01" → `decimal=5.01`.
        Box<str>,
    ),

    /// An inclusive range of decimal measurements.
    ///
    /// - Transaction "Fee $5–$7" → `range.low=5, range.high=7`.
    /// - Research note "Dose 2–3 mL" → `range.low=2, range.high=3`.
    Range {
        /// The lower inclusive endpoint of the range.
        ///
        /// - Transaction "Fee $5–$7" → `low=5`.
        /// - Research note "Dose 2–3 mL" → `low=2`.
        low: Box<str>,
        /// The upper inclusive endpoint of the range.
        ///
        /// - Transaction "Fee $5–$7" → `high=7`.
        /// - Research note "Dose 2–3 mL" → `high=3`.
        high: Box<str>,
    },
}

/// The original unit and an optional normalized unit code.
///
/// - Sensor "Flow 2 L/s" → `text=L/s, code=L/s`.
/// - Transaction "Fee $5 USD" → `text=$, code=USD`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QuantityUnit {
    /// The unit as stated in the source.
    ///
    /// - Sensor "Flow 2 L/s" → `text=L/s`.
    /// - Transaction "Fee $5 USD" → `text=$`.
    pub text: Box<str>,

    /// A normalized unit code when the unit can be identified.
    ///
    /// - Sensor "Flow 2 L/s" → `code=L/s`.
    /// - Transaction "Fee $5 USD" → `code=USD`.
    pub code: Option<Box<str>>,
}

/// The entity or role to which the quantity applies.
///
/// - Clinical note "Gabriel's pulse is 80 bpm" → `of=entity(Gabriel)`.
/// - Research note "Each subject received 4 mL" → `of=role(recipient)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum QuantityOf {
    /// The measured property belongs to an identified entity.
    ///
    /// - Clinical note "Gabriel's pulse is 80 bpm" → `of=entity(Gabriel)`.
    /// - Sensor "Pump A flow 2 L/s" → `of=entity(Pump A)`.
    Entity(
        /// The canonical ID of the measured entity.
        ///
        /// - Clinical note "Gabriel's pulse is 80 bpm" → `entity_id=Gabriel's ID`.
        /// - Sensor "Pump A flow 2 L/s" → `entity_id=Pump A's ID`.
        EntityId,
    ),

    /// The measured property applies to a structural or active schema role.
    ///
    /// - Research note "Each subject received 4 mL" → `of=role(recipient)`.
    /// - Transaction "Charge merchants $5 each" → `of=role(merchant)`.
    Role(
        /// The applicable role name.
        ///
        /// - Research note "Each subject received 4 mL" → `role=recipient`.
        /// - Transaction "Charge merchants $5 each" → `role=merchant`.
        Box<str>,
    ),
}

/// Identifies one total quantity within a scoped assertion.
///
/// - Clinical note "4 of 20 patients" → `assertion=patient count, ordinal=0`.
/// - Research note "7 of 30 samples" → `assertion=sample count, ordinal=0`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QuantityRef {
    /// The scoped assertion holding the total quantity.
    ///
    /// - Clinical note "4 of 20 patients" → `assertion=patient count row`.
    /// - Research note "7 of 30 samples" → `assertion=sample count row`.
    pub assertion: AssertionId,

    /// The zero-based quantity ordinal within the referenced assertion.
    ///
    /// - Clinical note "4 of 20 patients" → `ordinal=0 for total 20`.
    /// - Research note "7 of 30 samples" → `ordinal=0 for total 30`.
    pub ordinal: u16,
}

/// Separate source citations for the parts of a quantity.
///
/// - Sensor "Flow 2.5 L/s" → `value=5..8, unit=9..12`.
/// - Clinical note "HR 80 for Ana" → `value=3..5, of=10..13`.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct QuantitySpans {
    /// The byte range containing the decimal value or range.
    ///
    /// - Sensor "Flow 2.5 L/s" → `value=5..8`.
    /// - Clinical note "HR 80 for Ana" → `value=3..5`.
    pub value: Option<Span>,

    /// The byte range containing the expressed unit.
    ///
    /// - Sensor "Flow 2.5 L/s" → `unit=9..12`.
    /// - Transaction "Fee $5" → `unit=4..5`.
    pub unit: Option<Span>,

    /// The byte range identifying whose property is measured.
    ///
    /// - Clinical note "HR 80 for Ana" → `of=10..13`.
    /// - Sensor "Pump A flow 2 L/s" → `of=0..6`.
    pub of: Option<Span>,
}

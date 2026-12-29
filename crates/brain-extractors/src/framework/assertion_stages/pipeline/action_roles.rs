//! The object of an action is the thing it acts on.
//!
//! A fact that states no property value acts on its object; the party or
//! place a thing goes to is its recipient or destination, and the one it
//! comes from is its origin. A composition can file that party or place as
//! the object and leave the thing the clause names in no role at all:
//! "I shipped the cracked rotor back to Kestrel Instruments" composed as
//! ship → Kestrel Instruments, with the rotor only a referent the fact's
//! words hold.
//!
//! The shape is read from structure alone, never from the verb: a fact
//! stating no property whose object is a place or an organization, that
//! fills no recipient, origin or destination, while a referent inside its own
//! words that no role holds is a thing (not a person, place or
//! organization). Which of recipient, destination or origin the party takes
//! depends on the direction the words state, so the database never re-files
//! it: the memory is composed once more, told which facts have that shape.
//! The second composition replaces the first only when it decodes at least
//! as many facts; otherwise, or when it still has the shape, the memory
//! commits as composed and the outcome is counted.
//!
//! - "I need to return some boots to Ulvo" composed as return → Ulvo with
//!   "boots" a referent of the fact → composed again.
//! - "I visited Ulvo yesterday" (visit → Ulvo, no thing in its words), "I
//!   returned to Paris" (Paris as destination or as object, no thing), "I
//!   called Neria" (a person as object) → composed once.

use brain_core::derivation_timing::{self, MisfiledObject as Outcome};
use brain_core::nodes::assertion_derivation::{
    CandidateEntity, CandidateEntityRef, CandidateOutcome, CandidateRole, CandidateSlot,
    ComposedAssertions, ComposedCandidate,
};
use brain_core::nodes::{EntityKind, StructuralSlot};
use brain_core::time::Span;

use super::super::{ComposeInput, StageOutput};
use super::ground::EMBEDDED_REFERENT;

/// One fact composed with a party or place as the object of an action while
/// its own words name a thing no role holds: the fact's words, the object's
/// words and the thing's words, as spans of the memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MisfiledObject {
    fact: Span,
    party: Span,
    thing: Span,
}

impl MisfiledObject {
    /// The fact's quoted words.
    #[must_use]
    pub const fn fact(&self) -> Span {
        self.fact
    }

    /// The words of the party or place the fact holds as its object.
    #[must_use]
    pub const fn party(&self) -> Span {
        self.party
    }

    /// The words of the thing the fact names in no role.
    #[must_use]
    pub const fn thing(&self) -> Span {
        self.thing
    }
}

/// The decoded facts of `rows` composed with a party or place as an
/// action's object while a thing their words name fills no role.
pub fn misfiled_objects(
    input: &ComposeInput<'_>,
    rows: &[ComposedCandidate],
) -> Vec<MisfiledObject> {
    rows.iter()
        .filter_map(|row| match &row.outcome {
            CandidateOutcome::Decoded(candidate) => Some(candidate),
            CandidateOutcome::Rejected(_) => None,
        })
        .filter_map(|candidate| {
            let parts = candidate.parts();
            if parts.property.is_some() {
                return None;
            }
            let fields = || candidate.fields();
            let moves = fields().any(|field| {
                matches!(
                    field,
                    CandidateRole::Slot {
                        slot: StructuralSlot::Recipient
                            | StructuralSlot::Origin
                            | StructuralSlot::Destination,
                        ..
                    }
                )
            });
            if moves {
                return None;
            }
            let party = fields().find_map(|field| match field {
                CandidateRole::Slot {
                    slot: StructuralSlot::Object,
                    value: CandidateSlot::Entity(entity),
                } if kind_of(input, entity)
                    .is_some_and(|kind| kind.is_place() || kind.is_organization()) =>
                {
                    cited(input, field.value())
                }
                _ => None,
            })?;
            let thing = fields().find_map(|field| match field {
                CandidateRole::Qualifier {
                    label,
                    value: CandidateSlot::Entity(entity),
                } if &**label == EMBEDDED_REFERENT && is_thing(input, entity) => {
                    cited(input, field.value()).filter(|thing| !overlaps(*thing, party))
                }
                // A mention of the fact's words no role cites carries no kind:
                // it is a thing.
                CandidateRole::Qualifier {
                    label,
                    value: CandidateSlot::Literal { .. },
                } if &**label == EMBEDDED_REFERENT => {
                    cited(input, field.value()).filter(|thing| !overlaps(*thing, party))
                }
                _ => None,
            })?;
            let fact = input.verify_citation(parts.span).ok()?.span();
            Some(MisfiledObject { fact, party, thing })
        })
        .collect()
}

/// Which composition of a memory composed again for its misfiled objects
/// commits: the second when it decodes at least one fact and no fewer than
/// the first, else the first. The outcome is counted unless the second
/// commits with no misfiled object left.
pub fn settle<E>(
    input: &ComposeInput<'_>,
    first: StageOutput<ComposedAssertions>,
    second: Result<StageOutput<ComposedAssertions>, E>,
) -> StageOutput<ComposedAssertions> {
    let second = second
        .ok()
        .filter(|second| replaces(first.value(), second.value()));
    let Some(second) = second else {
        derivation_timing::misfiled_object(Outcome::RetryUnusable);
        tracing::debug!(
            target: "brain_extractors::compose_audit",
            "a composition with a misfiled action object was composed again without a usable reply; the first commits",
        );
        return first;
    };
    let outcome = if misfiled_objects(input, second.value().as_slice()).is_empty() {
        Outcome::Refiled
    } else {
        Outcome::StillMisfiled
    };
    derivation_timing::misfiled_object(outcome);
    tracing::debug!(
        target: "brain_extractors::compose_audit",
        outcome = outcome.label(),
        "a composition with a misfiled action object was composed again",
    );
    second
}

/// Whether a second composition of a memory replaces the first: it decodes
/// at least one fact and no fewer than the first.
pub fn replaces(first: &ComposedAssertions, second: &ComposedAssertions) -> bool {
    let decoded = |composed: &ComposedAssertions| {
        composed
            .as_slice()
            .iter()
            .filter(|row| matches!(row.outcome, CandidateOutcome::Decoded(_)))
            .count()
    };
    let second = decoded(second);
    second > 0 && second >= decoded(first)
}

/// A referent that is a thing: neither a person, a place nor an
/// organization, and neither an agent of the memory's source nor the
/// speaker's group. A description's
/// head the composer left unnamed carries no kind and is a thing.
fn is_thing(input: &ComposeInput<'_>, entity: &CandidateEntity) -> bool {
    if matches!(
        entity.reference,
        CandidateEntityRef::Source(_) | CandidateEntityRef::Group(_)
    ) {
        return false;
    }
    kind_of(input, entity)
        .is_none_or(|kind| !(kind.is_person() || kind.is_place() || kind.is_organization()))
}

/// The kind of a referent: its referent label, else its proposed type.
fn kind_of(input: &ComposeInput<'_>, entity: &CandidateEntity) -> Option<EntityKind> {
    let label = match &entity.reference {
        CandidateEntityRef::Finding(id) => input.findings().get(*id).map(|hit| hit.label),
        CandidateEntityRef::Named(named) => named.label,
        CandidateEntityRef::Described(described) => described.kind(),
        CandidateEntityRef::Open(open) => open.kind(),
        CandidateEntityRef::Source(_) | CandidateEntityRef::Group(_) => None,
    };
    label
        .and_then(|label| input.schema().detection_labels().get(label))
        .map(|label| &*label.key)
        .or_else(|| entity.proposed_type.as_ref().map(|kind| kind.base_form()))
        .and_then(EntityKind::of_label)
}

fn cited(input: &ComposeInput<'_>, value: &CandidateSlot) -> Option<Span> {
    let citation = value.citation()?;
    input
        .verify_citation(citation)
        .ok()
        .map(|cited| cited.span())
}

fn overlaps(left: Span, right: Span) -> bool {
    left.start() < right.end() && right.start() < left.end()
}

//! One memory's account of a property is one consistent account: the values it
//! affirms and the values it says have ended are ordered by the memory itself,
//! never left to contest each other in the cell.
//!
//! A memory ends an affirmed value of a subject's property in two ways, both
//! read from the structure of its own facts and never from their words:
//!
//! - it denies that same value of that property ("she moved to Amsterdam; she
//!   no longer lives in Berlin" → Berlin held until the denial holds);
//! - it reports a change of the subject from that value (the change's origin)
//!   to a value it affirms for the same property (the change's destination):
//!   the origin held until the destination holds ("Priya moved from Berlin to
//!   Amsterdam", "the fare rose from €4 to €5").
//!
//! A value whose start precedes the end holds from that start to the end. A
//! value whose own time cites no start inherited the memory's reference
//! instant; when the end is that same instant, the value held up to the end
//! from no stated start. Any other value keeps its own window: one the memory
//! dates at or after the end is a later account, and two values cited for one
//! instant are a disagreement the cell records as a contest. A value already
//! ending where its time says keeps that end.
//!
//! Across memories the cell orders the same pairs by world time: a denial
//! dated after another memory's affirmation of a value that changes ends it
//! at the denial's start, and an affirmation dated after a denial holds over
//! it.

use brain_core::nodes::{AssertionTimeBounds, Role};
use brain_core::{EntityId, StatementObject};

use super::{DatedStarts, FactValidity, StatedPiece};
use crate::space_derivation::assertion_projection::{statement_object, ReplayAssertionEffects};

/// The end each affirmed value of one memory has in that memory's own account.
/// Bounded by the memory's facts, so a scan is the lookup.
#[derive(Debug, Default)]
pub struct OwnEnds(Vec<(OwnValue, u64)>);

/// One value of one property of one subject.
#[derive(Clone, Debug, PartialEq)]
struct OwnValue {
    subject: EntityId,
    property: String,
    object: StatementObject,
}

impl OwnValue {
    fn of(piece: &StatedPiece) -> Self {
        Self {
            subject: piece.subject,
            property: piece.property.clone(),
            object: piece.object.clone(),
        }
    }
}

/// A change one memory reports: its subject left `origin` for `destination`.
struct Change {
    subject: EntityId,
    origin: StatementObject,
    destination: StatementObject,
}

impl OwnEnds {
    pub fn of(
        assertions: &[ReplayAssertionEffects<'_>],
        times: &std::collections::BTreeMap<u32, Option<AssertionTimeBounds>>,
        dated_starts: &DatedStarts,
        text: &str,
    ) -> Self {
        let mut stated: Vec<(StatedPiece, Option<u64>)> = Vec::new();
        let mut changes: Vec<Change> = Vec::new();
        for projected in assertions {
            let assertion = projected.row.assertion();
            if assertion.nested() {
                continue;
            }
            changes.extend(Change::of(assertion, text));
            let Some(statement) = projected.effects.statement.as_ref() else {
                continue;
            };
            let Some(piece) = StatedPiece::of(assertion, &statement.object) else {
                continue;
            };
            let validity = FactValidity::of(
                assertion,
                assertion,
                Some(statement),
                times.get(&projected.row.id().ordinal()).copied().flatten(),
                projected.effects.reference_unix_nanos,
                dated_starts,
            );
            stated.push((piece, validity.from));
        }

        let mut ends = Self::default();
        for (piece, from) in &stated {
            let Some(from) = *from else {
                continue;
            };
            if !piece.affirmed {
                ends.record(OwnValue::of(piece), from);
                continue;
            }
            for change in changes.iter().filter(|change| {
                change.subject == piece.subject && change.destination == piece.object
            }) {
                ends.record(
                    OwnValue {
                        subject: piece.subject,
                        property: piece.property.clone(),
                        object: change.origin.clone(),
                    },
                    from,
                );
            }
        }
        ends
    }

    /// The earliest end the memory gives `value`.
    fn record(&mut self, value: OwnValue, end: u64) {
        match self.0.iter_mut().find(|(known, _)| *known == value) {
            Some((_, earliest)) => *earliest = (*earliest).min(end),
            None => self.0.push((value, end)),
        }
    }

    fn end_of(&self, value: &OwnValue) -> Option<u64> {
        self.0
            .iter()
            .find(|(known, _)| known == value)
            .map(|(_, end)| *end)
    }

    /// The window of the affirmed value `piece`, which held `validity`, once
    /// the memory's own end of it applies. `cited_start` says whether the
    /// value's start came from a time the memory cites for it.
    pub fn close(&self, piece: &StatedPiece, cited_start: bool, validity: &mut FactValidity) {
        if !piece.affirmed || validity.to.is_some() {
            return;
        }
        let Some(end) = self.end_of(&OwnValue::of(piece)) else {
            return;
        };
        match validity.from {
            Some(from) if from < end => validity.to = Some(end),
            Some(from) if from == end && !cited_start => {
                validity.from = None;
                validity.to = Some(end);
            }
            Some(_) => {}
            None => validity.to = Some(end),
        }
    }
}

impl Change {
    /// The change an assertion reports, when it names its subject, the value
    /// the subject left and a different value it reached.
    fn of(assertion: &brain_core::nodes::Assertion, text: &str) -> Option<Self> {
        let subject = crate::space_assertion::subject_entity(assertion)?;
        let mut origin = None;
        let mut destination = None;
        for role in assertion.roles() {
            match role {
                Role::Origin(filler) if origin.is_none() => origin = statement_object(filler, text),
                Role::Destination(filler) if destination.is_none() => {
                    destination = statement_object(filler, text);
                }
                _ => {}
            }
        }
        let (origin, destination) = (origin?, destination?);
        (origin != destination).then_some(Self {
            subject,
            origin,
            destination,
        })
    }
}

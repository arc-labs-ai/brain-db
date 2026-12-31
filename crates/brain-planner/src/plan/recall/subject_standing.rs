//! Which entities a cue's subject may decide an answer from.
//!
//! An entity decides an answer when its identity is known or the reference
//! reaching it is resolved: a Confirmed entity however it is reached, or an
//! Open entity — created from a name or description nothing matched —
//! reached through a key exactly one entity holds (a name, a stated alias or
//! a description, anchored or not). An Open entity reached through no key,
//! or through a key several entities hold, is an unresolved reference: found
//! but not known. Its facts and memories stay retrievable as evidence, but
//! nothing decided from a bound subject (a single-claim shape, a set's holder
//! and completeness, an empty answer, a premise's asked entities, a grounded
//! cell or path) is ever decided from it:
//!
//! - a span naming only unresolved entities binds no subject and keeps them
//!   as its unresolved entities;
//! - a span naming deciding and unresolved entities binds the deciding ones
//!   only;
//! - one deciding entity resolves the span, several leave it ambiguous among
//!   them.

use brain_core::EntityId;
use brain_metadata::EntityStanding;

use super::slots::SlotResolution;

/// How a subject reached the entity it names.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Reach {
    /// Through a key exactly one entity holds.
    SoleHolder,
    /// Through a key several entities hold.
    SharedKey,
    /// Through no key: words alone, or a stored claim's subject.
    NoKey,
}

/// One entity a subject names, with whether its identity is known.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NamedEntity {
    entity: EntityId,
    standing: EntityStanding,
}

impl NamedEntity {
    #[must_use]
    pub const fn new(entity: EntityId, standing: EntityStanding) -> Self {
        Self { entity, standing }
    }

    /// Whether the entity, reached by `reach`, may decide an answer: it is
    /// Confirmed, or it is Open and the one entity holding the key reaching
    /// it.
    #[must_use]
    pub const fn decides(self, reach: Reach) -> bool {
        match (self.standing, reach) {
            (EntityStanding::Confirmed, _) | (EntityStanding::Open, Reach::SoleHolder) => true,
            (EntityStanding::Open, Reach::SharedKey | Reach::NoKey) => false,
        }
    }
}

/// A subject span's binding: the entities that decide it, and the
/// unresolved entities it names that only evidence an answer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SubjectBinding {
    deciding: SlotResolution<EntityId>,
    unresolved: Vec<EntityId>,
}

impl SubjectBinding {
    /// The binding of a span whose key names `named`: a resolved key is held
    /// by its one entity, an ambiguous key by each of several. One deciding
    /// entity resolves the span, several leave it ambiguous among them, none
    /// leaves it unknown; every unresolved entity is kept aside, once each,
    /// in lookup order.
    #[must_use]
    pub fn of(named: SlotResolution<NamedEntity>) -> Self {
        let (named, reach) = match named {
            SlotResolution::Unknown => (Vec::new(), Reach::NoKey),
            SlotResolution::Resolved(entity) => (vec![entity], Reach::SoleHolder),
            SlotResolution::Ambiguous(entities) => (entities, Reach::SharedKey),
        };
        let mut deciding: Vec<EntityId> = Vec::new();
        let mut unresolved: Vec<EntityId> = Vec::new();
        for named in named {
            let kept = if named.decides(reach) {
                &mut deciding
            } else {
                &mut unresolved
            };
            if !kept.contains(&named.entity) {
                kept.push(named.entity);
            }
        }
        let deciding = match deciding.len() {
            0 => SlotResolution::Unknown,
            1 => SlotResolution::Resolved(deciding[0]),
            _ => SlotResolution::Ambiguous(deciding),
        };
        Self {
            deciding,
            unresolved,
        }
    }

    /// The entities deciding the span.
    #[must_use]
    pub const fn deciding(&self) -> &SlotResolution<EntityId> {
        &self.deciding
    }

    /// The unresolved entities the span names.
    #[must_use]
    pub fn unresolved(&self) -> &[EntityId] {
        &self.unresolved
    }

    /// Whether the span names only unresolved entities: something found
    /// whose identity is not known.
    #[must_use]
    pub fn only_unresolved(&self) -> bool {
        matches!(self.deciding, SlotResolution::Unknown) && !self.unresolved.is_empty()
    }
}

#[cfg(test)]
#[path = "subject_standing_tests.rs"]
mod tests;

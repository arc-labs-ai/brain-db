//! The single-valued properties a space already records for the referents a
//! memory names.
//!
//! A memory that updates a fact must land in the same (subject, property)
//! cell as the fact it updates, or the earlier value is never superseded.
//! Before composing a memory, the owner reads the cells of every space entity
//! whose name the memory spells and offers them to the composer; a fact that
//! states a new value of one of them cites it, and the fact then takes that
//! cell's holder as its subject and that cell's property name, whatever words
//! the memory used for either.
//!
//! - Chat, earlier "the team standup moves to 10:00" (holder `team standup`,
//!   property `start time`); later "Our team standup is at 9:30" cites it and
//!   is filed under `start time`, not `scheduled time`.
//! - Contract, earlier "the contract renews at $48,000 per year" (holder
//!   `contract`, property `annual price`); later "the renewal drops to
//!   $45,000" cites it and binds its subject to `contract`.
//! - Clinical note, earlier "Patient's blood pressure 150/95" (holder
//!   `patient`, property `blood pressure`); later "BP now 130/85" cites it.

use super::property::{PropertyValues, StateProperty};

/// One single-valued property the space records for an entity: the
/// holder's name as the memory spells it, the property's name, and the
/// value currently recorded, when it is a value rather than an entity.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct KnownProperty {
    holder: Box<str>,
    property: StateProperty,
    value: Option<Box<str>>,
}

impl KnownProperty {
    /// Longest value text offered beside a known property, in bytes.
    pub const MAX_VALUE_BYTES: usize = 128;

    /// A known property of `holder`; `None` when the holder is blank or the
    /// property name cannot name a property. A longer value is cut at a
    /// character boundary.
    #[must_use]
    pub fn new(holder: &str, property: &str, value: Option<&str>) -> Option<Self> {
        let holder = holder.trim();
        if holder.is_empty() {
            return None;
        }
        let property = StateProperty::new(property, PropertyValues::One).ok()?;
        let value = value
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| {
                let mut end = value.len().min(Self::MAX_VALUE_BYTES);
                while !value.is_char_boundary(end) {
                    end -= 1;
                }
                value[..end].into()
            });
        Some(Self {
            holder: holder.into(),
            property,
            value,
        })
    }

    /// The holder's name, as the memory spells it.
    #[must_use]
    pub fn holder(&self) -> &str {
        &self.holder
    }

    /// The single-valued property a fact citing this cell states.
    #[must_use]
    pub const fn property(&self) -> &StateProperty {
        &self.property
    }

    /// The value the space currently records, when it is a value.
    #[must_use]
    pub fn value(&self) -> Option<&str> {
        self.value.as_deref()
    }
}

/// The known properties offered to one memory's composition, in offer order;
/// a composer cites one by its position. Bounded by [`KnownProperties::MAX`].
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct KnownProperties(Vec<KnownProperty>);

static NONE: KnownProperties = KnownProperties(Vec::new());

impl KnownProperties {
    /// Most known properties offered to one memory.
    pub const MAX: usize = 32;

    /// The first [`Self::MAX`] distinct `(holder, property)` cells of `rows`.
    #[must_use]
    pub fn new(rows: impl IntoIterator<Item = KnownProperty>) -> Self {
        let mut kept: Vec<KnownProperty> = Vec::new();
        for row in rows {
            if kept.len() == Self::MAX {
                break;
            }
            let repeated = kept.iter().any(|known| {
                known.property == row.property && known.holder.eq_ignore_ascii_case(&row.holder)
            });
            if !repeated {
                kept.push(row);
            }
        }
        Self(kept)
    }

    /// No known properties.
    #[must_use]
    pub fn none() -> &'static Self {
        &NONE
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    #[must_use]
    pub fn as_slice(&self) -> &[KnownProperty] {
        &self.0
    }

    /// The known property a composer cites by `key` (`p1` is the first).
    #[must_use]
    pub fn cited(&self, key: &str) -> Option<&KnownProperty> {
        let index: usize = key.trim().strip_prefix('p')?.parse().ok()?;
        self.0.get(index.checked_sub(1)?)
    }

    /// The key a composer cites the known property at `index` by.
    #[must_use]
    pub fn key(index: usize) -> String {
        format!("p{}", index + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cited_key_names_the_offered_cell_in_each_domain() {
        let known = KnownProperties::new([
            KnownProperty::new("team standup", "Start  Time", Some("T10:00")).unwrap(),
            KnownProperty::new("contract", "annual price", Some("$48,000 per year")).unwrap(),
            KnownProperty::new("patient", "blood pressure", None).unwrap(),
        ]);
        assert_eq!(known.cited("p1").unwrap().property().name(), "start time");
        assert_eq!(known.cited(" p2 ").unwrap().holder(), "contract");
        assert_eq!(known.cited("p3").unwrap().value(), None);
        assert_eq!(known.cited("p0"), None);
        assert_eq!(known.cited("p4"), None);
        assert_eq!(known.cited("start time"), None);
        assert_eq!(KnownProperties::key(1), "p2");
    }

    #[test]
    fn known_properties_are_distinct_cells_and_bounded() {
        let rows = (0..KnownProperties::MAX + 5)
            .map(|index| KnownProperty::new(&format!("sensor {index}"), "reading", None).unwrap());
        assert_eq!(
            KnownProperties::new(rows).as_slice().len(),
            KnownProperties::MAX
        );
        let repeated = KnownProperties::new([
            KnownProperty::new("Tenant", "notice period", Some("60 days")).unwrap(),
            KnownProperty::new("tenant", "Notice Period", Some("30 days")).unwrap(),
        ]);
        assert_eq!(repeated.as_slice().len(), 1);
        assert!(KnownProperty::new(" ", "reading", None).is_none());
        let long = "é".repeat(KnownProperty::MAX_VALUE_BYTES);
        let cut = KnownProperty::new("pump", "pressure", Some(&long)).unwrap();
        assert!(cut.value().unwrap().len() <= KnownProperty::MAX_VALUE_BYTES);
    }
}

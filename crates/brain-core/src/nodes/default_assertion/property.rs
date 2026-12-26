//! The property of its subject whose value an assertion states.

use crate::nodes::assertion::MAX_PROPERTY_NAME_BYTES;

/// The named property of the assertion's subject whose value the assertion's
/// object states, and whether the subject holds one value of it at a time.
///
/// The name is the plainest generic noun phrase for the property, without the
/// subject, the value, the time or the verb. It is stored lowercased with
/// whitespace runs collapsed, so two memories naming one property in different
/// case or spacing name the same property.
///
/// - Sensor "T-12 now reads 36.1 C" → `name=temperature reading, values=one`.
/// - Contract "the renewal drops to $45,000 per year" → `name=annual price, values=one`.
/// - Chat "Leah also plays chess" → `name=hobby, values=many`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StateProperty {
    name: Box<str>,
    values: PropertyValues,
}

/// How many values of a property a subject holds at one time.
///
/// - Clinical note "BP 130/85" → `values=one`: a new reading replaces the old one.
/// - Personal note "speaks Hindi and Tamil" → `values=many`: each language accumulates.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PropertyValues {
    /// The subject holds one value at a time: a later value replaces an earlier one.
    One,
    /// Values accumulate: a new value joins the earlier ones.
    Many,
}

/// A property name that cannot identify a property.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PropertyError {
    #[error("property name must contain text")]
    Empty,
    #[error("property name exceeds {MAX_PROPERTY_NAME_BYTES} bytes")]
    TooLong,
}

impl StateProperty {
    /// A property under its normalized name.
    ///
    /// # Errors
    /// [`PropertyError::Empty`] when the name holds no text and
    /// [`PropertyError::TooLong`] when the normalized name is over the limit.
    pub fn new(name: &str, values: PropertyValues) -> Result<Self, PropertyError> {
        let mut normalized = String::with_capacity(name.len());
        for word in name.split_whitespace() {
            if !normalized.is_empty() {
                normalized.push(' ');
            }
            normalized.extend(word.chars().flat_map(char::to_lowercase));
        }
        if normalized.is_empty() {
            return Err(PropertyError::Empty);
        }
        if normalized.len() > MAX_PROPERTY_NAME_BYTES {
            return Err(PropertyError::TooLong);
        }
        Ok(Self {
            name: normalized.into_boxed_str(),
            values,
        })
    }

    /// The normalized property name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn values(&self) -> PropertyValues {
        self.values
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn property_names_differing_only_in_case_or_spacing_name_one_property() {
        let a = StateProperty::new("  Temperature\tReading ", PropertyValues::One).unwrap();
        let b = StateProperty::new("temperature reading", PropertyValues::One).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.name(), "temperature reading");
    }

    #[test]
    fn a_property_needs_a_bounded_name() {
        assert_eq!(
            StateProperty::new(" \n", PropertyValues::Many),
            Err(PropertyError::Empty)
        );
        assert_eq!(
            StateProperty::new(
                &"a".repeat(MAX_PROPERTY_NAME_BYTES + 1),
                PropertyValues::One
            ),
            Err(PropertyError::TooLong)
        );
    }
}

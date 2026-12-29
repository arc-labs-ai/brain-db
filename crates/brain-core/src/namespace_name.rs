//! The registry, DSL and storage share the namespace-name rule `[a-z0-9][a-z0-9_-]*`,
//! with a maximum of [`NAMESPACE_NAME_MAX_LEN`] bytes.

/// A namespace name that satisfies the registry's length and character rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NamespaceName(String);

impl NamespaceName {
    /// Validate and retain the name exactly as supplied.
    ///
    /// # Errors
    /// Returns [`InvalidNamespaceName`] if the name violates the namespace-name rule.
    pub fn parse(name: &str) -> Result<Self, InvalidNamespaceName> {
        validate_namespace_name(name)?;
        Ok(Self(name.to_owned()))
    }

    /// Borrow the validated name as a string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Longest namespace name this engine accepts, in bytes.
pub const NAMESPACE_NAME_MAX_LEN: usize = 64;

/// Why a namespace name was refused.
#[derive(thiserror::Error, Debug, Clone, Copy, PartialEq, Eq)]
pub enum InvalidNamespaceName {
    #[error("a namespace name must not be empty")]
    Empty,
    #[error("a namespace name may be at most {NAMESPACE_NAME_MAX_LEN} bytes")]
    TooLong,
    #[error("a namespace name must match [a-z0-9][a-z0-9_-]*")]
    Shape,
}

/// Admit `name` as a namespace.
///
/// Request headers and the `act_as` selector require a nonempty ASCII name.
/// Tenants read the name back in identifiers they must be able to type.
/// On disk, the namespace's storage UUID names its directory.
/// Validation preserves the supplied name exactly. Rewriting two tenants' names
/// to the same value would merge their scopes.
///
/// # Errors
/// Returns [`InvalidNamespaceName`] with the rule the candidate violated.
pub fn validate_namespace_name(name: &str) -> Result<(), InvalidNamespaceName> {
    let Some((&first, rest)) = name.as_bytes().split_first() else {
        return Err(InvalidNamespaceName::Empty);
    };
    if name.len() > NAMESPACE_NAME_MAX_LEN {
        return Err(InvalidNamespaceName::TooLong);
    }
    if !first.is_ascii_lowercase() && !first.is_ascii_digit() {
        return Err(InvalidNamespaceName::Shape);
    }
    if rest.iter().all(|&byte| {
        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_' || byte == b'-'
    }) {
        Ok(())
    } else {
        Err(InvalidNamespaceName::Shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn namespace_name_refuses_empty_input() {
        assert_eq!(NamespaceName::parse(""), Err(InvalidNamespaceName::Empty));
    }

    #[test]
    fn namespace_name_enforces_the_byte_limit() {
        let max = "a".repeat(64);
        assert_eq!(NamespaceName::parse(&max).unwrap().as_str(), max.as_str());
        let too_long = "a".repeat(65);
        assert_eq!(
            validate_namespace_name(&too_long),
            Err(InvalidNamespaceName::TooLong)
        );
    }

    #[test]
    fn namespace_name_accepts_leading_digits_and_internal_separators() {
        let name = "1acme-west_ops";
        assert_eq!(NamespaceName::parse(name).unwrap().as_str(), name);
    }

    #[test]
    fn namespace_name_refuses_invalid_characters() {
        for name in ["-acme", "_acme", "Acme", "acmeWest", "acmé"] {
            assert_eq!(
                NamespaceName::parse(name),
                Err(InvalidNamespaceName::Shape),
                "{name}"
            );
        }
    }
}

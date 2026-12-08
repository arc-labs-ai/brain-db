//! The declarations a space schema holds and the bounds they live within.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use brain_core::{Cardinality, PredicateFacts, StatementKind};
use brain_protocol::schema::validator::{validate_predicate_name, validate_relation_type_name};

use super::SpaceSchemaInvalid;
use crate::system_schema::SYSTEM_SCHEMA_NAMESPACE;

/// The most entity types one space schema declares.
pub const MAX_SPACE_ENTITY_TYPES: usize = 256;
/// The most predicates one space schema declares.
pub const MAX_SPACE_PREDICATES: usize = 1024;
/// The most relation types one space schema declares.
pub const MAX_SPACE_RELATION_TYPES: usize = 256;
/// The most names one drop removes: every declaration a schema can hold.
pub const MAX_SPACE_DROP_NAMES: usize =
    MAX_SPACE_ENTITY_TYPES + MAX_SPACE_PREDICATES + MAX_SPACE_RELATION_TYPES;

/// A declaration's `"<namespace>:<name>"`. The namespace is a valid namespace
/// name other than the reserved system one; the name starts with a letter or
/// digit and continues with letters, digits, `_` or `-`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct QualifiedName(String);

impl QualifiedName {
    pub fn new(qualified: &str) -> Result<Self, SpaceSchemaInvalid> {
        let invalid = |reason: String| SpaceSchemaInvalid::Name {
            name: qualified.to_owned(),
            reason,
        };
        let Some((namespace, name)) = qualified.split_once(':') else {
            return Err(invalid("must be <namespace>:<name>".to_owned()));
        };
        brain_core::validate_namespace_name(namespace)
            .map_err(|error| invalid(format!("namespace {error}")))?;
        if namespace == SYSTEM_SCHEMA_NAMESPACE {
            return Err(SpaceSchemaInvalid::ReservedNamespace(qualified.to_owned()));
        }
        validate_predicate_name(name).map_err(|error| invalid(format!("name {error}")))?;
        Ok(Self(qualified.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The part after the namespace.
    #[must_use]
    pub fn local_name(&self) -> &str {
        self.0
            .split_once(':')
            .map_or(self.0.as_str(), |(_, name)| name)
    }
}

impl Borrow<str> for QualifiedName {
    fn borrow(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for QualifiedName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// How many values a predicate holds per subject.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PredicateCardinality {
    /// One current value: a new claim supersedes the prior one. This is what
    /// the predicate registry records as stateful.
    Single,
    /// Values accumulate.
    Multi,
}

impl PredicateCardinality {
    /// The cardinality the truth ladder reads for a cell of this predicate.
    #[must_use]
    pub const fn ladder(self) -> Cardinality {
        match self {
            Self::Single => Cardinality::ManyToOne,
            Self::Multi => Cardinality::OneToMany,
        }
    }
}

/// A predicate a space declares.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PredicateDecl {
    name: QualifiedName,
    cardinality: PredicateCardinality,
    volatile: bool,
    kind: Option<StatementKind>,
}

impl PredicateDecl {
    /// `kind` constrains the predicate's claims to one built-in kind; `None`
    /// admits every kind. A user-declared kind is refused.
    pub fn new(
        name: QualifiedName,
        cardinality: PredicateCardinality,
        volatile: bool,
        kind: Option<StatementKind>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        if let Some(kind) = kind {
            if !kind.is_builtin() {
                return Err(SpaceSchemaInvalid::CustomKind(kind.as_u8()));
            }
        }
        Ok(Self {
            name,
            cardinality,
            volatile,
            kind,
        })
    }

    #[must_use]
    pub fn name(&self) -> &QualifiedName {
        &self.name
    }
    #[must_use]
    pub fn cardinality(&self) -> PredicateCardinality {
        self.cardinality
    }
    /// A single-valued predicate retires its prior claim on write.
    #[must_use]
    pub fn is_stateful(&self) -> bool {
        self.cardinality == PredicateCardinality::Single
    }
    /// The value legitimately changes over time, so a later `valid_from`
    /// supersedes rather than contests.
    #[must_use]
    pub fn volatile(&self) -> bool {
        self.volatile
    }
    #[must_use]
    pub fn kind(&self) -> Option<StatementKind> {
        self.kind
    }

    /// What the truth ladder is told about this predicate, before the claim
    /// kind's own cardinality is added.
    #[must_use]
    pub fn facts(&self) -> PredicateFacts {
        PredicateFacts {
            cardinality: self.cardinality.ladder(),
            volatile: self.volatile,
        }
    }
}

/// A relation type a space declares. An absent endpoint admits any entity
/// type; a named one is a type the space declares or a system type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RelationTypeDecl {
    name: QualifiedName,
    from: Option<String>,
    to: Option<String>,
}

impl RelationTypeDecl {
    /// The local name matches `[a-z][a-z0-9_]*`; each named endpoint is a
    /// qualified entity type name, a `brain:` one included.
    pub fn new(
        name: QualifiedName,
        from: Option<&str>,
        to: Option<&str>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        validate_relation_type_name(name.local_name()).map_err(|error| {
            SpaceSchemaInvalid::Name {
                name: name.to_string(),
                reason: format!("relation type {error}"),
            }
        })?;
        Ok(Self {
            name,
            from: from.map(endpoint).transpose()?,
            to: to.map(endpoint).transpose()?,
        })
    }

    #[must_use]
    pub fn name(&self) -> &QualifiedName {
        &self.name
    }
    #[must_use]
    pub fn from(&self) -> Option<&str> {
        self.from.as_deref()
    }
    #[must_use]
    pub fn to(&self) -> Option<&str> {
        self.to.as_deref()
    }

    fn endpoints(&self) -> impl Iterator<Item = &str> {
        self.from.iter().chain(self.to.iter()).map(String::as_str)
    }
}

/// A relation endpoint: a system entity type or a valid space one.
fn endpoint(name: &str) -> Result<String, SpaceSchemaInvalid> {
    match name.split_once(':') {
        Some((SYSTEM_SCHEMA_NAMESPACE, local)) => {
            validate_predicate_name(local).map_err(|error| SpaceSchemaInvalid::Name {
                name: name.to_owned(),
                reason: format!("name {error}"),
            })?;
            Ok(name.to_owned())
        }
        _ => QualifiedName::new(name).map(|name| name.0),
    }
}

/// A set of declarations, each name at most once per category and each
/// category within its bound.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpaceSchemaDecls {
    entity_types: BTreeSet<QualifiedName>,
    predicates: BTreeMap<QualifiedName, PredicateDecl>,
    relation_types: BTreeMap<QualifiedName, RelationTypeDecl>,
}

impl SpaceSchemaDecls {
    /// Refuses a name repeated within a category and a category above its
    /// bound.
    pub fn new(
        entity_types: Vec<QualifiedName>,
        predicates: Vec<PredicateDecl>,
        relation_types: Vec<RelationTypeDecl>,
    ) -> Result<Self, SpaceSchemaInvalid> {
        let mut decls = Self::default();
        for name in entity_types {
            if !decls.entity_types.insert(name.clone()) {
                return Err(SpaceSchemaInvalid::Duplicate(name.0));
            }
        }
        for decl in predicates {
            if let Some(prior) = decls.predicates.insert(decl.name.clone(), decl) {
                return Err(SpaceSchemaInvalid::Duplicate(prior.name.0));
            }
        }
        for decl in relation_types {
            if let Some(prior) = decls.relation_types.insert(decl.name.clone(), decl) {
                return Err(SpaceSchemaInvalid::Duplicate(prior.name.0));
            }
        }
        decls
            .check_bounds()
            .map_err(|(kind, limit)| SpaceSchemaInvalid::TooMany { kind, limit })?;
        Ok(decls)
    }

    pub fn entity_types(&self) -> impl Iterator<Item = &QualifiedName> {
        self.entity_types.iter()
    }
    pub fn predicates(&self) -> impl Iterator<Item = &PredicateDecl> {
        self.predicates.values()
    }
    pub fn relation_types(&self) -> impl Iterator<Item = &RelationTypeDecl> {
        self.relation_types.values()
    }
    #[must_use]
    pub fn predicate(&self, name: &str) -> Option<&PredicateDecl> {
        self.predicates.get(name)
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entity_types.is_empty() && self.predicates.is_empty() && self.relation_types.is_empty()
    }

    /// `self` with every declaration of `other` added, a same-named one
    /// replaced.
    #[must_use]
    pub fn merged(&self, other: &Self) -> Self {
        let mut merged = self.clone();
        merged
            .entity_types
            .extend(other.entity_types.iter().cloned());
        merged.predicates.extend(
            other
                .predicates
                .iter()
                .map(|(name, decl)| (name.clone(), decl.clone())),
        );
        merged.relation_types.extend(
            other
                .relation_types
                .iter()
                .map(|(name, decl)| (name.clone(), decl.clone())),
        );
        merged
    }

    /// `self` without the named declarations. A name no category holds is
    /// returned as the error.
    pub fn without(&self, names: &[QualifiedName]) -> Result<Self, QualifiedName> {
        let mut kept = self.clone();
        for name in names {
            let removed = kept.entity_types.remove(name)
                | kept.predicates.remove(name).is_some()
                | kept.relation_types.remove(name).is_some();
            if !removed {
                return Err(name.clone());
            }
        }
        Ok(kept)
    }

    /// The category above its bound, with the bound.
    pub fn check_bounds(&self) -> Result<(), (&'static str, usize)> {
        if self.entity_types.len() > MAX_SPACE_ENTITY_TYPES {
            return Err(("entity types", MAX_SPACE_ENTITY_TYPES));
        }
        if self.predicates.len() > MAX_SPACE_PREDICATES {
            return Err(("predicates", MAX_SPACE_PREDICATES));
        }
        if self.relation_types.len() > MAX_SPACE_RELATION_TYPES {
            return Err(("relation types", MAX_SPACE_RELATION_TYPES));
        }
        Ok(())
    }

    /// The first relation endpoint that names a space entity type this
    /// schema does not declare, as `(relation, endpoint)`.
    pub fn undeclared_endpoint(&self) -> Option<(String, String)> {
        self.relation_types.values().find_map(|relation| {
            relation
                .endpoints()
                .find(|endpoint| {
                    endpoint.split_once(':').map(|(namespace, _)| namespace)
                        != Some(SYSTEM_SCHEMA_NAMESPACE)
                        && !self.entity_types.contains(*endpoint)
                })
                .map(|endpoint| (relation.name.0.clone(), endpoint.to_owned()))
        })
    }
}

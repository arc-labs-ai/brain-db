//! `entity_types` table — user-declared entity types.
//!
//! The attribute schema is stored as an opaque `Vec<u8>` blob; the
//! typed AST is defined by the schema DSL.

use crate::impl_redb_rkyv_value;
use brain_core::EntityTypeId;
use redb::TableDefinition;

pub const ENTITY_TYPES_TABLE: TableDefinition<'static, u32, EntityTypeDefinition> =
    TableDefinition::new("entity_types");

/// `entity_types_by_scope` — secondary index for
/// `(namespace_id, space, name) → EntityTypeId`.
///
/// `namespace_id` is the same tenant key every other row carries
/// (`RowScope.namespace_id`), so an entity type is scoped at least as
/// tightly as the entities that use it. Two tenants may therefore
/// declare the same type name without colliding.
///
/// `space` narrows one level further. A namespace is the tenant; a space
/// is one application inside it, and two applications in one company do
/// not necessarily share a domain model — a sales copilot's `Stage` has
/// nothing to do with a support bot's, and unioning them into one tenant
/// registry pollutes both extractors with the other's vocabulary.
///
/// [`SPACE_BASE`] (all-zero) is the NAMESPACE-WIDE row: the tenant's own
/// base schema, which every space in it sees. A non-zero space is an
/// OVERLAY that only that space sees, and which shadows the base for the
/// same name. The resolution chain is
/// `(ns, space) → (ns, base) → (SYSTEM, base)` — see
/// [`crate::entity::types::entity_type_lookup`].
///
/// A tenant that never uploads a space overlay keys every row at
/// `SPACE_BASE`, so the common shape pays nothing for this.
///
/// [`SPACE_BASE`]: crate::tables::scope::SPACE_BASE
pub const ENTITY_TYPES_BY_SCOPE_TABLE: TableDefinition<
    'static,
    (u32, [u8; 16], &'static str),
    u32,
> = TableDefinition::new("entity_types_by_scope");

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityTypeDefinition {
    pub entity_type_id: u32,
    pub name: String,
    /// Owning tenant. `NamespaceId::SYSTEM` for the built-ins (Person,
    /// Organization, …), which stay shared across every namespace.
    pub namespace_id: u32,
    /// rkyv-encoded attribute schema. The schema DSL defines the typed
    /// shape; this layer stores it as an opaque payload.
    pub schema_blob: Vec<u8>,
    pub created_at_unix_nanos: u64,
}

impl EntityTypeDefinition {
    #[must_use]
    pub fn new(
        id: EntityTypeId,
        namespace_id: u32,
        name: String,
        schema_blob: Vec<u8>,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            entity_type_id: id.raw(),
            name,
            namespace_id,
            schema_blob,
            created_at_unix_nanos,
        }
    }

    #[must_use]
    pub fn id(&self) -> EntityTypeId {
        EntityTypeId::from(self.entity_type_id)
    }
}

impl_redb_rkyv_value!(EntityTypeDefinition, "brain_metadata::EntityTypeDefinition");

/// The longest class noun, in UTF-8 bytes, that is interned as a type.
pub const OPEN_CLASS_NAME_MAX_BYTES: usize = 64;

/// A generic class noun ("tournament", "board game") as it is interned:
/// trimmed, inner whitespace collapsed to one space, lowercased, at most
/// [`OPEN_CLASS_NAME_MAX_BYTES`], with no control character and no `:` (a
/// type label is rendered as a `brain:<Name>` qualified name).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct OpenClassName(String);

/// Why a class noun cannot be interned.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OpenClassNameError {
    #[error("class name is empty")]
    Empty,
    #[error("class name is {0} bytes, over {OPEN_CLASS_NAME_MAX_BYTES}")]
    TooLong(usize),
    #[error("class name contains a control character or ':'")]
    ForbiddenCharacter,
}

impl OpenClassName {
    /// Normalize a class noun, refusing one that cannot name a type.
    pub fn parse(raw: &str) -> Result<Self, OpenClassNameError> {
        let mut name = String::with_capacity(raw.len());
        for word in raw.split_whitespace() {
            if !name.is_empty() {
                name.push(' ');
            }
            name.extend(word.chars().flat_map(char::to_lowercase));
        }
        if name.is_empty() {
            return Err(OpenClassNameError::Empty);
        }
        if name.chars().any(|c| c.is_control() || c == ':') {
            return Err(OpenClassNameError::ForbiddenCharacter);
        }
        if name.len() > OPEN_CLASS_NAME_MAX_BYTES {
            return Err(OpenClassNameError::TooLong(name.len()));
        }
        Ok(Self(name))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Why an open class type was not interned.
#[derive(Debug, thiserror::Error)]
pub enum OpenClassTypeError {
    #[error("an open class type is interned in one space, not the namespace base")]
    BaseScope,
    #[error(transparent)]
    Registry(#[from] crate::entity::types::EntityTypeOpError),
}

/// The entity type a class noun names in `scope`'s space, interning it as an
/// open type when no type of that name resolves there.
///
/// A name the space, its namespace base or the built-ins already declare
/// resolves to that declared type, so a class never shadows a declaration.
/// Otherwise the class is registered in the exact space alone, with an empty
/// attribute schema, and later calls return the same id. A class is never
/// interned at the namespace base: what one space's data calls a class is
/// that space's vocabulary.
pub fn intern_open_class_type(
    wtxn: &redb::WriteTransaction,
    scope: crate::tables::scope::RowScope,
    class: &OpenClassName,
    now_unix_nanos: u64,
) -> Result<EntityTypeId, OpenClassTypeError> {
    use crate::entity::types::{entity_type_intern, entity_type_lookup};
    use crate::tables::scope::{TypeScope, SPACE_BASE};

    if scope.space_id_bytes == SPACE_BASE {
        return Err(OpenClassTypeError::BaseScope);
    }
    let types = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    if let Some(declared) = entity_type_lookup(wtxn, types, class.as_str())? {
        return Ok(declared.id());
    }
    Ok(entity_type_intern(
        wtxn,
        types,
        class.as_str(),
        Vec::new(),
        now_unix_nanos,
    )?)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let et = EntityTypeDefinition::new(
            EntityTypeId::from(7),
            brain_core::NamespaceId::SYSTEM.raw(),
            "Person".into(),
            vec![1, 2, 3, 4],
            1_700_000_000_000_000_000,
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
            t.insert(&et.entity_type_id, &et).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let got = t.get(&et.entity_type_id).unwrap().unwrap().value();
        assert_eq!(got, et);
        assert_eq!(got.id(), EntityTypeId::from(7));
    }

    #[test]
    fn class_names_normalize_to_one_spelling() {
        let name = OpenClassName::parse("  Board\t  GAME ").unwrap();
        assert_eq!(name.as_str(), "board game");
        assert_eq!(OpenClassName::parse(" \n "), Err(OpenClassNameError::Empty));
        assert_eq!(
            OpenClassName::parse("brain:tournament"),
            Err(OpenClassNameError::ForbiddenCharacter)
        );
        assert_eq!(
            OpenClassName::parse(&"x".repeat(OPEN_CLASS_NAME_MAX_BYTES + 1)),
            Err(OpenClassNameError::TooLong(OPEN_CLASS_NAME_MAX_BYTES + 1))
        );
        assert!(OpenClassName::parse(&"x".repeat(OPEN_CLASS_NAME_MAX_BYTES)).is_ok());
    }

    /// A class is interned once per space, in that space alone, and a name a
    /// broader scope declares resolves to the declared type.
    #[test]
    fn open_class_types_are_per_space_and_never_shadow_a_declaration() {
        use crate::entity::types::entity_type_intern;
        use crate::tables::scope::{RowScope, TypeScope, SPACE_BASE};

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let ns = 90;
        let space_a = RowScope::from_bytes(ns, [0xA1; 16]);
        let space_b = RowScope::from_bytes(ns, [0xB2; 16]);
        let tournament = OpenClassName::parse("Tournament").unwrap();
        let dog = OpenClassName::parse("dog").unwrap();

        let wtxn = db.begin_write().unwrap();
        let declared_dog =
            entity_type_intern(&wtxn, TypeScope::base(ns), "dog", vec![9], 1).unwrap();
        let a = intern_open_class_type(&wtxn, space_a, &tournament, 2).unwrap();
        let a_again = intern_open_class_type(&wtxn, space_a, &tournament, 3).unwrap();
        let b = intern_open_class_type(&wtxn, space_b, &tournament, 4).unwrap();
        let a_dog = intern_open_class_type(&wtxn, space_a, &dog, 5).unwrap();
        let base = intern_open_class_type(&wtxn, RowScope::from_bytes(ns, SPACE_BASE), &dog, 6);
        wtxn.commit().unwrap();

        assert_eq!(a, a_again);
        assert_ne!(a, b);
        assert_eq!(a_dog, declared_dog);
        assert!(matches!(base, Err(OpenClassTypeError::BaseScope)));

        let rtxn = db.begin_read().unwrap();
        let index = rtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE).unwrap();
        let a_row = index.get(&(ns, [0xA1; 16], "tournament")).unwrap().unwrap();
        assert_eq!(a_row.value(), a.raw());
        assert!(index
            .get(&(ns, SPACE_BASE, "tournament"))
            .unwrap()
            .is_none());
        let row = rtxn
            .open_table(ENTITY_TYPES_TABLE)
            .unwrap()
            .get(&a.raw())
            .unwrap()
            .unwrap()
            .value();
        assert!(row.schema_blob.is_empty());
        assert_eq!(row.namespace_id, ns);
    }
}

//! `entity_types` table — declared entity types and the open class types a
//! space's data names.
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

/// Where an entity type comes from.
///
/// A declared type is schema vocabulary: extraction prompts, classifier
/// labels and type listings offer it. An open class is data: a class noun a
/// space's memories named, interned so its members can be indexed, and never
/// offered as vocabulary. Declaring the same name in the class's own space
/// turns the class into a declared type under the same id.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityTypeOrigin {
    Declared,
    /// An open class, registered by the earliest write that named it:
    /// `first_seen_lsn` is that write's origin, `None` while only writes with
    /// no origin named it.
    OpenClass {
        first_seen_lsn: Option<u64>,
    },
}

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
    pub origin: EntityTypeOrigin,
}

impl EntityTypeDefinition {
    /// A declared type.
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
            origin: EntityTypeOrigin::Declared,
        }
    }

    /// An open class type: the class noun `name`, with no attribute schema.
    #[must_use]
    pub fn open_class(
        id: EntityTypeId,
        namespace_id: u32,
        name: String,
        first_seen_lsn: Option<u64>,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            origin: EntityTypeOrigin::OpenClass { first_seen_lsn },
            ..Self::new(id, namespace_id, name, Vec::new(), created_at_unix_nanos)
        }
    }

    #[must_use]
    pub fn id(&self) -> EntityTypeId {
        EntityTypeId::from(self.entity_type_id)
    }

    /// Whether this type is schema vocabulary rather than an open class.
    #[must_use]
    pub fn is_declared(&self) -> bool {
        self.origin == EntityTypeOrigin::Declared
    }

    /// This open class as a declared type with `schema_blob`, keeping its id,
    /// name and registration time.
    #[must_use]
    pub fn adopted(self, schema_blob: Vec<u8>) -> Self {
        Self {
            schema_blob,
            origin: EntityTypeOrigin::Declared,
            ..self
        }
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
    intern_open_class_type_ordered(wtxn, scope, class, None, now_unix_nanos)
}

/// [`intern_open_class_type`] for the write at `first_seen`: a class first
/// named by a later write than `first_seen` is registered to this write
/// instead, with its origin and time, so the registration is the earliest
/// write's whatever order the writes commit in.
pub fn intern_open_class_type_ordered(
    wtxn: &redb::WriteTransaction,
    scope: crate::tables::scope::RowScope,
    class: &OpenClassName,
    first_seen: Option<brain_core::derivation_order::OriginKey>,
    now_unix_nanos: u64,
) -> Result<EntityTypeId, OpenClassTypeError> {
    use crate::entity::types::{entity_type_lookup, open_class_type_register};
    use crate::tables::scope::{TypeScope, SPACE_BASE};

    if scope.space_id_bytes == SPACE_BASE {
        return Err(OpenClassTypeError::BaseScope);
    }
    let types = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    if let Some(known) = entity_type_lookup(wtxn, types, class.as_str())? {
        if known.is_declared() {
            return Ok(known.id());
        }
    }
    Ok(open_class_type_register(
        wtxn,
        types,
        class.as_str(),
        first_seen.map(|origin| origin.lsn()),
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

    const NOW: u64 = 1_700_000_000_000_000_000;
    const NS: u32 = 90;
    const SPACE_A: [u8; 16] = [0xA1; 16];
    const SPACE_B: [u8; 16] = [0xB2; 16];

    fn class(db: &redb::Database, space: [u8; 16], noun: &str) -> EntityTypeId {
        let wtxn = db.begin_write().unwrap();
        let name = OpenClassName::parse(noun).unwrap();
        let id = intern_open_class_type(
            &wtxn,
            crate::tables::scope::RowScope::from_bytes(NS, space),
            &name,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    }

    fn declare(
        db: &redb::Database,
        scope: crate::tables::scope::TypeScope,
        name: &str,
        schema_blob: Vec<u8>,
    ) -> Result<EntityTypeId, crate::entity::types::EntityTypeOpError> {
        let wtxn = db.begin_write().unwrap();
        let id =
            crate::entity::types::entity_type_intern(&wtxn, scope, name, schema_blob, NOW + 9)?;
        wtxn.commit().unwrap();
        Ok(id)
    }

    fn listed(db: &redb::Database, scope: crate::tables::scope::TypeScope) -> Vec<String> {
        let rtxn = db.begin_read().unwrap();
        let mut names: Vec<String> = crate::entity::types::entity_type_list_scoped(&rtxn, scope)
            .unwrap()
            .into_iter()
            .map(|row| row.name)
            .collect();
        names.sort();
        names
    }

    fn row(db: &redb::Database, id: EntityTypeId) -> EntityTypeDefinition {
        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let row = t.get(&id.raw()).unwrap().unwrap().value();
        row
    }

    fn members(
        db: &redb::Database,
        space: [u8; 16],
        class: EntityTypeId,
    ) -> Vec<brain_core::EntityId> {
        use crate::tables::entity_class::{entities_of_class, ENTITIES_BY_CLASS_TABLE};
        let rtxn = db.begin_read().unwrap();
        let by_class = rtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
        let scope = crate::tables::scope::RowScope::from_bytes(NS, space);
        entities_of_class(&by_class, scope, class, None, 16).unwrap()
    }

    fn tag(
        db: &redb::Database,
        space: [u8; 16],
        entity: brain_core::EntityId,
        class: EntityTypeId,
    ) {
        use crate::tables::entity_class::{
            tag_entity_class, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
        };
        let wtxn = db.begin_write().unwrap();
        {
            let mut by_class = wtxn.open_table(ENTITIES_BY_CLASS_TABLE).unwrap();
            let mut by_entity = wtxn.open_table(CLASSES_BY_ENTITY_TABLE).unwrap();
            let scope = crate::tables::scope::RowScope::from_bytes(NS, space);
            tag_entity_class(&mut by_class, &mut by_entity, scope, entity, class).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// An open class is data: type listings, classifier labels and the
    /// extraction prompt's type block offer only declared types, while the
    /// class still resolves by name for its members.
    #[test]
    fn open_classes_are_absent_from_type_listings_and_labels() {
        use crate::entity::types::{
            entity_type_label_qnames, entity_type_lookup_rtxn, render_declared_entity_types_block,
        };
        use crate::tables::scope::TypeScope;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        declare(&db, TypeScope::base(NS), "Person", Vec::new()).unwrap();
        declare(&db, TypeScope::space(NS, SPACE_A), "Venue", Vec::new()).unwrap();
        let board_game = class(&db, SPACE_A, "Board Game");

        assert_eq!(
            listed(&db, TypeScope::space(NS, SPACE_A)),
            ["Person", "Venue"]
        );
        assert_eq!(listed(&db, TypeScope::base(NS)), ["Person"]);

        let rtxn = db.begin_read().unwrap();
        let labels = entity_type_label_qnames(&rtxn).unwrap();
        assert_eq!(labels, ["brain:Person", "brain:Venue"]);
        assert_eq!(
            render_declared_entity_types_block(&rtxn).unwrap(),
            "- brain:Person\n- brain:Venue\n"
        );
        let resolved = entity_type_lookup_rtxn(&rtxn, TypeScope::space(NS, SPACE_A), "board game")
            .unwrap()
            .unwrap();
        assert_eq!(resolved.id(), board_game);
        assert!(!resolved.is_declared());
        assert!(matches!(
            resolved.origin,
            EntityTypeOrigin::OpenClass { .. }
        ));
    }

    /// Declaring, in the class's own space, the exact name an open class
    /// holds adopts the class: the id, its registration time and every member
    /// tagged with it stay, and the type is listed from then on.
    #[test]
    fn declaring_a_spaces_open_class_adopts_it_with_its_members() {
        use crate::entity::types::EntityTypeOpError;
        use crate::tables::scope::TypeScope;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let space = TypeScope::space(NS, SPACE_A);
        let tournament = class(&db, SPACE_A, "Tournament");
        let chess_open = brain_core::EntityId::from_bytes([0x33; 16]);
        tag(&db, SPACE_A, chess_open, tournament);
        assert!(listed(&db, space).is_empty());

        let declared = declare(&db, space, "tournament", vec![7]).unwrap();

        assert_eq!(declared, tournament);
        let adopted = row(&db, declared);
        assert!(adopted.is_declared());
        assert_eq!(adopted.schema_blob, [7]);
        assert_eq!(adopted.name, "tournament");
        assert_eq!(adopted.created_at_unix_nanos, NOW);
        assert_eq!(members(&db, SPACE_A, declared), [chess_open]);
        assert_eq!(listed(&db, space), ["tournament"]);
        assert_eq!(class(&db, SPACE_A, "tournament"), declared);

        assert_eq!(
            declare(&db, space, "tournament", vec![7]).unwrap(),
            declared
        );
        assert!(matches!(
            declare(&db, space, "tournament", vec![8]),
            Err(EntityTypeOpError::AlreadyExists { existing_id, .. }) if existing_id == declared
        ));
        assert!(row(&db, declared).is_declared());
    }

    /// Adoption is by exact name in the exact space: another spelling and
    /// another space each declare a type of their own and leave the class open.
    #[test]
    fn only_the_exact_name_in_the_classs_own_space_adopts_it() {
        use crate::tables::scope::TypeScope;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let tournament = class(&db, SPACE_A, "tournament");

        let capitalised =
            declare(&db, TypeScope::space(NS, SPACE_A), "Tournament", Vec::new()).unwrap();
        let elsewhere =
            declare(&db, TypeScope::space(NS, SPACE_B), "tournament", Vec::new()).unwrap();

        assert_ne!(capitalised, tournament);
        assert_ne!(elsewhere, tournament);
        assert!(!row(&db, tournament).is_declared());
        assert_eq!(listed(&db, TypeScope::space(NS, SPACE_A)), ["Tournament"]);
    }

    /// A namespace-base declaration of a name one space holds as an open class
    /// is its own type: the base row is new, the space keeps its class and its
    /// members, the class still wins the name in that space (and so that space
    /// lists no type of that name), and every other space sees the declaration.
    #[test]
    fn a_namespace_base_declaration_leaves_a_spaces_open_class_in_place() {
        use crate::entity::types::entity_type_lookup_rtxn;
        use crate::tables::scope::TypeScope;

        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let tournament = class(&db, SPACE_A, "tournament");
        let chess_open = brain_core::EntityId::from_bytes([0x33; 16]);
        tag(&db, SPACE_A, chess_open, tournament);

        let base = declare(&db, TypeScope::base(NS), "tournament", vec![3]).unwrap();

        assert_ne!(base, tournament);
        assert!(!row(&db, tournament).is_declared());
        assert!(row(&db, base).is_declared());
        assert_eq!(members(&db, SPACE_A, tournament), [chess_open]);
        let rtxn = db.begin_read().unwrap();
        let in_a = entity_type_lookup_rtxn(&rtxn, TypeScope::space(NS, SPACE_A), "tournament")
            .unwrap()
            .unwrap();
        drop(rtxn);
        assert_eq!(in_a.id(), tournament);
        assert!(listed(&db, TypeScope::space(NS, SPACE_A)).is_empty());
        assert_eq!(listed(&db, TypeScope::space(NS, SPACE_B)), ["tournament"]);
        assert_eq!(class(&db, SPACE_A, "tournament"), tournament);
        assert_eq!(class(&db, SPACE_B, "tournament"), base);
    }
}

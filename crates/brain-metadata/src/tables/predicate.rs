//! `predicates` table — interned predicate registry.
//!
//! The row carries `kind_constraint`, `object_type_constraint_byte`,
//! `schema_version`, and `description`. A `predicates_by_scope` index
//! resolves `(qname, space)` to a `PredicateId`. The schema DSL
//! populates user predicates at `SCHEMA_UPLOAD` time; the system schema
//! seeds the five `behavior_*` predicates, and every other predicate is
//! interned on demand from an open-vocabulary write.

use crate::impl_redb_rkyv_value;
use brain_core::PredicateId;
use brain_core::{Predicate, StatementKind};
use redb::TableDefinition;

/// `predicates` table. Key is `PredicateId.raw()` (u32); value is
/// [`PredicateDefinition`].
pub const PREDICATES_TABLE: TableDefinition<'static, u32, PredicateDefinition> =
    TableDefinition::new("predicates");

/// `predicate_id_high_water` — singleton `() -> u32` holding the highest
/// `PredicateId` ever issued in this store.
///
/// Singleton convention: `()` key with `t.get(&())` / `t.insert(&(), &value)`,
/// matching [`crate::tables::next_lsn::NEXT_LSN_TABLE`].
///
/// Predicate ids are allocated from this mark rather than from the highest
/// key present in [`PREDICATES_TABLE`]. Dropping a predicate removes its row,
/// so a scan of live rows would hand the freed id straight back to the next
/// name interned, and every statement still holding that number would start
/// asserting a different predicate. The mark only ever rises, so a freed id
/// stays retired.
///
/// The mark is a singleton because [`PREDICATES_TABLE`] is keyed on the bare
/// id: one id space is shared by every namespace and space in the store.
///
/// A store written before the mark existed has no row. The allocator then
/// seeds the mark from the highest id still witnessed anywhere in the store,
/// including statements, contradiction records, and leftover embeddings that
/// may carry a retired predicate id after its registry row is gone.
pub const PREDICATE_ID_HIGH_WATER_TABLE: TableDefinition<'static, (), u32> =
    TableDefinition::new("predicate_id_high_water");

/// `predicates_by_scope` — secondary index for `(qname, space) →
/// PredicateId`. Key is the canonical `"namespace:name"` paired with the
/// space the declaration belongs to; value is the predicate id.
///
/// A predicate is addressed by its full qname, so the namespace is already
/// part of the key and needs no separate rung — `brain:owns` and `acme:owns`
/// are different predicates and a caller names which one it means. `space`
/// adds the one dimension the key lacked: two applications inside a tenant
/// can mean different things by the same predicate, and before this they
/// shared one row.
///
/// [`SPACE_BASE`] is the namespace-wide declaration. A lookup consults the
/// caller's space first and falls back to the base, so a space that declares
/// nothing of its own behaves exactly as it did when this index was keyed on
/// qname alone.
///
/// `qname` leads the key so every space's copy of one predicate is a
/// contiguous range — that is what lets "is this name declared in any space"
/// be a range scan rather than a table walk.
///
/// [`SPACE_BASE`]: crate::tables::scope::SPACE_BASE
pub const PREDICATES_BY_SCOPE_TABLE: TableDefinition<'static, (&str, [u8; 16]), u32> =
    TableDefinition::new("predicates_by_scope");

/// `predicate_review_queue` — durable record of predicate qnames the
/// extractor coined that NO schema declared. Key is the canonical
/// `"namespace:name"`; value is the number of times it was seen.
///
/// The statement itself is committed and queryable: Brain's predicate
/// vocabulary is open, and a coined name is interned on demand
/// (`SchemaOrigin::ImplicitFromWrite`). This queue exists so an operator
/// can see WHICH names the corpus keeps inventing and promote the
/// recurring ones into a real `SCHEMA_UPLOAD`, rather than scanning the
/// whole predicate registry for implicit rows.
///
/// Written by `predicate_intern_or_get`, read by `predicate_review_list`
/// (surfaced on the admin `/schema/review` endpoint). Nothing reads it on
/// the hot path.
pub const PREDICATE_REVIEW_QUEUE_TABLE: TableDefinition<'static, &str, u64> =
    TableDefinition::new("predicate_review_queue");

/// `predicate_embeddings` — per-predicate semantic vector, keyed by
/// `PredicateId.raw()` (u32). Value is the embedding as little-endian
/// `f32` bytes (BGE-small → 384 dims → 1536 bytes). Written when a
/// predicate is first interned at extraction time; read by the grounded
/// answer engine to match a query's relation against a subject's
/// predicates by cosine (the "two-way match", alongside the exact qname
/// index). Open-vocab predicates are never gated, so this is how a free
/// predicate stays *findable* by a paraphrased question.
pub const PREDICATE_EMBEDDINGS_TABLE: TableDefinition<'static, u32, &[u8]> =
    TableDefinition::new("predicate_embeddings");

/// Origin of a registered predicate. Tracks whether the row was
/// authored by an explicit `SCHEMA_UPLOAD` (strict mode) or interned
/// on demand from an open-vocabulary write (schemaless mode).
///
/// Encoded as a single byte (`origin_byte` below) plus a payload word:
/// for `SchemaDeclared(v)` the word holds the schema version; for
/// `ImplicitFromWrite { first_seen_lsn }` it holds the LSN. An implicit
/// row carries `schema_version = 0`, so query code that filters by
/// version skips it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SchemaOrigin {
    /// Predicate was registered through `SCHEMA_UPLOAD` for the
    /// referenced schema version.
    SchemaDeclared { version: u32 },
    /// Predicate was lazily interned because a STATEMENT_CREATE
    /// referenced it without a schema being declared. The `lsn` is
    /// captured at intern time so operator tooling can correlate
    /// vocabulary growth with the write stream.
    ImplicitFromWrite { first_seen_lsn: u64 },
}

impl SchemaOrigin {
    /// Tag byte: 0 = SchemaDeclared, 1 = ImplicitFromWrite. Anything
    /// else collapses to SchemaDeclared{0} on read for forwards-
    /// compatibility — corrupt rows degrade gracefully rather than
    /// vanish from query results.
    #[must_use]
    pub fn tag(self) -> u8 {
        match self {
            Self::SchemaDeclared { .. } => 0,
            Self::ImplicitFromWrite { .. } => 1,
        }
    }

    #[must_use]
    pub fn payload(self) -> u64 {
        match self {
            Self::SchemaDeclared { version } => u64::from(version),
            Self::ImplicitFromWrite { first_seen_lsn } => first_seen_lsn,
        }
    }

    #[must_use]
    pub fn decode(tag: u8, payload: u64) -> Self {
        match tag {
            1 => Self::ImplicitFromWrite {
                first_seen_lsn: payload,
            },
            // Tag 0 (and anything unknown — see doc above) is treated
            // as SchemaDeclared.
            _ => Self::SchemaDeclared {
                #[allow(clippy::cast_possible_truncation)]
                version: payload as u32,
            },
        }
    }

    /// Convenience: was this row authored by a SCHEMA_UPLOAD?
    #[must_use]
    pub fn is_schema_declared(self) -> bool {
        matches!(self, Self::SchemaDeclared { .. })
    }
}

/// A registered predicate. The `(namespace, name)` pair is logically
/// unique within a deployment; uniqueness is enforced by
/// [`PREDICATES_BY_SCOPE_TABLE`] writes inside `predicate_intern`.
///
/// `kind_constraint`: `0` means "any kind allowed", else `1=Fact /
/// 2=Preference / 3=Event / 4=Attribute / 5=Relation / 6=Directive`
/// (matching [`StatementKind::as_u8`] offset by 1). User-declared
/// `Custom` kinds are never used as a predicate constraint.
/// `object_type_constraint_byte`: `0` means "any object type", else
/// `1=Entity / 2=Value / 3=Memory / 4=Statement` (matches
/// `StatementObject::discriminant()` offset by 1).
/// `object_entity_type_id` narrows the `Entity` case to one declared
/// entity type (`object: Entity<Person>`); `0` means any entity type.
///
/// `origin_tag` + `origin_payload` encode the [`SchemaOrigin`].
/// Implicit-from-write rows are how Brain supports open-vocabulary
/// STATEMENT_CREATE without a schema declaration.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct PredicateDefinition {
    pub predicate_id: u32,
    pub namespace: String,
    pub name: String,
    pub kind_constraint: u8,
    pub object_type_constraint_byte: u8,
    /// Declared entity type of the object when
    /// `object_type_constraint_byte == 1`. `0` = any entity type.
    pub object_entity_type_id: u32,
    pub schema_version: u32,
    pub description: String,
    pub created_at_unix_nanos: u64,
    pub origin_tag: u8,
    pub origin_payload: u64,
    /// Auto-supersession flag. When true, statement_create tombstones
    /// any prior active statement with the same `(subject, predicate)`
    /// before inserting the new row.
    pub is_stateful: bool,
    /// Explicit time-to-live for statements of this predicate, in seconds.
    /// `0` = no TTL (persist indefinitely, the default). When non-zero, the
    /// reclaim worker soft-tombstones statements older than this (measured
    /// per kind from `event_at` for Events, `valid_from` otherwise). Set from
    /// the schema DSL `retention:` attribute at schema-apply time; lives only
    /// on the persisted row, not on the projected `Predicate` value type.
    pub retention_seconds: u64,
    /// The `EntityTypeId` a statement's SUBJECT must have for this
    /// predicate; `0` = any. Mirrors `object_entity_type_id` on the
    /// subject side. Appended last so the field order stays append-only.
    pub subject_entity_type_id: u32,
}

impl PredicateDefinition {
    #[must_use]
    pub fn id(&self) -> PredicateId {
        PredicateId::from(self.predicate_id)
    }

    /// Build a redb row from the brain-core value type, stamping the
    /// origin as `SchemaDeclared` at the predicate's `schema_version`.
    /// This is the schema-driven path `predicate_intern` takes;
    /// open-vocabulary writes go through
    /// [`Self::from_predicate_with_origin`].
    #[must_use]
    pub fn from_predicate(p: &Predicate, created_at_unix_nanos: u64) -> Self {
        let origin = SchemaOrigin::SchemaDeclared {
            version: p.schema_version,
        };
        Self::from_predicate_with_origin(p, created_at_unix_nanos, origin)
    }

    #[must_use]
    pub fn from_predicate_with_origin(
        p: &Predicate,
        created_at_unix_nanos: u64,
        origin: SchemaOrigin,
    ) -> Self {
        Self {
            predicate_id: p.id.raw(),
            namespace: p.namespace.clone(),
            name: p.name.clone(),
            kind_constraint: encode_kind_constraint(p.kind_constraint),
            object_type_constraint_byte: p.object_type_constraint_byte,
            object_entity_type_id: p.object_entity_type_id,
            subject_entity_type_id: p.subject_entity_type_id,
            schema_version: p.schema_version,
            description: p.description.clone(),
            created_at_unix_nanos,
            origin_tag: origin.tag(),
            origin_payload: origin.payload(),
            is_stateful: p.is_stateful,
            // Retention is a storage-only policy set separately at schema-apply
            // via `predicate_set_retention`; a freshly-built row defaults to
            // "no TTL" and the apply path stamps the declared value.
            retention_seconds: 0,
        }
    }

    #[must_use]
    pub fn origin(&self) -> SchemaOrigin {
        SchemaOrigin::decode(self.origin_tag, self.origin_payload)
    }

    /// Project to the brain-core value type. `created_at_unix_nanos`
    /// is intentionally dropped — it lives only in the persisted row.
    #[must_use]
    pub fn to_predicate(&self) -> Predicate {
        Predicate {
            id: self.id(),
            namespace: self.namespace.clone(),
            name: self.name.clone(),
            kind_constraint: decode_kind_constraint(self.kind_constraint),
            object_type_constraint_byte: self.object_type_constraint_byte,
            object_entity_type_id: self.object_entity_type_id,
            subject_entity_type_id: self.subject_entity_type_id,
            schema_version: self.schema_version,
            description: self.description.clone(),
            is_stateful: self.is_stateful,
        }
    }
}

/// `0 → None` / `1 → Fact / 2 → Preference / 3 → Event /
/// 4 → Attribute / 5 → Relation / 6 → Directive`. Every other byte
/// collapses to `None`: a user-declared `Custom` kind is never a
/// predicate constraint.
#[must_use]
pub fn decode_kind_constraint(b: u8) -> Option<StatementKind> {
    match b {
        1 => Some(StatementKind::Fact),
        2 => Some(StatementKind::Preference),
        3 => Some(StatementKind::Event),
        4 => Some(StatementKind::Attribute),
        5 => Some(StatementKind::Relation),
        6 => Some(StatementKind::Directive),
        // `0` (any) and any unknown byte collapse to None. User-declared
        // Custom kinds are not used as a coarse predicate constraint.
        _ => None,
    }
}

/// Inverse of [`decode_kind_constraint`].
#[must_use]
pub fn encode_kind_constraint(k: Option<StatementKind>) -> u8 {
    match k {
        Some(StatementKind::Fact) => 1,
        Some(StatementKind::Preference) => 2,
        Some(StatementKind::Event) => 3,
        Some(StatementKind::Attribute) => 4,
        Some(StatementKind::Relation) => 5,
        Some(StatementKind::Directive) => 6,
        // No coarse constraint for Custom kinds (treated as "any").
        Some(StatementKind::Custom(_)) | None => 0,
    }
}

impl_redb_rkyv_value!(PredicateDefinition, "brain_metadata::PredicateDefinition");

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use crate::tables::scope::SPACE_BASE;
    use redb::ReadableDatabase;

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let pred = Predicate {
            id: PredicateId::from(7),
            namespace: "acme".into(),
            name: "reports_to".into(),
            kind_constraint: Some(StatementKind::Fact),
            object_type_constraint_byte: 1,
            object_entity_type_id: 5,
            // Non-zero and different from the object's, so the round-trip
            // would fail if the two were ever crossed or one was dropped.
            subject_entity_type_id: 9,
            schema_version: 3,
            description: "Reports-to relation".into(),
            is_stateful: false,
        };
        let row = PredicateDefinition::from_predicate(&pred, 1_700_000_000_000_000_000);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(PREDICATES_TABLE).unwrap();
            t.insert(&row.predicate_id, &row).unwrap();
            let mut q = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
            q.insert(&("acme:reports_to", SPACE_BASE), &row.predicate_id)
                .unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(PREDICATES_TABLE).unwrap();
        let got = t.get(&row.predicate_id).unwrap().unwrap().value();
        assert_eq!(got, row);
        assert_eq!(got.to_predicate(), pred);

        let q = rtxn.open_table(PREDICATES_BY_SCOPE_TABLE).unwrap();
        let at_base = q
            .get(&("acme:reports_to", SPACE_BASE))
            .unwrap()
            .unwrap()
            .value();
        assert_eq!(at_base, row.predicate_id);
    }

    #[test]
    fn kind_constraint_round_trip() {
        assert_eq!(decode_kind_constraint(0), None);
        assert_eq!(decode_kind_constraint(1), Some(StatementKind::Fact));
        assert_eq!(decode_kind_constraint(2), Some(StatementKind::Preference));
        assert_eq!(decode_kind_constraint(3), Some(StatementKind::Event));
        assert_eq!(decode_kind_constraint(99), None);

        assert_eq!(encode_kind_constraint(None), 0);
        assert_eq!(encode_kind_constraint(Some(StatementKind::Fact)), 1);
        assert_eq!(encode_kind_constraint(Some(StatementKind::Preference)), 2);
        assert_eq!(encode_kind_constraint(Some(StatementKind::Event)), 3);
    }
}

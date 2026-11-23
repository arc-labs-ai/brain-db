//! opaque-body WAL body schemas.
//!
//! `WalPayload::PhaseBody` carries an opaque `body: Vec<u8>` selected by
//! a [`WalRecordKind`](brain_storage::wal::kinds::WalRecordKind). This
//! module defines what those bytes are, per kind, plus the rkyv
//! encode/decode pair for each.
//!
//! The bodies live here (brain-metadata) rather than in brain-ops
//! because they reuse brain-metadata row types as their payload, and
//! recovery — which replays these bodies into redb — already depends on
//! brain-metadata. brain-core ids are serde-only (not rkyv), so every
//! body stores ids in their byte / int forms (`[u8; 16]`, `u32`), the
//! same shape the redb rows use.
//!
//! ## Body selection by kind
//!
//! | `WalRecordKind`      | body type                  |
//! |----------------------|----------------------------|
//! | `EntityCreate`       | [`EntityCreateBody`] (= [`EntityMetadata`]) |
//! | `EntityUpdate`       | [`EntityUpdateBody`]       |
//! | `EntityRename`       | [`EntityRenameBody`]       |
//! | `EntityMerge`        | [`EntityMergeBody`]        |
//! | `EntityUnmerge`      | [`EntityUnmergeBody`]      |
//! | `EntityTombstone`    | [`EntityTombstoneBody`]    |
//! | `StatementCreate`    | [`StatementCreateBody`]    |
//! | `StatementSupersede` | [`StatementSupersedeBody`] |
//! | `StatementTombstone` | [`StatementTombstoneBody`] |
//! | `SchemaUpdate`       | [`SchemaUpdateBody`]       |
//! | `SpaceCreate`        | [`SpaceCreateBody`]        |
//! | `SpaceDelete`        | [`SpaceDeleteBody`]        |
//! | `SessionCreate`      | [`SessionCreateBody`]      |
//! | `SessionDelete`      | [`SessionDeleteBody`]      |
//!
//! `EntityCreate` aliases the rkyv row type directly because the row
//! already carries every derived/allocated field and converts to and
//! from the brain-core domain type via `From` / projection helpers.
//! Mutation ops carry the arguments their corresponding helper call
//! needs.
//!
//! Relations (`RelationCreate` / `RelationSupersede` /
//! `RelationTombstone`, `0x30..=0x32`) are NOT defined here — they ride
//! first-class typed `WalPayload` variants (`RelationLink` /
//! `RelationSupersede` / `RelationTombstone`). `Audit` (`0x50`) and
//! `StageCompleted` (`0x51`) have no body here; recovery only advances
//! `next_lsn` past them.

use crate::tables::entity::EntityMetadata;
use crate::tables::statement::StatementMetadata;

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// Failure decoding a opaque-body WAL body. A decode failure during
/// recovery is corruption: the bytes were CRC-verified at the framing
/// layer, so a validation miss here means the body schema and the
/// on-disk encoding disagree.
#[derive(thiserror::Error, Debug)]
pub enum PhaseBodyError {
    /// rkyv `check_bytes` validation rejected the archived root, or the
    /// subsequent deserialize failed.
    #[error("typed-graph body failed rkyv validation: {0}")]
    Decode(String),
}

// ---------------------------------------------------------------------------
// Create bodies — alias the existing row types.
// ---------------------------------------------------------------------------

/// `EntityCreate` (0x10) body: the full entity row. Recovery replays it
/// via `entity_put(Entity::from(&meta))`.
pub type EntityCreateBody = EntityMetadata;

/// `StatementCreate` (0x20) body: the statement row plus the schemaless
/// intern hint.
///
/// The row reuses [`StatementMetadata`]'s rkyv encoding (which already
/// carries subject / object / evidence / the four timestamps). The
/// predicate is special: on the schemaless write path the predicate id is
/// not resolved until the apply wtxn (which opens *after* the WAL append),
/// so `meta.predicate_id` holds the pre-intern placeholder and
/// `predicate_intern_hint` is `Some((namespace, name))`. Recovery
/// re-interns — deterministic because replay is LSN-ordered and
/// `predicate_intern_or_get` is idempotent — overrides the predicate, and
/// stamps `IMPLICIT_PREDICATE`, mirroring the live apply path. `None`
/// means the predicate in `meta` is authoritative (strict path).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementCreateBody {
    pub meta: StatementMetadata,
    pub predicate_intern_hint: Option<(String, String)>,
}

// ---------------------------------------------------------------------------
// Mutation bodies.
// ---------------------------------------------------------------------------

/// `EntityUpdate` (0x11) body. Mirrors the `entity_update` helper's
/// post-update state inputs: the new canonical name, the full alias
/// list, the opaque attributes blob, and the update timestamp.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityUpdateBody {
    pub id: [u8; 16],
    pub canonical_name: String,
    pub aliases: Vec<String>,
    /// rkyv-encoded `BTreeMap<String, Value>` blob, carried opaquely.
    pub attributes_blob: Vec<u8>,
    pub at_unix_nanos: u64,
}

/// `EntityTombstone` (0x13) body. Mirrors the `entity_tombstone`
/// helper's inputs.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityTombstoneBody {
    pub id: [u8; 16],
    pub at_unix_nanos: u64,
}

/// `EntityRename` (0x14) body. Mirrors `entity_rename`'s inputs: the
/// rename phase carries only the new canonical name; aliases and
/// attributes are untouched (entity_rename applies the alias-trail policy
/// itself, moving the old canonical into aliases).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityRenameBody {
    pub id: [u8; 16],
    pub new_canonical_name: String,
    pub at_unix_nanos: u64,
}

/// `EntityUnmerge` (0x15) body. Mirrors `unmerge_entity`'s inputs.
/// `actor_kind`: `0` = System (`actor_space` is `[0; 16]`), `1` = Space.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityUnmergeBody {
    pub merged: [u8; 16],
    pub actor_kind: u8,
    pub actor_space: [u8; 16],
    pub at_unix_nanos: u64,
}

/// `EntityMerge` (0x12) body. Mirrors the `merge_entity` helper's
/// inputs. `actor_kind` encodes `MergeActor`: `0` = `System` (and
/// `actor_space` is `[0; 16]`), `1` = `Space(actor_space)`.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EntityMergeBody {
    pub source: [u8; 16],
    pub target: [u8; 16],
    pub retain_aliases: bool,
    pub retain_attributes: bool,
    pub at_unix_nanos: u64,
    pub confidence: f32,
    pub reason: String,
    /// `0` = System, `1` = Space. See [`MergeActor`](crate::entity::merge::MergeActor).
    pub actor_kind: u8,
    /// `[0; 16]` when `actor_kind == 0` (System).
    pub actor_space: [u8; 16],
    pub grace_seconds: u64,
}

/// `StatementSupersede` (0x21) body. The new statement row plus the id
/// of the statement it replaces and the supersession timestamp.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementSupersedeBody {
    pub old_id: [u8; 16],
    pub new: StatementMetadata,
    pub at_unix_nanos: u64,
}

/// `StatementTombstone` (0x22) body. The statement id, the tombstone
/// reason byte (see `tables::statement::tombstone_reason`), and the
/// tombstone timestamp.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementTombstoneBody {
    pub id: [u8; 16],
    pub reason: u8,
    pub at_unix_nanos: u64,
}

/// One destructive drop target carried on a [`SchemaUpdateBody`] (SCHEMA_DROP).
/// `kind` matches `brain_protocol::schema_drop_target` (0 = predicate,
/// 1 = relation_type); `name` is the local (unqualified) target name.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SchemaDropTargetBody {
    pub kind: u8,
    pub name: String,
}

/// `SchemaUpdate` (0x40) body — the single WAL record behind every schema
/// mutation (UPLOAD / REPLACE / DROP). The schema DSL source text and its
/// upload timestamp, plus the destructive delta that REPLACE / DROP apply
/// *before* the (additive) upload. Recovery re-parses, validates, applies the
/// delta, then re-uploads the same way the live apply path does — storing the
/// source rather than a pre-parsed form keeps replay authoritative against the
/// parser that the running binary ships.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SchemaUpdateBody {
    /// Namespace + version this upload assigned. Carried so recovery can
    /// skip re-applying an already-present (namespace, version) — without
    /// it, `schema_upload`'s auto-increment would mint a duplicate on
    /// re-replay.
    pub namespace: String,
    pub version: u32,
    /// The SCOPE the upload applied at: all-zero
    /// ([`crate::tables::scope::SPACE_BASE`]) for the tenant's
    /// namespace-wide schema, a real space for an overlay.
    ///
    /// Carried because replay must land the definitions where the live
    /// apply landed them. Without it every replayed upload would be
    /// re-applied at the base, and a space's overlay would silently
    /// become its tenant's schema on the next restart — visible to every
    /// other space, which is the one thing an overlay exists to prevent.
    pub space: [u8; 16],
    /// Schema DSL source text, as UTF-8 bytes. Recovery re-parses +
    /// re-validates + re-uploads (the version it recomputes matches
    /// `version` because replay reconstructs schema state in LSN order).
    pub blob: Vec<u8>,
    pub created_at_unix_nanos: u64,
    /// REPLACE mode: drop *all* declared predicates / relation types /
    /// extractors in the namespace before the upload (the destructive
    /// escape hatch). `false` for plain UPLOAD and for targeted DROP.
    pub replace_all: bool,
    /// DROP mode: specific declared targets to remove before the upload.
    /// Empty for UPLOAD and REPLACE.
    pub drops: Vec<SchemaDropTargetBody>,
}

// ---------------------------------------------------------------------------
// Registry bodies (space / session).
// ---------------------------------------------------------------------------

/// `SpaceCreate` (0x60) body. Recovery replays via `registry::space_create`
/// (idempotent).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SpaceCreateBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    /// Human-readable structured space string the create resolved from.
    /// Carried in the WAL so recovery restores the registry's display
    /// string verbatim (the 16-byte id is a non-invertible UUIDv5 of it).
    pub space_string: String,
    pub created_at_unix_nanos: u64,
    pub metadata: Option<Vec<u8>>,
}

/// `SpaceDelete` (0x61) body. Recovery replays via
/// `registry::space_delete_registry` (idempotent — a re-replay of a deleted
/// space is a no-op).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SpaceDeleteBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
}

/// `SessionCreate` (0x62) body. Recovery replays via
/// `registry::session_create` (idempotent).
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SessionCreateBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub session_id: u64,
    pub created_at_unix_nanos: u64,
    pub title: Option<String>,
}

/// `SessionDelete` (0x63) body. Recovery replays via
/// `registry::session_delete_registry`. `hard` records the soft/hard mode the
/// handler chose for the memory cascade; the registry row removal is identical
/// either way.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct SessionDeleteBody {
    pub namespace_id: u32,
    pub space_id: [u8; 16],
    pub session_id: u64,
    pub hard: bool,
}

// ---------------------------------------------------------------------------
// Encode / decode.
// ---------------------------------------------------------------------------

/// Encode any typed-graph body. rkyv serialization of an owned, fully
/// constructed value is infallible.
macro_rules! body_codec {
    ($encode:ident, $decode:ident, $ty:ty) => {
        #[doc = concat!("Encode a [`", stringify!($ty), "`] to its WAL body bytes.")]
        #[must_use]
        pub fn $encode(body: &$ty) -> Vec<u8> {
            rkyv::to_bytes::<rkyv::rancor::Error>(body)
                .expect("invariant: typed-graph body rkyv encode is infallible")
                .into_vec()
        }

        #[doc = concat!("Decode a [`", stringify!($ty), "`] from WAL body bytes.")]
        ///
        /// # Errors
        ///
        /// Returns [`PhaseBodyError::Decode`] if the bytes fail
        /// rkyv `check_bytes` validation or the deserialize fails.
        pub fn $decode(bytes: &[u8]) -> Result<$ty, PhaseBodyError> {
            // `rkyv::access` resolves the archived root from the *end* of the
            // buffer and follows relative pointers that assume the buffer is
            // aligned to the archive's alignment. The encode side returns an
            // `AlignedVec`, but a WAL record body is a `&[u8]` slice at an
            // arbitrary offset inside the larger record buffer — almost never
            // aligned. Validating that slice directly trips "pointer out of
            // bounds". Copy into an `AlignedVec` so the relative-pointer
            // arithmetic is sound.
            let mut aligned = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
            aligned.extend_from_slice(bytes);
            let archived = rkyv::access::<rkyv::Archived<$ty>, rkyv::rancor::Error>(&aligned)
                .map_err(|e| PhaseBodyError::Decode(e.to_string()))?;
            rkyv::deserialize::<$ty, rkyv::rancor::Error>(archived)
                .map_err(|e| PhaseBodyError::Decode(format!("{e:?}")))
        }
    };
}

body_codec!(encode_entity_create, decode_entity_create, EntityCreateBody);
body_codec!(encode_entity_update, decode_entity_update, EntityUpdateBody);
body_codec!(encode_entity_merge, decode_entity_merge, EntityMergeBody);
body_codec!(
    encode_entity_tombstone,
    decode_entity_tombstone,
    EntityTombstoneBody
);
body_codec!(encode_entity_rename, decode_entity_rename, EntityRenameBody);
body_codec!(
    encode_entity_unmerge,
    decode_entity_unmerge,
    EntityUnmergeBody
);
body_codec!(
    encode_statement_create,
    decode_statement_create,
    StatementCreateBody
);
body_codec!(
    encode_statement_supersede,
    decode_statement_supersede,
    StatementSupersedeBody
);
body_codec!(
    encode_statement_tombstone,
    decode_statement_tombstone,
    StatementTombstoneBody
);
body_codec!(encode_schema_update, decode_schema_update, SchemaUpdateBody);
body_codec!(encode_space_create, decode_space_create, SpaceCreateBody);
body_codec!(encode_space_delete, decode_space_delete, SpaceDeleteBody);
body_codec!(
    encode_session_create,
    decode_session_create,
    SessionCreateBody
);
body_codec!(
    encode_session_delete,
    decode_session_delete,
    SessionDeleteBody
);

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity::EntityMetadata;
    use crate::tables::statement::{metadata_from_statement, tombstone_reason};
    use brain_core::{
        EntityId, EntityTypeId, EvidenceRef, ExtractorId, PredicateId, Statement, StatementKind,
        StatementObject, SubjectRef,
    };
    use smallvec::SmallVec;

    fn test_scope() -> crate::tables::scope::RowScope {
        crate::tables::scope::RowScope::from_bytes(
            brain_core::NamespaceId::SYSTEM.raw(),
            [0xAB; 16],
        )
    }

    fn sample_entity_metadata() -> EntityMetadata {
        let mut m = EntityMetadata::new_active(
            EntityId::new(),
            test_scope(),
            EntityTypeId::from(1),
            "Priya Patel".into(),
            "priya patel".into(),
            1_700_000_000_000_000_000,
        );
        m.add_alias("priya".into());
        m.add_alias("p. patel".into());
        m.attributes_blob = vec![0xDE, 0xAD, 0xBE, 0xEF];
        m.mention_count = 9;
        m
    }

    fn sample_statement_metadata() -> StatementMetadata {
        let s = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(EntityId::new()),
            PredicateId::from(7),
            StatementObject::Value(brain_core::StatementValue::Text("blue".into())),
            0.88,
            EvidenceRef::Inline(Box::new(SmallVec::new())),
            ExtractorId::from(3),
            1_700_000_000_000_000_000,
            1,
        );
        metadata_from_statement(&s, test_scope())
    }

    #[test]
    fn entity_create_body_round_trips() {
        let body = sample_entity_metadata();
        let bytes = encode_entity_create(&body);
        let got = decode_entity_create(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.aliases.len(), 2);
        assert_eq!(got.attributes_blob, vec![0xDE, 0xAD, 0xBE, 0xEF]);
    }

    #[test]
    fn entity_update_body_round_trips() {
        let body = EntityUpdateBody {
            id: EntityId::new().to_bytes(),
            canonical_name: "Priya P. Patel".into(),
            aliases: vec!["priya".into(), "p patel".into(), "priya p".into()],
            attributes_blob: vec![1, 2, 3, 4, 5],
            at_unix_nanos: 1_700_000_000_000_000_111,
        };
        let bytes = encode_entity_update(&body);
        let got = decode_entity_update(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.aliases.len(), 3);
    }

    #[test]
    fn entity_tombstone_body_round_trips() {
        let body = EntityTombstoneBody {
            id: EntityId::new().to_bytes(),
            at_unix_nanos: 1_700_000_000_000_000_222,
        };
        let bytes = encode_entity_tombstone(&body);
        let got = decode_entity_tombstone(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_rename_body_round_trips() {
        let body = EntityRenameBody {
            id: EntityId::new().to_bytes(),
            new_canonical_name: "Priya P. Patel".into(),
            at_unix_nanos: 1_700_000_000_000_000_321,
        };
        let bytes = encode_entity_rename(&body);
        let got = decode_entity_rename(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_unmerge_body_round_trips() {
        let body = EntityUnmergeBody {
            merged: EntityId::new().to_bytes(),
            actor_kind: 1,
            actor_space: [3u8; 16],
            at_unix_nanos: 1_700_000_000_000_000_456,
        };
        let bytes = encode_entity_unmerge(&body);
        let got = decode_entity_unmerge(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn entity_merge_body_round_trips_space_actor() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            retain_aliases: true,
            retain_attributes: false,
            at_unix_nanos: 1_700_000_000_000_000_333,
            confidence: 0.95,
            reason: "duplicate detected by resolver".into(),
            actor_kind: 1,
            actor_space: [7u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_entity_merge(&bytes).unwrap();
        assert_eq!(got, body);
        assert!(got.retain_aliases);
        assert!(!got.retain_attributes);
    }

    #[test]
    fn entity_merge_body_round_trips_system_actor() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            retain_aliases: false,
            retain_attributes: true,
            at_unix_nanos: 1_700_000_000_000_000_444,
            confidence: 0.7,
            reason: String::new(),
            actor_kind: 0,
            actor_space: [0u8; 16],
            grace_seconds: 0,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_entity_merge(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn statement_create_body_round_trips() {
        let body = StatementCreateBody {
            meta: sample_statement_metadata(),
            predicate_intern_hint: Some(("brain".into(), "likes".into())),
        };
        let bytes = encode_statement_create(&body);
        let got = decode_statement_create(&bytes).unwrap();
        assert_eq!(got, body);
        assert!(got.predicate_intern_hint.is_some());
    }

    #[test]
    fn statement_supersede_body_round_trips() {
        let body = StatementSupersedeBody {
            old_id: brain_core::StatementId::new().to_bytes(),
            new: sample_statement_metadata(),
            at_unix_nanos: 1_700_000_000_000_000_555,
        };
        let bytes = encode_statement_supersede(&body);
        let got = decode_statement_supersede(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn statement_tombstone_body_round_trips() {
        let body = StatementTombstoneBody {
            id: brain_core::StatementId::new().to_bytes(),
            reason: tombstone_reason::USER_REQUEST,
            at_unix_nanos: 1_700_000_000_000_000_666,
        };
        let bytes = encode_statement_tombstone(&body);
        let got = decode_statement_tombstone(&bytes).unwrap();
        assert_eq!(got, body);
    }

    #[test]
    fn schema_update_body_round_trips() {
        let body = SchemaUpdateBody {
            namespace: "acme".into(),
            version: 3,
            space: crate::tables::scope::SPACE_BASE,
            blob: b"entity Person { name: text }".to_vec(),
            created_at_unix_nanos: 1_700_000_000_000_000_777,
            replace_all: false,
            drops: Vec::new(),
        };
        let bytes = encode_schema_update(&body);
        let got = decode_schema_update(&bytes).unwrap();
        assert_eq!(got, body);
        assert_eq!(got.blob, b"entity Person { name: text }".to_vec());
        assert_eq!(got.version, 3);
    }

    #[test]
    fn decode_rejects_garbage_bytes() {
        let err = decode_entity_tombstone(&[0xFF, 0x00, 0x13, 0x37]);
        assert!(matches!(err, Err(PhaseBodyError::Decode(_))));
    }

    /// Regression: during recovery the body is a `&[u8]` slice carved out
    /// of a larger WAL record buffer, so it lands on an arbitrary
    /// (almost-never-aligned) address. Decoding such a slice directly used
    /// to trip rkyv's "pointer out of bounds" because `check_archived_root`
    /// assumes the buffer is aligned to the archive's alignment. The decode
    /// now copies into an `AlignedVec` first. This test reproduces the
    /// recovery layout by placing each encoded body at a deliberately odd
    /// offset inside a backing buffer and decoding from the misaligned
    /// sub-slice.
    fn decode_from_misaligned<T, F>(bytes: &[u8], decode: F) -> T
    where
        F: Fn(&[u8]) -> Result<T, PhaseBodyError>,
    {
        // Prefix with 1 byte to force an odd start offset, then decode the
        // tail sub-slice — the same shape a WAL body slice has.
        let mut backing = Vec::with_capacity(bytes.len() + 1);
        backing.push(0xAB);
        backing.extend_from_slice(bytes);
        decode(&backing[1..]).expect("misaligned decode must succeed")
    }

    #[test]
    fn entity_create_body_decodes_from_misaligned_slice() {
        let body = sample_entity_metadata();
        let bytes = encode_entity_create(&body);
        let got = decode_from_misaligned(&bytes, decode_entity_create);
        assert_eq!(got, body);
    }

    #[test]
    fn statement_create_body_decodes_from_misaligned_slice() {
        let body = StatementCreateBody {
            meta: sample_statement_metadata(),
            predicate_intern_hint: Some(("brain".into(), "likes".into())),
        };
        let bytes = encode_statement_create(&body);
        let got = decode_from_misaligned(&bytes, decode_statement_create);
        assert_eq!(got, body);
    }

    #[test]
    fn entity_merge_body_decodes_from_misaligned_slice() {
        let body = EntityMergeBody {
            source: EntityId::new().to_bytes(),
            target: EntityId::new().to_bytes(),
            retain_aliases: true,
            retain_attributes: false,
            at_unix_nanos: 1_700_000_000_000_000_333,
            confidence: 0.95,
            reason: "duplicate detected by resolver".into(),
            actor_kind: 1,
            actor_space: [7u8; 16],
            grace_seconds: 7 * 24 * 60 * 60,
        };
        let bytes = encode_entity_merge(&body);
        let got = decode_from_misaligned(&bytes, decode_entity_merge);
        assert_eq!(got, body);
    }

    #[test]
    fn schema_update_body_decodes_from_misaligned_slice() {
        let body = SchemaUpdateBody {
            namespace: "acme".into(),
            version: 3,
            space: crate::tables::scope::SPACE_BASE,
            blob: b"entity Person { name: text }".to_vec(),
            created_at_unix_nanos: 1_700_000_000_000_000_777,
            replace_all: false,
            drops: Vec::new(),
        };
        let bytes = encode_schema_update(&body);
        let got = decode_from_misaligned(&bytes, decode_schema_update);
        assert_eq!(got, body);
    }
}

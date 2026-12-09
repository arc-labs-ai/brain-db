//! WAL record kind discriminator.
//!
//! This module defines the `record_type` byte and the opaque-body
//! extensions.
//!
//! ## Discriminant ranges
//!
//! - **1..=4 and 6..=15** — substrate kinds.
//! - **0x10..=0x51** — typed-graph kinds ("WAL frame types") carried as
//!   opaque bodies, with reserved gaps inside the block for grouping.
//!   `0x23..=0x25` are the three currency-moving statement operations
//!   (§6c): resolve-conflict, retroactive invalidation and re-tier.
//! - **0x60..=0x63** — registry kinds (space / session), also opaque-bodied.
//! - **0x64..=0x70** — typed memory lifecycle and space generation records.
//!   `0x6B..=0x6D` are the space edit, schema and usage requests; `0x6E`
//!   retires one space generation; `0x6F` erases one subject from one space
//!   generation; `0x70` commits one consolidation step of one space
//!   generation.
//! - **128..** — reserved for v2+ (incompatible format).
//!
//! opaque-body bodies are treated as opaque `Vec<u8>` payloads by
//! the framing layer; the typed body schemas (entities, statements,
//! relations, schema DSL, audit) are layered above.

/// One variant per `record_type` byte.
///
/// The discriminant matches the on-disk table exactly so casts to/from
/// `u8` are the on-disk encoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WalRecordKind {
    // ---- Substrate ----
    Encode = 1,
    Forget = 2,
    Link = 3,
    Unlink = 4,
    Reclaim = 6,
    Consolidate = 7,
    UpdateKind = 8,
    UpdateSession = 9,
    CheckpointBegin = 10,
    CheckpointEnd = 11,
    TxnBegin = 12,
    TxnCommit = 13,
    TxnAbort = 14,
    MigrateEmbedding = 15,

    // ---- opaque-body phases ("WAL frame types") ----
    /// 0x10 — entity creation.
    EntityCreate = 0x10,
    /// 0x11 — entity attribute / alias update.
    EntityUpdate = 0x11,
    /// 0x12 — merge of one entity into another.
    EntityMerge = 0x12,
    /// 0x13 — entity tombstoned.
    EntityTombstone = 0x13,
    /// 0x14 — entity canonical-name rename (alias-trail policy).
    EntityRename = 0x14,
    /// 0x15 — reverse of a prior merge.
    EntityUnmerge = 0x15,
    /// 0x20 — statement creation.
    StatementCreate = 0x20,
    /// 0x21 — supersession of an existing statement.
    StatementSupersede = 0x21,
    /// 0x22 — statement tombstoned.
    StatementTombstone = 0x22,
    /// 0x23 — a contest over one `(subject, predicate)` cell closed in
    /// favour of one claim.
    StatementResolveConflict = 0x23,
    /// 0x24 — retroactive invalidation: the claim's interval was never
    /// valid, and every `valid_to` it caused is reverted.
    StatementVoid = 0x24,
    /// 0x25 — a claim's provenance tier changed. The one operation that
    /// mutates a tier after write.
    StatementRetier = 0x25,
    /// 0x30 — relation creation.
    RelationCreate = 0x30,
    /// 0x31 — supersession of an existing relation.
    RelationSupersede = 0x31,
    /// 0x32 — relation tombstoned.
    RelationTombstone = 0x32,
    /// 0x40 — schema document uploaded.
    SchemaUpdate = 0x40,
    /// 0x50 — extractor / resolution audit entry.
    Audit = 0x50,
    /// 0x51 — background-stage completion notification (auto_edge /
    /// temporal_edge / extractor / hype). Opaque-body, always flagged
    /// `FLAG_SUBSCRIBE_EVENT` — this is a subscribe-replay change-feed
    /// record, not state to replay into the DB (there is no durable
    /// counterpart record the way typed-graph writes have one).
    /// Recovery skips it exactly like the flagged typed-graph event
    /// records.
    StageCompleted = 0x51,

    // ---- Registry phases (space / session) ----
    /// 0x60 — space registry row created / provisioned.
    SpaceCreate = 0x60,
    /// 0x61 — space scope-prefix delete (registry + cascade).
    SpaceDelete = 0x61,
    /// 0x62 — session registry row created / provisioned.
    SessionCreate = 0x62,
    /// 0x63 — session registry row deleted.
    SessionDelete = 0x63,

    // ---- Memory-lifecycle extension (v1-minor, additive) ----
    /// 0x64 — un-tombstone a soft-forgotten memory (FORGET soft-cascade
    /// revert). Carries a first-class typed payload (not an opaque body),
    /// the mirror of [`Self::Forget`]: recovery re-activates the row,
    /// clears `tombstoned_at`, re-inserts the timeline entry, and restores
    /// the dedup fingerprint — idempotently.
    RestoreMemory = 0x64,
    /// A sealed ENCODE scoped to a physical space generation.
    SpaceEncode = 0x65,
    /// A bounded transaction group scoped to a physical generation.
    SpaceTransaction = 0x66,
    /// A caller-declared claim scoped to one physical generation.
    SpaceClaim = 0x67,
    /// One memory's derived graph, or one requested graph write, scoped to one physical
    /// generation.
    SpaceDerivation = 0x68,
    /// One batch of derived memory-to-memory links, scoped to one physical generation.
    SpaceLink = 0x69,
    /// One batch of sealed entity embeddings, scoped to one physical generation.
    SpaceEntityVectors = 0x6A,
    /// One authorised edit of a space's claims, entities or relations, scoped to one physical
    /// generation.
    SpaceEdit = 0x6B,
    /// One upload, replacement or drop of a space's schema, scoped to one physical generation.
    SpaceSchema = 0x6C,
    /// One batch of usage feedback on a space's memories, scoped to one physical generation.
    SpaceUsage = 0x6D,
    /// The retirement of one physical generation of a space: once synced, the generation's keys,
    /// placement and files are destroyed.
    SpaceRetire = 0x6E,
    /// The erasure of one subject from one physical generation of a space: once synced, the
    /// subject's keys in that generation are destroyed and its rows are swept.
    SpaceSubjectErase = 0x6F,
    /// One consolidation step of one physical generation: at most one consolidated memory derived
    /// from its sources, and the memories that leave the consolidation queue.
    SpaceConsolidation = 0x70,
}

impl WalRecordKind {
    /// Inverse of the `#[repr(u8)]` cast. Returns `None` for `0`
    /// (reserved) and any value not in a defined slot of the
    /// substrate (1..=4 and 6..=15) or opaque-body tables.
    pub const fn from_u8(b: u8) -> Option<Self> {
        Some(match b {
            // Substrate.
            1 => Self::Encode,
            2 => Self::Forget,
            3 => Self::Link,
            4 => Self::Unlink,
            6 => Self::Reclaim,
            7 => Self::Consolidate,
            8 => Self::UpdateKind,
            9 => Self::UpdateSession,
            10 => Self::CheckpointBegin,
            11 => Self::CheckpointEnd,
            12 => Self::TxnBegin,
            13 => Self::TxnCommit,
            14 => Self::TxnAbort,
            15 => Self::MigrateEmbedding,
            // opaque-body phases.
            0x10 => Self::EntityCreate,
            0x11 => Self::EntityUpdate,
            0x12 => Self::EntityMerge,
            0x13 => Self::EntityTombstone,
            0x14 => Self::EntityRename,
            0x15 => Self::EntityUnmerge,
            0x20 => Self::StatementCreate,
            0x21 => Self::StatementSupersede,
            0x22 => Self::StatementTombstone,
            0x23 => Self::StatementResolveConflict,
            0x24 => Self::StatementVoid,
            0x25 => Self::StatementRetier,
            0x30 => Self::RelationCreate,
            0x31 => Self::RelationSupersede,
            0x32 => Self::RelationTombstone,
            0x40 => Self::SchemaUpdate,
            0x50 => Self::Audit,
            0x51 => Self::StageCompleted,
            0x60 => Self::SpaceCreate,
            0x61 => Self::SpaceDelete,
            0x62 => Self::SessionCreate,
            0x63 => Self::SessionDelete,
            0x64 => Self::RestoreMemory,
            0x65 => Self::SpaceEncode,
            0x66 => Self::SpaceTransaction,
            0x67 => Self::SpaceClaim,
            0x68 => Self::SpaceDerivation,
            0x69 => Self::SpaceLink,
            0x6A => Self::SpaceEntityVectors,
            0x6B => Self::SpaceEdit,
            0x6C => Self::SpaceSchema,
            0x6D => Self::SpaceUsage,
            0x6E => Self::SpaceRetire,
            0x6F => Self::SpaceSubjectErase,
            0x70 => Self::SpaceConsolidation,
            _ => return None,
        })
    }

    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// `true` for opaque-body kinds: the typed-graph block
    /// (`0x10..=0x51`) and the registry block (`0x60..=0x63`). `false` for
    /// `RestoreMemory`, which carries a first-class typed payload. The
    /// substrate WAL apply-paths ignore opaque bodies; their hydration
    /// goes through the typed-graph sinks.
    #[must_use]
    pub const fn has_opaque_body(self) -> bool {
        let d = self as u8;
        (d >= 0x10 && d <= 0x51) || (d >= 0x60 && d <= 0x63)
    }
}

/// Every kind, in declaration order. Useful for exhaustive tests.
pub const ALL_KINDS: &[WalRecordKind] = &[
    // Substrate.
    WalRecordKind::Encode,
    WalRecordKind::Forget,
    WalRecordKind::Link,
    WalRecordKind::Unlink,
    WalRecordKind::Reclaim,
    WalRecordKind::Consolidate,
    WalRecordKind::UpdateKind,
    WalRecordKind::UpdateSession,
    WalRecordKind::CheckpointBegin,
    WalRecordKind::CheckpointEnd,
    WalRecordKind::TxnBegin,
    WalRecordKind::TxnCommit,
    WalRecordKind::TxnAbort,
    WalRecordKind::MigrateEmbedding,
    // opaque-body phases.
    WalRecordKind::EntityCreate,
    WalRecordKind::EntityUpdate,
    WalRecordKind::EntityMerge,
    WalRecordKind::EntityTombstone,
    WalRecordKind::EntityRename,
    WalRecordKind::EntityUnmerge,
    WalRecordKind::StatementCreate,
    WalRecordKind::StatementSupersede,
    WalRecordKind::StatementTombstone,
    WalRecordKind::StatementResolveConflict,
    WalRecordKind::StatementVoid,
    WalRecordKind::StatementRetier,
    WalRecordKind::RelationCreate,
    WalRecordKind::RelationSupersede,
    WalRecordKind::RelationTombstone,
    WalRecordKind::SchemaUpdate,
    WalRecordKind::Audit,
    WalRecordKind::StageCompleted,
    // Registry phases.
    WalRecordKind::SpaceCreate,
    WalRecordKind::SpaceDelete,
    WalRecordKind::SessionCreate,
    WalRecordKind::SessionDelete,
    // Memory-lifecycle extension.
    WalRecordKind::RestoreMemory,
    WalRecordKind::SpaceEncode,
    WalRecordKind::SpaceTransaction,
    WalRecordKind::SpaceClaim,
    WalRecordKind::SpaceDerivation,
    WalRecordKind::SpaceLink,
    WalRecordKind::SpaceEntityVectors,
    WalRecordKind::SpaceEdit,
    WalRecordKind::SpaceSchema,
    WalRecordKind::SpaceUsage,
    WalRecordKind::SpaceRetire,
    WalRecordKind::SpaceSubjectErase,
    WalRecordKind::SpaceConsolidation,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discriminants_match_spec_table() {
        // Substrate.
        assert_eq!(WalRecordKind::Encode.as_u8(), 1);
        assert_eq!(WalRecordKind::Forget.as_u8(), 2);
        assert_eq!(WalRecordKind::Link.as_u8(), 3);
        assert_eq!(WalRecordKind::Unlink.as_u8(), 4);
        assert_eq!(WalRecordKind::Reclaim.as_u8(), 6);
        assert_eq!(WalRecordKind::Consolidate.as_u8(), 7);
        assert_eq!(WalRecordKind::UpdateKind.as_u8(), 8);
        assert_eq!(WalRecordKind::UpdateSession.as_u8(), 9);
        assert_eq!(WalRecordKind::CheckpointBegin.as_u8(), 10);
        assert_eq!(WalRecordKind::CheckpointEnd.as_u8(), 11);
        assert_eq!(WalRecordKind::TxnBegin.as_u8(), 12);
        assert_eq!(WalRecordKind::TxnCommit.as_u8(), 13);
        assert_eq!(WalRecordKind::TxnAbort.as_u8(), 14);
        assert_eq!(WalRecordKind::MigrateEmbedding.as_u8(), 15);

        // opaque-body phases.
        assert_eq!(WalRecordKind::EntityCreate.as_u8(), 0x10);
        assert_eq!(WalRecordKind::EntityUpdate.as_u8(), 0x11);
        assert_eq!(WalRecordKind::EntityMerge.as_u8(), 0x12);
        assert_eq!(WalRecordKind::EntityTombstone.as_u8(), 0x13);
        assert_eq!(WalRecordKind::EntityRename.as_u8(), 0x14);
        assert_eq!(WalRecordKind::EntityUnmerge.as_u8(), 0x15);
        assert_eq!(WalRecordKind::StatementCreate.as_u8(), 0x20);
        assert_eq!(WalRecordKind::StatementSupersede.as_u8(), 0x21);
        assert_eq!(WalRecordKind::StatementTombstone.as_u8(), 0x22);
        assert_eq!(WalRecordKind::StatementResolveConflict.as_u8(), 0x23);
        assert_eq!(WalRecordKind::StatementVoid.as_u8(), 0x24);
        assert_eq!(WalRecordKind::StatementRetier.as_u8(), 0x25);
        assert_eq!(WalRecordKind::RelationCreate.as_u8(), 0x30);
        assert_eq!(WalRecordKind::RelationSupersede.as_u8(), 0x31);
        assert_eq!(WalRecordKind::RelationTombstone.as_u8(), 0x32);
        assert_eq!(WalRecordKind::SchemaUpdate.as_u8(), 0x40);
        assert_eq!(WalRecordKind::Audit.as_u8(), 0x50);
        assert_eq!(WalRecordKind::StageCompleted.as_u8(), 0x51);

        // Registry and memory-lifecycle kinds.
        assert_eq!(WalRecordKind::SpaceCreate.as_u8(), 0x60);
        assert_eq!(WalRecordKind::SpaceDelete.as_u8(), 0x61);
        assert_eq!(WalRecordKind::SessionCreate.as_u8(), 0x62);
        assert_eq!(WalRecordKind::SessionDelete.as_u8(), 0x63);
        assert_eq!(WalRecordKind::RestoreMemory.as_u8(), 0x64);
        assert_eq!(WalRecordKind::SpaceEncode.as_u8(), 0x65);
        assert_eq!(WalRecordKind::SpaceTransaction.as_u8(), 0x66);
        assert_eq!(WalRecordKind::SpaceClaim.as_u8(), 0x67);
        assert_eq!(WalRecordKind::SpaceDerivation.as_u8(), 0x68);
        assert_eq!(WalRecordKind::SpaceLink.as_u8(), 0x69);
        assert_eq!(WalRecordKind::SpaceEntityVectors.as_u8(), 0x6A);
        assert_eq!(WalRecordKind::SpaceEdit.as_u8(), 0x6B);
        assert_eq!(WalRecordKind::SpaceSchema.as_u8(), 0x6C);
        assert_eq!(WalRecordKind::SpaceUsage.as_u8(), 0x6D);
        assert_eq!(WalRecordKind::SpaceRetire.as_u8(), 0x6E);
        assert_eq!(WalRecordKind::SpaceSubjectErase.as_u8(), 0x6F);
        assert_eq!(WalRecordKind::SpaceConsolidation.as_u8(), 0x70);
    }

    #[test]
    fn from_u8_round_trips_every_kind() {
        for &k in ALL_KINDS {
            assert_eq!(WalRecordKind::from_u8(k.as_u8()), Some(k));
        }
    }

    #[test]
    fn from_u8_rejects_reserved_and_unknown() {
        assert_eq!(WalRecordKind::from_u8(0), None); // reserved
        assert_eq!(WalRecordKind::from_u8(5), None); // gap in the substrate block
                                                     // Gaps inside the opaque-body block (entity 0x16..=0x1F, etc.).
        assert_eq!(WalRecordKind::from_u8(0x16), None);
        assert_eq!(WalRecordKind::from_u8(0x26), None);
        assert_eq!(WalRecordKind::from_u8(0x41), None); // extractor toggle removed
        assert_eq!(WalRecordKind::from_u8(0x52), None); // beyond 0x51 stage-completed
        assert_eq!(WalRecordKind::from_u8(0x71), None); // first past the space kinds
        assert_eq!(WalRecordKind::from_u8(0x7F), None);
        assert_eq!(WalRecordKind::from_u8(128), None); // reserved for v2+
        assert_eq!(WalRecordKind::from_u8(255), None);
    }

    #[test]
    fn all_kinds_covers_every_variant() {
        // If a new variant is added without updating ALL_KINDS, this
        // catches it via the byte set.
        let seen: std::collections::HashSet<u8> = ALL_KINDS.iter().map(|k| k.as_u8()).collect();
        assert_eq!(
            seen.len(),
            49,
            "14 substrate + 18 graph + 4 registry + 13 typed memory and space kinds"
        );
        for v in [1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15] {
            assert!(
                seen.contains(&v),
                "substrate kind {v} missing from ALL_KINDS"
            );
        }
        for v in [
            0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x20, 0x21, 0x22, 0x23, 0x24, 0x25, 0x30, 0x31,
            0x32, 0x40, 0x50, 0x51, 0x60, 0x61, 0x62, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
            0x6A, 0x6B, 0x6C, 0x6D, 0x6E, 0x6F, 0x70,
        ] {
            assert!(
                seen.contains(&v),
                "opaque-body kind 0x{v:02X} missing from ALL_KINDS"
            );
        }
    }

    #[test]
    fn has_opaque_body_partition() {
        // Substrate and space generation kinds carry typed payloads.
        for k in [
            WalRecordKind::Encode,
            WalRecordKind::Forget,
            WalRecordKind::MigrateEmbedding,
            WalRecordKind::SpaceDerivation,
            WalRecordKind::SpaceLink,
            WalRecordKind::SpaceEntityVectors,
            WalRecordKind::SpaceEdit,
            WalRecordKind::SpaceSchema,
            WalRecordKind::SpaceUsage,
            WalRecordKind::SpaceRetire,
            WalRecordKind::SpaceSubjectErase,
            WalRecordKind::SpaceConsolidation,
        ] {
            assert!(!k.has_opaque_body(), "{k:?} should not have opaque body");
        }
        // These kinds DO have opaque bodies.
        for k in [
            WalRecordKind::EntityCreate,
            WalRecordKind::StatementSupersede,
            WalRecordKind::Audit,
            WalRecordKind::StageCompleted,
        ] {
            assert!(k.has_opaque_body(), "{k:?} should have opaque body");
        }
    }
}

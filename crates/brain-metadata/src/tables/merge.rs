//! `merge_log` table — entity merge history.
//!
//! Unmerge replays this record in reverse. The key names the owning scope,
//! timestamp, and merge id for scoped time-ordered traversal. Grace-period
//! unmerge consults this table to reconstruct the pre-merge state.
//!
//! The row carries everything unmerge needs to replay the diff: the
//! rerouted statements, relations and contests, the claim currencies the
//! merge's re-resolution moved, and the audit lifecycle.

use crate::impl_redb_rkyv_value;
use crate::tables::contradiction::ContradictionAudit;
use crate::tables::statement::EvidenceEntryRow;
use brain_core::{EntityId, MergeId};
use redb::TableDefinition;

pub type MergeLogKey = (u32, [u8; 16], u64, [u8; 16]);

pub const MERGE_LOG_TABLE: TableDefinition<'static, MergeLogKey, MergeRecord> =
    TableDefinition::new("merge_log");

type ScopedMergedEntity = (u32, [u8; 16], [u8; 16]);
type MergeAuditLocation = (u64, [u8; 16]);

/// The audit timestamp and merge ID for each entity with a live redirect.
pub const ACTIVE_MERGE_BY_ENTITY_TABLE: TableDefinition<
    'static,
    ScopedMergedEntity,
    MergeAuditLocation,
> = TableDefinition::new("active_merge_by_entity");

/// Overflow rows for merges that re-routed many statements / relations
/// — the re-routed-id lists live here when they don't fit inline.
pub const ENTITY_MERGE_AUDIT_OVERFLOW: TableDefinition<
    'static,
    (u32, [u8; 16], [u8; 16], u32),
    MergeAuditOverflow,
> = TableDefinition::new("entity_merge_audit_overflow");

// ---------------------------------------------------------------------------
// Constants.
// ---------------------------------------------------------------------------

/// Actor-kind byte values for [`MergeRecord::actor_kind`] and
/// [`MergeRecord::unmerged_by_actor_kind`]. `System` is the resolver /
/// background worker; `Space` is an operator space_id over the wire.
pub mod actor_kind {
    pub const SYSTEM: u8 = 0;
    pub const SPACE: u8 = 1;
}

// ---------------------------------------------------------------------------
// Re-route records — the exact per-row diff unmerge replays in reverse.
// ---------------------------------------------------------------------------

/// One statement re-routed off the merged entity during a merge.
///
/// A statement is re-routed on its subject side (subject was the merged
/// entity), its object side (object was `Entity(merged)`), or both
/// (a self-referential statement). The subject-side reroute bumps the
/// row `version`; `old_version` / `new_version` capture that so unmerge
/// restores the exact prior value and rewrites the chain-table key back.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct StatementReroute {
    pub statement_id_bytes: [u8; 16],
    /// `1` iff the subject was re-pointed merged → survivor.
    pub subject_changed: u8,
    /// `1` iff the object `Entity(merged)` was re-pointed to survivor.
    pub object_changed: u8,
    /// Version before the subject-side bump. Equals `new_version` when
    /// only the object changed (no bump).
    pub old_version: u32,
    /// Version after the subject-side bump.
    pub new_version: u32,
    /// Chain root (unchanged by reroute) — needed to rewrite the
    /// version-keyed chain-table row on unmerge.
    pub chain_root_bytes: [u8; 16],
}

/// One cell's open contest row re-keyed off the merged entity during a merge.
///
/// The contest index is keyed on the cell (§5b), so re-pointing a claim's
/// subject re-keys the contest over it exactly as it re-keys the claim. The
/// row either moved whole or was unioned into a contest the survivor's cell
/// already held; `unioned` says which, because an unmerge splits the one case
/// and moves the other back.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ContestReroute {
    pub predicate_id: u32,
    /// The id the merged entity's contest row carried. A union discarded it
    /// in favour of the survivor's, so it exists nowhere else.
    pub audit_id_bytes: [u8; 16],
    pub detected_at_unix_nanos: u64,
    /// The claims that row named.
    pub claim_ids: Vec<[u8; 16]>,
    /// `1` iff the survivor's cell already held an open contest and the
    /// merged entity's claims were unioned into it.
    pub unioned: u8,
}

/// One claim a merge moved off `Current` when it re-resolved the survivor's
/// cell. Every such claim was `Current` before the merge, so the row's prior
/// state is `Current` with the fields recorded here, and unmerge restores
/// exactly that.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct CurrencyReroute {
    pub statement_id_bytes: [u8; 16],
    /// The currency byte the merge set: `Superseded` or `Contested`. Unmerge
    /// restores the claim only while it is still in this state, because a
    /// later operation that moved it is not the merge's to undo.
    pub currency_after: u8,
    pub superseded_by_before: Option<[u8; 16]>,
    pub valid_to_before: Option<u64>,
    pub state_since_before: u64,
    pub record_invalidated_at_before: Option<u64>,
}

/// Evidence a merge folded into a claim when it folded a later-recorded claim
/// naming the same object into it. Unmerge removes exactly these entries.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct EvidenceFold {
    /// The claim that kept the cell's value and gained the evidence.
    pub into_bytes: [u8; 16],
    /// The entries the fold added, each one absent from that claim before.
    pub added: Vec<EvidenceEntryRow>,
    /// The claim's confidence before the fold.
    pub confidence_before: f32,
    /// The claim's confidence the fold left. Unmerge restores
    /// `confidence_before` only while the claim still holds this value.
    pub confidence_after: f32,
}

/// One survivor cell `(survivor, predicate)` whose claims a merge
/// re-resolved, because the merge brought claims from both entities into
/// one cell.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct CellResettle {
    pub predicate_id: u32,
    /// Every claim the re-resolution moved off `Current`, in the order it
    /// moved them.
    pub claims: Vec<CurrencyReroute>,
    /// `1` iff the re-resolution opened or widened the cell's contest row.
    pub contest_written: u8,
    /// The cell's contest row before the re-resolution wrote it, `None` when
    /// the cell had none. Meaningful only when `contest_written == 1`.
    pub contest_before: Option<ContradictionAudit>,
    /// The evidence each fold added to the claim it folded into, in the order
    /// the folds ran.
    pub folds: Vec<EvidenceFold>,
    /// Every claim the re-resolution left current but closed at the start of
    /// a dated plan that takes the cell over from it, in the order it closed
    /// them.
    pub bounds: Vec<ValidityBound>,
}

/// A current claim a merge closed at a plan's start. Unmerge restores
/// `valid_to_before` only while the claim still ends at `valid_to_after`.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ValidityBound {
    pub statement_id_bytes: [u8; 16],
    pub valid_to_before: Option<u64>,
    pub valid_to_after: u64,
}

/// The endpoint changes made by one merge and its remaining symmetric claims.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct RelationReroute {
    pub relation_id_bytes: [u8; 16],
    pub old_from_bytes: [u8; 16],
    pub old_to_bytes: [u8; 16],
    pub new_from_bytes: [u8; 16],
    pub new_to_bytes: [u8; 16],
    /// `1` iff the `from` endpoint was re-pointed merged → survivor.
    pub from_changed: u8,
    /// `1` iff the `to` endpoint was re-pointed merged → survivor.
    pub to_changed: u8,
    symmetric_claims: u8,
}

impl RelationReroute {
    pub fn new(
        relation_id_bytes: [u8; 16],
        (old_from_bytes, old_to_bytes): ([u8; 16], [u8; 16]),
        (new_from_bytes, new_to_bytes): ([u8; 16], [u8; 16]),
        (from_changed, to_changed): (bool, bool),
        symmetric: bool,
    ) -> Self {
        let (from_changed, to_changed) = (u8::from(from_changed), u8::from(to_changed));
        Self {
            relation_id_bytes,
            old_from_bytes,
            old_to_bytes,
            new_from_bytes,
            new_to_bytes,
            from_changed,
            to_changed,
            symmetric_claims: if symmetric {
                from_changed + to_changed
            } else {
                0
            },
        }
    }

    pub fn symmetric_claims(&self) -> u8 {
        self.symmetric_claims
    }

    /// An endpoint restored below this merge leaves its claim here.
    pub fn release_symmetric_claims(&mut self, count: u8) {
        self.symmetric_claims = self.symmetric_claims.saturating_sub(count);
    }
}

/// The currency and validity diff for a relation moved off its slot by a merge.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct RelationSettlement {
    relation_id_bytes: [u8; 16],
    holder_bytes: [u8; 16],
    superseded_by_before: Option<[u8; 16]>,
    valid_to_before: Option<u64>,
    valid_to_after: Option<u64>,
}

impl RelationSettlement {
    pub fn new(
        relation_id_bytes: [u8; 16],
        holder_bytes: [u8; 16],
        superseded_by_before: Option<[u8; 16]>,
        valid_to_before: Option<u64>,
        valid_to_after: Option<u64>,
    ) -> Self {
        Self {
            relation_id_bytes,
            holder_bytes,
            superseded_by_before,
            valid_to_before,
            valid_to_after,
        }
    }

    pub fn relation_id_bytes(&self) -> [u8; 16] {
        self.relation_id_bytes
    }

    pub fn holder_bytes(&self) -> [u8; 16] {
        self.holder_bytes
    }

    pub fn superseded_by_before(&self) -> Option<[u8; 16]> {
        self.superseded_by_before
    }

    pub fn valid_to_before(&self) -> Option<u64> {
        self.valid_to_before
    }

    pub fn valid_to_after(&self) -> Option<u64> {
        self.valid_to_after
    }
}

/// One class tag a merge moved from the merged entity onto the survivor.
///
/// `survivor_had` is `1` when the survivor was already tagged with the
/// class, so an unmerge returns the tag to the merged entity and leaves the
/// survivor's own tag in place.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClassMove {
    pub class_type_id: u32,
    pub survivor_had: u8,
}

// ---------------------------------------------------------------------------
// MergeRecord (v2).
// ---------------------------------------------------------------------------

/// Full merge audit row. Carries the complete diff between pre-merge
/// and post-merge state — unmerge replays this in reverse.
///
/// `statements_rerouted` / `relations_rerouted` count re-routed graph
/// rows; the id lists themselves live in the overflow table.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct MergeRecord {
    pub merge_id_bytes: [u8; 16],
    pub survivor_bytes: [u8; 16],
    pub merged_bytes: [u8; 16],

    // Pre-merge / post-merge identity.
    pub merged_at_unix_nanos: u64,
    pub grace_period_until_unix_nanos: u64,
    pub confidence: f32,
    /// Operator-supplied reason. Capped at 4 KiB.
    pub reason: String,
    /// See [`actor_kind`].
    pub actor_kind: u8,
    /// `[0; 16]` when `actor_kind == SYSTEM`.
    pub actor_space_bytes: [u8; 16],

    // Re-routing counts.
    pub statements_rerouted: u32,
    pub relations_rerouted: u32,

    /// Per-row statement re-route diff. Inlined (typical mention_count is
    /// well under 1000, so the row stays far below redb's per-value cap);
    /// the `entity_merge_audit_overflow` table stays reserved for the
    /// very-high-degree case.
    pub rerouted_statements: Vec<StatementReroute>,
    /// Per-row relation re-route diff.
    pub rerouted_relations: Vec<RelationReroute>,
    /// Relations moved off their slots, in settlement order.
    pub settled_relations: Vec<RelationSettlement>,
    /// Per-cell contest re-key diff. One entry per cell whose open contest
    /// the merge moved onto the survivor; empty when no rerouted claim's
    /// cell was contested.
    pub rerouted_contests: Vec<ContestReroute>,
    /// Per-cell currency diff of the survivor cells the merge re-resolved.
    /// Empty when no rerouted claim met a claim of the survivor's in a
    /// single-valued cell.
    pub resettled_cells: Vec<CellResettle>,
    /// Every class tag of the merged entity, now held by the survivor.
    pub moved_classes: Vec<ClassMove>,

    // Status.
    /// `0` = reversible (within grace); `1` = finalized (post-grace
    /// or unmerged).
    pub finalized: u8,
    /// `0` = still merged; otherwise the unmerge time.
    pub unmerged_at_unix_nanos: u64,
    /// See [`actor_kind`]; `0` if not unmerged.
    pub unmerged_by_actor_kind: u8,
    /// `[0; 16]` if not unmerged or unmerge actor is `SYSTEM`.
    pub unmerged_by_space_bytes: [u8; 16],
}

impl MergeRecord {
    /// Build a fresh merge record with empty diff lists. Callers fill
    /// in the re-route diffs before inserting.
    ///
    /// There is no name diff to record. An entity's names live on its
    /// mentions, and a merge moves no mention: it is a redirect, so the
    /// survivor is rendered from its own mentions and from those of
    /// everything merged into it, and an unmerge is the removal of the
    /// redirect. Nothing is folded, so nothing has to be unfolded.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        merge_id: MergeId,
        survivor: EntityId,
        merged: EntityId,
        merged_at_unix_nanos: u64,
        grace_period_until_unix_nanos: u64,
        confidence: f32,
        reason: String,
        actor_kind: u8,
        actor_space_bytes: [u8; 16],
    ) -> Self {
        Self {
            merge_id_bytes: merge_id.to_bytes(),
            survivor_bytes: survivor.to_bytes(),
            merged_bytes: merged.to_bytes(),
            merged_at_unix_nanos,
            grace_period_until_unix_nanos,
            confidence,
            reason,
            actor_kind,
            actor_space_bytes,
            statements_rerouted: 0,
            relations_rerouted: 0,
            rerouted_statements: Vec::new(),
            rerouted_relations: Vec::new(),
            settled_relations: Vec::new(),
            rerouted_contests: Vec::new(),
            resettled_cells: Vec::new(),
            moved_classes: Vec::new(),
            finalized: 0,
            unmerged_at_unix_nanos: 0,
            unmerged_by_actor_kind: 0,
            unmerged_by_space_bytes: [0; 16],
        }
    }

    #[must_use]
    pub fn merge_id(&self) -> MergeId {
        MergeId::from(self.merge_id_bytes)
    }

    #[must_use]
    pub fn survivor(&self) -> EntityId {
        EntityId::from(self.survivor_bytes)
    }

    #[must_use]
    pub fn merged(&self) -> EntityId {
        EntityId::from(self.merged_bytes)
    }

    /// True iff the merge is past its grace window or has been
    /// explicitly unmerged (either way, no further reversal is
    /// allowed).
    #[must_use]
    pub fn is_finalized(&self) -> bool {
        self.finalized != 0
    }

    /// True iff `unmerged_at_unix_nanos != 0`.
    #[must_use]
    pub fn is_unmerged(&self) -> bool {
        self.unmerged_at_unix_nanos != 0
    }
}

// ---------------------------------------------------------------------------
// MergeAuditOverflow.
// ---------------------------------------------------------------------------

/// Overflow chunk for very-large re-route lists. Each chunk holds up
/// to a few thousand re-routed ids; redb's per-value 1 MiB cap drives
/// the chunking.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct MergeAuditOverflow {
    pub rerouted_statement_ids: Vec<[u8; 16]>,
    pub rerouted_relation_ids: Vec<[u8; 16]>,
}

impl_redb_rkyv_value!(MergeRecord, "brain_metadata::MergeRecord");
impl_redb_rkyv_value!(MergeAuditOverflow, "brain_metadata::MergeAuditOverflow");

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::{ReadableDatabase, ReadableTable};

    fn sample_record() -> MergeRecord {
        let survivor = EntityId::new();
        let merged = EntityId::new();
        let merge_id = MergeId::new();
        let mut rec = MergeRecord::new(
            merge_id,
            survivor,
            merged,
            1_700_000_000_000_000_000,
            1_700_604_800_000_000_000,
            0.92,
            "duplicate detected".to_owned(),
            actor_kind::SPACE,
            [7u8; 16],
        );
        rec.statements_rerouted = 2;
        rec.relations_rerouted = 1;
        rec.moved_classes = vec![
            ClassMove {
                class_type_id: 41,
                survivor_had: 0,
            },
            ClassMove {
                class_type_id: 42,
                survivor_had: 1,
            },
        ];
        rec
    }

    #[test]
    fn merge_record_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let mut rec = sample_record();
        rec.settled_relations.push(RelationSettlement::new(
            [1; 16],
            [2; 16],
            None,
            None,
            Some(42),
        ));
        let key = (
            1u32,
            [7u8; 16],
            rec.merged_at_unix_nanos,
            rec.merge_id_bytes,
        );

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(MERGE_LOG_TABLE).unwrap();
            t.insert(&key, &rec).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(MERGE_LOG_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got.settled_relations, rec.settled_relations);
        assert_eq!(got, rec);
        assert_eq!(got.survivor(), rec.survivor());
        assert_eq!(got.merged(), rec.merged());
        assert_eq!(got.merge_id(), rec.merge_id());
        assert!(!got.is_finalized());
        assert!(!got.is_unmerged());
        // A merge records no name diff: an entity's names live on its
        // mentions and a merge moves none of them.
        assert_eq!(got.statements_rerouted, 2);
        assert_eq!(got.relations_rerouted, 1);
    }

    #[test]
    fn merge_record_unmerge_lifecycle() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let mut rec = sample_record();
        let key = (
            1u32,
            [7u8; 16],
            rec.merged_at_unix_nanos,
            rec.merge_id_bytes,
        );

        // Insert the merge audit.
        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(MERGE_LOG_TABLE).unwrap();
                t.insert(&key, &rec).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Simulate an unmerge.
        rec.unmerged_at_unix_nanos = rec.merged_at_unix_nanos + 60_000_000_000;
        rec.unmerged_by_actor_kind = actor_kind::SPACE;
        rec.unmerged_by_space_bytes = [9u8; 16];
        rec.finalized = 1;
        {
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(MERGE_LOG_TABLE).unwrap();
                t.insert(&key, &rec).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(MERGE_LOG_TABLE).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert!(got.is_unmerged());
        assert!(got.is_finalized());
        assert_eq!(got.unmerged_by_actor_kind, actor_kind::SPACE);
        assert_eq!(got.unmerged_by_space_bytes, [9u8; 16]);
    }

    #[test]
    fn overflow_table_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let merge_id_bytes = MergeId::new().to_bytes();
        let payload = MergeAuditOverflow {
            rerouted_statement_ids: vec![[1u8; 16], [2u8; 16]],
            rerouted_relation_ids: vec![[3u8; 16]],
        };
        let key = (1u32, [7u8; 16], merge_id_bytes, 0u32);

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW).unwrap();
            t.insert(&key, &payload).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW).unwrap();
        let got = t.get(&key).unwrap().unwrap().value();
        assert_eq!(got, payload);
    }

    #[test]
    fn time_ordered_range_scan() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);

        // Insert three audits with strictly increasing timestamps.
        let ts_base = 1_700_000_000_000_000_000u64;
        let merge_ids: Vec<_> = (0..3).map(|_| MergeId::new()).collect();
        let recs: Vec<_> = merge_ids
            .iter()
            .enumerate()
            .map(|(i, mid)| {
                MergeRecord::new(
                    *mid,
                    EntityId::new(),
                    EntityId::new(),
                    ts_base + i as u64 * 1_000_000_000,
                    ts_base + i as u64 * 1_000_000_000 + 604_800_000_000_000,
                    0.9,
                    format!("audit #{i}"),
                    actor_kind::SYSTEM,
                    [0; 16],
                )
            })
            .collect();

        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(MERGE_LOG_TABLE).unwrap();
            for rec in &recs {
                t.insert(
                    &(
                        1u32,
                        [7u8; 16],
                        rec.merged_at_unix_nanos,
                        rec.merge_id_bytes,
                    ),
                    rec,
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(MERGE_LOG_TABLE).unwrap();
        let collected: Vec<_> = t
            .iter()
            .unwrap()
            .map(|entry| entry.unwrap().1.value().merged_at_unix_nanos)
            .collect();
        assert_eq!(
            collected,
            vec![ts_base, ts_base + 1_000_000_000, ts_base + 2_000_000_000,]
        );
    }
}

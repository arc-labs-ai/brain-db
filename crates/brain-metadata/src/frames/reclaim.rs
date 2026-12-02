//! Pointer-authoritative erasure of sealed memory frames.

use std::collections::{BTreeMap, BTreeSet};
use std::{fs, io};

use brain_core::MemoryId;
use brain_storage::frames::compact::{plan_rewrite, CompactionIntent, CompactionReport};
use brain_storage::frames::pipeline::{FrameBinding, FrameOpener, FrameSealer, PipelineError};
use brain_storage::frames::segment::{read_tip, write_tip, SegmentError, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{row_ids, Tip};
use brain_storage::layout::SpacePaths;

use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::vector_pointer::memory_vector_pointer_scan_space;
use crate::{
    memory_vector_pointer_put, FrameCrypto, MetadataDb, RowScope, SealedUnder, VectorPointer,
    VectorPointerOpError,
};

const CLASS: &str = "memory_embedding";

/// A live row's id, the pointer naming where its vector sits, and the key
/// that sealed the frame holding it.
type LiveRow = (u128, VectorPointer, FrameKey);

/// A referenced frame whose key, body, or pointer identities refused validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameRefusal {
    pub segment: u64,
    pub frame_offset: u64,
    /// Absent when the pointer does not name a readable frame boundary.
    pub frame_index: Option<u64>,
    pub reason: String,
}

/// A receipt is complete only when `refused_frame` is absent and the call succeeds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReclaimReport {
    /// Dead frames encountered inside pointer-referenced segments, never opened.
    pub frames_dropped_unopened: u64,
    /// Sealed payload bytes of unopened frames omitted from the installed replacement,
    /// including tags and key selectors. These bytes remain in pending segments.
    /// Excludes framing, segment headers, and unreferenced segments never read;
    /// retirement on a later pass does not recount these bytes.
    pub dead_frame_sealed_bytes_omitted_from_replacement: u64,
    /// Opened input frames whose survivors were installed in the replacement.
    pub frames_rewritten: u64,
    /// Opened plaintext accounting from the installed rewrite plan only.
    /// Its row counts exclude unopened frames whose row counts are unknowable.
    /// Reclaimed plaintext bytes describe the replacement, not physical deletion.
    pub compaction: CompactionReport,
    /// Segment sequences whose files were actually retired during this pass.
    pub segments_retired: Vec<u64>,
    /// Segments superseded during this pass, retained for readers of old pointers.
    /// A later pass may retire them once they are unreferenced at pass entry.
    pub segments_superseded_pending_retirement: Vec<u64>,
    pub active_sequence: u64,
    /// An aborted preflight changes no file, tip, or pointer and has zero counters.
    pub refused_frame: Option<FrameRefusal>,
}

#[derive(Debug, thiserror::Error)]
pub enum ReclaimError {
    #[error(transparent)]
    Io(#[from] io::Error),
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error(transparent)]
    Pipeline(#[from] PipelineError),
    #[error(transparent)]
    Pointer(#[from] VectorPointerOpError),
    #[error(transparent)]
    Transaction(#[from] redb::TransactionError),
    #[error(transparent)]
    Commit(#[from] redb::CommitError),
    #[error("no vector segment sequence remains above {0}")]
    SequenceExhausted(u64),
}

struct Group {
    key: FrameKey,
    bodies: Vec<Vec<u8>>,
    rewritten: Vec<Vec<u8>>,
    live: BTreeSet<u128>,
    occurrences: BTreeMap<u128, usize>,
    // Repeated live ids retain the occurrence each committed pointer selected.
    selected: BTreeMap<u128, usize>,
}

/// Erase rows without pointers and collapse referenced segments into one replacement.
///
/// The caller exclusively owns this space's frame lifecycle for the entire call:
/// appenders must be closed, and key destruction and other segment/tip writers
/// must be serialized with it. Readers may finish using pointers superseded by
/// this pass, but must drain before the next pass begins.
/// Paths and keys must belong to `scope`. A redb write transaction excludes
/// metadata writers from snapshot acquisition through pointer publication.
/// Tombstones with pointers survive. Every referenced frame is validated before
/// any mutation; a refusal is returned in the report and certifies no erasure.
///
/// After a successful pass without refusal, pointers name only live rows;
/// tombstoned rows retaining pointers count as live. Dropped rows are absent from
/// the active segment, but their bytes may persist in superseded segments until
/// a later pass. Crypto-shredding makes a destroyed subject's data unreadable;
/// this pass does not provide that guarantee.
///
/// The replacement is durable before its tip, and the tip before one atomic
/// pointer commit. Retirement removes only segments below the tip that were
/// already unreferenced at pass entry and remain unreferenced after publication.
/// Segments superseded by this pass remain on disk pending a later pass.
/// No crash state produced by this pass makes `FrameAppender::open` refuse the
/// space: unpublished replacements above the tip are retired on open; published
/// replacements preserve old pointer targets until a subsequent pass relocates
/// them. No separate boot-time reconciliation is required.
///
/// A failed publication or commit can leave a replacement for the next pass.
/// After any such error the caller must reopen its appender. A successful clean
/// retry preserves the tip and active bytes and retires any obsolete segments.
pub fn reclaim_memory_frames(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
) -> Result<ReclaimReport, ReclaimError> {
    reclaim_with_hook(db, scope, paths, keys, |_| {})
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    ReplacementSynced,
    TipPublished,
    PointersCommitted,
}

fn reclaim_with_hook(
    db: &MetadataDb,
    scope: RowScope,
    paths: &SpacePaths,
    keys: &dyn SubjectDataKeys,
    mut hook: impl FnMut(Stage),
) -> Result<ReclaimReport, ReclaimError> {
    let wtxn = db.write_txn()?;
    let snapshot = db.read_txn()?;
    let rows = memory_vector_pointer_scan_space(&snapshot, scope)?;
    let tip = read_tip(paths)?;
    let sequences = sequences(paths)?;
    if !(sequences.is_empty() && tip == Tip::empty()) && !sequences.contains(&tip.sequence) {
        return Err(PipelineError::MissingActiveSegment {
            sequence: tip.sequence,
            highest: sequences.last().copied(),
        }
        .into());
    }
    let mut report = ReclaimReport {
        active_sequence: tip.sequence,
        ..Default::default()
    };
    let mut pointers = BTreeMap::new();
    let mut frames: BTreeMap<(u64, u64), Vec<LiveRow>> = BTreeMap::new();
    for (row, pointer) in rows {
        let subject = match (pointer.sealed_under, row.subject()) {
            (SealedUnder::Space, None) => None,
            (SealedUnder::Subject, Some(subject)) => Some(subject),
            _ => {
                return Ok(refused(
                    tip,
                    pointer,
                    None,
                    "pointer sealing identity disagrees with memory",
                ))
            }
        };
        let key = FrameKey {
            space: scope.space(),
            subject,
        };
        pointers.insert(row.memory_id().raw(), (pointer, key));
        frames
            .entry((pointer.segment, pointer.frame_offset))
            .or_default()
            .push((row.memory_id().raw(), pointer, key));
    }
    let referenced: BTreeSet<_> = pointers.values().map(|(p, _)| p.segment).collect();
    let live: BTreeSet<_> = pointers.keys().copied().collect();
    let crypto = FrameCrypto::new(scope, keys);
    let mut groups: Vec<Group> = Vec::new();
    for &sequence in &referenced {
        let representative = pointers
            .values()
            .find(|(p, _)| p.segment == sequence)
            .unwrap()
            .0;
        if sequence > tip.sequence {
            return Ok(refused(
                tip,
                representative,
                None,
                "pointer names unpublished segment",
            ));
        }
        let segment = match VectorSegment::open_read_only(paths, scope.space(), sequence) {
            Ok(segment) => segment,
            Err(error) => return Ok(refused(tip, representative, None, error)),
        };
        let stored = match segment.read_all() {
            Ok(stored) => stored,
            Err(error) => return Ok(refused(tip, representative, None, error)),
        };
        if sequence == tip.sequence && segment.frame_count() != tip.frames {
            return Ok(refused(
                tip,
                representative,
                None,
                "active segment requires appender recovery",
            ));
        }
        for frame in stored {
            let Some(wanted) = frames.remove(&(sequence, frame.offset)) else {
                report.frames_dropped_unopened += 1;
                report.dead_frame_sealed_bytes_omitted_from_replacement +=
                    frame.sealed.len() as u64;
                continue;
            };
            let (_, pointer, key) = wanted[0];
            let index = Some(frame.frame_index);
            if wanted.iter().any(|(_, _, other)| *other != key) {
                return Ok(refused(
                    tip,
                    pointer,
                    index,
                    "frame pointers name different sealing keys",
                ));
            }
            let body = match crypto.open(
                key,
                FrameBinding {
                    segment: sequence,
                    frame_index: frame.frame_index,
                    class: CLASS,
                },
                &frame.nonce,
                &frame.sealed,
            ) {
                Ok(body) => body,
                Err(error) => return Ok(refused(tip, pointer, index, error)),
            };
            let ids = match row_ids(&body) {
                Ok(ids) => ids,
                Err(error) => return Ok(refused(tip, pointer, index, error)),
            };
            for &(id, p, _) in &wanted {
                if ids.get(usize::from(p.row_index())) != Some(&id) {
                    return Ok(refused(
                        tip,
                        p,
                        index,
                        "pointer row identity disagrees with frame",
                    ));
                }
            }
            let group = match groups.iter().position(|group| group.key == key) {
                Some(group) => group,
                None => {
                    groups.push(Group {
                        key,
                        bodies: Vec::new(),
                        rewritten: Vec::new(),
                        live: pointers
                            .iter()
                            .filter_map(|(&id, (_, owner))| (*owner == key).then_some(id))
                            .collect(),
                        occurrences: BTreeMap::new(),
                        selected: BTreeMap::new(),
                    });
                    groups.len() - 1
                }
            };
            for (row_index, &id) in ids.iter().enumerate() {
                if !groups[group].live.contains(&id) {
                    continue;
                }
                let (p, _) = pointers[&id];
                let occurrence = groups[group].occurrences.entry(id).or_default();
                let ordinal = *occurrence;
                *occurrence += 1;
                if p.segment == sequence
                    && p.frame_offset == frame.offset
                    && usize::from(p.row_index()) == row_index
                {
                    groups[group].selected.insert(id, ordinal);
                }
            }
            groups[group].bodies.push(body);
        }
    }
    if let Some(wanted) = frames.values().next() {
        return Ok(refused(
            tip,
            wanted[0].1,
            None,
            "pointer does not name a frame boundary",
        ));
    }
    for group in &mut groups {
        let (rewritten, accounting) =
            plan_rewrite(&group.bodies, &group.live, CompactionIntent::Erase)
                .expect("all input bodies validated before planning");
        group.rewritten = rewritten;
        add_report(&mut report.compaction, accounting);
    }
    let located_on_active = referenced.iter().all(|&s| s == tip.sequence);
    let empty_active = tip.frames == 0
        && match fs::metadata(paths.vector_segment(tip.sequence)) {
            Ok(metadata) => {
                metadata.len() == brain_storage::frames::format::SEGMENT_HEADER_BYTES as u64
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound && sequences.is_empty() => true,
            Err(error) => return Err(error.into()),
        };
    let clean = located_on_active
        && report.frames_dropped_unopened == 0
        && groups.iter().all(|group| group.bodies == group.rewritten)
        && (!referenced.is_empty() || empty_active)
        && sequences.iter().all(|&s| s <= tip.sequence);
    drop(snapshot);
    if clean {
        report.compaction = CompactionReport::default();
        retire_below(
            paths,
            scope,
            &sequences,
            tip.sequence,
            &referenced,
            &BTreeSet::new(),
            &mut report,
        )?;
        drop(wtxn);
        return Ok(report);
    }
    let highest = sequences
        .last()
        .copied()
        .unwrap_or(tip.sequence)
        .max(tip.sequence);
    let sequence = highest
        .checked_add(1)
        .ok_or(ReclaimError::SequenceExhausted(highest))?;
    let mut replacement = VectorSegment::create_exclusive(paths, scope.space(), sequence)?;
    let mut updated = Vec::new();
    let mut replacement_tip = Tip {
        sequence,
        frames: 0,
        rows: 0,
    };
    for group in groups {
        let mut occurrences: BTreeMap<u128, usize> = BTreeMap::new();
        for body in group.rewritten {
            let (nonce, sealed) = crypto.seal(
                group.key,
                FrameBinding {
                    segment: sequence,
                    frame_index: replacement_tip.frames,
                    class: CLASS,
                },
                &body,
            )?;
            let offset = replacement.append_sealed(&nonce, &sealed)?;
            let ids = row_ids(&body).expect("planned body is valid");
            replacement_tip = replacement_tip.appended(ids.len() as u64);
            for (row_index, id) in ids.into_iter().enumerate() {
                let occurrence = occurrences.entry(id).or_default();
                let ordinal = *occurrence;
                *occurrence += 1;
                if group.selected.get(&id) != Some(&ordinal) {
                    continue;
                }
                let sealed_under = pointers[&id].0.sealed_under;
                let pointer = VectorPointer::new(sequence, offset, row_index as u16, sealed_under)
                    .expect("planner bounds frame rows");
                updated.push((MemoryId::from_be_bytes(id.to_be_bytes()), pointer));
            }
        }
    }
    drop(replacement);
    hook(Stage::ReplacementSynced);
    write_tip(paths, replacement_tip)?;
    hook(Stage::TipPublished);
    for (id, pointer) in updated {
        memory_vector_pointer_put(&wtxn, id, pointer)?;
    }
    wtxn.commit()?;
    hook(Stage::PointersCommitted);
    report.active_sequence = sequence;
    report.frames_rewritten = report.compaction.frames_read;
    let now_referenced = if live.is_empty() {
        BTreeSet::new()
    } else {
        BTreeSet::from([sequence])
    };
    retire_below(
        paths,
        scope,
        &sequences,
        sequence,
        &now_referenced,
        &referenced,
        &mut report,
    )?;
    Ok(report)
}

fn refused(
    tip: Tip,
    pointer: VectorPointer,
    frame_index: Option<u64>,
    reason: impl ToString,
) -> ReclaimReport {
    ReclaimReport {
        active_sequence: tip.sequence,
        refused_frame: Some(FrameRefusal {
            segment: pointer.segment,
            frame_offset: pointer.frame_offset,
            frame_index,
            reason: reason.to_string(),
        }),
        ..Default::default()
    }
}

fn add_report(total: &mut CompactionReport, next: CompactionReport) {
    total.frames_read += next.frames_read;
    total.frames_skipped += next.frames_skipped;
    total.frames_written += next.frames_written;
    total.frames_passed_through += next.frames_passed_through;
    total.rows_kept += next.rows_kept;
    total.rows_dropped += next.rows_dropped;
    total.bytes_reclaimed += next.bytes_reclaimed;
}

fn retire_below(
    paths: &SpacePaths,
    scope: RowScope,
    sequences: &[u64],
    active: u64,
    referenced: &BTreeSet<u64>,
    superseded: &BTreeSet<u64>,
    report: &mut ReclaimReport,
) -> Result<(), ReclaimError> {
    for &sequence in sequences {
        if sequence >= active || referenced.contains(&sequence) {
            continue;
        }
        if superseded.contains(&sequence) {
            report.segments_superseded_pending_retirement.push(sequence);
        } else if VectorSegment::retire(paths, scope.space(), sequence)? {
            report.segments_retired.push(sequence);
        }
    }
    Ok(())
}

fn sequences(paths: &SpacePaths) -> Result<Vec<u64>, ReclaimError> {
    let entries = match fs::read_dir(paths.vectors()) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error.into()),
    };
    let mut sequences = Vec::new();
    for entry in entries {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("vec") {
            continue;
        }
        let sequence = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.parse::<u64>().ok())
            .filter(|&sequence| path == paths.vector_segment(sequence))
            .ok_or_else(|| PipelineError::InvalidSegmentName { path: path.clone() })?;
        if !entry.file_type()?.is_file() {
            return Err(PipelineError::InvalidSegmentFile { path }.into());
        }
        sequences.push(sequence);
    }
    sequences.sort_unstable();
    Ok(sequences)
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use brain_core::{
        MemoryKind, NamespaceId, SessionId, SpaceId, SubjectId, TrustTier, VECTOR_DIM,
    };
    use brain_storage::frames::pipeline::{open_frame, FrameAppender};
    use brain_storage::frames::{decode_body, encode_body};
    use redb::ReadableTable;

    use crate::tables::entity_mention::MintingFixtureKeys;
    use crate::tables::memory::{
        flags, memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE,
    };
    use crate::{memory_vector_pointer_get, memory_vector_pointer_remove};

    use super::*;

    const SUBJECT: SubjectId = SubjectId::from_bytes([2; 16]);

    struct Fixture {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        paths: SpacePaths,
        scope: RowScope,
        keys: MintingFixtureKeys,
    }

    impl Fixture {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
            let scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::default());
            let paths = SpacePaths::at(dir.path(), scope.space());
            Self {
                _dir: dir,
                db,
                paths,
                scope,
                keys: MintingFixtureKeys::new(),
            }
        }

        fn key(&self, subject: Option<SubjectId>) -> FrameKey {
            FrameKey {
                space: self.scope.space(),
                subject,
            }
        }

        fn id(n: u64) -> MemoryId {
            MemoryId::pack(0, n, 0)
        }

        fn vector(n: u64) -> [f32; VECTOR_DIM] {
            std::array::from_fn(|lane| n as f32 + lane as f32 * 0.125)
        }

        fn add_frame(&self, subject: Option<SubjectId>, ids: &[u64]) -> Vec<u8> {
            let tip = read_tip(&self.paths).unwrap();
            let mut segment =
                VectorSegment::open(&self.paths, self.scope.space(), tip.sequence).unwrap();
            let rows: Vec<_> = ids
                .iter()
                .map(|&n| (Self::id(n).raw(), Self::vector(n)))
                .collect();
            let body = encode_body(&rows).unwrap();
            let (nonce, sealed) = FrameCrypto::new(self.scope, &self.keys)
                .seal(
                    self.key(subject),
                    FrameBinding {
                        segment: tip.sequence,
                        frame_index: tip.frames,
                        class: CLASS,
                    },
                    &body,
                )
                .unwrap();
            let offset = segment.append_sealed(&nonce, &sealed).unwrap();
            write_tip(
                &self.paths,
                Tip {
                    frames: tip.frames + 1,
                    rows: tip.rows + rows.len() as u64,
                    ..tip
                },
            )
            .unwrap();
            drop(segment);
            let wtxn = self.db.write_txn().unwrap();
            for (row_index, &n) in ids.iter().enumerate() {
                let id = Self::id(n);
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::SYSTEM,
                    self.scope.space(),
                    SessionId::DEFAULT,
                    id.slot(),
                    id.version(),
                    subject.map(|subject| MemorySubject::new(subject).unwrap()),
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [0; 16],
                    0.5,
                    4,
                    1,
                );
                wtxn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), row)
                    .unwrap();
                memory_scope_index_put(
                    &wtxn,
                    self.scope.namespace_id,
                    self.scope.space_id_bytes,
                    id.to_be_bytes(),
                )
                .unwrap();
                memory_vector_pointer_put(
                    &wtxn,
                    id,
                    VectorPointer::new(
                        tip.sequence,
                        offset,
                        row_index as u16,
                        if subject.is_some() {
                            SealedUnder::Subject
                        } else {
                            SealedUnder::Space
                        },
                    )
                    .unwrap(),
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
            sealed
        }

        fn forget(&self, n: u64, hard: bool) {
            let id = Self::id(n);
            let wtxn = self.db.write_txn().unwrap();
            {
                let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
                let mut row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
                row.flags &= !flags::ACTIVE;
                if hard {
                    row.flags |= flags::HARD_FORGOTTEN;
                }
                memories.insert(id.to_be_bytes(), row).unwrap();
            }
            if hard {
                memory_vector_pointer_remove(&wtxn, id).unwrap();
            }
            wtxn.commit().unwrap();
        }

        fn pointer(&self, n: u64) -> Option<VectorPointer> {
            memory_vector_pointer_get(&self.db.read_txn().unwrap(), Self::id(n)).unwrap()
        }

        fn assert_vector(&self, n: u64) {
            let snapshot = self.db.read_txn().unwrap();
            let pointer = memory_vector_pointer_get(&snapshot, Self::id(n))
                .unwrap()
                .unwrap();
            let row = snapshot
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .get(Self::id(n).to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let segment =
                VectorSegment::open_read_only(&self.paths, self.scope.space(), pointer.segment)
                    .unwrap();
            let body = open_frame(
                &segment,
                &FrameCrypto::new(self.scope, &self.keys),
                self.key(row.subject()),
                pointer.frame_offset,
                CLASS,
            )
            .unwrap();
            assert_eq!(
                decode_body(&body).unwrap()[usize::from(pointer.row_index())],
                (Self::id(n).raw(), Self::vector(n))
            );
        }

        fn reclaim(&self) -> ReclaimReport {
            let report =
                reclaim_memory_frames(&self.db, self.scope, &self.paths, &self.keys).unwrap();
            assert!(report.refused_frame.is_none(), "{report:?}");
            report
        }

        fn crash(&self, stage: Stage) {
            let interrupted = catch_unwind(AssertUnwindSafe(|| {
                reclaim_with_hook(&self.db, self.scope, &self.paths, &self.keys, |at| {
                    if at == stage {
                        panic!("simulated crash");
                    }
                })
                .unwrap();
            }));
            assert!(interrupted.is_err());
        }

        fn assert_seal_absent(&self, seal: &[u8]) {
            for sequence in sequences(&self.paths).unwrap() {
                let bytes = fs::read(self.paths.vector_segment(sequence)).unwrap();
                assert!(!bytes.windows(seal.len()).any(|window| window == seal));
            }
        }

        fn reopen_appender(&self) {
            drop(FrameAppender::open(self.paths.clone(), self.scope.space(), CLASS).unwrap());
        }
    }

    #[test]
    fn superseded_segment_remains_readable_through_a_precommit_pointer() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let snapshot = f.db.read_txn().unwrap();
        let old_pointer = memory_vector_pointer_get(&snapshot, Fixture::id(1))
            .unwrap()
            .unwrap();
        let old_bytes = fs::read(f.paths.vector_segment(old_pointer.segment)).unwrap();

        let report = f.reclaim();

        assert!(report.segments_retired.is_empty());
        assert_eq!(
            report.segments_superseded_pending_retirement,
            vec![old_pointer.segment]
        );
        assert_ne!(f.pointer(1).unwrap().segment, old_pointer.segment);
        assert_eq!(
            memory_vector_pointer_get(&snapshot, Fixture::id(1)).unwrap(),
            Some(old_pointer)
        );
        assert_eq!(
            fs::read(f.paths.vector_segment(old_pointer.segment)).unwrap(),
            old_bytes
        );
        let segment =
            VectorSegment::open_read_only(&f.paths, f.scope.space(), old_pointer.segment).unwrap();
        let body = open_frame(
            &segment,
            &FrameCrypto::new(f.scope, &f.keys),
            f.key(None),
            old_pointer.frame_offset,
            CLASS,
        )
        .unwrap();
        assert_eq!(
            decode_body(&body).unwrap()[usize::from(old_pointer.row_index())],
            (Fixture::id(1).raw(), Fixture::vector(1))
        );
    }

    #[test]
    fn next_pass_retires_pending_segment_and_removes_forgotten_frame_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(None, &[2]);
        f.forget(2, true);

        let first = f.reclaim();
        assert_eq!(first.frames_dropped_unopened, 1);
        assert_eq!(
            first.dead_frame_sealed_bytes_omitted_from_replacement,
            dead.len() as u64
        );
        assert!(first.segments_retired.is_empty());
        assert_eq!(first.segments_superseded_pending_retirement, vec![0]);
        assert!(fs::read(f.paths.vector_segment(0))
            .unwrap()
            .windows(dead.len())
            .any(|window| window == dead));
        let active = fs::read(f.paths.vector_segment(first.active_sequence)).unwrap();
        assert!(!active.windows(dead.len()).any(|window| window == dead));

        let second = f.reclaim();
        assert_eq!(second.segments_retired, vec![0]);
        assert!(second.segments_superseded_pending_retirement.is_empty());
        assert_eq!(second.frames_dropped_unopened, 0);
        assert_eq!(second.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        assert!(!f.paths.vector_segment(0).exists());
        f.assert_seal_absent(&dead);
        f.assert_vector(1);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, first.active_sequence);
        assert_eq!(
            fs::read(f.paths.vector_segment(first.active_sequence)).unwrap(),
            active
        );
    }

    #[test]
    fn retirement_preserves_live_pointer_target_and_unreferenced_tip_across_two_passes() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        for sequence in [1, 2] {
            drop(VectorSegment::create_exclusive(&f.paths, f.scope.space(), sequence).unwrap());
        }
        let tip = Tip {
            sequence: 2,
            frames: 0,
            rows: 0,
        };
        write_tip(&f.paths, tip).unwrap();
        let live_bytes = fs::read(f.paths.vector_segment(0)).unwrap();
        let tip_bytes = fs::read(f.paths.vector_segment(2)).unwrap();
        for pass in 0..2 {
            let referenced = BTreeSet::from([f.pointer(1).unwrap().segment]);
            let mut report = ReclaimReport::default();
            retire_below(
                &f.paths,
                f.scope,
                &sequences(&f.paths).unwrap(),
                tip.sequence,
                &referenced,
                &BTreeSet::new(),
                &mut report,
            )
            .unwrap();
            assert_eq!(
                report.segments_retired,
                if pass == 0 { vec![1] } else { vec![] }
            );
            assert!(report.segments_superseded_pending_retirement.is_empty());
            assert_eq!(fs::read(f.paths.vector_segment(0)).unwrap(), live_bytes);
            assert_eq!(fs::read(f.paths.vector_segment(2)).unwrap(), tip_bytes);
            assert_eq!(read_tip(&f.paths).unwrap(), tip);
            f.assert_vector(1);
        }
    }

    #[test]
    fn settled_pass_retires_nothing_and_preserves_tip_and_segment_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        f.reclaim();
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        let tip = fs::read(f.paths.tip()).unwrap();
        let before: Vec<_> = sequences(&f.paths)
            .unwrap()
            .into_iter()
            .map(|sequence| {
                (
                    sequence,
                    fs::read(f.paths.vector_segment(sequence)).unwrap(),
                )
            })
            .collect();

        let report = f.reclaim();

        assert_eq!(
            report,
            ReclaimReport {
                active_sequence: read_tip(&f.paths).unwrap().sequence,
                ..Default::default()
            }
        );
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!(
            sequences(&f.paths).unwrap(),
            before.iter().map(|(s, _)| *s).collect::<Vec<_>>()
        );
        for (sequence, bytes) in before {
            assert_eq!(fs::read(f.paths.vector_segment(sequence)).unwrap(), bytes);
        }
        f.assert_vector(1);
    }

    #[test]
    fn dead_frame_is_dropped_unopened_even_after_its_key_is_destroyed() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 1);
        assert_eq!(
            report.dead_frame_sealed_bytes_omitted_from_replacement,
            dead.len() as u64
        );
        assert!(report.dead_frame_sealed_bytes_omitted_from_replacement > 0);
        assert_eq!(report.compaction.bytes_reclaimed, 0);
        assert!(report.segments_retired.is_empty());
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        assert!(fs::read(f.paths.vector_segment(0))
            .unwrap()
            .windows(dead.len())
            .any(|window| window == dead));
        let retired = f.reclaim();
        assert_eq!(retired.segments_retired, vec![0]);
        assert!(retired.segments_superseded_pending_retirement.is_empty());
        assert_eq!(retired.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        f.assert_seal_absent(&dead);
        assert!(f.pointer(2).is_none());
        f.assert_vector(1);
    }

    #[test]
    fn mixed_frame_keeps_exact_live_vectors_and_commits_their_placements() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2, 3]);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 2);
        assert_eq!(report.compaction.rows_dropped, 1);
        assert!(report.compaction.bytes_reclaimed > 0);
        assert_eq!(report.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        for n in [1, 3] {
            assert_eq!(f.pointer(n).unwrap().segment, report.active_sequence);
            f.assert_vector(n);
        }
        assert!(f.pointer(2).is_none());
    }

    #[test]
    fn subject_and_space_key_groups_survive_in_one_replacement() {
        let f = Fixture::new();
        f.add_frame(Some(SUBJECT), &[1, 2]);
        f.add_frame(None, &[3]);
        f.add_frame(Some(SubjectId::from_bytes([3; 16])), &[4]);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 3);
        assert_eq!(
            sequences(&f.paths).unwrap(),
            vec![0, report.active_sequence]
        );
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        for n in [1, 3, 4] {
            f.assert_vector(n);
        }
        assert_eq!(f.pointer(1).unwrap().sealed_under, SealedUnder::Subject);
        assert_eq!(f.pointer(3).unwrap().sealed_under, SealedUnder::Space);
    }

    #[test]
    fn soft_forgotten_pointer_survives_rewrite() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(1, false);
        f.forget(2, true);
        let report = f.reclaim();
        assert_eq!(report.compaction.rows_kept, 1);
        f.assert_vector(1);
        let snapshot = f.db.read_txn().unwrap();
        assert!(snapshot
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(Fixture::id(1).to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .is_tombstoned());
    }

    #[test]
    fn refusing_live_frame_aborts_without_any_mutation() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.add_frame(Some(SUBJECT), &[3]);
        f.forget(2, true);
        let old = fs::read(f.paths.vector_segment(0)).unwrap();
        let tip = fs::read(f.paths.tip()).unwrap();
        let pointers = [f.pointer(1), f.pointer(3)];
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = reclaim_memory_frames(&f.db, f.scope, &f.paths, &f.keys).unwrap();
        let refusal = report.refused_frame.unwrap();
        assert_eq!(refusal.segment, 0);
        assert_eq!(refusal.frame_index, Some(1));
        assert_eq!(refusal.frame_offset, pointers[1].unwrap().frame_offset);
        assert_eq!(report.compaction, CompactionReport::default());
        assert_eq!(fs::read(f.paths.vector_segment(0)).unwrap(), old);
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!([f.pointer(1), f.pointer(3)], pointers);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0]);
    }

    #[test]
    fn crash_before_tip_publication_is_cleaned_by_appender_open() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let pointer = f.pointer(1);
        f.crash(Stage::ReplacementSynced);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, 0);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        assert_eq!(f.pointer(1), pointer);
        f.reopen_appender();
        assert_eq!(sequences(&f.paths).unwrap(), vec![0]);
        f.assert_vector(1);
    }

    #[test]
    fn crash_after_pointer_commit_is_finished_without_rewriting_active() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        f.crash(Stage::PointersCommitted);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        assert_eq!(f.pointer(1).unwrap().segment, 1);
        let tip = read_tip(&f.paths).unwrap();
        let active = fs::read(f.paths.vector_segment(1)).unwrap();
        f.reopen_appender();
        let report = f.reclaim();
        assert_eq!(report.segments_retired, vec![0]);
        assert_eq!(read_tip(&f.paths).unwrap(), tip);
        assert_eq!(fs::read(f.paths.vector_segment(1)).unwrap(), active);
        f.assert_vector(1);
    }

    #[test]
    fn second_pass_preserves_tip_and_active_bytes() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        let first = f.reclaim();
        let tip = fs::read(f.paths.tip()).unwrap();
        let active = fs::read(f.paths.vector_segment(first.active_sequence)).unwrap();
        let second = f.reclaim();
        assert_eq!(second.active_sequence, first.active_sequence);
        assert_eq!(second.frames_dropped_unopened, 0);
        assert_eq!(second.dead_frame_sealed_bytes_omitted_from_replacement, 0);
        assert_eq!(second.compaction, CompactionReport::default());
        assert_eq!(second.segments_retired, vec![0]);
        assert!(second.segments_superseded_pending_retirement.is_empty());
        assert_eq!(fs::read(f.paths.tip()).unwrap(), tip);
        assert_eq!(
            fs::read(f.paths.vector_segment(first.active_sequence)).unwrap(),
            active
        );
    }

    #[test]
    fn dead_frame_before_live_frame_preserves_rebound_vector() {
        let f = Fixture::new();
        let dead = f.add_frame(None, &[1]);
        f.add_frame(None, &[2]);
        f.forget(1, true);
        let old_offset = f.pointer(2).unwrap().frame_offset;
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 1);
        assert!(f.pointer(2).unwrap().frame_offset < old_offset);
        f.assert_vector(2);
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        f.assert_seal_absent(&dead);
    }

    #[test]
    fn crash_after_tip_before_pointers_follows_old_pointers_and_erases_both_old_files() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        let old_pointer = f.pointer(1);
        f.crash(Stage::TipPublished);
        assert_eq!(read_tip(&f.paths).unwrap().sequence, 1);
        assert_eq!(f.pointer(1), old_pointer);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 1]);
        f.reopen_appender();
        f.assert_vector(1);
        let report = f.reclaim();
        assert_eq!(report.active_sequence, 2);
        assert_eq!(report.segments_retired, vec![1]);
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        assert_eq!(report.compaction.rows_kept, 1);
        assert_eq!(report.frames_dropped_unopened, 1);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 2]);
        assert_eq!(f.pointer(1).unwrap().segment, 2);
        f.assert_vector(1);
        assert_eq!(f.reclaim().segments_retired, vec![0]);
        f.assert_seal_absent(&dead);
        f.reopen_appender();
    }

    #[test]
    fn appends_after_tip_pointer_crash_preserve_all_referenced_segments_and_key_order() {
        let f = Fixture::new();
        f.add_frame(None, &[1]);
        let dead = f.add_frame(Some(SUBJECT), &[2]);
        f.forget(2, true);
        f.crash(Stage::TipPublished);
        f.reopen_appender();
        f.add_frame(None, &[3]);
        assert_eq!(f.pointer(1).unwrap().segment, 0);
        assert_eq!(f.pointer(3).unwrap().segment, 1);
        let report = f.reclaim();
        assert!(report.segments_retired.is_empty());
        assert_eq!(report.segments_superseded_pending_retirement, vec![0, 1]);
        assert_eq!(report.compaction.rows_kept, 2);
        for n in [1, 3] {
            f.assert_vector(n);
        }
        let p1 = f.pointer(1).unwrap();
        let p3 = f.pointer(3).unwrap();
        assert_eq!(p1.frame_offset, p3.frame_offset);
        let segment =
            VectorSegment::open_read_only(&f.paths, f.scope.space(), report.active_sequence)
                .unwrap();
        let body = open_frame(
            &segment,
            &FrameCrypto::new(f.scope, &f.keys),
            f.key(None),
            p1.frame_offset,
            CLASS,
        )
        .unwrap();
        assert_eq!(
            row_ids(&body).unwrap(),
            vec![Fixture::id(1).raw(), Fixture::id(3).raw()]
        );
        assert_eq!(p1.row_index(), 0);
        assert_eq!(p3.row_index(), 1);
        assert_eq!(f.reclaim().segments_retired, vec![0, 1]);
        f.assert_seal_absent(&dead);
        f.reopen_appender();
    }

    #[test]
    fn replacement_sequence_exceeds_unpublished_files_without_opening_them() {
        let f = Fixture::new();
        f.add_frame(None, &[1, 2]);
        f.forget(2, true);
        fs::write(f.paths.vector_segment(7), b"incomplete crashed replacement").unwrap();
        let report = f.reclaim();
        assert_eq!(report.active_sequence, 8);
        assert_eq!(report.segments_retired, vec![7]);
        assert_eq!(report.segments_superseded_pending_retirement, vec![0]);
        assert_eq!(sequences(&f.paths).unwrap(), vec![0, 8]);
        f.assert_vector(1);
        f.reopen_appender();
    }

    #[test]
    fn fully_unreferenced_active_is_retired_without_opening_its_destroyed_key() {
        let f = Fixture::new();
        let dead = f.add_frame(Some(SUBJECT), &[1]);
        f.forget(1, true);
        assert!(f.keys.destroy_subject(SUBJECT));
        let report = f.reclaim();
        assert_eq!(report.frames_dropped_unopened, 0);
        assert_eq!(report.compaction, CompactionReport::default());
        assert_eq!(report.segments_retired, vec![0]);
        let tip = read_tip(&f.paths).unwrap();
        assert_eq!((tip.frames, tip.rows), (0, 0));
        f.assert_seal_absent(&dead);
        f.reopen_appender();
        assert!(f.reclaim().segments_retired.is_empty());
        assert_eq!(read_tip(&f.paths).unwrap(), tip);
    }
}

//! Stages replacement geometry from one published view and records snapshot.

use std::collections::HashSet;
use std::ops::Range;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::ivf::chunk::{self, ChunkRow, DecodedChunk};
use brain_index::ivf::maintain::{ListMean, ListRadius};
use brain_index::rabitq::{CodeBits, RabitqEncoder, RotatedCentroid, Rotation};
use brain_metadata::tables::memory_ivf_list::{
    applied, erasure_epoch, has_ivf_member_geometry, placement, visit_pending_erasure_lists,
    PlacementCommit,
};
use brain_metadata::SubjectKeyState;
use brain_storage::vector_index::{
    ChunkPointer, ChunkSegmentWriter, Manifest, ManifestDraft, VectorIndexError, VectorIndexStore,
};

use super::disk_ivf::{
    ChunkEntry, ChunkKeys, ChunkLevel, ChunkOpenRefused, ListRow, ManifestPayload,
};
use super::{
    BuildError, DiskIvfView, KeyDomain, PinnedBytes, SpaceIvfKeys, SpaceVectorSnapshot, ViewBudget,
    DISK_IVF_CODE_BITS,
};
use crate::executor::VectorBudget;

type Vector = [f32; VECTOR_DIM];

/// The independent replacement and its workspace, held until publication.
pub struct StagedRecentre {
    manifest: Manifest,
    membership: PlacementCommit,
    reservation: PinnedBytes,
}

impl StagedRecentre {
    pub fn into_parts(self) -> (Manifest, PlacementCommit, PinnedBytes) {
        (self.manifest, self.membership, self.reservation)
    }
}

impl SpaceVectorSnapshot<'_, '_, '_> {
    /// Stage the pending erasure lists and any lists still naming erased
    /// domains. A retry reads the durable checkpoint against the latest base.
    pub fn stage_erasure_recentre(
        &mut self,
        source: &DiskIvfView,
        store: &mut VectorIndexStore,
        keys: &SpaceIvfKeys<'_>,
        budget: &VectorBudget,
    ) -> Result<Option<StagedRecentre>, BuildError> {
        let epoch = erasure_epoch(self.txn())?;
        if source.identity() != self.identity()
            || store.binding().identity() != self.identity()
            || keys.identity() != self.identity()
            || store.chain().map(|chain| chain.sequence()) != Some(source.sequence())
            || applied(self.txn())? != source.sequence()
            || source.erasure_epoch() > epoch
        {
            return Err(BuildError::RecentreSource);
        }
        if epoch == source.erasure_epoch() {
            return Ok(None);
        }
        let sequence = source
            .sequence()
            .checked_add(1)
            .ok_or(VectorIndexError::SequenceExhausted)?;
        let reservation = reserve(source, budget, store)?;
        let plan = Rewrite::new(self, source, keys, epoch, store)?;
        let mut membership = PlacementCommit::recentered(sequence, source.sequence());
        let rotation = Rotation::from_seed(source.rotation_seed());
        let encoder = RabitqEncoder::new(rotation, CodeBits::new(DISK_IVF_CODE_BITS)?);
        let mut writer = store.chunk_writer()?;
        let mut output = Vec::new();
        let mut reader = ChunkReader {
            store,
            keys,
            buffer: Vec::new(),
        };
        let mut lists = Vec::with_capacity(source.centroids().len());
        let mut rows = Vec::new();
        for (number, (centroid, stats)) in source
            .centroids()
            .iter()
            .zip(source.list_metadata())
            .enumerate()
        {
            let list = number as u32;
            let row = if plan.affected[number].is_some() {
                membership.rewrote(list);
                stage_list(
                    (list, &plan.inputs[number]),
                    source,
                    self,
                    &mut reader,
                    &mut ListOutput {
                        writer: &mut writer,
                        encoder: &encoder,
                        rows: &mut rows,
                        output: &mut output,
                    },
                )?
            } else {
                ListRow::new(*centroid, stats.radius(), stats.codes(), stats.dead())?
            };
            lists.push(row);
        }
        for (index, (pointer, entry)) in source.directory().iter().enumerate() {
            if plan.replace[index] {
                continue;
            }
            let pointer = if plan.tainted.contains(&pointer.segment()) {
                let Some(plaintext) = reader.open(*pointer, entry.domain())? else {
                    return Err(BuildError::ChangedSnapshot);
                };
                append(&mut writer, keys, entry.domain(), &plaintext)?
            } else {
                *pointer
            };
            output.push((pointer, entry.clone()));
        }

        output.sort_unstable_by_key(|(pointer, _)| *pointer);
        let (pointers, chunks) = output.into_iter().unzip();
        let payload = ManifestPayload::Base {
            erasure_epoch: epoch,
            rotation_seed: source.rotation_seed(),
            lists,
            calibration: source.calibration().clone(),
            chunks,
        };
        let draft = ManifestDraft::base(sequence, *store.binding(), pointers)?;
        let seal = keys.seal_manifest(&draft, &payload.encode()?)?;
        let manifest = draft.finish(seal.nonce(), seal.sealed())?;
        Ok(Some(StagedRecentre {
            manifest,
            membership,
            reservation,
        }))
    }
}

/// One directory extent and the range belonging to a list.
struct Input {
    entry: usize,
    rows: Range<usize>,
}

struct Rewrite {
    inputs: Vec<Vec<Input>>,
    affected: Vec<Option<u64>>,
    replace: Vec<bool>,
    tainted: HashSet<u64>,
}

impl Rewrite {
    fn new(
        snapshot: &SpaceVectorSnapshot<'_, '_, '_>,
        view: &DiskIvfView,
        keys: &SpaceIvfKeys<'_>,
        epoch: u64,
        store: &VectorIndexStore,
    ) -> Result<Self, BuildError> {
        let mut plan = Self {
            inputs: (0..view.centroids().len()).map(|_| Vec::new()).collect(),
            affected: vec![None; view.centroids().len()],
            replace: vec![false; view.directory().len()],
            tainted: HashSet::new(),
        };
        let mut invalid_epoch = false;
        visit_pending_erasure_lists(snapshot.txn(), |list, touched| {
            invalid_epoch |= touched > epoch;
            if let Some(checkpoint) = plan.affected.get_mut(list as usize) {
                *checkpoint = Some(touched);
            }
        })?;
        if invalid_epoch {
            return Err(BuildError::RecentreCheckpoint);
        }

        // Retired extents in the active chain have no effective directory
        // entry. Their old geometry can survive until the chain is rebased.
        for retired in store
            .chain()
            .into_iter()
            .flat_map(|chain| chain.deltas())
            .flat_map(|delta| delta.retired())
        {
            plan.tainted.insert(retired.segment());
        }
        // Without a membership proof, training inputs or obsolete extents
        // can have influenced a centroid beyond the touched directory.
        if !plan.tainted.is_empty() || !has_ivf_member_geometry(snapshot.txn(), view.sequence())? {
            for touched in &mut plan.affected {
                touched.get_or_insert(epoch);
            }
        }

        for (index, (pointer, entry)) in view.directory().iter().enumerate() {
            let erased = match keys.state(entry.domain()) {
                SubjectKeyState::Live => false,
                SubjectKeyState::Erased => true,
                SubjectKeyState::Unknown => {
                    return Err(BuildError::ChunkOpen {
                        pointer: *pointer,
                        source: ChunkOpenRefused::NoKey,
                    })
                }
            };
            for (list, rows) in ranges(entry) {
                let Some(inputs) = plan.inputs.get_mut(list as usize) else {
                    return Err(BuildError::ChunkDirectory(*pointer));
                };
                inputs.push(Input { entry: index, rows });
                if erased && plan.affected[list as usize].is_some() {
                    plan.affected[list as usize] = Some(epoch);
                }
            }
        }

        let mut work: Vec<_> = plan
            .affected
            .iter()
            .enumerate()
            .filter_map(|(list, touched)| touched.map(|_| list))
            .collect();
        while let Some(list) = work.pop() {
            for input in &plan.inputs[list] {
                if std::mem::replace(&mut plan.replace[input.entry], true) {
                    continue;
                }
                let (pointer, entry) = &view.directory()[input.entry];
                plan.tainted.insert(pointer.segment());
                for (list, _) in ranges(entry) {
                    let affected = &mut plan.affected[list as usize];
                    if affected.is_none() {
                        *affected = Some(epoch);
                        work.push(list as usize);
                    }
                }
            }
        }
        Ok(plan)
    }
}

fn ranges(entry: &ChunkEntry) -> impl Iterator<Item = (u32, Range<usize>)> + '_ {
    let (single, packed) = match entry.level() {
        ChunkLevel::L1 { list } => (Some((*list, 0..entry.codes() as usize)), &[][..]),
        ChunkLevel::L0(ranges) => (None, ranges.as_ref()),
    };
    single.into_iter().chain(packed.iter().map(|range| {
        let start = range.first_code as usize;
        (range.list, start..start + range.codes as usize)
    }))
}

fn reserve(
    view: &DiskIvfView,
    budget: &VectorBudget,
    store: &VectorIndexStore,
) -> Result<PinnedBytes, BuildError> {
    let (ranges, largest, largest_rows) = view.directory().iter().fold(
        (0_u64, 0_u64, 0_u64),
        |(ranges, largest, rows), (pointer, entry)| {
            let entries = match entry.level() {
                ChunkLevel::L0(ranges) => ranges.len() as u64,
                ChunkLevel::L1 { .. } => 1,
            };
            (
                ranges.saturating_add(entries),
                largest.max(pointer.framed_len()),
                rows.max(u64::from(entry.codes())),
            )
        },
    );
    let retired = store
        .chain()
        .into_iter()
        .flat_map(|chain| chain.deltas())
        .map(|delta| delta.retired().len() as u64)
        .sum::<u64>();
    // The plan, list rows, manifest bytes and serialized copies coexist at
    // the final seal. Each input range yields at most one output chunk.
    let directory =
        ranges.saturating_mul(8 * size_of::<(Input, ChunkEntry, ChunkPointer)>() as u64);
    let metadata = view
        .resident_bytes()
        .saturating_mul(6)
        .saturating_add(retired.saturating_mul(size_of::<ChunkPointer>() as u64));
    // One framed read, plaintext, sealed output and the encoded rows and
    // padded code blocks of one input range can be held at once.
    let chunk = largest
        .saturating_mul(6)
        .saturating_add(largest_rows.saturating_mul(size_of::<ChunkRow>() as u64))
        .saturating_add(
            chunk::chunk_bytes(CodeBits::new(DISK_IVF_CODE_BITS)?, 1).unwrap_or(0) as u64,
        );
    budget
        .pin(metadata.saturating_add(directory).saturating_add(chunk))
        .ok_or(BuildError::OverBudget)
}

struct ChunkReader<'a, 'k> {
    store: &'a VectorIndexStore,
    keys: &'a SpaceIvfKeys<'k>,
    buffer: Vec<u8>,
}

impl ChunkReader<'_, '_> {
    fn open(
        &mut self,
        pointer: ChunkPointer,
        domain: KeyDomain,
    ) -> Result<Option<Vec<u8>>, BuildError> {
        if self.keys.state(domain) == SubjectKeyState::Erased {
            return Ok(None);
        }
        let chunk = self.store.read_chunk(pointer, &mut self.buffer)?;
        match self.keys.open(domain, pointer, chunk) {
            Ok(bytes) => Ok(Some(bytes)),
            Err(ChunkOpenRefused::NoKey) if self.keys.state(domain) == SubjectKeyState::Erased => {
                Ok(None)
            }
            Err(source) => Err(BuildError::ChunkOpen { pointer, source }),
        }
    }

    fn members(
        &mut self,
        input: &Input,
        view: &DiskIvfView,
        list: u32,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
        mut visit: impl FnMut(MemoryId, &Vector) -> Result<(), BuildError>,
    ) -> Result<(), BuildError> {
        let (pointer, entry) = &view.directory()[input.entry];
        let Some(plaintext) = self.open(*pointer, entry.domain())? else {
            return Ok(());
        };
        let decoded = DecodedChunk::from_plaintext(plaintext)?;
        if decoded.rows() != entry.codes() as usize || decoded.bits().get() != DISK_IVF_CODE_BITS {
            return Err(BuildError::ChunkDirectory(*pointer));
        }
        for index in input.rows.clone() {
            let id = MemoryId::from_be_bytes(*decoded.key(index));
            if !placement(snapshot.txn(), id)?.is_some_and(|stored| {
                stored.list() == list && stored.placed_seq() <= view.sequence()
            }) {
                continue;
            }
            let Some(row) = snapshot.memory(id)? else {
                return Err(BuildError::ChunkDirectory(*pointer));
            };
            if row.subject().map_or(KeyDomain::Space, KeyDomain::Subject) != entry.domain() {
                return Err(BuildError::ChunkDirectory(*pointer));
            }
            match snapshot.memory_vector(&row)? {
                Some(vector) => visit(id, &vector)?,
                None if self.keys.state(entry.domain()) == SubjectKeyState::Erased => {}
                None => return Err(BuildError::ChunkDirectory(*pointer)),
            }
        }
        Ok(())
    }
}

struct ListOutput<'a> {
    writer: &'a mut ChunkSegmentWriter,
    encoder: &'a RabitqEncoder,
    rows: &'a mut Vec<ChunkRow>,
    output: &'a mut Vec<(ChunkPointer, ChunkEntry)>,
}

fn stage_list(
    (list, inputs): (u32, &[Input]),
    view: &DiskIvfView,
    snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    reader: &mut ChunkReader<'_, '_>,
    output: &mut ListOutput<'_>,
) -> Result<ListRow, BuildError> {
    let mut mean = ListMean::new();
    let mut count = 0;
    for input in inputs {
        reader.members(input, view, list, snapshot, |_, vector| {
            mean.push(vector);
            count += 1;
            Ok(())
        })?;
    }
    let Some(centroid) = mean.finish() else {
        return Ok(ListRow::new([0.0; VECTOR_DIM], 0.0, 0, 0)?);
    };
    let mut radius = ListRadius::new(&centroid);
    let rotated = RotatedCentroid::new(output.encoder.rotation(), &centroid)?;
    let mut encoded = 0;
    for input in inputs {
        reader.members(input, view, list, snapshot, |id, vector| {
            radius.add(vector);
            output.rows.push(ChunkRow {
                key: id.to_be_bytes(),
                code: output.encoder.encode(vector, &rotated)?,
            });
            Ok(())
        })?;
        if output.rows.is_empty() {
            continue;
        }
        let domain = view.directory()[input.entry].1.domain();
        let codes = u32::try_from(output.rows.len()).map_err(|_| BuildError::TooManyCodes)?;
        encoded += u64::from(codes);
        let bytes = chunk::encode(CodeBits::new(DISK_IVF_CODE_BITS)?, output.rows)?;
        output.rows.clear();
        let pointer = append(output.writer, reader.keys, domain, &bytes)?;
        output.output.push((
            pointer,
            ChunkEntry::new(domain, ChunkLevel::L1 { list }, codes)?,
        ));
    }
    if count != encoded {
        return Err(BuildError::ChangedSnapshot);
    }
    Ok(ListRow::new(centroid, radius.finish(), count, 0)?)
}

fn append(
    writer: &mut ChunkSegmentWriter,
    keys: &SpaceIvfKeys<'_>,
    domain: KeyDomain,
    plaintext: &[u8],
) -> Result<ChunkPointer, BuildError> {
    let seal = keys.seal_chunk(domain, writer.sequence(), writer.next_offset(), plaintext)?;
    Ok(writer.append(seal.nonce(), seal.sealed())?)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use brain_index::ivf::maintain::recentre;
    use brain_metadata::tables::memory_ivf_list::{
        advance_erasure_epoch, checkpoint_erasure_lists, commit_placements, pending_erasure_lists,
    };
    use brain_metadata::tables::vector_pointer::memory_vector_pointer_remove;
    use brain_storage::vector_index::IndexBinding;
    use brain_storage::GenerationFileIdentity;

    use super::*;
    use crate::executor::resident_space_vectors::fixture::{
        axis, id, keys, Generation, Memory, ALICE, BOB, MODEL,
    };

    #[test]
    fn disk_ivf_recentring_restarts_from_checkpoints_and_reencodes_surviving_members() {
        let generation = Generation::new(1);
        let alice = Memory {
            subject: Some(ALICE),
            ..Memory::new(1, axis(0))
        };
        let bob = Memory {
            subject: Some(BOB),
            ..Memory::new(2, axis(1))
        };
        let a = Memory::new(3, axis(2));
        let b = Memory::new(4, axis(3));
        let c = Memory::new(5, axis(4));
        generation.add(&[alice, bob, a, b, c]);
        let binding = IndexBinding::new(generation.identity, GenerationFileIdentity::mint(), MODEL);
        let mut store = VectorIndexStore::open(generation.frames.clone(), binding).unwrap();
        let mut writer = store.chunk_writer().unwrap();
        let mut custody = keys();
        let seed = 17;
        let bits = CodeBits::new(DISK_IVF_CODE_BITS).unwrap();
        let encoder = RabitqEncoder::new(Rotation::from_seed(seed), bits);
        let old_centroid = axis(0);
        let old = RotatedCentroid::new(encoder.rotation(), &old_centroid).unwrap();
        let mut pointers = Vec::new();
        let mut entries = Vec::new();
        {
            let keys = SpaceIvfKeys::new(&custody, generation.identity);
            for (domain, level, members) in [
                (
                    KeyDomain::Subject(ALICE),
                    ChunkLevel::L1 { list: 0 },
                    &[(1, axis(0))][..],
                ),
                (
                    KeyDomain::Subject(BOB),
                    ChunkLevel::L1 { list: 1 },
                    &[(2, axis(1))][..],
                ),
                (
                    KeyDomain::Space,
                    ChunkLevel::L0(Box::new([
                        super::super::L0Range {
                            list: 0,
                            first_code: 0,
                            codes: 2,
                        },
                        super::super::L0Range {
                            list: 1,
                            first_code: 2,
                            codes: 1,
                        },
                    ])),
                    &[(3, axis(2)), (4, axis(3)), (5, axis(4))][..],
                ),
            ] {
                let rows: Vec<_> = members
                    .iter()
                    .map(|(slot, vector)| ChunkRow {
                        key: id(*slot).to_be_bytes(),
                        code: encoder.encode(vector, &old).unwrap(),
                    })
                    .collect();
                pointers.push(
                    append(
                        &mut writer,
                        &keys,
                        domain,
                        &chunk::encode(bits, &rows).unwrap(),
                    )
                    .unwrap(),
                );
                entries.push(ChunkEntry::new(domain, level, rows.len() as u32).unwrap());
            }
            let payload = ManifestPayload::Base {
                erasure_epoch: 0,
                rotation_seed: seed,
                lists: vec![
                    ListRow::new(old_centroid, 1.0, 3, 0).unwrap(),
                    ListRow::new(old_centroid, 1.0, 2, 0).unwrap(),
                ],
                calibration: Default::default(),
                chunks: entries,
            };
            let draft = ManifestDraft::base(1, binding, pointers.clone()).unwrap();
            let seal = keys
                .seal_manifest(&draft, &payload.encode().unwrap())
                .unwrap();
            store
                .publish(draft.finish(seal.nonce(), seal.sealed()).unwrap())
                .unwrap();
        }
        let txn = generation.db.write_txn().unwrap();
        let mut commit = PlacementCommit::for_member_geometry(1);
        for (slot, list) in [(1, 0), (2, 1), (3, 0), (4, 0), (5, 1)] {
            commit.place(id(slot), list);
        }
        commit_placements(&txn, &commit).unwrap();
        txn.commit().unwrap();
        let erase = |slot, checkpoint| {
            let txn = generation.db.write_txn().unwrap();
            advance_erasure_epoch(&txn).unwrap();
            if checkpoint {
                checkpoint_erasure_lists(&txn, &[id(slot)]).unwrap();
            }
            memory_vector_pointer_remove(&txn, id(slot)).unwrap();
            txn.commit().unwrap();
        };
        let view = |store: &VectorIndexStore, keys: &SpaceIvfKeys<'_>| {
            let base = store.chain().unwrap().base();
            DiskIvfView::load(
                vec![(base.sequence(), base.as_bytes().to_vec())],
                &binding,
                keys,
            )
            .unwrap()
        };

        erase(1, true);
        custody.destroy_subject(ALICE);
        let budget = VectorBudget::new(1024 * 1024);
        {
            let keys = SpaceIvfKeys::new(&custody, generation.identity);
            let source = view(&store, &keys);
            let staged = generation.snapshot_as(generation.identity, &custody, |snapshot| {
                assert!(matches!(
                    snapshot.stage_erasure_recentre(
                        &source,
                        &mut store,
                        &keys,
                        &VectorBudget::new(1)
                    ),
                    Err(BuildError::OverBudget)
                ));
                assert_eq!(
                    pending_erasure_lists(snapshot.txn(), None, 2).unwrap(),
                    [(0, 1)]
                );
                snapshot
                    .stage_erasure_recentre(&source, &mut store, &keys, budget.as_ref())
                    .unwrap()
                    .unwrap()
            });
            assert_eq!(store.chain().unwrap().sequence(), 1);
            assert_eq!(source.centroids()[0], old_centroid);
            assert!(ChunkReader {
                store: &store,
                keys: &keys,
                buffer: Vec::new()
            }
            .open(pointers[2], KeyDomain::Space)
            .unwrap()
            .is_some());
            drop(staged);
        }
        assert_eq!(budget.reserved(), 0);
        drop(store);
        let mut store = VectorIndexStore::open(generation.frames.clone(), binding).unwrap();
        // The old directory still names Bob even if no placement was visible to his sweep.
        erase(2, false);
        custody.destroy_subject(BOB);
        let keys = SpaceIvfKeys::new(&custody, generation.identity);
        let source = view(&store, &keys);
        let replacement = generation.snapshot_as(generation.identity, &custody, |snapshot| {
            snapshot
                .stage_erasure_recentre(&source, &mut store, &keys, budget.as_ref())
                .unwrap()
                .unwrap()
        });
        let (manifest, _, _reservation) = replacement.into_parts();
        store.publish(manifest).unwrap();
        let rewritten = view(&store, &keys);
        assert_eq!(rewritten.erasure_epoch(), 2);
        assert_eq!(rewritten.codes(), 3);
        let mut reader = ChunkReader {
            store: &store,
            keys: &keys,
            buffer: Vec::new(),
        };
        for (index, members) in [&[(3, &axis(2)), (4, &axis(3))][..], &[(5, &axis(4))][..]]
            .into_iter()
            .enumerate()
        {
            let geometry = recentre(members).unwrap();
            assert_eq!(rewritten.centroids()[index], geometry.centroid);
            assert_eq!(rewritten.list_metadata()[index].radius(), geometry.radius);
            let center = RotatedCentroid::new(encoder.rotation(), &geometry.centroid).unwrap();
            let expected: Vec<_> = members
                .iter()
                .map(|(slot, vector)| ChunkRow {
                    key: id(*slot).to_be_bytes(),
                    code: encoder.encode(vector, &center).unwrap(),
                })
                .collect();
            let [pointer] = rewritten.l1_chunks(index as u32) else {
                panic!("one survivor chunk per list")
            };
            assert_eq!(
                reader.open(*pointer, KeyDomain::Space).unwrap().unwrap(),
                chunk::encode(bits, &expected).unwrap(),
            );
        }
    }
}

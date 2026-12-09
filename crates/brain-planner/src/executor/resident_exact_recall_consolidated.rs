//! The consolidated collapse of a recall's candidates.
//!
//! A `Consolidated` memory summarises its sources: the memories it holds a
//! `DerivedFrom` edge to. A source is already consolidated when an active
//! `Consolidated` memory of the space holds such an edge to it. When a
//! recall's weighed candidates hold an active `Consolidated` memory and some
//! of its sources, those sources leave the candidates and the `Consolidated`
//! memory ranks at the best weighed score among itself and them, so the limit
//! keeps the summary in place of what it summarises. Sources stay in the
//! space; an edge read still shows them.

use std::collections::HashMap;

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use brain_index::RankedItemId;
use brain_metadata::tables::edge::{
    range_bounds, EdgeData, EdgeKey, EdgeOpError, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use redb::ReadableTable;

use crate::recall_limits::CONSOLIDATED_SOURCES;
use crate::retrieval::fusion::FusedItem;

use super::{order_weighted, RecallResult, RecallTxnOverlay, ResidentSpaceRecordsError};

type EdgeTable = redb::ReadOnlyTable<&'static [u8], EdgeData>;

/// The `Consolidated` memories among one recall's weighed candidates, each
/// with the sources it holds, in the order they were noted.
#[derive(Default)]
pub struct ConsolidatedHits {
    summaries: Vec<(MemoryId, Vec<MemoryId>)>,
}

impl ConsolidatedHits {
    /// Notes `summary`, an active `Consolidated` candidate that kept its
    /// weight, with the sources [`DerivedFromReads::sources`] read for it.
    pub fn note(&mut self, summary: MemoryId, sources: Vec<MemoryId>) {
        self.summaries.push((summary, sources));
    }

    /// Each noted memory that `score` scores, at the best score among itself
    /// and the sources `score` scores: the least it ranks at once collapsed,
    /// unless another noted memory absorbs it.
    pub fn raised<'a>(
        &'a self,
        score: impl Fn(MemoryId) -> Option<f64> + 'a,
    ) -> impl Iterator<Item = (MemoryId, f64)> + 'a {
        self.summaries.iter().filter_map(move |(summary, sources)| {
            let own = score(*summary)?;
            let best = sources
                .iter()
                .filter(|source| *source != summary)
                .filter_map(|source| score(*source))
                .fold(own, f64::max);
            Some((*summary, best))
        })
    }

    /// Removes from `ranks` every source of a noted memory that `ranks`
    /// also holds, raises that memory to the best score among itself and its
    /// removed sources, and reorders `ranks` by score. A noted memory that
    /// `ranks` does not hold removes nothing. Returns the number of sources
    /// removed.
    pub fn collapse(
        &self,
        ranks: &mut Vec<FusedItem>,
        mut checkpoint: impl FnMut() -> RecallResult<()>,
    ) -> RecallResult<usize> {
        if self.summaries.is_empty() {
            return Ok(0);
        }
        let positions: HashMap<MemoryId, usize> = ranks
            .iter()
            .enumerate()
            .filter_map(|(index, item)| match item.id {
                RankedItemId::Memory(id) => Some((id, index)),
                _ => None,
            })
            .collect();
        let mut collapsed = vec![false; ranks.len()];
        let mut raised = Vec::with_capacity(self.summaries.len());
        for (canonical, sources) in &self.summaries {
            checkpoint()?;
            let Some(&at) = positions.get(canonical) else {
                continue;
            };
            let mut best = ranks[at].fused_score;
            for source in sources {
                if source == canonical {
                    continue;
                }
                if let Some(&index) = positions.get(source) {
                    collapsed[index] = true;
                    best = best.max(ranks[index].fused_score);
                }
            }
            raised.push((at, best));
        }
        let removed = collapsed.iter().filter(|gone| **gone).count();
        if removed == 0 {
            return Ok(0);
        }
        for (at, score) in raised {
            if !collapsed[at] {
                ranks[at].fused_score = score;
            }
        }
        let mut index = 0;
        ranks.retain(|_| {
            let keep = !collapsed[index];
            index += 1;
            keep
        });
        order_weighted(ranks);
        Ok(removed)
    }
}

/// The `DerivedFrom` edges one recall reads in its snapshot, with the
/// transaction's pending links and unlinks laid over them. Each edge table is
/// opened on first use.
pub struct DerivedFromReads<'t> {
    txn: &'t redb::ReadTransaction,
    overlay: Option<&'t RecallTxnOverlay>,
    forward: Option<EdgeTable>,
    reverse: Option<EdgeTable>,
}

impl<'t> DerivedFromReads<'t> {
    pub fn new(txn: &'t redb::ReadTransaction, overlay: Option<&'t RecallTxnOverlay>) -> Self {
        Self {
            txn,
            overlay,
            forward: None,
            reverse: None,
        }
    }

    /// The memories `canonical` holds a `DerivedFrom` edge to, or `None`
    /// when it holds more than [`CONSOLIDATED_SOURCES`] in the snapshot or
    /// after the pending edges. Reads at most [`CONSOLIDATED_SOURCES`] + 1
    /// edges.
    pub fn sources(&mut self, canonical: MemoryId) -> RecallResult<Option<Vec<MemoryId>>> {
        let overlay = self.overlay;
        let edges = open(self.txn, &mut self.forward, false)?;
        let anchor = NodeRef::Memory(canonical);
        let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(EdgeKind::DerivedFrom)));
        let range = edges
            .range(lo.as_slice()..=hi.as_slice())
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut sources = Vec::new();
        let mut committed = 0_usize;
        for entry in range.take(CONSOLIDATED_SOURCES + 1) {
            let (key, _) = entry.map_err(ResidentSpaceRecordsError::from)?;
            let key = EdgeKey::decode(key.value())
                .map_err(|error| ResidentSpaceRecordsError::from(EdgeOpError::from(error)))?;
            let NodeRef::Memory(source) = key.to else {
                continue;
            };
            if key.from != anchor {
                continue;
            }
            committed += 1;
            if !overlay.is_some_and(|overlay| {
                overlay.unlink_matches(canonical, EdgeKind::DerivedFrom, source)
            }) {
                sources.push(source);
            }
        }
        if committed > CONSOLIDATED_SOURCES {
            return Ok(None);
        }
        if let Some(overlay) = overlay {
            for (kind, source, _) in overlay.merged_outgoing_edges(canonical) {
                if kind == EdgeKind::DerivedFrom && !sources.contains(&source) {
                    sources.push(source);
                }
            }
        }
        Ok((sources.len() <= CONSOLIDATED_SOURCES).then_some(sources))
    }

    /// Every memory holding a `DerivedFrom` edge to `source` in the snapshot
    /// or through a pending link: each memory that may summarise it. A
    /// pending unlink keeps its holder listed.
    pub fn holders(&mut self, source: MemoryId) -> RecallResult<Vec<MemoryId>> {
        let overlay = self.overlay;
        let edges = open(self.txn, &mut self.reverse, true)?;
        let anchor = NodeRef::Memory(source);
        let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(EdgeKind::DerivedFrom)));
        let range = edges
            .range(lo.as_slice()..=hi.as_slice())
            .map_err(ResidentSpaceRecordsError::from)?;
        let mut holders = Vec::new();
        for entry in range {
            let (key, _) = entry.map_err(ResidentSpaceRecordsError::from)?;
            let key = EdgeKey::decode(key.value())
                .map_err(|error| ResidentSpaceRecordsError::from(EdgeOpError::from(error)))?;
            if let (true, NodeRef::Memory(holder)) = (key.from == anchor, key.to) {
                holders.push(holder);
            }
        }
        if let Some(overlay) = overlay {
            for edge in overlay.edges_at(source) {
                if edge.kind == EdgeKind::DerivedFrom
                    && edge.to == source
                    && !holders.contains(&edge.from)
                {
                    holders.push(edge.from);
                }
            }
        }
        Ok(holders)
    }
}

/// The edge table in `slot`, opened in `txn` on first use: the reverse
/// table when `reverse`, the forward table otherwise.
fn open<'s>(
    txn: &redb::ReadTransaction,
    slot: &'s mut Option<EdgeTable>,
    reverse: bool,
) -> RecallResult<&'s EdgeTable> {
    let definition = if reverse {
        EDGES_REVERSE_TABLE
    } else {
        EDGES_TABLE
    };
    Ok(match slot {
        Some(table) => table,
        None => slot.insert(
            txn.open_table(definition)
                .map_err(ResidentSpaceRecordsError::from)?,
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
    use brain_metadata::tables::edge::{link, zero_disambiguator, EDGES_REVERSE_TABLE};
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::MetadataDb;

    use super::super::ExactRecallInputs;

    const T0: u64 = 1_700_000_000_000_000_000;

    struct Space {
        _dir: tempfile::TempDir,
        db: MetadataDb,
        namespace: NamespaceId,
        space: SpaceId,
    }

    impl Space {
        fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
            Self {
                _dir: dir,
                db,
                namespace: NamespaceId::from(7),
                space: SpaceId::new(),
            }
        }

        fn memory(&self, slot: u64, kind: MemoryKind) -> MemoryMetadata {
            let id = MemoryId::pack(self.namespace.raw(), slot, 1);
            let row = MemoryMetadata::new_active(
                id,
                self.namespace,
                self.space,
                SessionId::DEFAULT,
                id.slot(),
                id.version(),
                None,
                TrustTier::Observed,
                kind,
                [3; 16],
                0.6,
                4,
                T0,
            );
            let wtxn = self.db.write_txn().unwrap();
            wtxn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(&id.to_be_bytes(), &row)
                .unwrap();
            wtxn.commit().unwrap();
            row
        }

        fn derive(&self, canonical: &MemoryMetadata, sources: &[&MemoryMetadata]) {
            let wtxn = self.db.write_txn().unwrap();
            {
                let mut edges = wtxn.open_table(EDGES_TABLE).unwrap();
                let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
                for source in sources {
                    link(
                        &mut edges,
                        &mut reverse,
                        NodeRef::Memory(canonical.memory_id()),
                        EdgeKindRef::Builtin(EdgeKind::DerivedFrom),
                        NodeRef::Memory(source.memory_id()),
                        zero_disambiguator(),
                        &EdgeData::new(1.0, 1, 1, T0),
                    )
                    .unwrap();
                }
            }
            wtxn.commit().unwrap();
        }

        /// Notes every row, collapses `ranks` in one snapshot and applies `limit`.
        fn collapse(
            &self,
            rows: &[&MemoryMetadata],
            overlay: Option<&RecallTxnOverlay>,
            ranks: &mut Vec<FusedItem>,
            limit: usize,
        ) -> usize {
            let txn = self.db.read_txn().unwrap();
            let mut edges = DerivedFromReads::new(&txn, overlay);
            let mut hits = ConsolidatedHits::default();
            for row in rows {
                if row.kind() != Ok(MemoryKind::Consolidated) {
                    continue;
                }
                if let Some(sources) = edges.sources(row.memory_id()).unwrap() {
                    hits.note(row.memory_id(), sources);
                }
            }
            let removed = hits.collapse(ranks, || Ok(())).unwrap();
            ranks.truncate(limit);
            removed
        }
    }

    fn fused(row: &MemoryMetadata, score: f64) -> FusedItem {
        FusedItem {
            id: RankedItemId::Memory(row.memory_id()),
            fused_score: score,
            contributing: Vec::new(),
            rerank_score: None,
        }
    }

    fn page(ranks: &[FusedItem]) -> Vec<(RankedItemId, f64)> {
        ranks
            .iter()
            .map(|item| (item.id, item.fused_score))
            .collect()
    }

    fn at(row: &MemoryMetadata, score: f64) -> (RankedItemId, f64) {
        (RankedItemId::Memory(row.memory_id()), score)
    }

    #[test]
    fn consolidated_hides_sources_in_page() {
        let space = Space::new();
        let [first, second, third, other] =
            [1, 2, 3, 4].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(5, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second, &third]);

        let mut ranks = vec![
            fused(&first, 0.9),
            fused(&other, 0.8),
            fused(&second, 0.7),
            fused(&summary, 0.2),
        ];
        let rows = [&first, &other, &second, &summary];
        assert_eq!(space.collapse(&rows, None, &mut ranks, 2), 2);
        assert_eq!(page(&ranks), [at(&summary, 0.9), at(&other, 0.8)]);
    }

    #[test]
    fn only_a_consolidated_memory_collapses_what_it_derives_from() {
        let space = Space::new();
        let [source, episodic, other] =
            [1, 2, 3].map(|slot| space.memory(slot, MemoryKind::Episodic));
        space.derive(&episodic, &[&source]);
        let summary = space.memory(4, MemoryKind::Consolidated);
        space.derive(&summary, &[&other]);

        let mut ranks = vec![
            fused(&source, 0.9),
            fused(&episodic, 0.5),
            fused(&summary, 0.4),
        ];
        let rows = [&source, &episodic, &summary];
        assert_eq!(space.collapse(&rows, None, &mut ranks, 10), 0);
        assert_eq!(
            page(&ranks),
            [at(&source, 0.9), at(&episodic, 0.5), at(&summary, 0.4)]
        );
    }

    #[test]
    fn a_summary_outside_the_candidates_hides_nothing() {
        let space = Space::new();
        let [first, second] = [1, 2].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(3, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second]);

        let mut ranks = vec![fused(&first, 0.9), fused(&second, 0.7)];
        assert_eq!(space.collapse(&[&first, &second], None, &mut ranks, 10), 0);
        assert_eq!(page(&ranks), [at(&first, 0.9), at(&second, 0.7)]);
    }

    #[test]
    fn a_summary_over_the_source_cap_collapses_none() {
        let space = Space::new();
        let sources: Vec<_> = (1..=CONSOLIDATED_SOURCES as u64 + 1)
            .map(|slot| space.memory(slot, MemoryKind::Episodic))
            .collect();
        let summary = space.memory(1_000, MemoryKind::Consolidated);
        space.derive(&summary, &sources.iter().collect::<Vec<_>>());

        let mut ranks = vec![fused(&sources[0], 0.9), fused(&summary, 0.5)];
        let rows = [&sources[0], &summary];
        assert_eq!(space.collapse(&rows, None, &mut ranks, 10), 0);
        assert_eq!(page(&ranks), [at(&sources[0], 0.9), at(&summary, 0.5)]);
    }

    #[test]
    fn pending_unlinks_do_not_lift_a_summary_over_the_cap() {
        let space = Space::new();
        let sources: Vec<_> = (1..=CONSOLIDATED_SOURCES as u64 + 2)
            .map(|slot| space.memory(slot, MemoryKind::Episodic))
            .collect();
        let summary = space.memory(1_000, MemoryKind::Consolidated);
        space.derive(&summary, &sources.iter().collect::<Vec<_>>());
        let mut inputs = ExactRecallInputs::new("cue", None, 0.0);
        for source in &sources[1..3] {
            inputs
                .overlay_unlink(
                    summary.memory_id(),
                    EdgeKind::DerivedFrom,
                    source.memory_id(),
                )
                .unwrap();
        }

        let mut ranks = vec![fused(&sources[0], 0.9), fused(&summary, 0.5)];
        let rows = [&sources[0], &summary];
        let overlay = inputs.overlay.as_ref();
        assert_eq!(space.collapse(&rows, overlay, &mut ranks, 10), 0);
        assert_eq!(page(&ranks), [at(&sources[0], 0.9), at(&summary, 0.5)]);
    }

    #[test]
    fn pending_links_and_unlinks_apply_to_the_collapse() {
        let space = Space::new();
        let [kept, unlinked, linked] =
            [1, 2, 3].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(4, MemoryKind::Consolidated);
        space.derive(&summary, &[&kept, &unlinked]);

        let mut inputs = ExactRecallInputs::new("cue", None, 0.0);
        let kind = EdgeKind::DerivedFrom;
        let canonical = summary.memory_id();
        inputs
            .overlay_unlink(canonical, kind, unlinked.memory_id())
            .unwrap();
        inputs
            .overlay_link(canonical, kind, linked.memory_id(), 1.0)
            .unwrap();

        let mut ranks = vec![
            fused(&kept, 0.9),
            fused(&unlinked, 0.8),
            fused(&linked, 0.7),
            fused(&summary, 0.1),
        ];
        let rows = [&kept, &unlinked, &linked, &summary];
        let overlay = inputs.overlay.as_ref();
        assert_eq!(space.collapse(&rows, overlay, &mut ranks, 10), 2);
        assert_eq!(page(&ranks), [at(&summary, 0.9), at(&unlinked, 0.8)]);
    }

    #[test]
    fn holders_list_committed_and_pending_summaries() {
        let space = Space::new();
        let [source, other] = [1, 2].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let [committed, pending] = [3, 4].map(|slot| space.memory(slot, MemoryKind::Consolidated));
        space.derive(&committed, &[&source]);
        space.derive(&pending, &[&other]);
        let mut inputs = ExactRecallInputs::new("cue", None, 0.0);
        inputs
            .overlay_link(
                pending.memory_id(),
                EdgeKind::DerivedFrom,
                source.memory_id(),
                1.0,
            )
            .unwrap();

        let txn = space.db.read_txn().unwrap();
        let mut edges = DerivedFromReads::new(&txn, inputs.overlay.as_ref());
        assert_eq!(
            edges.holders(source.memory_id()).unwrap(),
            [committed.memory_id(), pending.memory_id()]
        );
        assert_eq!(
            edges.holders(other.memory_id()).unwrap(),
            [pending.memory_id()]
        );
        assert!(edges.holders(committed.memory_id()).unwrap().is_empty());
    }
}

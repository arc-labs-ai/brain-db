use std::collections::{HashMap, HashSet};

use brain_core::{EdgeKind, EdgeKindRef, MemoryId, NodeRef};
use brain_index::RankedItemId;
use brain_metadata::tables::edge::{range_bounds, EdgeData, EdgeKey, EdgeOpError, EDGES_TABLE};
use redb::ReadableTable;

use crate::recall_limits::CONSOLIDATED_SOURCES;
use crate::retrieval::fusion::FusedItem;

use super::{RecallResult, RecallTxnOverlay, ResidentSpaceRecordsError};

type EdgeTable = redb::ReadOnlyTable<&'static [u8], EdgeData>;

/// The `Consolidated` memories among one recall's weighed candidates, each
/// with the sources it holds when recall reads them, in the order they were
/// noted.
///
/// A summary is written by a model from its sources and states nothing first
/// hand, so it stands in for its sources and never competes with them: it
/// ranks no higher than the strongest of its sources that is a candidate of
/// the recall, and every such source is weighed. A summary ahead of a source
/// of its own that ranks on the recall's page is placed just behind the lowest
/// such source; one none of whose sources ranks on the page is placed just
/// behind its strongest candidate source. A summary none of whose sources is a
/// candidate keeps its own score. It is withheld when every source it holds
/// already ranks ahead of it, so it would add nothing the reader has not
/// already been given; a source is never removed in favour of its summary.
#[derive(Default)]
pub struct ConsolidatedHits {
    summaries: Vec<NotedSummary>,
}

struct NotedSummary {
    id: MemoryId,
    sources: Option<Vec<MemoryId>>,
}

impl ConsolidatedHits {
    /// Notes `summary`, an active `Consolidated` candidate that kept its
    /// weight, with the sources [`DerivedFromReads::sources`] read for it
    /// (`None` when it holds more than recall reads).
    pub fn note(&mut self, summary: MemoryId, sources: Option<Vec<MemoryId>>) {
        self.summaries.push(NotedSummary {
            id: summary,
            sources,
        });
    }

    /// How many summaries were noted.
    pub fn noted(&self) -> usize {
        self.summaries.len()
    }

    /// Every source the summaries noted from the `from`-th on hold, other
    /// than a summary itself.
    pub fn sources_from(&self, from: usize) -> Vec<MemoryId> {
        self.summaries
            .iter()
            .skip(from)
            .flat_map(|noted| {
                noted
                    .sources
                    .iter()
                    .flatten()
                    .copied()
                    .filter(move |source| *source != noted.id)
            })
            .collect()
    }

    /// Places every noted summary in `ranks`, which is in weighted order,
    /// behind its sources among the first `page` hits that are not
    /// summaries, else behind its strongest source in `ranks`; then removes
    /// every summary whose sources all rank ahead of it, and returns the
    /// removed summaries in rank order.
    pub fn place(
        &self,
        ranks: &mut Vec<FusedItem>,
        page: usize,
        mut checkpoint: impl FnMut() -> RecallResult<()>,
    ) -> RecallResult<Vec<MemoryId>> {
        if self.summaries.is_empty() {
            return Ok(Vec::new());
        }
        let summaries: HashSet<MemoryId> = self.summaries.iter().map(|noted| noted.id).collect();
        let mut scores = HashMap::with_capacity(ranks.len());
        let mut paged = HashMap::new();
        for (at, item) in ranks.iter().enumerate() {
            if at.is_multiple_of(CHECKPOINT) {
                checkpoint()?;
            }
            if let RankedItemId::Memory(id) = item.id {
                scores.insert(id, item.fused_score);
                if paged.len() < page && !summaries.contains(&id) {
                    paged.insert(id, item.fused_score);
                }
            }
        }
        let mut placed = HashMap::new();
        for NotedSummary {
            id: summary,
            sources,
        } in &self.summaries
        {
            checkpoint()?;
            let (Some(&own), Some(sources)) = (scores.get(summary), sources) else {
                continue;
            };
            let readable = || sources.iter().filter(|source| *source != summary);
            let lowest_paged = readable()
                .filter_map(|source| paged.get(source).copied())
                .min_by(f64::total_cmp);
            let strongest = readable()
                .filter_map(|source| scores.get(source).copied())
                .max_by(f64::total_cmp);
            if let Some(bound) = lowest_paged.or(strongest) {
                if bound <= own {
                    placed.insert(RankedItemId::Memory(*summary), bound.next_down());
                }
            }
        }
        if !placed.is_empty() {
            for item in ranks.iter_mut() {
                if let Some(&score) = placed.get(&item.id) {
                    item.fused_score = score;
                }
            }
            ranks.sort_by(|left, right| right.fused_score.total_cmp(&left.fused_score));
        }
        let mut positions = HashMap::with_capacity(ranks.len());
        for (at, item) in ranks.iter().enumerate() {
            if at.is_multiple_of(CHECKPOINT) {
                checkpoint()?;
            }
            if let RankedItemId::Memory(id) = item.id {
                positions.insert(id, at);
            }
        }
        let mut withheld = HashSet::new();
        for NotedSummary {
            id: summary,
            sources,
        } in &self.summaries
        {
            checkpoint()?;
            let (Some(&at), Some(sources)) = (positions.get(summary), sources) else {
                continue;
            };
            if SummaryPlace::of(*summary, at, sources, &positions) == SummaryPlace::Trailing {
                withheld.insert(RankedItemId::Memory(*summary));
            }
        }
        let mut removed = Vec::with_capacity(withheld.len());
        ranks.retain(|item| match item.id {
            RankedItemId::Memory(id) if withheld.contains(&item.id) => {
                removed.push(id);
                false
            }
            _ => true,
        });
        Ok(removed)
    }
}

/// How often [`ConsolidatedHits::place`] checks the deadline
/// while indexing positions.
const CHECKPOINT: usize = 64;

/// Where a summary ranks against the sources it holds. Empty, self-only and
/// unreadable source lists place it [`SummaryPlace::Unknown`], which keeps it.
#[derive(PartialEq, Eq, Debug)]
enum SummaryPlace {
    Unknown,
    /// At least one source ranks behind it or is not a candidate: the
    /// summary brings that source's content forward.
    Leads,
    /// Every source ranks ahead of it.
    Trailing,
}

impl SummaryPlace {
    fn of(
        summary: MemoryId,
        at: usize,
        sources: &[MemoryId],
        positions: &HashMap<MemoryId, usize>,
    ) -> Self {
        let mut place = Self::Unknown;
        for &source in sources {
            if source == summary {
                continue;
            }
            match positions.get(&source) {
                Some(&rank) if rank < at => place = Self::Trailing,
                _ => return Self::Leads,
            }
        }
        place
    }
}

/// The `DerivedFrom` edges one recall reads in its snapshot, with the
/// transaction's pending links and unlinks laid over them. The forward edge table is
/// opened on first use.
pub struct DerivedFromReads<'t> {
    txn: &'t redb::ReadTransaction,
    overlay: Option<&'t RecallTxnOverlay>,
    forward: Option<EdgeTable>,
}

impl<'t> DerivedFromReads<'t> {
    pub fn new(txn: &'t redb::ReadTransaction, overlay: Option<&'t RecallTxnOverlay>) -> Self {
        Self {
            txn,
            overlay,
            forward: None,
        }
    }

    /// The memories `canonical` holds a `DerivedFrom` edge to, or `None`
    /// when it holds more than [`CONSOLIDATED_SOURCES`] in the snapshot or
    /// after the pending edges. Reads at most [`CONSOLIDATED_SOURCES`] + 1
    /// edges.
    pub fn sources(&mut self, canonical: MemoryId) -> RecallResult<Option<Vec<MemoryId>>> {
        let overlay = self.overlay;
        let edges = open(self.txn, &mut self.forward)?;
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
}

fn open<'s>(
    txn: &redb::ReadTransaction,
    slot: &'s mut Option<EdgeTable>,
) -> RecallResult<&'s EdgeTable> {
    Ok(match slot {
        Some(table) => table,
        None => slot.insert(
            txn.open_table(EDGES_TABLE)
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

        /// Notes every row, places summaries in `ranks` for a page of `limit`
        /// hits in one snapshot and applies `limit`. Returns how many
        /// summaries were withheld.
        fn filter_summaries(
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
                hits.note(row.memory_id(), edges.sources(row.memory_id()).unwrap());
            }
            let removed = hits.place(ranks, limit, || Ok(())).unwrap();
            ranks.truncate(limit);
            removed.len()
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
    fn consolidated_summary_preserves_matching_sources() {
        let space = Space::new();
        let [first, second, other] = [1, 2, 4].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(5, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second]);

        let mut ranks = vec![
            fused(&first, 0.9),
            fused(&other, 0.8),
            fused(&second, 0.7),
            fused(&summary, 0.2),
        ];
        let rows = [&first, &other, &second, &summary];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 2), 1);
        assert_eq!(page(&ranks), [at(&first, 0.9), at(&other, 0.8)]);
    }

    #[test]
    fn summary_with_unranked_sources_keeps_its_own_score() {
        let space = Space::new();
        let [source, episodic, other] =
            [1, 2, 3].map(|slot| space.memory(slot, MemoryKind::Episodic));
        space.derive(&episodic, &[&source]);
        let summary = space.memory(4, MemoryKind::Consolidated);
        space.derive(&summary, &[&source, &other]);

        let mut ranks = vec![
            fused(&source, 0.9),
            fused(&episodic, 0.5),
            fused(&summary, 0.4),
        ];
        let rows = [&source, &episodic, &summary];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 10), 0);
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
        assert_eq!(
            space.filter_summaries(&[&first, &second], None, &mut ranks, 10),
            0
        );
        assert_eq!(page(&ranks), [at(&first, 0.9), at(&second, 0.7)]);
    }

    #[test]
    fn a_summary_over_the_source_cap_keeps_its_own_rank() {
        let space = Space::new();
        let sources: Vec<_> = (1..=CONSOLIDATED_SOURCES as u64 + 1)
            .map(|slot| space.memory(slot, MemoryKind::Episodic))
            .collect();
        let summary = space.memory(1_000, MemoryKind::Consolidated);
        space.derive(&summary, &sources.iter().collect::<Vec<_>>());

        let mut ranks = vec![fused(&sources[0], 0.9), fused(&summary, 0.5)];
        let rows = [&sources[0], &summary];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 10), 0);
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
        assert_eq!(space.filter_summaries(&rows, overlay, &mut ranks, 10), 0);
        assert_eq!(page(&ranks), [at(&sources[0], 0.9), at(&summary, 0.5)]);
    }

    #[test]
    fn pending_links_and_unlinks_apply_to_summary_coverage() {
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
        assert_eq!(space.filter_summaries(&rows, overlay, &mut ranks, 10), 1);
        assert_eq!(
            page(&ranks),
            [at(&kept, 0.9), at(&unlinked, 0.8), at(&linked, 0.7)]
        );
    }

    /// A summary never outranks a source of its own on the page: it is placed
    /// just behind that source, and stays because another source of it is
    /// off the page.
    #[test]
    fn a_summary_ranks_behind_its_source_on_the_page() {
        let space = Space::new();
        let [first, second, other] = [1, 2, 3].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(4, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second]);

        let mut ranks = vec![
            fused(&summary, 0.95),
            fused(&first, 0.9),
            fused(&other, 0.6),
            fused(&second, 0.5),
        ];
        let rows = [&summary, &first, &other, &second];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 2), 0);
        assert_eq!(
            page(&ranks),
            [at(&first, 0.9), at(&summary, 0.9_f64.next_down())]
        );
    }

    /// A summary ranked first whose every source is on the page falls behind
    /// them and is withheld: the sources state each fact first-hand.
    #[test]
    fn a_summary_ranked_first_yields_to_its_sources_on_the_page() {
        let space = Space::new();
        let [first, second] = [1, 2].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(3, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second]);

        let mut ranks = vec![
            fused(&summary, 0.9),
            fused(&first, 0.8),
            fused(&second, 0.7),
        ];
        let rows = [&summary, &first, &second];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 10), 1);
        assert_eq!(page(&ranks), [at(&first, 0.8), at(&second, 0.7)]);
    }

    /// A summary ranks no higher than its strongest source among the
    /// recall's candidates: with every source off the page, it falls just
    /// behind that source, and is kept because another of its sources is not
    /// ahead of it.
    #[test]
    fn a_summary_ranks_no_higher_than_its_strongest_source_off_the_page() {
        let space = Space::new();
        let [source, unweighed, other, another] =
            [1, 2, 3, 4].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(5, MemoryKind::Consolidated);
        space.derive(&summary, &[&source, &unweighed]);

        let mut ranks = vec![
            fused(&summary, 0.9),
            fused(&other, 0.8),
            fused(&another, 0.7),
            fused(&source, 0.1),
        ];
        let rows = [&summary, &other, &another, &source];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 10), 0);
        assert_eq!(
            page(&ranks),
            [
                at(&other, 0.8),
                at(&another, 0.7),
                at(&source, 0.1),
                at(&summary, 0.1_f64.next_down())
            ]
        );
    }

    /// A summary that matched only through its own wording, with none of
    /// its sources among the recall's candidates, keeps its own score: it is
    /// the only memory that answers the cue.
    #[test]
    fn a_summary_none_of_whose_sources_is_a_candidate_keeps_its_own_score() {
        let space = Space::new();
        let [first, second, other] = [1, 2, 3].map(|slot| space.memory(slot, MemoryKind::Episodic));
        let summary = space.memory(4, MemoryKind::Consolidated);
        space.derive(&summary, &[&first, &second]);

        let mut ranks = vec![fused(&summary, 0.9), fused(&other, 0.8)];
        let rows = [&summary, &other];
        assert_eq!(space.filter_summaries(&rows, None, &mut ranks, 2), 0);
        assert_eq!(page(&ranks), [at(&summary, 0.9), at(&other, 0.8)]);
    }
}

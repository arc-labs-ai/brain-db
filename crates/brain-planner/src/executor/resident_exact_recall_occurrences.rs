use brain_metadata::{
    has_occurrence_index, occurrence_distinct, occurrence_holder_dimensions,
    occurrence_named_entity, occurrence_peers, occurrence_postings, occurrence_seeds,
    occurrence_validity, OccurrencePeer, OccurrenceRole, SpaceDerivationError,
};

use super::*;

const RECORD_SEEDS: usize = 4;
const JOIN_SEEDS: usize = 4;
const ANCHORS: usize = 2;
const PEERS: usize = 8;
const VISITS: usize = 64;
const OCCURRENCE_CANDIDATES: usize = 256;
const HYDRATION_BYTES: usize = 16 * 1024;
const DEADLINE_RESERVE: Duration = Duration::from_millis(1);
const EXCHANGE_MEMBER_BYTES: usize = 96;

use brain_protocol::ops::memory::{
    RecallTraceOccurrence as OccurrenceRecallTrace, RecallTraceOccurrenceCap as OccurrenceRecallCap,
};

type Dimension = (EntityId, OccurrenceRole, String);

fn storage<T>(result: Result<T, SpaceDerivationError>) -> RecallResult<T> {
    result.map_err(|error| ResidentSpaceRecordsError::from(error).into())
}

pub struct OccurrenceWalk {
    scores: HashMap<MemoryId, f64>,
    trace: OccurrenceRecallTrace,
    bytes: usize,
}

impl OccurrenceWalk {
    pub fn merge(
        mut self,
        ranks: &mut Vec<FusedItem>,
        candidate_limit: usize,
    ) -> OccurrenceRecallTrace {
        if self.trace.cap.is_none() && !self.scores.is_empty() {
            let overlap = ranks
                .iter()
                .filter(|item| {
                    matches!(item.id, RankedItemId::Memory(id) if self.scores.contains_key(&id))
                })
                .count();
            let new_candidates = self.scores.len() - overlap;
            let capacity = candidate_limit
                .saturating_sub(ranks.len())
                .min(OCCURRENCE_CANDIDATES);
            if new_candidates > capacity {
                self.trace.cap = Some(OccurrenceRecallCap::Candidates);
                return self.trace;
            }
            self.trace.admissions = new_candidates;
            for item in ranks.iter_mut() {
                if let RankedItemId::Memory(id) = item.id {
                    if let Some(score) = self.scores.remove(&id) {
                        item.fused_score += score;
                    }
                }
            }
            for (id, score) in self.scores {
                ranks.push(FusedItem {
                    id: ranked(id, score as f32).id,
                    fused_score: score,
                    contributing: Vec::new(),
                    rerank_score: None,
                });
            }
            sort_by_fused_score(ranks);
        }
        self.trace
    }
}

struct Walker<'a, F> {
    resident: &'a ResidentSpaceUse,
    read: RecallRead<'a>,
    inputs: &'a ExactRecallInputs<'a>,
    accepts: &'a F,
    deadline: Instant,
    through: u64,
    walk: OccurrenceWalk,
}

impl<F: Fn(&MemoryMetadata) -> bool> Walker<'_, F> {
    fn stop(&mut self, cap: OccurrenceRecallCap) {
        if self.walk.trace.cap.is_none() {
            self.walk.trace.cap = Some(cap);
        }
    }

    fn ready(&mut self) -> RecallResult<bool> {
        self.read.context.check()?;
        if self.deadline.saturating_duration_since(Instant::now()) <= DEADLINE_RESERVE {
            self.stop(OccurrenceRecallCap::Deadline);
        }
        Ok(self.walk.trace.cap.is_none())
    }

    fn remaining(&self) -> usize {
        VISITS - self.walk.trace.visited
    }

    fn page(&mut self, visited: usize, complete: bool) -> bool {
        self.walk.trace.visited += visited;
        if !complete {
            self.stop(if self.remaining() == 0 {
                OccurrenceRecallCap::Visited
            } else {
                OccurrenceRecallCap::Peers
            });
        }
        complete
    }

    fn visible(&self, id: MemoryId) -> RecallResult<Option<MemoryMetadata>> {
        if self
            .inputs
            .overlay
            .as_ref()
            .is_some_and(|overlay| overlay.is_tombstoned(id))
        {
            return Ok(None);
        }
        Ok(self
            .resident
            .read_memory_from(self.read.table, id)?
            .filter(|row| !row.is_tombstoned() && (self.accepts)(row)))
    }

    fn admit(
        &mut self,
        peer: OccurrencePeer,
        seed: Option<MemoryId>,
        score: f64,
        state: bool,
        weigher: &RecallWeigher,
        admitted: &mut HashSet<MemoryId>,
    ) -> RecallResult<()> {
        if !self.ready()? || seed == Some(peer.source) {
            return Ok(());
        }
        let Some(row) = self.visible(peer.source)? else {
            return Ok(());
        };
        if weigher.weigh(&row, false)?.is_none() {
            return Ok(());
        }
        let txn = self.read.snapshot.txn;
        let Some(validity) = storage(occurrence_validity(txn, peer.source, peer.local_id))? else {
            return Ok(());
        };
        if validity.from_unix_nanos > self.through
            || (state
                && validity
                    .until_unix_nanos
                    .is_some_and(|until| until <= self.through))
        {
            return Ok(());
        }
        if !admitted.contains(&peer.source) && admitted.len() == PEERS {
            self.stop(OccurrenceRecallCap::Peers);
            return Ok(());
        }
        admitted.insert(peer.source);
        if let Some(prior) = self.walk.scores.get_mut(&peer.source) {
            *prior = prior.max(score);
            return Ok(());
        }
        let mut bytes = row.text_size as usize + EXCHANGE_MEMBER_BYTES;
        let mut exchange_text = if self.inputs.include_text {
            row.text_size as usize
        } else {
            0
        };
        for id in row.exchange_neighbours().into_iter().flatten() {
            if let Some(neighbour) = self.visible(id)? {
                if neighbour.subject() == row.subject() && neighbour.session_id == row.session_id {
                    bytes += EXCHANGE_MEMBER_BYTES;
                    if self.inputs.include_text {
                        bytes += neighbour.text_size as usize;
                        exchange_text += neighbour.text_size as usize;
                    }
                }
            }
        }
        bytes += exchange_text.min(MAX_EXCHANGE_TEXT_BYTES);
        if self.walk.bytes + bytes > HYDRATION_BYTES {
            self.stop(OccurrenceRecallCap::Hydration);
            return Ok(());
        }
        self.walk.bytes += bytes;
        self.walk.scores.insert(peer.source, score);
        Ok(())
    }

    fn follow_dimension(
        &mut self,
        dimension: &Dimension,
        seed: Option<MemoryId>,
        score: f64,
        weigher: &RecallWeigher,
    ) -> RecallResult<()> {
        if !self.ready()? {
            return Ok(());
        }
        let txn = self.read.snapshot.txn;
        let (entity, role, predicate) = dimension;
        let mut admitted = HashSet::new();
        // Membership and historical postings can cite the same source.
        let mut inspected = HashSet::new();
        for distinct in [true, false] {
            let budget = self.remaining();
            if budget == 0 {
                self.stop(OccurrenceRecallCap::Visited);
                break;
            }
            let page = if distinct {
                storage(occurrence_distinct(
                    txn, *entity, *role, predicate, None, budget,
                ))?
            } else {
                storage(occurrence_postings(
                    txn,
                    *entity,
                    *role,
                    predicate,
                    self.through,
                    budget,
                ))?
            };
            if !self.page(page.visited, page.complete) {
                break;
            }
            for entry in page.postings {
                if !self.ready()? {
                    break;
                }
                if entry.valid_from_unix_nanos <= self.through
                    && inspected.insert((entry.source, entry.local_id))
                {
                    self.admit(
                        OccurrencePeer {
                            source: entry.source,
                            local_id: entry.local_id,
                        },
                        seed,
                        score,
                        entry.object.is_some(),
                        weigher,
                        &mut admitted,
                    )?;
                }
            }
            if self.walk.trace.cap.is_some() {
                break;
            }
        }
        Ok(())
    }

    fn follow_mentions(
        &mut self,
        canonical: OccurrencePeer,
        seed: MemoryId,
        score: f64,
        weigher: &RecallWeigher,
    ) -> RecallResult<()> {
        if !self.ready()? {
            return Ok(());
        }
        let mut admitted = HashSet::new();
        if canonical.source != seed {
            if self.remaining() == 0 {
                self.stop(OccurrenceRecallCap::Visited);
                return Ok(());
            }
            self.walk.trace.visited += 1;
            self.admit(canonical, Some(seed), score, false, weigher, &mut admitted)?;
            if !self.ready()? {
                return Ok(());
            }
        }
        let page = storage(occurrence_peers(
            self.read.snapshot.txn,
            canonical.source,
            canonical.local_id,
            self.remaining(),
        ))?;
        if !self.page(page.visited, page.complete) {
            return Ok(());
        }
        for peer in page.peers {
            if !self.ready()? {
                break;
            }
            self.admit(peer, Some(seed), score, false, weigher, &mut admitted)?;
        }
        Ok(())
    }

    fn run(
        &mut self,
        seeds: &[FusedItem],
        scope: RowScope,
        weigher: &RecallWeigher,
    ) -> RecallResult<()> {
        let txn = self.read.snapshot.txn;
        if !storage(has_occurrence_index(txn))? {
            return Ok(());
        }
        let mut sources = Vec::new();
        let mut records_read = 0;
        for item in seeds.iter().take(JOIN_SEEDS) {
            if !self.ready()? {
                return Ok(());
            }
            let id = memory_id_for_hydration(item.id)?;
            if self.visible(id)?.is_none() {
                continue;
            }
            let records = storage(occurrence_seeds(txn, id, RECORD_SEEDS - records_read))?;
            records_read += records.len();
            self.walk.trace.seeds = records_read;
            self.walk.trace.visited += records.len();
            if !records.is_empty() {
                sources.push((id, item.fused_score, records));
            }
            if records_read == RECORD_SEEDS {
                break;
            }
        }

        let mut names = HashSet::new();
        let mut aliases = Vec::new();
        if let Some(keys) = self.inputs.occurrence_names {
            let cue = self.inputs.cue;
            let mut words = Vec::new();
            let mut start = None;
            for (at, ch) in cue.char_indices() {
                if ch.is_alphanumeric() {
                    start.get_or_insert(at);
                } else if let Some(from) = start.take() {
                    words.push((from, &cue[from..at]));
                    if words.len() == 16 {
                        break;
                    }
                }
            }
            if let Some(from) = start {
                words.push((from, &cue[from..]));
            }
            for width in (1..=3).rev() {
                for span in words.windows(width) {
                    if !self.ready()? {
                        return Ok(());
                    }
                    let (end, word) = span[width - 1];
                    let name = &cue[span[0].0..end + word.len()];
                    if !names.insert(name) {
                        continue;
                    }
                    let (entity, visited, complete) = storage(occurrence_named_entity(
                        txn,
                        keys,
                        scope,
                        name,
                        self.remaining(),
                    ))?;
                    if !self.page(visited, complete) {
                        return Ok(());
                    }
                    if let Some(entity) = entity.filter(|id| !aliases.contains(id)) {
                        aliases.push(entity);
                    }
                }
            }
        }

        let has_independent_alias = aliases.iter().any(|alias| {
            !sources.iter().any(|(_, _, records)| {
                records
                    .iter()
                    .any(|record| record.roles.iter().any(|(entity, _)| entity == alias))
            })
        });
        let source_joins = sources
            .len()
            .min(JOIN_SEEDS - usize::from(has_independent_alias));
        let mut holders = HashSet::new();
        let mut joins = source_joins;
        for (id, score, records) in sources.into_iter().take(source_joins) {
            let mut dimensions = Vec::new();
            let mut mentions = Vec::new();
            for record in records {
                let Some(validity) = storage(occurrence_validity(txn, id, record.local_id))? else {
                    continue;
                };
                if validity.from_unix_nanos > self.through {
                    continue;
                }
                if !mentions.contains(&record.canonical) {
                    mentions.push(record.canonical);
                }
                for (entity, role) in record.roles {
                    let dimension = (entity, role, record.predicate.clone());
                    if !dimensions.contains(&dimension) {
                        dimensions.push(dimension);
                    }
                }
            }
            // Prefer dimensions explicitly grounded in the cue.
            dimensions.sort_by_key(|(entity, _, _)| !aliases.contains(entity));
            for dimension in dimensions.iter().take(1) {
                holders.insert(dimension.0);
                self.follow_dimension(dimension, Some(id), score * 0.5, weigher)?;
            }
            for canonical in mentions.into_iter().take(ANCHORS - 1) {
                self.follow_mentions(canonical, id, score * 0.5, weigher)?;
            }
        }
        let score = seeds.first().map_or_else(
            || 1.0 / (f64::from(crate::retrieval::fusion::DEFAULT_K) + 1.0),
            |item| item.fused_score,
        ) * 0.5;
        for entity in aliases
            .into_iter()
            .filter(|entity| !holders.contains(entity))
        {
            if !self.ready()? {
                return Ok(());
            }
            if joins == JOIN_SEEDS {
                break;
            }
            let page = storage(occurrence_holder_dimensions(txn, entity, self.remaining()))?;
            let visited = page.len();
            if !self.page(visited, visited < self.remaining()) {
                break;
            }
            joins += 1;
            for (role, predicate) in page.into_iter().flatten().take(ANCHORS) {
                self.follow_dimension(&(entity, role, predicate), None, score, weigher)?;
            }
        }
        self.ready()?;
        Ok(())
    }
}

pub fn occurrence_walk(
    resident: &ResidentSpaceUse,
    read: RecallRead<'_>,
    inputs: &ExactRecallInputs<'_>,
    accepts: &impl Fn(&MemoryMetadata) -> bool,
    deadline: Instant,
    seeds: &[FusedItem],
    weigher: &RecallWeigher,
) -> RecallResult<OccurrenceWalk> {
    let scope = RowScope::new(resident.records.namespace, resident.identity().space());
    let mut walker = Walker {
        resident,
        read,
        inputs,
        accepts,
        deadline,
        through: inputs
            .occurrence_as_of
            .unwrap_or(if inputs.read_at_unix_nanos == 0 {
                u64::MAX
            } else {
                inputs.read_at_unix_nanos
            }),
        walk: OccurrenceWalk {
            scores: HashMap::new(),
            trace: OccurrenceRecallTrace::default(),
            bytes: 0,
        },
    };
    walker.run(seeds, scope, weigher)?;
    Ok(walker.walk)
}

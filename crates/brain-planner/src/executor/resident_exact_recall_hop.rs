//! The second hop of recall: `seed -[r1]-> bridge entity -[r2]-> target`.
//!
//! A hop starts from the strongest lane-found memories, follows the entities
//! they bind that the cue does not name, and reaches the other memories that
//! mention those entities. It reads stored structure only, spends a fixed
//! number of index reads, and never votes: a reached memory keeps the score a
//! lane gave it, and a memory only the hop reached is placed by its path score
//! below every lane candidate.

use std::collections::{HashMap, HashSet};

use brain_core::{stands_as_words, word_set, EntityId, MemoryId, StatementId};

use crate::recall_limits::{HOP_BRIDGES, HOP_FANOUT, HOP_READS, HOP_SEEDS};

/// Edges from a seed to the memories a hop reaches.
pub const HOP_DEPTH: u8 = 2;

/// How a memory binds an entity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HopBinding {
    /// A stored statement of the memory names the entity. `similarity` is
    /// the cue's cosine to that statement when its vector is resident.
    Statement {
        statement: StatementId,
        similarity: Option<f32>,
    },
    /// The memory mentions the entity without a statement binding it.
    Mention,
}

impl HopBinding {
    pub fn statement(self) -> Option<StatementId> {
        match self {
            Self::Statement { statement, .. } => Some(statement),
            Self::Mention => None,
        }
    }

    fn similarity(self) -> Option<f32> {
        match self {
            Self::Statement { similarity, .. } => similarity,
            Self::Mention => None,
        }
    }

    /// Bridge order: statement evidence by the cue's similarity, then a
    /// statement without a resident vector, then a mention.
    fn bridge_order(self, other: Self) -> std::cmp::Ordering {
        let key = |binding: Self| match binding {
            Self::Statement {
                similarity: Some(similarity),
                ..
            } => (0_u8, -similarity),
            Self::Statement { .. } => (1, 0.0),
            Self::Mention => (2, 0.0),
        };
        let (left, right) = (key(self), key(other));
        left.0.cmp(&right.0).then(left.1.total_cmp(&right.1))
    }
}

/// One memory as the hop reads it: its text and the entities it binds.
pub struct HopMemory {
    text: String,
    bindings: Vec<(EntityId, HopBinding)>,
}

impl HopMemory {
    pub fn new(text: String, bindings: Vec<(EntityId, HopBinding)>) -> Self {
        Self { text, bindings }
    }
}

/// A bridge entity's stored spellings and the memories the text index finds
/// for them.
#[derive(Default)]
pub struct HopSpelled {
    spellings: Vec<String>,
    memories: Vec<MemoryId>,
}

impl HopSpelled {
    pub fn new(spellings: Vec<String>, memories: Vec<MemoryId>) -> Self {
        Self {
            spellings,
            memories,
        }
    }
}

/// The stored structure a hop reads. Each method is one index read.
pub trait HopGraph {
    type Error;

    /// The memory's text and bindings; `None` when this recall may not read it.
    fn memory(&mut self, memory: MemoryId) -> Result<Option<HopMemory>, Self::Error>;

    /// Memories the mention index lists for `entity`, at most `limit`.
    fn mentions(&mut self, entity: EntityId, limit: usize) -> Result<Vec<MemoryId>, Self::Error>;

    /// The entity's stored spellings and at most `limit` memories the text
    /// index finds for them.
    fn spelled(&mut self, entity: EntityId, limit: usize) -> Result<HopSpelled, Self::Error>;
}

/// How one memory was reached.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HopPath {
    pub seed: MemoryId,
    pub r1: HopBinding,
    pub entity: EntityId,
    pub r2: HopBinding,
    pub target: MemoryId,
    pub path_score: f64,
}

/// Everything one hop reached, and what it cost.
#[derive(Debug, Default)]
pub struct HopReach {
    paths: Vec<HopPath>,
    reads: usize,
    hubs_skipped: usize,
    witness_rejects: usize,
}

impl HopReach {
    /// One path per reached memory, strongest first.
    pub fn paths(&self) -> &[HopPath] {
        &self.paths
    }

    pub fn reads(&self) -> usize {
        self.reads
    }

    pub fn hubs_skipped(&self) -> usize {
        self.hubs_skipped
    }

    pub fn witness_rejects(&self) -> usize {
        self.witness_rejects
    }

    #[cfg(test)]
    pub fn of_paths(paths: Vec<HopPath>) -> Self {
        Self {
            paths,
            ..Self::default()
        }
    }

    fn charge(&mut self) -> bool {
        if self.reads == HOP_READS {
            return false;
        }
        self.reads += 1;
        true
    }

    fn reach(&mut self, path: HopPath, best: &mut HashMap<MemoryId, usize>) {
        match best.get(&path.target) {
            Some(&at) if self.paths[at].path_score >= path.path_score => {}
            Some(&at) => self.paths[at] = path,
            None => {
                best.insert(path.target, self.paths.len());
                self.paths.push(path);
            }
        }
    }
}

/// Walks one hop from `seeds`, the lane-fused memories with their fused
/// scores in rank order. Entities in `cue_entities` are never bridges: the
/// lanes already followed them.
pub fn hop<G: HopGraph>(
    graph: &mut G,
    seeds: &[(MemoryId, f64)],
    cue_entities: &[EntityId],
) -> Result<HopReach, G::Error> {
    let seeds = &seeds[..seeds.len().min(HOP_SEEDS)];
    let seed_ids: HashSet<MemoryId> = seeds.iter().map(|&(id, _)| id).collect();
    let mut reach = HopReach::default();
    let mut best = HashMap::new();
    // Enough to tell a hub from a bridge once the seeds are set aside.
    let lookup = HOP_FANOUT + 1 + seed_ids.len();
    for &(seed, seed_score) in seeds {
        if !reach.charge() {
            break;
        }
        let Some(source) = graph.memory(seed)? else {
            continue;
        };
        for (entity, r1) in bridges(&source, cue_entities) {
            if !reach.charge() {
                break;
            }
            let mut targets = graph.mentions(entity, lookup)?;
            if !reach.charge() {
                break;
            }
            let spelled = graph.spelled(entity, lookup)?;
            targets.extend(spelled.memories.iter().copied());
            let mut seen = HashSet::new();
            targets.retain(|target| !seed_ids.contains(target) && seen.insert(*target));
            if targets.len() > HOP_FANOUT {
                reach.hubs_skipped += 1;
                continue;
            }
            let seed_witness = witnessed(&spelled.spellings, &source.text);
            for target in targets {
                if !reach.charge() {
                    break;
                }
                let Some(read) = graph.memory(target)? else {
                    continue;
                };
                let target_witness = witnessed(&spelled.spellings, &read.text);
                if !consistent(&seed_witness, &target_witness) {
                    reach.witness_rejects += 1;
                    continue;
                }
                let (r2, similarity) = target_evidence(&read, entity);
                let path = HopPath {
                    seed,
                    r1,
                    entity,
                    r2,
                    target,
                    path_score: seed_score * f64::from(similarity.max(0.0)),
                };
                reach.reach(path, &mut best);
            }
        }
    }
    reach.paths.sort_by(|left, right| {
        right
            .path_score
            .total_cmp(&left.path_score)
            .then_with(|| left.target.cmp(&right.target))
    });
    Ok(reach)
}

/// The entities `source` binds that the cue does not name, strongest
/// statement evidence first, at most [`HOP_BRIDGES`].
fn bridges(source: &HopMemory, cue_entities: &[EntityId]) -> Vec<(EntityId, HopBinding)> {
    let mut strongest: Vec<(EntityId, HopBinding)> = Vec::new();
    for &(entity, binding) in &source.bindings {
        if cue_entities.contains(&entity) {
            continue;
        }
        match strongest.iter_mut().find(|(known, _)| *known == entity) {
            Some((_, kept)) if binding.bridge_order(*kept).is_lt() => *kept = binding,
            Some(_) => {}
            None => strongest.push((entity, binding)),
        }
    }
    strongest.sort_by(|(_, left), (_, right)| left.bridge_order(*right));
    strongest.truncate(HOP_BRIDGES);
    strongest
}

/// The target's evidence for the step: its statement binding `entity` that
/// the cue is most similar to, otherwise a mention scored by the target's
/// statement the cue is most similar to.
fn target_evidence(target: &HopMemory, entity: EntityId) -> (HopBinding, f32) {
    let mut bound: Option<(HopBinding, f32)> = None;
    let mut closest = 0.0_f32;
    for &(bound_entity, binding) in &target.bindings {
        let similarity = binding.similarity();
        if let Some(similarity) = similarity {
            closest = closest.max(similarity);
        }
        if bound_entity == entity && binding.statement().is_some() {
            let similarity = similarity.unwrap_or(0.0);
            if bound.is_none_or(|(_, kept)| similarity > kept) {
                bound = Some((binding, similarity));
            }
        }
    }
    bound.unwrap_or((HopBinding::Mention, closest))
}

/// The spellings that occur in `text` as whole words, case-insensitively.
/// Whole words follow Unicode word segmentation, so a spelling written against
/// a particle in an unspaced script occurs.
fn witnessed<'s>(spellings: &'s [String], text: &str) -> Vec<&'s str> {
    let text = text.to_lowercase();
    spellings
        .iter()
        .map(String::as_str)
        .filter(|spelling| occurs(&text, &spelling.trim().to_lowercase()))
        .collect()
}

fn occurs(text: &str, spelling: &str) -> bool {
    !spelling.is_empty()
        && text
            .match_indices(spelling)
            .any(|(at, _)| stands_as_words(text, at, at + spelling.len()))
}

/// A step is valid when both memories witness the bridge and the words of
/// one witnessed spelling contain the other's: `Dr. Lena Brandt` and
/// `Lena Brandt` agree, `Depot 4` and `Depot 7` do not.
fn consistent(seed: &[&str], target: &[&str]) -> bool {
    seed.iter().any(|left| {
        let left = word_set(left);
        target.iter().any(|right| {
            let right = word_set(right);
            left.is_subset(&right) || right.is_subset(&left)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn memory(slot: u64) -> MemoryId {
        MemoryId::pack(7, slot, 1)
    }

    fn entity(id: u8) -> EntityId {
        EntityId::from_bytes([id; 16])
    }

    fn statement(id: u8, similarity: f32) -> HopBinding {
        HopBinding::Statement {
            statement: StatementId::from_bytes([id; 16]),
            similarity: Some(similarity),
        }
    }

    /// An in-memory graph that counts the reads the hop makes.
    #[derive(Default)]
    struct Graph {
        texts: HashMap<MemoryId, String>,
        bindings: HashMap<MemoryId, Vec<(EntityId, HopBinding)>>,
        spellings: HashMap<EntityId, Vec<String>>,
        hidden: HashSet<MemoryId>,
        reads: usize,
    }

    impl Graph {
        fn write(&mut self, id: MemoryId, text: &str, bindings: &[(EntityId, HopBinding)]) {
            self.texts.insert(id, text.to_owned());
            self.bindings.insert(id, bindings.to_vec());
        }

        fn name(&mut self, entity: EntityId, spellings: &[&str]) {
            self.spellings
                .insert(entity, spellings.iter().map(|s| (*s).to_owned()).collect());
        }
    }

    impl HopGraph for Graph {
        type Error = std::convert::Infallible;

        fn memory(&mut self, memory: MemoryId) -> Result<Option<HopMemory>, Self::Error> {
            self.reads += 1;
            if self.hidden.contains(&memory) {
                return Ok(None);
            }
            Ok(self
                .texts
                .get(&memory)
                .map(|text| HopMemory::new(text.clone(), self.bindings[&memory].clone())))
        }

        fn mentions(
            &mut self,
            entity: EntityId,
            limit: usize,
        ) -> Result<Vec<MemoryId>, Self::Error> {
            self.reads += 1;
            let mut found: Vec<_> = self
                .bindings
                .iter()
                .filter(|(_, bound)| bound.iter().any(|(id, _)| *id == entity))
                .map(|(id, _)| *id)
                .collect();
            found.sort_unstable();
            found.truncate(limit);
            Ok(found)
        }

        fn spelled(&mut self, entity: EntityId, limit: usize) -> Result<HopSpelled, Self::Error> {
            self.reads += 1;
            let spellings = self.spellings.get(&entity).cloned().unwrap_or_default();
            let mut found: Vec<_> = self
                .texts
                .iter()
                .filter(|(_, text)| !witnessed(&spellings, text).is_empty())
                .map(|(id, _)| *id)
                .collect();
            found.sort_unstable();
            found.truncate(limit);
            Ok(HopSpelled::new(spellings, found))
        }
    }

    struct Chain {
        seed_text: &'static str,
        bridge: &'static [&'static str],
        target_text: &'static str,
        cue_named: &'static str,
    }

    const CHAINS: [Chain; 3] = [
        Chain {
            seed_text: "Dr. Lena Brandt treats Omar Siddiq for atrial fibrillation.",
            bridge: &["Dr. Lena Brandt", "Lena Brandt"],
            target_text: "Lena Brandt works at Westfield Cardiology Clinic on Harbor Road.",
            cue_named: "Omar Siddiq",
        },
        Chain {
            seed_text: "Polar Instruments installed sensor TX-9 at the cold store.",
            bridge: &["Polar Instruments"],
            target_text: "Polar Instruments' support line is staffed by technician Bruno.",
            cue_named: "sensor TX-9",
        },
        Chain {
            seed_text: "The ledger-db cluster runs in eu-west-1.",
            bridge: &["ledger-db"],
            target_text: "The billing-api depends on ledger-db for invoices.",
            cue_named: "eu-west-1",
        },
    ];

    /// seed (binds the cue entity and the bridge), target (mentions the bridge).
    fn chain(
        graph: &mut Graph,
        chain: &Chain,
        base: u64,
    ) -> (MemoryId, MemoryId, EntityId, EntityId) {
        let (seed, target) = (memory(base), memory(base + 1));
        let (named, bridge) = (entity(base as u8), entity(base as u8 + 1));
        graph.name(named, &[chain.cue_named]);
        graph.name(bridge, chain.bridge);
        graph.write(
            seed,
            chain.seed_text,
            &[
                (named, statement(base as u8, 0.9)),
                (bridge, statement(base as u8 + 1, 0.6)),
            ],
        );
        graph.write(target, chain.target_text, &[(bridge, HopBinding::Mention)]);
        (seed, target, named, bridge)
    }

    #[test]
    fn a_hop_reaches_the_neighbour_through_a_bridge_the_seed_binds() {
        for (index, case) in CHAINS.iter().enumerate() {
            let mut graph = Graph::default();
            let (seed, target, named, bridge) = chain(&mut graph, case, 10 * index as u64 + 10);
            let reach = hop(&mut graph, &[(seed, 0.5)], &[named]).unwrap();
            let [path] = reach.paths() else {
                panic!(
                    "{:?}: one reached memory, got {:?}",
                    case.seed_text,
                    reach.paths()
                );
            };
            assert_eq!(
                (path.seed, path.entity, path.target),
                (seed, bridge, target)
            );
            assert_eq!(
                path.r1.statement(),
                Some(StatementId::from_bytes([10 * index as u8 + 11; 16]))
            );
            assert_eq!(path.r2, HopBinding::Mention);
            assert!(path.path_score <= 0.5, "{path:?}");
            assert_eq!(reach.witness_rejects(), 0);
        }
    }

    #[test]
    fn the_cue_entities_are_never_bridges() {
        for (index, case) in CHAINS.iter().enumerate() {
            let mut graph = Graph::default();
            let (seed, _, named, bridge) = chain(&mut graph, case, 10 * index as u64 + 10);
            let other = memory(10 * index as u64 + 5);
            graph.write(other, case.cue_named, &[(named, HopBinding::Mention)]);
            let reach = hop(&mut graph, &[(seed, 0.5)], &[named]).unwrap();
            assert!(
                reach.paths().iter().all(|path| path.entity == bridge),
                "{:?}",
                reach.paths()
            );
            assert!(reach.paths().iter().all(|path| path.target != other));
        }
    }

    #[test]
    fn a_step_whose_target_does_not_witness_the_bridge_is_refused() {
        let cases = [
            (
                "Depot 4",
                "Depot 7",
                "The pallets left Depot 4 at dawn.",
                "Depot 7 received the spare axles.",
            ),
            (
                "Ward 3B",
                "Ward 3C",
                "The patient was moved to Ward 3B.",
                "Ward 3C ran out of saline.",
            ),
            (
                "Clause 12",
                "Clause 14",
                "Clause 12 caps the liability.",
                "Clause 14 sets the venue in Lyon.",
            ),
        ];
        for (index, (right, wrong, seed_text, target_text)) in cases.into_iter().enumerate() {
            let mut graph = Graph::default();
            let base = 10 * index as u64 + 10;
            let (seed, target, bridge) = (memory(base), memory(base + 1), entity(base as u8));
            // A false merge put both spellings on one entity and bound the target to it.
            graph.name(bridge, &[right, wrong]);
            graph.write(seed, seed_text, &[(bridge, statement(1, 0.7))]);
            graph.write(target, target_text, &[(bridge, HopBinding::Mention)]);
            let reach = hop(&mut graph, &[(seed, 0.5)], &[]).unwrap();
            assert!(
                reach.paths().is_empty(),
                "{right} vs {wrong}: {:?}",
                reach.paths()
            );
            assert_eq!(reach.witness_rejects(), 1);
        }
    }

    #[test]
    fn a_bridge_written_against_a_particle_in_an_unspaced_script_is_witnessed() {
        let mut graph = Graph::default();
        let (seed, target) = (memory(10), memory(11));
        let (named, bridge) = (entity(10), entity(11));
        graph.name(named, &["メトホルミン"]);
        graph.name(bridge, &["マリア・ロペス"]);
        graph.write(
            seed,
            "マリア・ロペスはメトホルミンを始めた。",
            &[(named, statement(10, 0.9)), (bridge, statement(11, 0.6))],
        );
        graph.write(
            target,
            "マリア・ロペスは港区の診療所に通っている。",
            &[(bridge, HopBinding::Mention)],
        );
        let reach = hop(&mut graph, &[(seed, 0.5)], &[named]).unwrap();
        let [path] = reach.paths() else {
            panic!("one reached memory, got {:?}", reach.paths());
        };
        assert_eq!((path.entity, path.target), (bridge, target));
        assert_eq!(reach.witness_rejects(), 0);
    }

    #[test]
    fn a_spelling_inside_a_longer_name_does_not_witness_the_bridge() {
        let mut graph = Graph::default();
        let (seed, target, bridge) = (memory(10), memory(11), entity(10));
        graph.name(bridge, &["Maria"]);
        graph.write(
            seed,
            "Maria started metformin.",
            &[(bridge, statement(1, 0.7))],
        );
        graph.write(
            target,
            "Mariah moved to Lyon.",
            &[(bridge, HopBinding::Mention)],
        );
        let reach = hop(&mut graph, &[(seed, 0.5)], &[]).unwrap();
        assert!(reach.paths().is_empty(), "{:?}", reach.paths());
        assert_eq!(reach.witness_rejects(), 1);
    }

    #[test]
    fn a_hub_bridge_over_the_fanout_is_skipped() {
        for (index, spelling) in ["Harbor Road", "Kestrel Logistics", "Postgres"]
            .into_iter()
            .enumerate()
        {
            let mut graph = Graph::default();
            let base = 100 * index as u64 + 100;
            let (seed, hub) = (memory(base), entity(index as u8 + 1));
            graph.name(hub, &[spelling]);
            graph.write(
                seed,
                &format!("{spelling} is where it started."),
                &[(hub, statement(1, 0.8))],
            );
            for n in 1..=HOP_FANOUT as u64 + 1 {
                graph.write(
                    memory(base + n),
                    &format!("Note {n} about {spelling}."),
                    &[(hub, HopBinding::Mention)],
                );
            }
            let reach = hop(&mut graph, &[(seed, 0.5)], &[]).unwrap();
            assert!(reach.paths().is_empty(), "{spelling}: {:?}", reach.paths());
            assert_eq!(reach.hubs_skipped(), 1);
            graph.texts.remove(&memory(base + 1));
            graph.bindings.remove(&memory(base + 1));
            let reach = hop(&mut graph, &[(seed, 0.5)], &[]).unwrap();
            assert_eq!(
                reach.paths().len(),
                HOP_FANOUT,
                "{spelling}: at the fanout the bridge is followed"
            );
            assert_eq!(reach.hubs_skipped(), 0);
        }
    }

    #[test]
    fn the_hop_never_reads_more_than_its_bound() {
        assert_eq!(HOP_READS, 63);
        for (index, domain) in ["clinic", "depot", "cluster"].into_iter().enumerate() {
            let mut graph = Graph::default();
            let base = 1000 * index as u64 + 1000;
            let mut seeds = Vec::new();
            for s in 0..HOP_SEEDS as u64 + 2 {
                let seed = memory(base + 100 * s);
                let mut bound = Vec::new();
                for b in 0..HOP_BRIDGES as u64 + 2 {
                    let bridge = entity((index * 40 + (s * 6 + b) as usize + 1) as u8);
                    let spelling = format!("{domain} {s}-{b}");
                    graph.name(bridge, &[&spelling]);
                    bound.push((bridge, statement(b as u8, 0.5)));
                    for t in 1..=HOP_FANOUT as u64 {
                        graph.write(
                            memory(base + 100 * s + 10 * (b + 1) + t),
                            &format!("Note {t} on {spelling}."),
                            &[(bridge, HopBinding::Mention)],
                        );
                    }
                }
                let text = bound
                    .iter()
                    .map(|(bridge, _)| graph.spellings[bridge][0].clone())
                    .collect::<Vec<_>>()
                    .join(", ");
                graph.write(seed, &text, &bound);
                seeds.push((seed, 0.5));
            }
            let reach = hop(&mut graph, &seeds, &[]).unwrap();
            assert!(reach.reads() <= HOP_READS, "{domain}: {}", reach.reads());
            assert_eq!(
                graph.reads,
                reach.reads(),
                "{domain}: every read is counted"
            );
            assert_eq!(reach.paths().len(), HOP_SEEDS * HOP_BRIDGES * HOP_FANOUT);
        }
    }

    #[test]
    fn bridges_follow_the_statement_the_cue_is_closest_to() {
        let mut graph = Graph::default();
        let seed = memory(1);
        let (weak, strong, mentioned) = (entity(1), entity(2), entity(3));
        graph.name(weak, &["Arden Foods"]);
        graph.name(strong, &["Tomasz Wolny"]);
        graph.name(mentioned, &["Rotterdam"]);
        graph.write(
            seed,
            "Tomasz Wolny manages the Arden Foods account from Rotterdam.",
            &[
                (mentioned, HopBinding::Mention),
                (weak, statement(1, 0.2)),
                (strong, statement(2, 0.8)),
            ],
        );
        for (slot, spelling, bridge) in [
            (2, "Tomasz Wolny", strong),
            (3, "Arden Foods", weak),
            (4, "Rotterdam", mentioned),
        ] {
            graph.write(
                memory(slot),
                &format!("{spelling} was mentioned."),
                &[(bridge, HopBinding::Mention)],
            );
        }
        let reach = hop(&mut graph, &[(seed, 0.5)], &[]).unwrap();
        let mut entities: Vec<_> = reach.paths().iter().map(|path| path.entity).collect();
        entities.sort_unstable();
        assert_eq!(
            entities,
            [weak, strong],
            "two bridges, the mention-only entity comes last"
        );
    }
}

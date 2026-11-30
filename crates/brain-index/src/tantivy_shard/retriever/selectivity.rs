//! Measures lexical space-filter selectivity and per-space ranking under a shared shard.
//!
//! Run the large-scale version with:
//! `BRAIN_LEXICAL_SELECTIVITY_DOCS=200000 cargo test -p brain-index --release --lib selectivity -- --nocapture --test-threads=1`

use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{MemoryId, SpaceId};
use tantivy::TantivyDocument;
use tempfile::TempDir;

use super::{
    LexicalFilters, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, RankedItemId,
    TantivyLexicalRetriever,
};
use crate::tantivy_shard::{LexicalIndexes, LexicalScope, SpaceLexical};

/// Resolves each namespace's index directories under one root.
///
/// The leaf names are this resolver's own choice: the engine's directory names
/// belong to the storage layout, which sits below this crate, and no test here
/// may spell them.
#[derive(Debug)]
struct TestDirs {
    root: std::path::PathBuf,
}

impl crate::tantivy_shard::LexicalDirs for TestDirs {
    fn dir(
        &self,
        key: crate::tantivy_shard::LexicalKey,
        scope: LexicalScope,
    ) -> std::path::PathBuf {
        let leaf = match scope {
            LexicalScope::MemoryText => "memory-text",
            LexicalScope::StatementText => "statement-text",
        };
        self.root
            .join(key.namespace.raw().to_string())
            .join(key.space_ord.to_string())
            .join(leaf)
    }
}

const NS: crate::tantivy_shard::LexicalKey =
    crate::tantivy_shard::LexicalKey::new(brain_core::NamespaceId::SYSTEM, 1);

fn registry(root: &std::path::Path) -> Arc<LexicalIndexes> {
    Arc::new(LexicalIndexes::new(
        Arc::new(TestDirs {
            root: root.to_path_buf(),
        }),
        crate::tantivy_shard::DEFAULT_RESIDENT_SPACES,
        crate::tantivy_shard::WriterPermits::new(crate::tantivy_shard::DEFAULT_WRITER_PERMITS),
    ))
}

const QUERIES: usize = 16;
const REPS: usize = 3;
const K: usize = 16;
const UNBOUNDED: usize = 100_000;
const SEED: u64 = 0x8f3c_2a71_9d54_b6e1;

const FUNCTION_WORDS: &[&str] = &[
    "the", "and", "of", "to", "in", "for", "with", "on", "a", "an", "by", "from", "as", "at", "is",
    "that",
];

const TOPICS: &[&[&str]] = &[
    &[
        "server",
        "network",
        "storage",
        "compute",
        "cluster",
        "deploy",
        "monitor",
        "backup",
        "cloud",
        "service",
        "database",
        "latency",
        "secure",
        "scale",
        "traffic",
        "packet",
        "queue",
        "cache",
        "runtime",
        "config",
        "release",
        "reliable",
        "container",
        "worker",
        "route",
        "metric",
        "memory",
        "process",
        "virtual",
        "system",
    ],
    &[
        "market", "credit", "price", "trade", "profit", "budget", "income", "asset", "fund",
        "bank", "loan", "cash", "tax", "stock", "value", "rate", "growth", "risk", "invest",
        "account", "demand", "supply", "cost", "revenue", "share", "capital", "finance", "sale",
        "debt", "secure",
    ],
    &[
        "patient", "clinic", "doctor", "care", "health", "medical", "dose", "treat", "blood",
        "heart", "study", "diagnose", "therapy", "nurse", "hospital", "symptom", "disease", "test",
        "record", "organ", "vaccine", "recovery", "pain", "well", "body", "research", "cell",
        "risk", "clinical", "safe",
    ],
    &[
        "travel",
        "hotel",
        "flight",
        "train",
        "road",
        "ticket",
        "beach",
        "city",
        "map",
        "guide",
        "tour",
        "visit",
        "trip",
        "luggage",
        "airport",
        "garden",
        "museum",
        "local",
        "route",
        "country",
        "season",
        "book",
        "room",
        "passenger",
        "bridge",
        "station",
        "view",
        "walk",
        "coast",
        "journey",
    ],
    &[
        "cook",
        "kitchen",
        "recipe",
        "bread",
        "soup",
        "spice",
        "fresh",
        "taste",
        "oven",
        "meal",
        "rice",
        "sauce",
        "knife",
        "bake",
        "plate",
        "sweet",
        "salt",
        "vegetable",
        "dinner",
        "fruit",
        "serve",
        "heat",
        "dish",
        "flavor",
        "market",
        "cream",
        "bean",
        "roast",
        "pan",
        "food",
    ],
    &[
        "court",
        "legal",
        "judge",
        "claim",
        "contract",
        "law",
        "case",
        "trial",
        "policy",
        "right",
        "counsel",
        "party",
        "evidence",
        "rule",
        "appeal",
        "notice",
        "record",
        "order",
        "statute",
        "duty",
        "review",
        "file",
        "hearing",
        "agreement",
        "public",
        "permit",
        "valid",
        "term",
        "act",
        "justice",
    ],
    &[
        "sport",
        "team",
        "game",
        "player",
        "coach",
        "score",
        "field",
        "ball",
        "race",
        "match",
        "league",
        "win",
        "train",
        "run",
        "season",
        "goal",
        "strong",
        "club",
        "fan",
        "track",
        "tournament",
        "pass",
        "defend",
        "attack",
        "skill",
        "final",
        "play",
        "fast",
        "champion",
        "home",
    ],
    &[
        "music", "song", "band", "sound", "voice", "guitar", "piano", "stage", "rhythm", "melody",
        "note", "concert", "listen", "record", "album", "drum", "artist", "dance", "chord", "live",
        "radio", "verse", "perform", "track", "classic", "loud", "quiet", "tune", "screen",
        "light",
    ],
];

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

#[derive(Clone)]
struct CorpusDoc {
    id: MemoryId,
    space: SpaceId,
    body: String,
}

struct ProbeCorpus {
    label: &'static str,
    space: SpaceId,
    docs: Vec<CorpusDoc>,
}

struct ProbeResult {
    space_label: &'static str,
    space_docs: usize,
    selectivity: f64,
    queries: usize,
    candidate_set_mismatches: usize,
    candidate_set_size_differences: Vec<(usize, usize)>,
    /// Queries whose scoped top-k came back shorter than the space's own
    /// matching-document count allows.
    short_top_k: usize,
    foreign_hits: usize,
    recall_at_k: f64,
    /// Recall the lane would deliver if the space filter were applied to a
    /// shared top-k after collection instead of inside the query.
    post_filter_recall_at_k: f64,
    rank1_agree: f64,
    scoped_p50_us: u128,
    scoped_p95_us: u128,
    truth_p50_us: u128,
    truth_p95_us: u128,
    unscoped_p50_us: u128,
    unscoped_p95_us: u128,
    mean_truth_set: f64,
    mean_unscoped_set: f64,
    all_scoped_nonempty: bool,
}

fn corpus_docs() -> usize {
    std::env::var("BRAIN_LEXICAL_SELECTIVITY_DOCS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6_000)
}

fn deterministic_space(n: u64) -> SpaceId {
    let mut bytes = [0u8; 16];
    bytes[8..].copy_from_slice(&n.to_be_bytes());
    SpaceId::from(bytes)
}

fn make_body(rng: &mut SplitMix64) -> String {
    let topic = TOPICS[rng.below(TOPICS.len())];
    let length = 18 + rng.below(21);
    (0..length)
        .map(|_| {
            if rng.below(100) < 35 {
                FUNCTION_WORDS[rng.below(FUNCTION_WORDS.len())]
            } else {
                let a = rng.below(topic.len());
                let b = rng.below(topic.len());
                topic[a.min(b)]
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn build_corpus() -> (Vec<CorpusDoc>, Vec<ProbeCorpus>, HashMap<MemoryId, SpaceId>) {
    let total = corpus_docs();
    let labels = ["n/2", "n/20", "n/200", "n/2_000", "n/20_000"];
    let divisors = [2, 20, 200, 2_000, 20_000];
    let spaces: Vec<SpaceId> = (0..labels.len())
        .map(|i| deterministic_space(i as u64 + 1))
        .collect();
    let mut remaining = total;
    let mut allocations = Vec::with_capacity(divisors.len());
    for divisor in divisors {
        let wanted = (total / divisor).max(4);
        let count = wanted.min(remaining);
        allocations.push(count);
        remaining -= count;
    }
    let filler_count = 16usize.max(remaining / 30);
    let filler_spaces: Vec<SpaceId> = (0..filler_count)
        .map(|i| deterministic_space(i as u64 + 32))
        .collect();
    let mut rng = SplitMix64(SEED);
    let mut docs = Vec::with_capacity(total);
    let mut by_id = HashMap::with_capacity(total);
    let mut probes = labels
        .iter()
        .zip(spaces.iter().copied())
        .map(|(&label, space)| ProbeCorpus {
            label,
            space,
            docs: Vec::new(),
        })
        .collect::<Vec<_>>();
    for sequence in 1..=total {
        let mut cumulative = 0;
        let probe_index = allocations
            .iter()
            .position(|&count| {
                cumulative += count;
                sequence <= cumulative
            })
            .unwrap_or(usize::MAX);
        let space = if probe_index < probes.len() {
            probes[probe_index].space
        } else {
            filler_spaces[(sequence - allocations.iter().sum::<usize>() - 1) % filler_spaces.len()]
        };
        let doc = CorpusDoc {
            id: MemoryId::pack(0, sequence as u64, 0),
            space,
            body: make_body(&mut rng),
        };
        by_id.insert(doc.id, space);
        if let Some(probe) = probes.get_mut(probe_index) {
            probe.docs.push(doc.clone());
        }
        docs.push(doc);
    }
    (docs, probes, by_id)
}

fn write_docs(shard: &SpaceLexical, docs: &[CorpusDoc]) {
    let schema = shard.memory_text.index.schema();
    let id_field = schema.get_field("memory_id").expect("memory_id");
    let text_field = schema.get_field("text").expect("text");
    let space_field = schema.get_field("space_id").expect("space_id");
    let kind_field = schema.get_field("kind").expect("kind");
    let created_field = schema.get_field("created_at").expect("created_at");
    let mut writer = shard
        .memory_text
        .index
        .writer_with_num_threads(1, 200_000_000)
        .expect("writer");
    for doc in docs {
        let mut tantivy_doc = TantivyDocument::default();
        tantivy_doc.add_bytes(id_field, &doc.id.raw().to_be_bytes());
        tantivy_doc.add_text(text_field, &doc.body);
        let space: [u8; 16] = doc.space.into();
        tantivy_doc.add_bytes(space_field, &space);
        tantivy_doc.add_u64(kind_field, 0);
        tantivy_doc.add_u64(created_field, 0);
        writer.add_document(tantivy_doc).expect("add document");
    }
    writer.commit().expect("commit");
    shard.memory_text.bump_commit_generation();
}

fn open_index(dir: &TempDir, docs: &[CorpusDoc]) -> (Arc<SpaceLexical>, TantivyLexicalRetriever) {
    let indexes = registry(dir.path());
    let lexical = indexes.get(NS).expect("open namespace indexes");
    write_docs(&lexical, docs);
    let retriever = TantivyLexicalRetriever::new(indexes);
    (lexical, retriever)
}

fn query_for(doc: &CorpusDoc) -> LexicalQuery {
    let function_words: HashSet<&str> = FUNCTION_WORDS.iter().copied().collect();
    let mut terms = Vec::new();
    for word in doc.body.split_whitespace() {
        if !function_words.contains(word) && !terms.iter().any(|term| term == word) {
            terms.push(word.to_owned());
        }
        if terms.len() == 4 {
            break;
        }
    }
    LexicalQuery {
        terms,
        ..Default::default()
    }
}

fn ids(results: &[super::RankedItem]) -> HashSet<MemoryId> {
    results
        .iter()
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some(id),
            _ => None,
        })
        .collect()
}

fn percentile(samples: &mut [u128], fraction: usize) -> u128 {
    samples.sort_unstable();
    samples[(samples.len() * fraction / 100).min(samples.len() - 1)]
}

#[allow(clippy::cast_precision_loss)]
fn run_measurement() -> Vec<ProbeResult> {
    let (all_docs, probes, space_by_id) = build_corpus();
    let shared_dir = TempDir::new().expect("shared tempdir");
    let (_shared_shard, shared) = open_index(&shared_dir, &all_docs);
    let mut truth_dirs = Vec::new();
    let mut truth_retrievers = Vec::new();
    for probe in &probes {
        let dir = TempDir::new().expect("truth tempdir");
        let (_, retriever) = open_index(&dir, &probe.docs);
        truth_dirs.push(dir);
        truth_retrievers.push(retriever);
    }
    let _keep_dirs_alive = (shared_dir, truth_dirs);
    let mut rng = SplitMix64(SEED ^ 0x4d59_5df4_1234_5678);
    let mut output = Vec::new();
    for (probe, truth) in probes.iter().zip(truth_retrievers.iter()) {
        let mut queries = Vec::with_capacity(QUERIES);
        while queries.len() < QUERIES {
            let doc = &probe.docs[rng.below(probe.docs.len())];
            let query = query_for(doc);
            if query.terms.len() >= 2 {
                queries.push(query);
            }
        }
        let scoped_config = LexicalRetrieverConfig {
            top_k: UNBOUNDED,
            ..Default::default()
        };
        let top_config = LexicalRetrieverConfig {
            top_k: K,
            ..Default::default()
        };
        let mut mismatches = 0;
        let mut short_top_k = 0usize;
        let mut candidate_set_size_differences = Vec::new();
        let mut foreign_hits = 0;
        let mut all_scoped_nonempty = true;
        let mut truth_size = 0usize;
        let mut unscoped_size = 0usize;
        for query in &queries {
            let mut scoped_query = query.clone();
            scoped_query.filters = LexicalFilters {
                space_ids: vec![probe.space],
                ..Default::default()
            };
            let unscoped = shared
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    query,
                    LexicalScope::MemoryText,
                    &scoped_config,
                )
                .expect("unscoped");
            let scoped = shared
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    &scoped_query,
                    LexicalScope::MemoryText,
                    &scoped_config,
                )
                .expect("scoped");
            let truth_hits = truth
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    query,
                    LexicalScope::MemoryText,
                    &scoped_config,
                )
                .expect("truth");
            all_scoped_nonempty &= !scoped.is_empty();
            if ids(&scoped) != ids(&truth_hits) {
                mismatches += 1;
                candidate_set_size_differences.push((scoped.len(), truth_hits.len()));
            }
            foreign_hits += scoped
                .iter()
                .filter(|item| match item.id {
                    RankedItemId::Memory(id) => space_by_id.get(&id) != Some(&probe.space),
                    _ => true,
                })
                .count();
            truth_size += truth_hits.len();
            unscoped_size += unscoped.len();
            // A top-k scoped query fills its k slots from the space's own
            // matching documents whenever the space holds that many.
            let scoped_at_k = shared
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    &scoped_query,
                    LexicalScope::MemoryText,
                    &top_config,
                )
                .expect("scoped top k");
            if scoped_at_k.len() != K.min(truth_hits.len()) {
                short_top_k += 1;
            }
        }
        let mut recall = 0.0;
        let mut post_filter_recall = 0.0;
        let mut rank_agree = 0usize;
        for query in &queries {
            let mut scoped_query = query.clone();
            scoped_query.filters = LexicalFilters {
                space_ids: vec![probe.space],
                ..Default::default()
            };
            let scoped = shared
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    &scoped_query,
                    LexicalScope::MemoryText,
                    &top_config,
                )
                .expect("scoped top k");
            let truth_hits = truth
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    query,
                    LexicalScope::MemoryText,
                    &top_config,
                )
                .expect("truth top k");
            let truth_ids = ids(&truth_hits);
            let overlap = ids(&scoped).intersection(&truth_ids).count();
            recall += overlap as f64 / truth_ids.len().max(1) as f64;
            // The alternative the lane does not take: collect a shared top-k
            // first, then drop every document outside the space.
            let unscoped = shared
                .retrieve(
                    NS.namespace,
                    &[NS.space_ord],
                    query,
                    LexicalScope::MemoryText,
                    &top_config,
                )
                .expect("unscoped top k");
            let survivors: HashSet<MemoryId> = ids(&unscoped)
                .into_iter()
                .filter(|id| space_by_id.get(id) == Some(&probe.space))
                .collect();
            post_filter_recall +=
                survivors.intersection(&truth_ids).count() as f64 / truth_ids.len().max(1) as f64;
            if scoped.first().map(|hit| hit.id) == truth_hits.first().map(|hit| hit.id) {
                rank_agree += 1;
            }
        }
        let mut scoped_times = Vec::new();
        let mut truth_times = Vec::new();
        let mut unscoped_times = Vec::new();
        for query in &queries {
            let mut scoped_query = query.clone();
            scoped_query.filters = LexicalFilters {
                space_ids: vec![probe.space],
                ..Default::default()
            };
            black_box(
                shared
                    .retrieve(
                        NS.namespace,
                        &[NS.space_ord],
                        &scoped_query,
                        LexicalScope::MemoryText,
                        &top_config,
                    )
                    .expect("warm scoped"),
            );
            black_box(
                truth
                    .retrieve(
                        NS.namespace,
                        &[NS.space_ord],
                        query,
                        LexicalScope::MemoryText,
                        &top_config,
                    )
                    .expect("warm truth"),
            );
            black_box(
                shared
                    .retrieve(
                        NS.namespace,
                        &[NS.space_ord],
                        query,
                        LexicalScope::MemoryText,
                        &top_config,
                    )
                    .expect("warm unscoped"),
            );
        }
        for _ in 0..REPS {
            for query in &queries {
                let mut scoped_query = query.clone();
                scoped_query.filters = LexicalFilters {
                    space_ids: vec![probe.space],
                    ..Default::default()
                };
                let start = Instant::now();
                black_box(
                    shared
                        .retrieve(
                            NS.namespace,
                            &[NS.space_ord],
                            &scoped_query,
                            LexicalScope::MemoryText,
                            &top_config,
                        )
                        .expect("timed scoped"),
                );
                scoped_times.push(start.elapsed().as_micros());
                let start = Instant::now();
                black_box(
                    truth
                        .retrieve(
                            NS.namespace,
                            &[NS.space_ord],
                            query,
                            LexicalScope::MemoryText,
                            &top_config,
                        )
                        .expect("timed truth"),
                );
                truth_times.push(start.elapsed().as_micros());
                let start = Instant::now();
                black_box(
                    shared
                        .retrieve(
                            NS.namespace,
                            &[NS.space_ord],
                            query,
                            LexicalScope::MemoryText,
                            &top_config,
                        )
                        .expect("timed unscoped"),
                );
                unscoped_times.push(start.elapsed().as_micros());
            }
        }
        output.push(ProbeResult {
            space_label: probe.label,
            space_docs: probe.docs.len(),
            selectivity: probe.docs.len() as f64 / all_docs.len().max(1) as f64,
            queries: queries.len(),
            candidate_set_mismatches: mismatches,
            candidate_set_size_differences,
            short_top_k,
            foreign_hits,
            recall_at_k: recall / queries.len() as f64,
            post_filter_recall_at_k: post_filter_recall / queries.len() as f64,
            rank1_agree: rank_agree as f64 / queries.len() as f64,
            scoped_p50_us: percentile(&mut scoped_times, 50),
            scoped_p95_us: percentile(&mut scoped_times, 95),
            truth_p50_us: percentile(&mut truth_times, 50),
            truth_p95_us: percentile(&mut truth_times, 95),
            unscoped_p50_us: percentile(&mut unscoped_times, 50),
            unscoped_p95_us: percentile(&mut unscoped_times, 95),
            mean_truth_set: truth_size as f64 / queries.len() as f64,
            mean_unscoped_set: unscoped_size as f64 / queries.len() as f64,
            all_scoped_nonempty,
        });
    }
    output
}

#[test]
fn space_filter_selects_in_the_index_at_every_selectivity() {
    let results = run_measurement();
    println!("corpus docs: {}", corpus_docs());
    println!(
        "{:<9} {:>9} {:>11} {:>8} {:>10} {:>7} {:>13} {:>13} {:>13} {:>10} {:>10}",
        "space",
        "docs",
        "selectivity",
        "recall@k",
        "postfilt@k",
        "rank1",
        "scoped us",
        "per-space us",
        "unscoped us",
        "set(space)",
        "set(shard)"
    );
    for result in &results {
        println!(
            "{:<9} {:>9} {:>11.6} {:>8.3} {:>10.3} {:>7.3} {:>6}/{:<6} {:>6}/{:<6} {:>6}/{:<6} {:>10.1} {:>10.1}",
            result.space_label,
            result.space_docs,
            result.selectivity,
            result.recall_at_k,
            result.post_filter_recall_at_k,
            result.rank1_agree,
            result.scoped_p50_us,
            result.scoped_p95_us,
            result.truth_p50_us,
            result.truth_p95_us,
            result.unscoped_p50_us,
            result.unscoped_p95_us,
            result.mean_truth_set,
            result.mean_unscoped_set
        );
    }
    for result in &results {
        assert_eq!(
            result.candidate_set_mismatches, 0,
            "{}: the scoped query must return exactly the space's matching documents, sizes {:?}",
            result.space_label, result.candidate_set_size_differences
        );
        assert_eq!(
            result.short_top_k, 0,
            "{}: a scoped top-{K} query came back short of the space's own matching documents",
            result.space_label
        );
        assert_eq!(
            result.foreign_hits, 0,
            "{}: a scoped query returned a document from another space",
            result.space_label
        );
        assert!(
            result.all_scoped_nonempty,
            "{}: a query drawn from the space's own text returned nothing",
            result.space_label
        );
        assert_eq!(result.queries, QUERIES);
    }
}

/// Infrastructure vocabulary the dense-shard regression test draws filler text
/// from. The three query terms lead the list, so every filler document is a
/// real BM25 competitor for the target space's own sentences.
const DENSE_FILLER_WORDS: &[&str] = &[
    "network",
    "storage",
    "resilient",
    "service",
    "cluster",
    "reliable",
    "gateway",
    "capacity",
    "operator",
    "recovery",
    "region",
    "volume",
];

#[test]
fn sparse_space_keeps_its_own_hits_under_a_dense_shared_shard() {
    const FILLER_DOCS: u64 = 2_995;
    const FILLER_SPACES: u64 = 399;
    const TARGET_SPACE_KEY: u64 = 250;
    const TOP_K: usize = 64;

    let target = deterministic_space(TARGET_SPACE_KEY);
    let mut rng = SplitMix64(0x51ed_270b_7b4a_c1e9);
    let mut docs = Vec::new();
    for sequence in 1..=FILLER_DOCS {
        let space_index = sequence % FILLER_SPACES;
        let space_key = if space_index >= TARGET_SPACE_KEY {
            space_index + 1
        } else {
            space_index
        };
        // Short documents over the same vocabulary, each carrying the query
        // terms repeatedly: shard-wide BM25 ranks them above the target
        // space's longer natural sentences.
        let length = 8 + rng.below(5);
        let body = (0..length)
            .map(|_| {
                let first = rng.below(DENSE_FILLER_WORDS.len());
                let second = rng.below(DENSE_FILLER_WORDS.len());
                DENSE_FILLER_WORDS[first.min(second)]
            })
            .collect::<Vec<_>>()
            .join(" ");
        docs.push(CorpusDoc {
            id: MemoryId::pack(0, sequence, 0),
            space: deterministic_space(space_key),
            body,
        });
    }
    let target_texts = [
        "the network storage system remains resilient during scheduled maintenance windows",
        "a resilient network protects storage and service records for the whole region",
        "reliable storage keeps network recovery practical for every operator on call",
        "the service writes to resilient storage beside the network gateway each night",
        "operators review reliable storage capacity before a resilient network cutover",
    ];
    for (offset, body) in target_texts.into_iter().enumerate() {
        docs.push(CorpusDoc {
            id: MemoryId::pack(0, FILLER_DOCS + 1 + offset as u64, 0),
            space: target,
            body: body.into(),
        });
    }

    let dir = TempDir::new().expect("tempdir");
    let (_shard, retriever) = open_index(&dir, &docs);
    let query = LexicalQuery {
        terms: vec!["network".into(), "storage".into(), "resilient".into()],
        ..Default::default()
    };
    let scoped_query = LexicalQuery {
        filters: LexicalFilters {
            space_ids: vec![target],
            ..Default::default()
        },
        ..query.clone()
    };
    let config = LexicalRetrieverConfig {
        top_k: TOP_K,
        ..Default::default()
    };
    let scoped = retriever
        .retrieve(
            NS.namespace,
            &[NS.space_ord],
            &scoped_query,
            LexicalScope::MemoryText,
            &config,
        )
        .expect("scoped");
    let unscoped = retriever
        .retrieve(
            NS.namespace,
            &[NS.space_ord],
            &query,
            LexicalScope::MemoryText,
            &config,
        )
        .expect("unscoped");

    let target_ids: HashSet<MemoryId> = docs
        .iter()
        .filter(|doc| doc.space == target)
        .map(|doc| doc.id)
        .collect();
    assert_eq!(
        ids(&scoped),
        target_ids,
        "the scoped query returns every matching document of the space and nothing else"
    );
    assert_eq!(
        scoped.len(),
        target_ids.len(),
        "scoped results carry no duplicates"
    );
    assert_eq!(
        unscoped.len(),
        TOP_K,
        "the shard-wide query fills the top-k from the other spaces"
    );
    let survivors = ids(&unscoped).intersection(&target_ids).count();
    assert!(
        survivors < target_ids.len(),
        "a shard-wide top-k already holds {survivors} of the space's {} documents, so this corpus cannot tell a pre-filter from a post-filter",
        target_ids.len()
    );
}

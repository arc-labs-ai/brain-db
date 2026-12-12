//! A published exact-space generation seeded with deterministic text rows.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::Instant;

use brain_core::{
    EntityId, EntityType, ExtractorId, Polarity, StatementKind, StatementObject, StatementValue,
    SubjectRef, WriterChannel,
};
use brain_core::{
    MemoryId, MemoryKind, NamespaceId, RequestId, Salience, SessionId, SpaceId, TrustTier,
    VECTOR_DIM,
};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_index::{lexical_terms, SpaceAddress, TantivyLexicalRetriever};
use brain_metadata::entity::merge::{merge_entity, MergeActor};
use brain_metadata::recovery::memory::cascade_space_forget;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::SubjectPostingsMaintainer;
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::{
    entity_mention_record, entity_put, DeclScope, MentionWrite, StatementMaintainers,
};
use brain_ops::index::text_indexer::{lexical_indexes, rebuild_statements, ShardLexicalDirs};
use brain_ops::writer::extractor_writes::{statement_create_internal, StatementCreatePayload};

use crate::probes::Memory;
use brain_metadata::memory_frames::append_memory_frame_at;
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};
use brain_metadata::tables::statement::OpenStatementRows;
use brain_metadata::{
    ensure_lexical_key, insert_terms, GenerationKeyState, GenerationRootKeys, InMemoryEntityKeys,
    LexicalAnalyzer, MetadataDb, PublishedSpaceRecords, RowScope, SpacePlacement, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
};
use brain_ops::write::{Phase, SpaceEncodeIntent, Write, WriteId};
use brain_planner::executor::{
    ProcessLexicalAnalyzer, ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceWrite,
};
use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};
use brain_storage::wal::Lsn;
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity};
use redb::ReadableTable;
use tempfile::TempDir;

pub const NAMESPACE: u32 = 7;
/// The term every RECALL cue searches for.
pub const CUE: &str = "needle";
/// Rows per seeding transaction.
pub const BATCH_ROWS: u64 = 1_024;
/// A row carries at most this many distinct lexical terms.
pub const MAX_TERMS_PER_ROW: usize = 8;
/// The cue term appears in at most this share of rows, in percent.
pub const MAX_CUE_PERCENT: u64 = 5;
/// Seeded text never exceeds this many bytes in total.
pub const MAX_TEXT_BYTES: u64 = 64 * 1024 * 1024;

const CACHE_BYTES: usize = 1024 * 1024;
const VOCABULARY: u64 = 17_576;
const FILLER_WORDS: u64 = 5;
const CUE_EVERY: u64 = 25;
const MARKER: u8 = 20;

/// Fixed key material every seeded payload and RECALL decrypts with.
pub fn recall_keys(
    _: Option<brain_core::SubjectId>,
) -> Result<InMemoryEntityKeys, brain_metadata::GenerationKeyError> {
    Ok(InMemoryEntityKeys::new([8; 32]))
}

pub fn unit_vector() -> [f32; VECTOR_DIM] {
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 1.0;
    vector
}

fn memory_id(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE, slot, 1)
}

fn has_cue(slot: u64) -> bool {
    slot == 1 || slot.is_multiple_of(CUE_EVERY)
}

fn filler_word(slot: u64, position: u64) -> String {
    let mut index = slot
        .wrapping_mul(2_654_435_761)
        .wrapping_add(position.wrapping_mul(40_503))
        % VOCABULARY;
    let mut word = String::from("qx");
    for _ in 0..3 {
        word.push(char::from(b'a' + u8::try_from(index % 26).unwrap()));
        index /= 26;
    }
    word
}

/// Deterministic text for one row: the cue on every 25th row, filler words elsewhere.
pub fn row_text(slot: u64) -> String {
    let mut words = Vec::new();
    if has_cue(slot) {
        words.push(CUE.to_owned());
    }
    words.extend((0..FILLER_WORDS).map(|position| filler_word(slot, position)));
    words.join(" ")
}

/// A generation holding `rows` memories, opened as a resident ready for RECALL.
pub struct SeededSpace {
    _root: TempDir,
    resident: ResidentSpaceRecords,
    identity: SpaceIdentity,
    catalog: Arc<NamespaceCatalog>,
    active: SpacePlacement,
    next_commit: Cell<u64>,
    rows: u64,
    cue_rows: u64,
    text_bytes: u64,
}

impl SeededSpace {
    /// Publishes a generation and seeds `rows` rows, with one vector frame per
    /// row when `with_frames`. Panics naming the budget when the corpus
    /// would exceed a lexical-lane limit.
    pub fn build(rows: u64, with_frames: bool) -> Self {
        Self::build_inner(rows, with_frames, None)
    }

    pub fn build_subject(rows: u64, enabled: bool, fresh_process: bool) -> Self {
        Self::build_inner(
            rows,
            false,
            Some(SubjectSeed {
                enabled,
                fresh_process,
            }),
        )
    }

    fn build_inner(rows: u64, with_frames: bool, subject: Option<SubjectSeed>) -> Self {
        let root = tempfile::tempdir().unwrap();
        let namespace = NamespaceId(NAMESPACE);
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(namespace.raw(), "bench".into())]).unwrap();
        let locator = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(locator.root()).unwrap();
        let control = MetadataDb::open(locator.metadata_db()).unwrap();
        let limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(CACHE_BYTES).unwrap();
        SpacePlacements::new(control.db(), locator.uuid(), limit)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let mut continuation = SpacePublicationContinuation::new(
            &control,
            &catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            locator.uuid(),
            SpaceId::from([7; 16]),
            [4; 16],
            19,
            "bench".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            continuation.provision_first(registration).unwrap()
        else {
            panic!("bench fixture must publish its generation");
        };
        let active = continuation
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let identity = active.intent().identity();
        let paths = SpaceGenerationPaths::new(root.path(), &locator, identity).unwrap();
        let mut pin = || {
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(identity, &mut custody, &ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("bench generation must have a live key");
            };
            PublishedSpaceRecords::pin(&paths, active, snapshot).unwrap()
        };

        let (db, seed_pin) = pin().open_clean_pinned(cache).unwrap();
        let (cue_rows, text_bytes) = seed(&db, &seed_pin, rows, with_frames, subject.is_some());
        if let Some(subject) = subject {
            let db = db.with_entity_keys(Arc::new(subject_keys()));
            let db = if subject.enabled {
                db.with_statement_maintainers(Arc::new(StatementMaintainers::new(
                    vec![Arc::new(SubjectPostingsMaintainer)],
                    Vec::new(),
                    0,
                )))
            } else {
                db
            };
            let scope = RowScope::new(namespace, identity.space());
            subject.populate(&db, scope, rows);
            if !subject.fresh_process {
                let dirs = ShardLexicalDirs::from_catalog(catalog.clone());
                rebuild_statements(&dirs, SpaceAddress::new(namespace, identity.space()), &db)
                    .unwrap();
            }
        } else {
            drop(db);
        }
        drop(seed_pin);
        let resident = ResidentSpaceRecords::open(pin(), namespace, &catalog, cache).unwrap();
        Self {
            _root: root,
            resident,
            identity,
            catalog,
            active,
            next_commit: Cell::new(1),
            rows,
            cue_rows,
            text_bytes,
        }
    }

    /// The generation's single writer, as a committing ENCODE holds it.
    pub fn write(&self) -> ResidentSpaceWrite {
        self.resident.try_write(self.identity).unwrap()
    }

    /// One reader of the generation, as RECALL reads it.
    pub fn read(&self) -> ResidentSpaceRead {
        self.resident.try_read(self.identity).unwrap()
    }

    /// Commits one new ENCODE through the production commit path, so the
    /// space has taken a write since the last RECALL. Each call uses a fresh
    /// LSN, request and memory slot, under the caller's held `operation`.
    pub fn commit_encode(&self, operation: &ResidentSpaceWrite) {
        let step = self.next_commit.get();
        self.next_commit.set(step + 1);
        let slot = self.rows + step;
        let id = memory_id(slot);
        let space = self.identity.space();
        let request = RequestId::from(u128::from(step).to_be_bytes());
        let keys = recall_keys(None).unwrap();
        let write = Write::single(
            WriteId::from_request(request, space),
            space,
            Phase::UpsertMemory {
                id,
                text: row_text(slot),
                vector: Box::new(unit_vector()),
                kind: MemoryKind::Episodic,
                salience: Salience::default(),
                session_id: SessionId::DEFAULT,
                subject: None,
                tier: TrustTier::Observed,
                created_at_unix_nanos: 11 + step,
                occurred_at_unix_nanos: None,
                arena_slot: id.slot(),
                embedding_model_fp: [20; 16],
                content_hash: None,
                deduplicate: false,
            },
        )
        .with_namespace(NamespaceId(NAMESPACE))
        .with_request_hash([6; 32]);
        let intent = SpaceEncodeIntent::new(self.identity, &self.catalog, request, write).unwrap();
        let payload =
            brain_ops::writer::wal_map::space_encode_to_wal_payload(&intent, &keys).unwrap();
        operation
            .resident()
            .commit_encode(self.active, Lsn(step), &payload, &keys)
            .unwrap();
    }

    pub fn statement_search(&self) -> Arc<TantivyLexicalRetriever> {
        let dirs = ShardLexicalDirs::from_catalog(self.catalog.clone());
        let indexes = lexical_indexes(dirs);
        indexes
            .get(SpaceAddress::new(
                NamespaceId(NAMESPACE),
                self.identity.space(),
            ))
            .unwrap();
        Arc::new(TantivyLexicalRetriever::new(indexes))
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn rows(&self) -> u64 {
        self.rows
    }

    pub fn cue_rows(&self) -> u64 {
        self.cue_rows
    }

    pub fn text_bytes(&self) -> u64 {
        self.text_bytes
    }
}

/// Seeds every row, closes the writer database, and returns
/// `(rows containing the cue, total text bytes)`.
fn seed(
    db: &MetadataDb,
    pin: &PublishedSpaceRecords,
    rows: u64,
    with_frames: bool,
    subject: bool,
) -> (u64, u64) {
    let identity = pin.generation().identity();
    let scope = RowScope::new(NamespaceId(NAMESPACE), identity.space());
    let keys = recall_keys(None).unwrap();
    let frame_paths = with_frames.then(|| pin.generation().frame_paths().unwrap());
    let vector = unit_vector();
    let cue_term = lexical_terms(CUE).remove(0);
    let stamp = ProcessLexicalAnalyzer.stamp();
    let (mut cue_rows, mut text_bytes) = (0, 0);

    let mut next = 1;
    while next <= rows {
        let end = (next + BATCH_ROWS - 1).min(rows);
        let txn = db.write_txn().unwrap();
        {
            for slot in next..=end {
                let id = memory_id(slot);
                let text = row_text(slot);
                let terms: BTreeSet<String> = lexical_terms(&text).into_iter().collect();
                assert!(
                    terms.len() <= MAX_TERMS_PER_ROW,
                    "budget REBUILD_INSERTS: row {slot} has {} distinct lexical terms, limit {MAX_TERMS_PER_ROW}",
                    terms.len(),
                );
                cue_rows += u64::from(terms.contains(&cue_term));
                text_bytes += text.len() as u64;
                let mut row = MemoryMetadata::new_active(
                    id,
                    NamespaceId(NAMESPACE),
                    identity.space(),
                    if subject {
                        subject_session(slot)
                    } else {
                        SessionId::DEFAULT
                    },
                    id.slot(),
                    id.version(),
                    None,
                    TrustTier::Observed,
                    MemoryKind::Episodic,
                    [MARKER; 16],
                    0.5,
                    u32::from(MARKER),
                    1000 + u64::from(MARKER),
                );
                row.text_size = u32::try_from(text.len()).unwrap();
                txn.open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(id.to_be_bytes(), &row)
                    .unwrap();
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                put_text_keyed(&txn, Some(&keys), &keying, id, text.as_bytes()).unwrap();
                let term_key =
                    ensure_lexical_key(&txn, Some(&keys), NAMESPACE, identity.space(), &stamp)
                        .unwrap();
                let digests: Vec<_> = terms.iter().map(|term| term_key.digest(term)).collect();
                insert_terms(&txn, id, &digests).unwrap();
                if let Some(paths) = &frame_paths {
                    append_memory_frame_at(&txn, paths, scope, &keys, id, &vector).unwrap();
                }
            }
        }
        txn.commit().unwrap();
        next = end + 1;
    }

    assert!(cue_rows > 0, "fixture: no row carries the cue term");
    assert!(
        cue_rows * 100 <= rows * MAX_CUE_PERCENT,
        "budget LEXICAL_CANDIDATES: cue term in {cue_rows} of {rows} rows, limit {MAX_CUE_PERCENT}%",
    );
    assert!(
        text_bytes <= MAX_TEXT_BYTES,
        "budget REBUILD_BYTES: {text_bytes} text bytes, limit {MAX_TEXT_BYTES}",
    );
    (cue_rows, text_bytes)
}

pub const SUBJECT_NAME: &str = "Arden";
pub const FILTER_SESSION: u64 = 41;
const EXTRACTED_AT: u64 = 1_000_000_000;

pub fn subject_keys() -> InMemoryEntityKeys {
    let mut keys = recall_keys(None).unwrap();
    keys.admit_subject(FIXTURE_SUBJECT, [4; 32]);
    keys
}

fn subject_session(slot: u64) -> SessionId {
    SessionId::from(FILTER_SESSION + slot % 2)
}

#[derive(Clone, Copy)]
struct SubjectSeed {
    enabled: bool,
    fresh_process: bool,
}

struct NamedSubject {
    id: EntityId,
    name: String,
    first_slot: u64,
    count: u64,
}

fn zipf_subjects(rows: u64) -> Vec<NamedSubject> {
    let subjects = rows.min(256);
    let weights: Vec<_> = (1..=subjects)
        .map(|rank| (rank as f64).powf(-1.1))
        .collect();
    let total: f64 = weights.iter().sum();
    let mut first_slot = 1;
    let mut cumulative = 0.0;
    weights
        .into_iter()
        .enumerate()
        .map(|(index, weight)| {
            cumulative += weight;
            let end =
                (cumulative / total * (rows - subjects) as f64).round() as u64 + index as u64 + 1;
            let subject = NamedSubject {
                id: EntityId::new(),
                name: if index == 0 {
                    SUBJECT_NAME.into()
                } else {
                    format!("Person{index}")
                },
                first_slot,
                count: end + 1 - first_slot,
            };
            first_slot = end + 1;
            subject
        })
        .collect()
}

fn write_spelling(db: &MetadataDb, scope: RowScope, subject: &NamedSubject) {
    let txn = db.write_txn().unwrap();
    entity_put(
        &txn,
        &subject_keys(),
        scope,
        subject.id,
        EntityType::PERSON_ID,
        &MentionWrite::named(
            FIXTURE_SUBJECT,
            subject_session(subject.first_slot),
            memory_id(subject.first_slot),
            EXTRACTED_AT,
            &subject.name,
        ),
    )
    .unwrap();
    txn.commit().unwrap();
}

impl SubjectSeed {
    fn name(self) -> &'static str {
        if self.enabled {
            "enabled"
        } else {
            "disabled"
        }
    }

    fn populate(self, db: &MetadataDb, scope: RowScope, rows: u64) {
        let subjects = zipf_subjects(rows);
        let txn = db.write_txn().unwrap();
        let predicate = predicate_intern_or_get(
            &txn,
            DeclScope::space("facts", scope.space_id_bytes),
            "interest",
            1,
            1,
        )
        .unwrap();
        txn.commit().unwrap();
        let started = Instant::now();
        for subject in &subjects {
            write_spelling(db, scope, subject);
        }
        let name_ns = started.elapsed().as_nanos() as f64 / subjects.len() as f64;
        let keys = subject_keys();
        for subject in &subjects {
            let end = subject.first_slot + subject.count;
            for first in (subject.first_slot + 1..end).step_by(BATCH_ROWS as usize) {
                let txn = db.write_txn().unwrap();
                for slot in first..(first + BATCH_ROWS).min(end) {
                    entity_mention_record(
                        &txn,
                        &keys,
                        subject.id,
                        &MentionWrite::named(
                            FIXTURE_SUBJECT,
                            subject_session(slot),
                            memory_id(slot),
                            EXTRACTED_AT + slot,
                            &subject.name,
                        ),
                    )
                    .unwrap();
                }
                txn.commit().unwrap();
            }
        }
        let rss_before = self
            .fresh_process
            .then(|| Memory::rss_kb().expect("VmRSS before statements"));
        let mut extraction = std::time::Duration::ZERO;
        let mut payloads = Vec::with_capacity(256);
        let mut relevant = 0;
        let mut relevant_outside = 0;
        for subject in &subjects {
            for offset in 0..subject.count {
                let slot = subject.first_slot + offset;
                let matches = offset.is_multiple_of(13) && !has_cue(slot);
                relevant += u64::from(matches);
                relevant_outside += u64::from(matches && subject.count - offset > 64);
                payloads.push(StatementCreatePayload {
                    kind: StatementKind::Fact,
                    subject: SubjectRef::Entity(subject.id),
                    predicate,
                    object: StatementObject::Value(StatementValue::Text(if matches {
                        format!("{CUE} activity {slot}")
                    } else {
                        format!("pastime {slot}")
                    })),
                    confidence: 0.99,
                    evidence_memory_ids: vec![memory_id(slot)],
                    extractor_id: ExtractorId::from(1),
                    schema_version: 1,
                    extracted_at_unix_nanos: EXTRACTED_AT + slot,
                    is_stateful: false,
                    event_at_unix_nanos: None,
                    session_id: subject_session(slot),
                    polarity: Polarity::Affirmed,
                    asserted_by: Some(FIXTURE_SUBJECT),
                    tier: TrustTier::Observed,
                    writer: WriterChannel::first_party(1),
                });
                if payloads.len() == payloads.capacity() {
                    extraction += commit_extraction(db, scope, &payloads);
                    payloads.clear();
                }
            }
        }
        if !payloads.is_empty() {
            extraction += commit_extraction(db, scope, &payloads);
        }

        if let Some(before) = rss_before {
            let after = Memory::rss_kb().expect("VmRSS after seed");
            let arm = self.name();
            let delta = i128::from(after) - i128::from(before);
            println!("subject_rss store={arm} rows={rows} before_kib={before} after_kib={after} delta_kib={delta} kib_per_10k={:.2}", delta as f64 * 10_000.0 / rows as f64);
            println!("subject_write store={arm} statements={rows} extraction_ns_per_statement={:.2} spellings={} entity_write_ns_per_spelling={name_ns:.2}",
                extraction.as_nanos() as f64 / rows as f64, subjects.len());
            name_index_cost(db, scope, &subjects, arm);
            lifecycle_cost(db, scope, &subjects, arm, rows);
        } else if self.enabled {
            report_coverage(&subjects, relevant, relevant_outside);
        }
    }
}

fn commit_extraction(
    db: &MetadataDb,
    scope: RowScope,
    batch: &[StatementCreatePayload],
) -> std::time::Duration {
    let started = Instant::now();
    let txn = db.statement_write_txn().unwrap();
    for payload in batch {
        statement_create_internal(&txn, scope, payload).unwrap();
    }
    txn.commit().unwrap();
    started.elapsed()
}

fn name_index_cost(db: &MetadataDb, scope: RowScope, subjects: &[NamedSubject], arm: &str) {
    use brain_metadata::entity::subject_names::index_subject_name;

    let spellings: Vec<_> = subjects
        .iter()
        .map(|s| format!("{} Alternative", s.name))
        .collect();
    let keys = subject_keys();
    let started = Instant::now();
    let txn = db.write_txn().unwrap();
    for (subject, spelling) in subjects.iter().zip(&spellings) {
        index_subject_name(&txn, &keys, scope, subject.id, spelling).unwrap();
    }
    txn.commit().unwrap();
    println!(
        "subject_name_index store={arm} spellings={} ns_per_spelling={:.2}",
        spellings.len(),
        started.elapsed().as_nanos() as f64 / spellings.len() as f64
    );
}

fn lifecycle_cost(
    db: &MetadataDb,
    scope: RowScope,
    subjects: &[NamedSubject],
    arm: &str,
    rows: u64,
) {
    let before = live_statements(db);
    let started = Instant::now();
    for slot in (2..=rows).step_by(97) {
        let forget = ForgetPayload {
            memory_id: memory_id(slot),
            request_id: RequestId::from(u128::from(slot).to_be_bytes()),
            space_id: scope.space(),
            namespace_id: scope.namespace(),
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        };
        let txn = db.statement_write_txn().unwrap();
        let at = EXTRACTED_AT + rows + slot;
        let prior = db.forget_memory_in_txn(&txn, slot, at, &forget).unwrap();
        cascade_space_forget(&txn, &forget, prior, at).unwrap();
        txn.commit().unwrap();
    }
    let elapsed = started.elapsed();
    let changed = before - live_statements(db);
    println!(
        "subject_forget store={arm} changed={changed} ns_per_statement={:.2}",
        elapsed.as_nanos() as f64 / changed as f64
    );

    let started = Instant::now();
    let txn = db.statement_write_txn().unwrap();
    let merge = merge_entity(
        &txn,
        subjects[0].id,
        subjects[1].id,
        1.0,
        "benchmark".into(),
        MergeActor::Space(scope.space_id_bytes),
        60,
        EXTRACTED_AT + rows + 2,
    )
    .unwrap();
    txn.commit().unwrap();
    println!(
        "subject_merge store={arm} changed={} ns_per_statement={:.2}",
        merge.statements_rerouted,
        started.elapsed().as_nanos() as f64 / f64::from(merge.statements_rerouted)
    );
}

fn live_statements(db: &MetadataDb) -> usize {
    let txn = db.read_txn().unwrap();
    let rows = txn.open_statement_rows().unwrap();
    rows.iter()
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .expect("statement recount")
                .1
                .value()
                .tombstoned
                == 0
        })
        .count()
}

fn report_coverage(subjects: &[NamedSubject], relevant: u64, outside: u64) {
    let mut counts: Vec<_> = subjects.iter().map(|subject| subject.count).collect();
    counts.sort_unstable();
    let percentile = |pct: usize| counts[(counts.len() * pct).div_ceil(100) - 1];
    let above = |window| {
        counts.iter().filter(|&&count| count > window).count() as f64 / counts.len() as f64
    };
    println!("subject_coverage subjects={} p50={} p90={} p99={} max={} above_64_share={:.6} above_256_share={:.6} relevant={relevant} relevant_outside_64={outside} relevant_outside_64_share={:.6}",
        counts.len(), percentile(50), percentile(90), percentile(99), counts.last().unwrap(),
        above(64), above(256), outside as f64 / relevant as f64);
}

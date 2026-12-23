//! One holder's facet read within a request's budget.
//!
//! - `relation/holder_5k`: a holder with 5 000 members under one relation;
//!   the read stops at the request's row budget and returns a truncated view.
//! - `class/holder_5k`: the same holder's 5 000 claims about entities of one
//!   class, read under the class key.
//! - `class/space_50k_entities`: a space holding 50 000 entities of one class
//!   and 5 000 claims by other holders, read for a holder with 20 members of
//!   that class: the cost follows the holder's members, not the space.
//! - `relation/space_50k_entities`: the same holder's 20 members under the
//!   relation key in the same space.
//!
//! Every read spends one [`FacetBudget::for_request`]: 2 048 rows, 64
//! occurrences, 32 listed members, no deadline. After criterion, each case is
//! timed `SAMPLES` more times and its p50, p99, rows spent and the store's
//! bytes are printed as `facet_read` lines.
//!
//! Run: `cargo bench -p brain-metadata --bench facet_read`.

use std::time::{Duration, Instant};

use brain_core::{
    EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity,
    PredicateId, SessionId, SourceGroup, Statement, StatementId, StatementKind, StatementObject,
    SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::facet::{
    read_facet, FacetBudget, FacetKey, FacetView, MemoryOccurredTimes, OccurredTimeError,
    RelationSenses, MAX_FACET_MEMBERS, MAX_REQUEST_OCCURRENCES, MAX_REQUEST_ROW_READS,
};
use brain_metadata::statement::write_statement_rows;
use brain_metadata::tables::entity_class::{
    tag_entity_class, CLASSES_BY_ENTITY_TABLE, ENTITIES_BY_CLASS_TABLE,
};
use brain_metadata::{MetadataDb, RowScope};
use criterion::{black_box, Criterion};
use tempfile::TempDir;

const NOW: u64 = 1_767_225_600_000_000_000;
const DAY: u64 = 86_400 * 1_000_000_000;
const WON: u32 = 10;
const OTHER: u32 = 11;
const TOURNAMENT: u32 = 900;
const HOLDER_MEMBERS: usize = 5_000;
const SPACE_ENTITIES: usize = 50_000;
const SMALL_HOLDER_MEMBERS: usize = 20;
const SAMPLES: usize = 2_000;
const BATCH: usize = 5_000;

fn scope() -> RowScope {
    RowScope::from_bytes(7, [0xA1; 16])
}

fn entity(index: usize, salt: u8) -> EntityId {
    let mut bytes = [salt; 16];
    bytes[8..].copy_from_slice(&(index as u64).to_be_bytes());
    EntityId::from_bytes(bytes)
}

/// `subject` won `object` on its own day, told by one memory.
fn claim(subject: EntityId, predicate: u32, object: EntityId, index: usize) -> Statement {
    let at = NOW - (index as u64 % 365) * DAY;
    let mut statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Event,
        SubjectRef::Entity(subject),
        PredicateId::from(predicate),
        StatementObject::Entity(object),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry {
            memory_id: MemoryId::pack(7, index as u64 + 1, 1),
            source_group: SourceGroup::from_group_id(1),
            confidence_milli: 900,
            timestamp_unix_nanos: at,
            extractor_id: ExtractorId::from(0),
        }]),
        ExtractorId::from(0),
        at,
        1,
    );
    statement.event_at_unix_nanos = Some(at);
    statement.valid_from_unix_nanos = Some(at);
    statement
}

fn write(db: &MetadataDb, statements: &[Statement]) {
    for chunk in statements.chunks(BATCH) {
        let wtxn = db.statement_write_txn().expect("write txn");
        for statement in chunk {
            write_statement_rows(&wtxn, scope(), SessionId::DEFAULT, statement)
                .expect("statement rows");
        }
        wtxn.commit().expect("commit statements");
    }
}

fn tag(db: &MetadataDb, entities: impl Iterator<Item = EntityId>) {
    let entities: Vec<EntityId> = entities.collect();
    for chunk in entities.chunks(BATCH) {
        let wtxn = db.write_txn().expect("write txn");
        {
            let mut by_class = wtxn.open_table(ENTITIES_BY_CLASS_TABLE).expect("by class");
            let mut by_entity = wtxn.open_table(CLASSES_BY_ENTITY_TABLE).expect("by entity");
            for entity in chunk {
                tag_entity_class(
                    &mut by_class,
                    &mut by_entity,
                    scope(),
                    *entity,
                    EntityTypeId::from(TOURNAMENT),
                )
                .expect("class tag");
            }
        }
        wtxn.commit().expect("commit tags");
    }
}

struct Store {
    db: MetadataDb,
    holder: EntityId,
    bytes: u64,
    _dir: TempDir,
}

fn open() -> (TempDir, MetadataDb) {
    let dir = TempDir::new().expect("tempdir");
    let db = MetadataDb::open(dir.path().join("facet.redb")).expect("open db");
    (dir, db)
}

/// The bytes `db`'s pages store, metadata included, fragmentation not.
fn stored_bytes(db: &MetadataDb) -> u64 {
    let wtxn = db.write_txn().expect("write txn");
    let stats = wtxn.stats().expect("stats");
    let bytes = stats.stored_bytes() + stats.metadata_bytes();
    wtxn.abort().expect("abort");
    bytes
}

fn finish(dir: TempDir, db: MetadataDb, holder: EntityId) -> Store {
    let bytes = stored_bytes(&db);
    Store {
        db,
        holder,
        bytes,
        _dir: dir,
    }
}

/// One holder with `HOLDER_MEMBERS` wins, each a tournament.
fn holder_5k() -> Store {
    let (dir, db) = open();
    let holder = entity(0, 0x01);
    let claims: Vec<Statement> = (0..HOLDER_MEMBERS)
        .map(|index| claim(holder, WON, entity(index, 0x10), index))
        .collect();
    write(&db, &claims);
    tag(&db, (0..HOLDER_MEMBERS).map(|index| entity(index, 0x10)));
    finish(dir, db, holder)
}

/// `SPACE_ENTITIES` tournaments, `HOLDER_MEMBERS` wins by a thousand other
/// holders, and `SMALL_HOLDER_MEMBERS` wins by the read holder.
fn space_50k() -> Store {
    let (dir, db) = open();
    let holder = entity(0, 0x01);
    tag(&db, (0..SPACE_ENTITIES).map(|index| entity(index, 0x10)));
    let mut claims: Vec<Statement> = (0..HOLDER_MEMBERS)
        .map(|index| claim(entity(index % 1_000, 0x02), WON, entity(index, 0x10), index))
        .collect();
    claims.extend((0..SMALL_HOLDER_MEMBERS).map(|index| {
        claim(
            holder,
            WON,
            entity(HOLDER_MEMBERS + index, 0x10),
            HOLDER_MEMBERS + index,
        )
    }));
    claims.extend((0..SMALL_HOLDER_MEMBERS).map(|index| {
        claim(
            holder,
            OTHER,
            entity(index, 0x20),
            HOLDER_MEMBERS + SMALL_HOLDER_MEMBERS + index,
        )
    }));
    write(&db, &claims);
    finish(dir, db, holder)
}

fn relation() -> FacetKey {
    FacetKey::Relation(RelationSenses::new(&[PredicateId::from(WON)]).expect("one sense"))
}

fn class() -> FacetKey {
    FacetKey::Class(EntityTypeId::from(TOURNAMENT))
}

/// Memories whose sources name no time.
struct Undated;

impl MemoryOccurredTimes for Undated {
    fn occurred_at(&mut self, _: MemoryId) -> Result<Option<u64>, OccurredTimeError> {
        Ok(None)
    }
}

/// One request's read of `store`'s holder under `key`, and the rows it left.
fn read(store: &Store, key: &FacetKey) -> (FacetView, u32) {
    let rtxn = store.db.read_txn().expect("read txn");
    let mut budget = FacetBudget::for_request(None);
    let view = read_facet(
        &rtxn,
        scope(),
        store.holder,
        key,
        NOW,
        &mut budget,
        &mut Undated,
    )
    .expect("facet");
    (view, budget.rows_left())
}

struct Case {
    name: &'static str,
    store: Store,
    key: FacetKey,
}

fn cases() -> Vec<Case> {
    let holder = holder_5k();
    let holder_class = holder_5k();
    let space = space_50k();
    let space_relation = space_50k();
    vec![
        Case {
            name: "relation/holder_5k",
            store: holder,
            key: relation(),
        },
        Case {
            name: "class/holder_5k",
            store: holder_class,
            key: class(),
        },
        Case {
            name: "class/space_50k_entities",
            store: space,
            key: class(),
        },
        Case {
            name: "relation/space_50k_entities",
            store: space_relation,
            key: relation(),
        },
    ]
}

fn bench(c: &mut Criterion, cases: &[Case]) {
    let mut group = c.benchmark_group("facet_read");
    for case in cases {
        group.bench_function(case.name, |b| {
            b.iter(|| black_box(read(&case.store, &case.key)));
        });
    }
    group.finish();
}

fn percentile(sorted: &[Duration], fraction: f64) -> Duration {
    let at = ((sorted.len() as f64 * fraction).ceil() as usize).clamp(1, sorted.len()) - 1;
    sorted[at]
}

/// The stored bytes one `(entity, class)` tag adds to both class indexes,
/// measured over `SPACE_ENTITIES` tags.
fn class_tag_bytes() -> f64 {
    let (_dir, db) = open();
    tag(&db, std::iter::once(entity(usize::MAX, 0x30)));
    let before = stored_bytes(&db);
    tag(&db, (0..SPACE_ENTITIES).map(|index| entity(index, 0x10)));
    (stored_bytes(&db) - before) as f64 / SPACE_ENTITIES as f64
}

fn report(cases: &[Case]) {
    println!(
        "facet_read class_tag_bytes={:.1} over={SPACE_ENTITIES}",
        class_tag_bytes()
    );
    println!(
        "facet_read budget rows={MAX_REQUEST_ROW_READS} occurrences={MAX_REQUEST_OCCURRENCES} \
         members={MAX_FACET_MEMBERS} deadline=none samples={SAMPLES}"
    );
    for case in cases {
        let mut times = Vec::with_capacity(SAMPLES);
        let mut last = None;
        for _ in 0..SAMPLES {
            let started = Instant::now();
            let read = black_box(read(&case.store, &case.key));
            times.push(started.elapsed());
            last = Some(read);
        }
        times.sort_unstable();
        let (view, rows_left) = last.expect("one sample");
        println!(
            "facet_read case={} p50_us={:.1} p99_us={:.1} max_us={:.1} listed={} total={} \
             truncation={:?} rows_spent={} stored_bytes={}",
            case.name,
            percentile(&times, 0.50).as_secs_f64() * 1e6,
            percentile(&times, 0.99).as_secs_f64() * 1e6,
            times[times.len() - 1].as_secs_f64() * 1e6,
            view.members().len(),
            view.total(),
            view.truncation(),
            MAX_REQUEST_ROW_READS - rows_left,
            case.store.bytes,
        );
    }
}

fn benches(cases: &[Case]) {
    let mut criterion = Criterion::default()
        .sample_size(50)
        .warm_up_time(Duration::from_millis(500))
        .measurement_time(Duration::from_secs(3))
        .configure_from_args();
    bench(&mut criterion, cases);
}

fn main() {
    let cases = cases();
    benches(&cases);
    report(&cases);
    Criterion::default().configure_from_args().final_summary();
}

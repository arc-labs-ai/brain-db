//! A memory forgotten for good leaves the cells, edge groups, entity kinds
//! and spellings its derivation entered exactly as if it had never been
//! written, whatever order its derivation and the others committed in.

use brain_core::derivation_order::OriginKey;
use brain_core::nodes::assertion::Modality;
use brain_core::{
    Cardinality, Entity, EntityId, EntityKind, EntityType, ExtractorId, MemoryKind, NamespaceId,
    Polarity, PredicateId, Relation, RelationId, RelationTypeId, SessionId, SourceGroup, Statement,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use proptest::prelude::*;
use redb::ReadableTable;

use super::*;
use crate::entity::ops::{
    entity_identity_get, entity_mention_record_ordered, entity_put_named,
    entity_record_kind_evidence, entity_rendered_name, normalize_name, MentionOrder, MentionWrite,
};
use crate::relation::ops::relation_create_ordered;
use crate::relation::types::relation_type_intern;
use crate::relation::{RelationOrder, EDGE_LOG_TABLE};
use crate::schema::predicate::predicate_intern;
use crate::statement::evidence::pack_evidence_ids;
use crate::statement::{statement_create_ordered, CellOrder, CELL_LOG_TABLE};
use crate::tables::entity_mention::{fixture_entity_keys, MentionPayload, FIXTURE_SUBJECT};
use crate::tables::memory::{flags, memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use crate::tables::relation::{RelationAttribution, RELATION_METADATA_TABLE};
use crate::tables::scope::DeclScope;
use crate::tables::statement::OpenStatementRows;
use crate::MetadataDb;

const NOW: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;
const FORGOT_AT: u64 = NOW + 1_000;
/// The memory that names the fixture's entities, written after every write
/// of a case so its spellings sight last.
const NAMER: u64 = 99;

fn scope() -> RowScope {
    RowScope::from_bytes(7, [0xAB; 16])
}

fn memory(write: usize) -> MemoryId {
    MemoryId::pack(7, write as u64 + 1, 1)
}

fn origin(write: usize) -> OriginKey {
    OriginKey::new((write as u64 + 1) * 10).unwrap()
}

/// What one memory's derivation contributes: a claim in the subject's
/// single-valued cell, a relation from the subject, a kind for the subject
/// and a spelling of it.
#[derive(Clone, Debug)]
struct Write {
    claim: Statement,
    relation: Relation,
    to_second: bool,
    kind: &'static str,
    spelling: &'static str,
}

struct Store {
    _dir: tempfile::TempDir,
    db: MetadataDb,
}

/// The ids every store of one case shares.
struct Ids {
    subject: EntityId,
    targets: [EntityId; 2],
    predicate: PredicateId,
    relation_type: RelationTypeId,
}

fn ids() -> Ids {
    Ids {
        subject: EntityId::from_bytes([0x51; 16]),
        targets: [
            EntityId::from_bytes([0x52; 16]),
            EntityId::from_bytes([0x53; 16]),
        ],
        predicate: PredicateId::from(0),
        relation_type: RelationTypeId::from(0),
    }
}

/// A store holding `writes` memories, the subject and two targets, the
/// subject's single-valued predicate and a relation type relating many to
/// many, the same in every store a case opens.
fn store(writes: usize, subject_name: &str, target_names: [&str; 2]) -> (Store, Ids) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::test_support::open_fixture_store(
        dir.path().join("generation.redb"),
        scope().namespace_id,
    );
    let mut ids = ids();
    let wtxn = db.write_txn().unwrap();
    for write in (0..writes).map(memory).chain([MemoryId::pack(7, NAMER, 1)]) {
        let mut row = MemoryMetadata::new_active(
            write,
            NamespaceId::from(7),
            scope().space(),
            SessionId::DEFAULT,
            write.slot(),
            write.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0; 16],
            0.5,
            0,
            NOW,
        );
        row.encoded_at_lsn = write.slot() * 10;
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&write.to_be_bytes(), &row)
            .unwrap();
        memory_scope_index_put(
            &wtxn,
            scope().namespace_id,
            scope().space_id_bytes,
            write.to_be_bytes(),
        )
        .unwrap();
    }
    for (id, name) in std::iter::once((ids.subject, subject_name)).chain(
        ids.targets
            .iter()
            .copied()
            .zip(target_names.iter().copied()),
    ) {
        entity_put_named(
            &wtxn,
            &fixture_entity_keys(),
            scope(),
            &Entity::new_active(
                id,
                EntityType::PERSON_ID,
                name.into(),
                normalize_name(name),
                NOW + DAY,
            ),
            Some(FIXTURE_SUBJECT),
            SessionId::DEFAULT,
            MemoryId::pack(7, NAMER, 1),
            NOW + DAY,
        )
        .unwrap();
    }
    ids.predicate = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        "role",
        Some(StatementKind::Fact),
        2,
        1,
        "",
        true,
        NOW,
    )
    .unwrap();
    ids.relation_type = relation_type_intern(
        &wtxn,
        DeclScope::space("test", scope().space_id_bytes),
        "works_with",
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    (Store { _dir: dir, db }, ids)
}

fn claim(
    ids: &Ids,
    value: &str,
    tier: TrustTier,
    denied: bool,
    from_days: Option<u64>,
) -> Statement {
    let mut s = Statement::new_root(
        brain_core::StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(ids.subject),
        ids.predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        if denied {
            Polarity::Denied
        } else {
            Polarity::Affirmed
        },
        tier,
        WriterChannel::first_party(1),
        0.9,
        brain_core::EvidenceRef::default(),
        ExtractorId::from(0),
        NOW,
        1,
    );
    s.valid_from_unix_nanos = from_days.map(|days| NOW + days * DAY);
    s
}

fn relation(ids: &Ids, to_second: bool, planned: bool) -> Relation {
    let mut r = Relation::new_root(
        RelationId::new(),
        ids.relation_type,
        ids.subject,
        ids.targets[usize::from(to_second)],
        0.8,
        Vec::new(),
        ExtractorId::from(0),
        NOW,
        false,
    );
    if planned {
        r.modality = Modality::Planned;
    }
    r
}

/// Commit write `k`'s derivation.
fn apply(store: &Store, ids: &Ids, k: usize, write: &Write) {
    let at = NOW + k as u64 + 1;
    let wtxn = store.db.statement_write_txn().unwrap();
    let mut claim = write.claim.clone();
    claim.evidence = pack_evidence_ids(
        &wtxn,
        scope(),
        vec![memory(k)],
        SourceGroup::from_group_id(1),
        0.9,
        at,
        ExtractorId::from(0),
    )
    .unwrap();
    statement_create_ordered(
        &wtxn,
        scope(),
        SessionId::DEFAULT,
        &claim,
        CellOrder::Origin {
            claim: origin(k).claim(0),
            at_unix_nanos: at,
            citations: &[],
        },
    )
    .unwrap();
    let mut relation = write.relation.clone();
    relation.evidence = vec![memory(k)];
    relation.extracted_at_unix_nanos = at;
    let (landed, _) = relation_create_ordered(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::DEFAULT,
        &relation,
        RelationOrder::Origin {
            claim: origin(k).claim(1),
            at_unix_nanos: at,
        },
    )
    .unwrap();
    AssertionProjectionSource::new(scope(), memory(k))
        .record_relation(&wtxn, relation.id, landed)
        .unwrap();
    entity_record_kind_evidence(
        &wtxn,
        ids.subject,
        &EntityKind::new(write.kind).unwrap(),
        Some((origin(k), memory(k))),
    )
    .unwrap();
    entity_mention_record_ordered(
        &wtxn,
        &fixture_entity_keys(),
        ids.subject,
        &MentionWrite {
            subject: Some(FIXTURE_SUBJECT),
            session: SessionId::DEFAULT,
            memory_id: memory(k),
            recorded_at_unix_nanos: at,
            payload: MentionPayload::named(write.spelling),
        },
        MentionOrder::Origin {
            written_at_unix_nanos: NOW + k as u64,
            claim: origin(k).claim(0),
        },
    )
    .unwrap();
    wtxn.commit().unwrap();
}

/// Forget memory `k` for good.
fn forget(store: &Store, k: usize) -> SpaceForgetCascade {
    let wtxn = store.db.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = table
            .get(&memory(k).to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        row.flags &= !flags::ACTIVE;
        table.insert(&memory(k).to_be_bytes(), &row).unwrap();
    }
    wtxn.commit().unwrap();
    let wtxn = store.db.statement_write_txn().unwrap();
    let cascade = apply_space_forget_cascade(
        &wtxn,
        scope(),
        memory(k),
        SpaceForgetTransition::HardFromActive,
        FORGOT_AT,
        crate::cascade::ForgetGrace::DEFAULT,
    )
    .unwrap();
    wtxn.commit().unwrap();
    cascade
}

/// Where one logged claim or relation stands: evidence for another, or a
/// row of its own with every field a fold writes and the memories evidencing
/// it. A row is named by the claim it stands for, so a row a withdrawn claim
/// handed to its heir compares equal to the heir's own row.
#[derive(Debug, PartialEq)]
enum Standing {
    Folded([u8; 16]),
    Row(Vec<u64>, Vec<[u8; 16]>),
}

/// The cell, edge groups, kind and rendered name of the case's subject, each
/// logged claim named by its origin.
#[derive(Debug, PartialEq)]
struct Settled {
    cell: Vec<([u8; 16], Standing)>,
    contest: Option<Vec<[u8; 16]>>,
    edges: Vec<([u8; 16], Standing)>,
    kind: Option<String>,
    kind_evidence: Vec<(String, u32, u64)>,
    name: Option<(String, Vec<String>, u32, u64)>,
}

fn opt(v: Option<u64>) -> u64 {
    v.unwrap_or(u64::MAX)
}

fn claim_label(claim: [u8; 12]) -> [u8; 16] {
    let mut label = [0; 16];
    label[..12].copy_from_slice(&claim);
    label
}

/// Names each row id by the logged claim that stands as that row.
struct Labels(Vec<([u8; 16], [u8; 16])>);

impl Labels {
    fn of(&self, id: [u8; 16]) -> [u8; 16] {
        self.0
            .iter()
            .find(|(row, _)| *row == id)
            .map_or(id, |(_, label)| *label)
    }

    fn all(&self, ids: impl IntoIterator<Item = [u8; 16]>) -> Vec<[u8; 16]> {
        ids.into_iter().map(|id| self.of(id)).collect()
    }
}

fn settled(store: &Store, ids: &Ids) -> Settled {
    let rtxn = store.db.read_txn().unwrap();
    let statements = rtxn.open_statement_rows().unwrap();
    let logged: Vec<_> = rtxn
        .open_table(CELL_LOG_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, value) = entry.unwrap();
            (claim_label(key.value().4), value.value())
        })
        .collect();
    let labels = Labels(
        logged
            .iter()
            .filter(|(_, l)| l.folded_into_bytes.is_none())
            .map(|(label, l)| (l.entered.statement_id_bytes, *label))
            .collect(),
    );
    let mut cell = Vec::new();
    for (label, logged) in &logged {
        let id = logged.entered.statement_id_bytes;
        let standing = match logged.folded_into_bytes {
            Some(into) => Standing::Folded(labels.of(into)),
            None => {
                let m = statements.get(&id).unwrap().expect("a logged row").value();
                assert!(!m.is_tombstoned(), "a logged claim's row is live");
                let mut evidence: Vec<[u8; 16]> = m
                    .evidence_inline
                    .iter()
                    .map(|e| e.memory_id_bytes)
                    .collect();
                evidence.sort_unstable();
                Standing::Row(
                    vec![
                        u64::from(m.currency),
                        u64::from(m.version),
                        opt(m.valid_to_unix_nanos),
                        m.state_since_unix_nanos,
                        opt(m.record_invalidated_at_unix_nanos),
                        u64::from(m.confidence.to_bits()),
                    ],
                    labels
                        .all(
                            [m.chain_root_bytes]
                                .into_iter()
                                .chain(m.superseded_by_bytes)
                                .chain(m.supersedes_bytes),
                        )
                        .into_iter()
                        .chain(evidence)
                        .collect(),
                )
            }
        };
        cell.push((*label, standing));
    }
    let contest = rtxn
        .open_table(crate::tables::contradiction::STATEMENT_CONTRADICTION_AUDIT_TABLE)
        .ok()
        .and_then(|t| {
            t.get(&crate::tables::contradiction::contest_index_key(
                scope(),
                ids.subject,
                ids.predicate,
            ))
            .unwrap()
            .map(|g| {
                let mut members = labels.all(g.value().contradicting_statement_ids);
                members.sort_unstable();
                members
            })
        });
    let relations = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let logged: Vec<_> = rtxn
        .open_table(EDGE_LOG_TABLE)
        .unwrap()
        .iter()
        .unwrap()
        .map(|entry| {
            let (key, value) = entry.unwrap();
            let key = key.value();
            (claim_label(key.5), key.6, value.value())
        })
        .collect();
    let labels = Labels(
        logged
            .iter()
            .filter(|(_, _, l)| l.folded_into_bytes.is_none())
            .map(|(label, id, _)| (*id, *label))
            .collect(),
    );
    let mut edges = Vec::new();
    for (label, id, logged) in &logged {
        let standing = match logged.folded_into_bytes {
            Some(into) => Standing::Folded(labels.of(into)),
            None => {
                let m = relations.get(id).unwrap().expect("a logged row").value();
                assert!(!m.is_tombstoned(), "a logged relation's row is live");
                let mut evidence = m.evidence_inline.clone();
                evidence.sort_unstable();
                Standing::Row(
                    vec![
                        u64::from(m.is_current),
                        u64::from(m.version),
                        opt(m.valid_to_unix_nanos),
                    ],
                    labels
                        .all(
                            [m.chain_root_bytes]
                                .into_iter()
                                .chain(m.superseded_by_bytes)
                                .chain(m.supersedes_bytes),
                        )
                        .into_iter()
                        .chain(evidence)
                        .collect(),
                )
            }
        };
        edges.push((*label, standing));
    }
    let row = entity_identity_get(&rtxn, ids.subject).unwrap().unwrap();
    let mut kind_evidence: Vec<(String, u32, u64)> = row
        .kind_evidence()
        .iter()
        .map(|e| (e.kind.clone(), e.memories, e.first_origin))
        .collect();
    kind_evidence.sort();
    let name = entity_rendered_name(&rtxn, &fixture_entity_keys(), ids.subject)
        .unwrap()
        .map(|name| {
            (
                name.canonical_name,
                name.aliases,
                name.mention_count,
                name.first_recorded_at_unix_nanos,
            )
        });
    Settled {
        cell,
        contest,
        edges,
        kind: row.kind.clone(),
        kind_evidence,
        name,
    }
}

/// Commit `writes` in `order` (indexes into `writes`), then forget each of
/// `forgotten` for good, and settle the subject.
fn settle(
    writes: &[Write],
    order: &[usize],
    forgotten: &[usize],
    names: (&str, [&str; 2]),
) -> (Store, Settled) {
    let (store, ids) = store(writes.len(), names.0, names.1);
    for &k in order {
        apply(&store, &ids, k, &writes[k]);
    }
    for &k in forgotten {
        forget(&store, k);
    }
    let state = settled(&store, &ids);
    (store, state)
}

/// Write `writes` with `absent` never written, in origin order.
fn never_written(writes: &[Write], absent: usize, names: (&str, [&str; 2])) -> Settled {
    let order: Vec<usize> = (0..writes.len()).filter(|&k| k != absent).collect();
    settle(writes, &order, &[], names).1
}

const NAMES: (&str, [&str; 2]) = ("Placeholder Subject", ["Placeholder A", "Placeholder B"]);

fn arb_write() -> impl Strategy<Value = Write> {
    (
        prop::sample::select(vec!["payments", "engineering"]),
        prop::sample::select(vec![
            TrustTier::Observed,
            TrustTier::Asserted,
            TrustTier::Curated,
        ]),
        prop::bool::weighted(0.2),
        prop::option::of(0u64..3),
        prop::bool::ANY,
        prop::bool::weighted(0.3),
        prop::sample::select(vec!["person", "organization"]),
        prop::sample::select(vec!["Ada", "Ada L.", "Lovelace"]),
    )
        .prop_map(
            |(value, tier, denied, from, to_second, planned, kind, spelling)| {
                let ids = ids();
                Write {
                    claim: claim(&ids, value, tier, denied, from),
                    relation: relation(&ids, to_second, planned),
                    to_second,
                    kind,
                    spelling,
                }
            },
        )
}

/// The predicate and relation type a fresh store interns, which every
/// store of a case shares.
fn interned() -> (PredicateId, RelationTypeId) {
    let (_store, ids) = store(0, NAMES.0, NAMES.1);
    (ids.predicate, ids.relation_type)
}

fn with_interned(mut writes: Vec<Write>) -> Vec<Write> {
    let (predicate, relation_type) = interned();
    for write in &mut writes {
        write.claim.predicate = predicate;
        write.relation.relation_type = relation_type;
        debug_assert_eq!(
            write.relation.to_entity,
            ids().targets[usize::from(write.to_second)]
        );
    }
    writes
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]

    #[test]
    fn forgetting_a_write_in_any_commit_order_equals_never_writing_it(
        (writes, order, gone) in prop::collection::vec(arb_write(), 3..=3)
            .prop_flat_map(|writes| {
                (Just(writes), Just(vec![0usize, 1, 2]).prop_shuffle(), 0usize..3)
            })
    ) {
        let writes = with_interned(writes);
        let expected = never_written(&writes, gone, NAMES);
        let (_store, forgot) = settle(&writes, &order, &[gone], NAMES);
        prop_assert_eq!(forgot, expected, "arrival order {:?}, forgot write {}", order, gone);
    }
}

/// One write about the subject: its claim's value, tier and start day,
/// whether its relation reaches the second target, its kind and spelling.
type WriteRow = (
    &'static str,
    TrustTier,
    Option<u64>,
    bool,
    &'static str,
    &'static str,
);

/// Writes about one subject, in origin order.
fn writes(rows: &[WriteRow]) -> Vec<Write> {
    let ids = ids();
    with_interned(
        rows.iter()
            .map(|&(value, tier, from, to_second, kind, spelling)| Write {
                claim: claim(&ids, value, tier, false, from),
                relation: relation(&ids, to_second, false),
                to_second,
                kind,
                spelling,
            })
            .collect(),
    )
}

#[test]
fn forgetting_a_later_dosage_restores_the_dosage_it_replaced() {
    let names = ("Patient 4471", ["Metformin", "Lisinopril"]);
    let doses = writes(&[
        (
            "500 mg twice daily",
            TrustTier::Observed,
            None,
            false,
            "patient",
            "Patient 4471",
        ),
        (
            "850 mg twice daily",
            TrustTier::Asserted,
            Some(1),
            false,
            "patient",
            "Pt. 4471",
        ),
    ]);
    let (store, forgot) = settle(&doses, &[1, 0], &[1], names);
    assert_eq!(forgot, never_written(&doses, 1, names));
    assert_eq!(
        forgot.cell.len(),
        1,
        "the forgotten write leaves the cell log"
    );
    assert_eq!(
        forgot.cell[0].0,
        claim_label(origin(0).claim(0).to_be_bytes())
    );
    let rtxn = store.db.read_txn().unwrap();
    let row = rtxn
        .open_statement_rows()
        .unwrap()
        .get(&doses[0].claim.id.to_bytes())
        .unwrap()
        .unwrap()
        .value();
    assert!(row.is_current(), "the earlier dosage is current again");
    assert_eq!(row.valid_to_unix_nanos, None, "and open-ended");
    assert_eq!(row.superseded_by_bytes, None);
    let replaced = rtxn
        .open_statement_rows()
        .unwrap()
        .get(&doses[1].claim.id.to_bytes())
        .unwrap()
        .unwrap()
        .value();
    assert!(replaced.is_tombstoned(), "the forgotten dosage is retired");
}

#[test]
fn forgetting_the_first_witness_of_a_dependency_hands_it_to_the_next() {
    let names = ("checkout-service", ["payments-api", "ledger-db"]);
    let witnesses = writes(&[
        (
            "tier-1",
            TrustTier::Observed,
            None,
            false,
            "service",
            "checkout",
        ),
        (
            "tier-1",
            TrustTier::Observed,
            None,
            false,
            "service",
            "checkout-svc",
        ),
        (
            "tier-1",
            TrustTier::Observed,
            None,
            false,
            "component",
            "checkout-svc",
        ),
    ]);
    let (store, forgot) = settle(&witnesses, &[0, 2, 1], &[0], names);
    assert_eq!(forgot, never_written(&witnesses, 0, names));
    let first = witnesses[0].relation.id;
    let rtxn = store.db.read_txn().unwrap();
    let relations = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let kept = relations.get(&first.to_bytes()).unwrap().unwrap().value();
    assert!(
        kept.is_current(),
        "the dependency keeps its relation, now the next witness's"
    );
    let mut evidence = kept.evidence_inline.clone();
    evidence.sort_unstable();
    let mut want = vec![memory(1).to_be_bytes(), memory(2).to_be_bytes()];
    want.sort_unstable();
    assert_eq!(evidence, want, "it carries only the remaining witnesses");
    assert!(
        relations
            .get(&witnesses[1].relation.id.to_bytes())
            .unwrap()
            .is_none(),
        "the next witness takes the row rather than opening one"
    );
    let second = claim_label(origin(1).claim(1).to_be_bytes());
    let third = claim_label(origin(2).claim(1).to_be_bytes());
    assert!(
        forgot
            .edges
            .iter()
            .any(|(claim, s)| *claim == third && *s == Standing::Folded(second)),
        "the third witness folds into the second"
    );
    assert_eq!(
        forgot.name.as_ref().map(|name| name.0.as_str()),
        Some("checkout-svc"),
        "the earliest remaining spelling names the service"
    );
    assert_eq!(forgot.kind.as_deref(), Some("service"));
}

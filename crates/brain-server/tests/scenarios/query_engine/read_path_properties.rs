use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

use brain_core::{EntityId, MemoryId, NamespaceId, StatementId, StatementObject};
use brain_metadata::query_access::{ReadAdmission, ReadWork, ScopedRead};
use brain_metadata::space_stats::{
    ObservedPrefixCount, PrefixCount, PrefixPublication, PrefixReader,
};
use brain_metadata::{RecordStamp, VersionRead, VersionRow};
use brain_planner::executor::{
    execute_read_page, PageAccessError, PageBinding, PageIncomplete, PageOutcome, PageRequest,
    QueryDeadline, RecallReadPolicy, RequiredCoverage, ResidentRecallRead,
};
use brain_planner::plan::recall::{RequiredIntent, RequiredProjection};
use brain_planner::query::{
    execute_required_rows, AdmittedRow, AggregateExpr, ApproximateCoverage, Approximation,
    BranchFrontier, BranchId, IncompleteCause, JoinKey, JoinKind, OperatorBudget, PhysicalRowPlan,
    PinnedRowStats, PullError, PulledRow, QueryFault, QueryScope, QueryStop, ReadDeclaration,
    ReadDomain, ReadOutcome, ReadRequest, ReadStatus, RequiredBranch, RequiredRowSource,
    RowAccessCatalog, RowAccessKey, RowConsumption, RowOperator, RowPlan, RowPull, RowSource,
    Scalar, ScopedCandidate, ScopedProjection, ScopedRowSource, ScopedSeek, Var, Witness,
    WorkBudget,
};
use brain_planner::query::{
    ExpansionAccess, IncompleteReason, JoinAccess, ReadSource, RowAccessBounds, RowStatistics,
    RowStrategy, SeekConstraint,
};
use brain_protocol::ops::memory::{
    EventOperandWire, EventOperatorWire, EventProjectionWire, EventResultWire,
};
use brain_protocol::{
    CheckedAnswerWire, CheckedStopWire, CheckedValueWire, ClaimCurrencyWire, ClaimStateWire,
    ClaimValueWire as NativeClaimValue, EvidenceRefWire, RecallRequest, RecallResponseFrame,
    RequestBody, ResolvedCell, ResponseBody, StatementObjectWire, WantWire,
};
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};

use super::generated::{cases, hops, pin, Case, EntityKind, DEPTH, PREDICATE, SCOPE};
use super::reference::{
    Answer, Binding, Entry, Fact, Hop, Id, Key, Log, Publication, TimeAxis, TimeFilter, Times,
    Value, Write,
};
use super::{
    ascending, entity, key, lower, now, pinned, source, Composition, Grant, Kind, Lab, Memory,
    Role, Setup, Walk, CLAIMS, COUNT, END, ENTITY, EXACT, FROM, MAX, MIN, OBJECT, SEED, SPACE,
    SUBJECT, TO,
};
use crate::harness::reads::{is_named, recall_request};

#[test]
fn read_path_reference_preserves_versions_witnesses_and_page_order() {
    let mut log = Log::default();
    let fact = |id, subject, object, times| Fact {
        id,
        subject,
        object,
        times,
        predicate: PREDICATE,
        affirmative: true,
        asserted: true,
    };
    let mut version = 0;
    let mut write = |log: &mut Log, scope, at, operation| {
        version += 1;
        log.record(Entry {
            scope,
            version,
            publication: at,
            write: operation,
        });
        version
    };
    let committed = Publication::Committed;
    for entity in 0..=3 {
        write(&mut log, SCOPE, committed(1), Write::Entity(entity));
    }
    for (entity, spelling) in [(0, "Éru"), (0, "E\u{301}RU"), (3, "Éru")] {
        write(
            &mut log,
            SCOPE,
            committed(1),
            Write::Alias {
                entity,
                spelling: spelling.into(),
            },
        );
    }
    for (id, said) in [(10, Some(-3)), (11, None), (12, Some(7))] {
        write(&mut log, SCOPE, committed(2), Write::Memory { id, said });
    }
    let times = Times {
        asserted: Some(5),
        event: Some(9),
        valid_from: Some(2),
        valid_until: Some(8),
        ..Times::default()
    };
    let first = write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Fact(fact(1, 0, Value::Entity(1), times)),
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Source {
            fact: 1,
            memory: 10,
        },
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Source {
            fact: 1,
            memory: 11,
        },
    );
    write(
        &mut log,
        SCOPE + 1,
        committed(3),
        Write::Memory { id: 13, said: None },
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Source {
            fact: 1,
            memory: 13,
        },
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Fact(fact(2, 1, Value::Integer(-7), times)),
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Source {
            fact: 2,
            memory: 12,
        },
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Fact(fact(3, 1, Value::Entity(0), times)),
    );
    write(
        &mut log,
        SCOPE,
        committed(3),
        Write::Source {
            fact: 3,
            memory: 10,
        },
    );

    let before = super::reference::Pin { valid: 2, ..pin(3) };
    assert!(matches!(
        log.view(before).unwrap().bind(&["Éru", "E\u{301}RU"]),
        Binding::Ambiguous(_)
    ));
    let initial = log.answers(before, 0, &[hops(2, false)]).unwrap();
    assert_eq!(initial.rows().len(), 1);
    assert_eq!(initial.rows()[0].value, Value::Integer(-7));
    assert_eq!(
        initial.rows()[0]
            .proof
            .iter()
            .map(|p| (p.occurrence, p.fact, p.source))
            .collect::<Vec<_>>(),
        [(1, 1, 10), (1, 1, 11), (2, 2, 12)]
    );
    assert_eq!(initial.rows()[0].proof[0].fact_version, first);
    assert_eq!(initial.rows()[0].proof[0].source_version, 8);
    assert!(log
        .answers(
            super::reference::Pin { valid: 8, ..before },
            0,
            &[hops(1, false)]
        )
        .unwrap()
        .rows()
        .is_empty());
    assert!(log
        .answers(
            super::reference::Pin {
                record: 2,
                ..before
            },
            0,
            &[hops(1, false)]
        )
        .unwrap()
        .rows()
        .is_empty());

    for (axis, start, end, count) in [
        (TimeAxis::Asserted, 5, 6, 2),
        (TimeAxis::Said, -3, -2, 1),
        (TimeAxis::Event, 9, 10, 2),
        (TimeAxis::Event, 5, 9, 0),
        (TimeAxis::Valid, 7, 8, 2),
    ] {
        let temporal = vec![Hop {
            predicate: Some(PREDICATE),
            reverse: false,
            time: Some(TimeFilter { axis, start, end }),
        }];
        assert_eq!(
            log.answers(before, 0, &[temporal])
                .unwrap()
                .rows()
                .iter()
                .map(|row| row.proof.len())
                .sum::<usize>(),
            count
        );
    }

    write(
        &mut log,
        SCOPE,
        committed(4),
        Write::Redirect { from: 3, to: 0 },
    );
    let corrected = write(
        &mut log,
        SCOPE,
        committed(4),
        Write::Fact(fact(1, 0, Value::Text("é".into()), times)),
    );
    write(
        &mut log,
        SCOPE,
        committed(4),
        Write::Fact(fact(4, 0, Value::Null, times)),
    );
    write(
        &mut log,
        SCOPE,
        committed(4),
        Write::Source {
            fact: 4,
            memory: 12,
        },
    );
    write(&mut log, SCOPE, Publication::Pending(9), Write::Retract(4));
    write(&mut log, SCOPE, Publication::Aborted, Write::Retract(1));
    write(
        &mut log,
        SCOPE,
        committed(5),
        Write::Custody {
            memory: 10,
            admitted: false,
        },
    );
    let after = super::reference::Pin {
        record: 4,
        ..before
    };
    assert_eq!(
        log.view(after).unwrap().bind(&["E\u{301}RU", "Éru"]),
        Binding::Unique(0)
    );
    assert_eq!(log.view(after).unwrap().bind(&["∅"]), Binding::Missing);
    let current = log.answers(after, 3, &[hops(1, false)]).unwrap();
    assert_eq!(current.members().len(), 2);
    let first_page = current.page(None, 1);
    assert_eq!(first_page[0].value, Value::Text("é".into()));
    assert_eq!(first_page[0].proof[0].fact_version, corrected);
    assert_eq!(first_page[0].proof[0].source, 11);
    assert_eq!(
        current.page(first_page.last().copied(), 1)[0].value,
        Value::Null
    );
    let pending = super::reference::Pin {
        pending: Some(9),
        ..after
    };
    assert_eq!(
        log.answers(pending, 0, &[hops(1, false)]).unwrap().rows(),
        std::slice::from_ref(first_page[0])
    );
    write(&mut log, SCOPE, committed(6), Write::Floor(4));
    assert!(log.answers(before, 0, &[hops(1, false)]).is_none());

    for case in cases() {
        let (forward, reverse) = permutation_truth(&case);
        assert_eq!(forward, reverse, "seed {}", case.seed);
    }

    // Three-bit seed and skew ranges shrink to the minimal conflicting topology.
    let replay = [0x5d; 32];
    let mut runner = TestRunner::new_with_rng(
        Config {
            failure_persistence: None,
            ..Config::default()
        },
        TestRng::from_seed(RngAlgorithm::ChaCha, &replay),
    );
    runner
        .run(&(0..8u32, 0..8u32, 0..8u32), |(seed, noise, skew)| {
            let case = Case {
                seed,
                alphabet: "Éru".into(),
                topology: super::generated::Topology::Mixed,
                kinds: vec![EntityKind::Organization],
                noise,
                skew,
            };
            let (forward, reverse) = permutation_truth(&case);
            proptest::prop_assert_eq!(forward, reverse);
            Ok(())
        })
        .unwrap();
}

type LogicalRow = (Value, Vec<(Id, Id)>);

fn permutation_truth(case: &Case) -> (Vec<LogicalRow>, Vec<LogicalRow>) {
    let members = |reversed| {
        let (log, at) = case.ledger(reversed);
        log.answers(pin(at), 0, &[hops(DEPTH, false)])
            .unwrap()
            .rows()
            .iter()
            .map(|row| {
                (
                    row.value.clone(),
                    row.proof
                        .iter()
                        .map(|proof| (proof.fact, proof.source))
                        .collect(),
                )
            })
            .collect()
    };
    (members(false), members(true))
}

fn kind(case: &Case, vertex: Id) -> Kind {
    match case.kind(vertex) {
        EntityKind::Person => Kind::Person,
        EntityKind::Organization => Kind::Organization,
        EntityKind::Place => Kind::Place,
        EntityKind::Thing => Kind::Thing,
    }
}

/// Whether the path edge is stored evidence of the generated fact `fact`:
/// its claim, or the relation a binary fact stores between its subject and
/// object.
fn proves(fixture: &Fixture, fact: Id, edge: &brain_protocol::ops::memory::PathEdgeWire) -> bool {
    use brain_protocol::ops::memory::{PathDirectionWire, PathEdgeEvidenceWire};
    match &edge.evidence {
        PathEdgeEvidenceWire::Claim { statement_id } => fixture.claims[&fact].0 == *statement_id,
        PathEdgeEvidenceWire::AssertionRelation(_) => {
            let NativeClaimValue::Entity { entity: to, .. } = &edge.to else {
                return false;
            };
            let (subject, object) = fixture.endpoints[&fact];
            let stored = match edge.direction {
                PathDirectionWire::Forward => (edge.from.id, to.id),
                PathDirectionWire::Backward => (to.id, edge.from.id),
            };
            stored == (subject, object)
        }
    }
}

struct Fixture {
    case: Case,
    log: Log,
    head: u64,
    namespace: NamespaceId,
    entities: BTreeMap<Id, Key>,
    claims: BTreeMap<Id, (Key, String)>,
    /// Each generated fact's subject and object entities.
    endpoints: BTreeMap<Id, (Key, Key)>,
    sources: BTreeMap<Id, u128>,
    cutoff: u64,
}

impl Fixture {
    async fn write(lab: &mut Lab, case: Case, reverse_writes: bool) -> Self {
        let (log, head) = case.ledger(reverse_writes);
        let edges = case.edges(reverse_writes);
        let mut sources = BTreeMap::new();
        for edge in &edges {
            let from = case.name(edge.from);
            let to = case.name(edge.to);
            let predicate = case.predicate(edge.predicate);
            let clause = format!("{from} {predicate} {to}");
            let from_kind = kind(&case, edge.from);
            let to_kind = kind(&case, edge.to);
            let fact = crate::harness::Fact::new(&clause, &predicate, &predicate)
                .subject(Role::named(&from, from_kind))
                .object(Role::named(&to, to_kind));
            let composition = Composition::new()
                .name(&from, from_kind)
                .name(&to, to_kind)
                .fact(fact);
            let memory = Memory::new(format!("{clause}. Source {}.", edge.id));
            let written = lab.write(&memory, &composition).await.settled();
            sources.insert(edge.id, written.memory);
        }
        let namespace = match sources.values().next() {
            Some(&memory) => MemoryId::from_raw(memory).namespace(),
            None => {
                let memory = Memory::new(format!("{}.", case.name(0)));
                let written = lab.write(&memory, &Composition::new()).await.settled();
                MemoryId::from_raw(written.memory).namespace()
            }
        };
        let allowed_vertices: BTreeSet<_> =
            edges.iter().flat_map(|edge| [edge.from, edge.to]).collect();
        let stored_entities = lab.entities().await;
        let entities: BTreeMap<_, _> = allowed_vertices
            .into_iter()
            .map(|id| {
                let name = case.name(id);
                let matching: Vec<_> = stored_entities
                    .iter()
                    .filter(|entity| is_named(entity, &name))
                    .collect();
                assert_eq!(matching.len(), 1, "storage: {name}");
                (id, matching[0].entity_id)
            })
            .collect();
        let endpoints = edges
            .iter()
            .map(|edge| (edge.id, (entities[&edge.from], entities[&edge.to])))
            .collect();
        let statements = lab.statements().await;
        let claims = edges.into_iter().map(|edge| {
            let matches: Vec<_> = statements.iter().filter(|claim|
                claim.subject == entities[&edge.from]
                && claim.object == StatementObjectWire::EntityRef(entities[&edge.to])
                && matches!(&claim.evidence, EvidenceRefWire::Inline(ids) if ids.contains(&sources[&edge.id].to_be_bytes()))
            ).collect();
            assert_eq!(matches.len(), 1, "storage: seed {} edge {edge:?}", case.seed);
            (edge.id, (matches[0].statement_id, matches[0].predicate.clone()))
        }).collect();
        Self {
            case,
            log,
            head,
            namespace,
            entities,
            claims,
            endpoints,
            sources,
            cutoff: now(),
        }
    }

    fn walk(&self, depth: usize, reverse: bool, bound: bool) -> Walk {
        let (start, end) = if reverse {
            (DEPTH as Id, 0)
        } else {
            (0, DEPTH as Id)
        };
        Walk {
            seed: self.entities.get(&start).copied().unwrap_or_default(),
            target: bound.then(|| self.entities.get(&end).copied().unwrap_or_default()),
            reverse,
            depth,
        }
    }

    fn truth(&self, depth: usize, reverse: bool, bound: bool) -> Vec<Answer> {
        let (start, end) = if reverse {
            (DEPTH as Id, 0)
        } else {
            (0, DEPTH as Id)
        };
        self.log
            .answers(pin(self.head), start, &[hops(depth, reverse)])
            .unwrap()
            .rows()
            .iter()
            .filter(|row| !bound || row.value == Value::Entity(end))
            .cloned()
            .collect()
    }
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct StoredProof {
    occurrence: u32,
    claim: Key,
    claim_stamp: RecordStamp,
    source: Key,
    source_stamp: RecordStamp,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct StoredAnswer {
    value: Key,
    proof: Vec<StoredProof>,
}

fn stamp(read: &VersionRead<'_>, row: VersionRow) -> RecordStamp {
    read.image(row)
        .unwrap()
        .expect("write receipt has a primary version")
        .header()
        .id()
        .recorded_from()
}

impl Fixture {
    fn receipts(&self, seek: &ScopedSeek<'_>, expected: &[Answer]) -> Vec<StoredAnswer> {
        // Receipt lookup is by exact write ID. Membership and witness ordering come from the log.
        let read = VersionRead::open(
            seek.read().transaction(),
            seek.read().scope(),
            Some(self.cutoff),
        )
        .unwrap();
        let mut rows: Vec<_> = expected
            .iter()
            .map(|answer| {
                let Value::Entity(endpoint) = answer.value else {
                    panic!("expected an entity terminal")
                };
                StoredAnswer {
                    value: self.entities[&endpoint],
                    proof: answer
                        .proof
                        .iter()
                        .map(|proof| {
                            let claim = self.claims[&proof.fact].0;
                            let source = MemoryId::from_raw(self.sources[&proof.source]);
                            StoredProof {
                                occurrence: 1,
                                claim,
                                claim_stamp: stamp(
                                    &read,
                                    VersionRow::Statement(StatementId::from_bytes(claim)),
                                ),
                                source: source.to_be_bytes(),
                                source_stamp: stamp(&read, VersionRow::Memory(source)),
                            }
                        })
                        .collect(),
                }
            })
            .collect();
        rows.sort();
        rows
    }
}

fn observed(
    row: &PulledRow,
    scope: QueryScope,
    slot: usize,
    budget: &mut WorkBudget,
) -> Result<StoredAnswer, PullError> {
    let mut answer = StoredAnswer {
        value: key(&row.row().values()[slot]),
        proof: Vec::new(),
    };
    row.visit_required_proof(budget, |witness, _| {
        let claim = witness.row();
        assert_eq!(claim.scope, scope, "admission/join: witness scope");
        if let Some(source) = witness.source() {
            assert_eq!(source.scope, scope, "admission/join: source scope");
            answer.proof.push(StoredProof {
                occurrence: witness.occurrence().0,
                claim: claim.id,
                claim_stamp: claim.recorded_from,
                source: source.id,
                source_stamp: source.recorded_from,
            });
        }
        Ok(())
    })?;
    Ok(answer)
}

fn open_budget(grant: Grant) -> Result<WorkBudget, QueryStop> {
    WorkBudget::new(
        grant.rows,
        grant.work,
        grant.bytes,
        QueryDeadline::new(Instant::now() + grant.within, Arc::default()),
    )
}

fn budget(grant: Grant) -> WorkBudget {
    open_budget(grant).unwrap()
}

fn access_catalog<'a>(
    seek: &'a ScopedSeek<'_>,
    counts: Option<&'a PrefixReader<'a>>,
) -> RowAccessCatalog<'a> {
    let coordinates = seek.read().coordinates();
    let scope = seek.scope();
    let publication = PrefixPublication {
        selected: coordinates.record(),
        applied: coordinates.applied(),
    };
    let mut catalog =
        RowAccessCatalog::new(scope, seek.read().scope(), publication, counts).unwrap();
    let entity = source("entity", 0, &[SEED], Some(SEED));
    let claims = source(CLAIMS, 1, &[FROM, TO], None);
    for logical in [&entity, &claims] {
        catalog.enroll_logical_source(logical);
    }
    for (access, row_key) in [
        (entity, RowAccessKey::Entity(SEED)),
        (claims, RowAccessKey::Claims),
        (
            source(SUBJECT, 1, &[FROM, TO], Some(FROM)),
            RowAccessKey::RawEndpoint {
                end: brain_metadata::query_access::ClaimEnd::Subject,
                entity: FROM,
                predicate: None,
            },
        ),
        (
            source(OBJECT, 1, &[FROM, TO], Some(TO)),
            RowAccessKey::RawEndpoint {
                end: brain_metadata::query_access::ClaimEnd::Object,
                entity: TO,
                predicate: None,
            },
        ),
    ] {
        catalog.enroll(access, row_key).unwrap();
    }
    catalog
}

fn project(
    candidate: ScopedCandidate<'_>,
    output: &mut ScopedProjection<'_, '_>,
    _: &mut WorkBudget,
) -> Result<bool, PullError> {
    match candidate.row() {
        AdmittedRow::Entity(row) => output.push(&entity(row.canonical().key().id().to_bytes()))?,
        AdmittedRow::Claim(row) => {
            let (Some(from), StatementObject::Entity(to)) =
                (row.subject().as_entity(), row.object())
            else {
                return Ok(false);
            };
            output.push(&entity(from.to_bytes()))?;
            output.push(&entity(to.to_bytes()))?;
        }
    }
    Ok(true)
}

fn scoped<'a>(
    seek: &'a ScopedSeek<'_>,
    catalog: &'a RowAccessCatalog<'a>,
) -> impl RequiredRowSource + 'a {
    ScopedRowSource::checked(seek.scope(), seek.read(), catalog, project, &|_| {}).unwrap()
}

fn declare(domain: ReadDomain, plans: &[&PhysicalRowPlan]) -> ReadDeclaration {
    ReadDeclaration::new(
        domain,
        plans
            .iter()
            .enumerate()
            .map(|(id, plan)| RequiredBranch::new(id_for(id), plan.contract().occurrences().into()))
            .collect(),
    )
}

fn id_for(id: usize) -> BranchId {
    BranchId(u32::try_from(id).unwrap())
}

fn exact(outcome: &ReadOutcome, expected: usize) {
    let ReadStatus::ExhaustedExact(certificate) = outcome.status() else {
        panic!("access/admission: required read did not exhaust: {outcome:?}");
    };
    assert_eq!(certificate.exhausted_rows(), expected as u64);
    assert_eq!(
        certificate.covered_branches().len(),
        outcome.exhausted_branches().len()
    );
    assert!(outcome.outstanding().is_none());
}

fn paths(
    seek: &ScopedSeek<'_>,
    catalog: &RowAccessCatalog<'_>,
    plans: &[&PhysicalRowPlan],
) -> Vec<StoredAnswer> {
    let mut work = budget(EXACT);
    let mut actual = Vec::new();
    let outcome = execute_required_rows(
        declare(ReadDomain::scoped(seek.scope(), seek.read()), plans),
        &mut work,
        |_| Ok(scoped(seek, catalog)),
        |branch, _| Ok(plans[branch.0 as usize]),
        |_, row, budget| {
            actual.push(observed(&row, seek.scope(), 1, budget)?);
            Ok(RowConsumption::Continue)
        },
    );
    exact(&outcome, actual.len());
    actual.sort();
    actual
}

fn aggregate(scope: QueryScope, input: RowPlan) -> RowPlan {
    let unique = RowPlan::new(scope, RowOperator::Distinct(Box::new([END])), vec![input]).unwrap();
    RowPlan::new(
        scope,
        RowOperator::Aggregate {
            group: Box::new([]),
            values: Box::new([
                (COUNT, AggregateExpr::Count { value: None }),
                (MIN, AggregateExpr::Min(END)),
                (MAX, AggregateExpr::Max(END)),
            ]),
        },
        vec![unique],
    )
    .unwrap()
}

fn assert_aggregate(
    seek: &ScopedSeek<'_>,
    catalog: &RowAccessCatalog<'_>,
    logical: RowPlan,
    expected: &[StoredAnswer],
) {
    let plan = lower(&aggregate(seek.scope(), logical), None);
    let mut budget = budget(EXACT);
    let mut rows = Vec::new();
    let outcome = execute_required_rows(
        declare(ReadDomain::scoped(seek.scope(), seek.read()), &[&plan]),
        &mut budget,
        |_| Ok(scoped(seek, catalog)),
        |_, _| Ok(plan.as_ref()),
        |_, row, _| {
            rows.push(row.row().values().to_vec());
            Ok(RowConsumption::Continue)
        },
    );
    exact(&outcome, 1);
    let members: BTreeSet<_> = expected.iter().map(|row| row.value).collect();
    let endpoint = |value: Option<&Key>| value.copied().map_or(Scalar::Null(ENTITY), entity);
    assert_eq!(
        rows,
        [vec![
            Scalar::Unsigned(members.len() as u64),
            endpoint(members.first()),
            endpoint(members.last())
        ]],
        "rank/page: distinct aggregate"
    );
}

fn joined(scope: QueryScope, input: RowPlan, ordered: bool) -> RowPlan {
    let left = if ordered {
        RowPlan::new(
            scope,
            RowOperator::Order(Box::new([ascending(END)])),
            vec![input],
        )
        .unwrap()
    } else {
        input
    };
    let r_from = Var(11);
    let r_to = Var(12);
    let base = source("join claims", 2, &[r_from, r_to], None);
    let right = RowPlan::new(scope, RowOperator::Scan(base), vec![]).unwrap();
    let right = if ordered {
        RowPlan::new(
            scope,
            RowOperator::Order(Box::new([ascending(r_from)])),
            vec![right],
        )
        .unwrap()
    } else {
        right
    };
    RowPlan::new(
        scope,
        RowOperator::Join {
            kind: JoinKind::Inner,
            keys: Box::new([JoinKey {
                left: END,
                right: r_from,
            }]),
            residual: None,
        },
        vec![left, right],
    )
    .unwrap()
}

// The cost observations force alternatives without changing any legal storage access.
struct CostProfile<'a> {
    catalog: &'a RowAccessCatalog<'a>,
    forward: u64,
    reverse: u64,
    indexed_join: bool,
}

impl RowStatistics for CostProfile<'_> {
    fn scope(&self) -> QueryScope {
        self.catalog.scope()
    }

    fn publication(&self) -> PrefixPublication {
        self.catalog.publication()
    }

    fn indexes(&self, source: &ReadSource) -> &[ReadSource] {
        if source.name() == "join claims" && !self.indexed_join {
            return &[];
        }
        self.catalog.indexes(source)
    }

    fn supports(&self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool {
        self.catalog.supports(source, bounds)
    }

    fn next_key(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<Var> {
        if seek.is_none() {
            return source.order().first().map(|key| key.var);
        }
        None
    }

    fn prefix(
        &self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
        work: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        work.charge().ok()?;
        // With ten postings per key, a balanced four-hop bound read can favor a split.
        // A ninety-to-one skew favors the opposite end; the storage still uses the real pin.
        let (postings, nonempty_children) = match (source.name(), seek) {
            ("entity", Some(_)) => (1, 0),
            (SUBJECT, Some(_)) => (self.forward, 0),
            (OBJECT, Some(_)) => (self.reverse, 0),
            ("join claims by subject", Some(_)) => (1, 0),
            (_, None) => (1_000, 100),
            _ => return None,
        };
        Some(ObservedPrefixCount::Exact(PrefixCount {
            postings,
            nonempty_children,
        }))
    }
}

#[tokio::test]
async fn generated_read_paths_match_the_independent_oracle() {
    for case in cases() {
        eprintln!("read-path access: {case:?}");
        let mut lab = Lab::boot(Setup::default()).await;
        let fixture = Fixture::write(&mut lab, case, false).await;
        let paused = lab.pause().await;
        pinned(&paused, fixture.namespace, None, None, |seek, legacy| {
            let counts = PrefixReader::for_scoped(seek.read()).ok();
            let catalog = access_catalog(seek, counts.as_ref());
            let coordinates = seek.read().coordinates();
            let publication = PrefixPublication {
                selected: coordinates.record(),
                applied: coordinates.applied(),
            };
            let stats = PinnedRowStats::new(&catalog, publication);
            let old_stats = PinnedRowStats::new(legacy, publication);
            for (depth, reverse, bound) in [
                (1, false, false),
                (2, false, false),
                (DEPTH, false, true),
                (DEPTH, true, true),
                (1, true, false),
            ] {
                let logical = fixture.walk(depth, reverse, bound).logical(seek.scope());
                let expected = fixture.receipts(seek, &fixture.truth(depth, reverse, bound));
                for plan in [
                    lower(&logical, None),
                    lower(&logical, Some(stats)),
                    lower(&logical, Some(old_stats)),
                ] {
                    assert_eq!(
                        paths(seek, &catalog, &[&plan]),
                        expected,
                        "access/admission: seed {}, plan {}",
                        fixture.case.seed,
                        plan.explain_row_plan()
                    );
                }
                assert_aggregate(seek, &catalog, logical, &expected);
            }

            for (depth, forward, reverse) in [(1, 1, 90), (1, 90, 1), (DEPTH, 3, 3)] {
                let profile = CostProfile {
                    catalog: &catalog,
                    forward,
                    reverse,
                    indexed_join: false,
                };
                let logical = fixture.walk(depth, false, true).logical(seek.scope());
                let physical = lower(&logical, Some(PinnedRowStats::new(&profile, publication)));
                let strategy = physical.inputs()[0].strategy();
                assert!(
                    matches!(
                        (depth, forward, strategy),
                        (
                            1,
                            1,
                            RowStrategy::Expand(ExpansionAccess::FromSeed { lookup: Some(_) })
                        ) | (
                            1,
                            90,
                            RowStrategy::Expand(ExpansionAccess::FromTerminal { .. })
                        ) | (DEPTH, _, RowStrategy::Expand(ExpansionAccess::Split { .. }))
                    ),
                    "access: forced expansion chose {strategy:?}"
                );
                let expected = fixture.receipts(seek, &fixture.truth(depth, false, true));
                assert_eq!(
                    paths(seek, &catalog, &[&physical]),
                    expected,
                    "access/admission: forced expansion"
                );
            }

            let expected = fixture.receipts(seek, &fixture.truth(2, false, false));
            for (ordered, indexed_join) in [(false, false), (true, false), (false, true)] {
                let logical = joined(
                    seek.scope(),
                    fixture.walk(1, false, false).logical(seek.scope()),
                    ordered,
                );
                let mut chained = access_catalog(seek, counts.as_ref());
                let scan = source("join claims", 2, &[Var(11), Var(12)], None);
                chained.enroll_logical_source(&scan);
                chained.enroll(scan, RowAccessKey::Claims).unwrap();
                chained
                    .enroll(
                        source(
                            "join claims by subject",
                            2,
                            &[Var(11), Var(12)],
                            Some(Var(11)),
                        ),
                        RowAccessKey::RawEndpoint {
                            end: brain_metadata::query_access::ClaimEnd::Subject,
                            entity: Var(11),
                            predicate: None,
                        },
                    )
                    .unwrap();
                let profile = CostProfile {
                    catalog: &chained,
                    forward: 3,
                    reverse: 3,
                    indexed_join,
                };
                let stats = PinnedRowStats::new(&profile, publication);
                let mut left_then_right = expected.clone();
                for row in &mut left_then_right {
                    row.proof[1].occurrence = 2;
                }
                let nested = lower(&logical, None);
                let costed = lower(&logical, Some(stats));
                assert!(matches!(
                    nested.strategy(),
                    RowStrategy::Join(JoinAccess::NestedLoop { .. })
                ));
                assert!(
                    matches!(
                        (ordered, indexed_join, costed.strategy()),
                        (false, false, RowStrategy::Join(JoinAccess::Hash { .. }))
                            | (true, false, RowStrategy::Join(JoinAccess::Merge))
                            | (false, true, RowStrategy::Join(JoinAccess::Indexed { .. }))
                    ),
                    "access: forced join chose {:?}",
                    costed.strategy()
                );
                for physical in [nested, costed] {
                    let plans = [physical.as_ref()];
                    let mut work = budget(EXACT);
                    let mut actual = Vec::new();
                    let mut physical_rows = 0;
                    let output_slot = physical
                        .contract()
                        .shape()
                        .fields()
                        .iter()
                        .position(|field| field.var() == Var(12))
                        .unwrap();
                    let outcome = execute_required_rows(
                        declare(ReadDomain::scoped(seek.scope(), seek.read()), &plans),
                        &mut work,
                        |_| Ok(scoped(seek, &chained)),
                        |_, _| Ok(physical.as_ref()),
                        |_, row, budget| {
                            let output = observed(&row, seek.scope(), output_slot, budget)?;
                            physical_rows += 1;
                            if output.value != fixture.walk(1, false, false).seed {
                                actual.push(output);
                            }
                            Ok(RowConsumption::Continue)
                        },
                    );
                    exact(&outcome, physical_rows);
                    actual.sort();
                    assert_eq!(
                        actual,
                        left_then_right,
                        "admission/join: {}",
                        physical.explain_row_plan()
                    );
                }
            }
        });
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Failure {
    None,
    Primary,
    Source,
}

struct Faulting<S> {
    inner: S,
    failure: Failure,
}

impl<S: RequiredRowSource> RowSource for Faulting<S> {
    fn scope(&self) -> QueryScope {
        self.inner.scope()
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        if self.failure == Failure::Primary && request.source().name() == CLAIMS {
            return Err(QueryFault::SourceContract.into());
        }
        self.inner.open(request, budget)
    }
}

impl<S: RequiredRowSource> RequiredRowSource for Faulting<S> {
    fn read_domain(&self) -> ReadDomain {
        self.inner.read_domain()
    }

    fn validate_witness(&self, witness: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
        if self.failure == Failure::Source && witness.source().is_some() {
            return Err(QueryFault::InvalidVersion.into());
        }
        self.inner.validate_witness(witness, budget)
    }
}

#[tokio::test]
async fn generated_read_paths_reject_incomplete_or_unsound_proofs() {
    for case in cases() {
        eprintln!("read-path admission: {case:?}");
        let mut lab = Lab::boot(Setup::default()).await;
        let fixture = Fixture::write(&mut lab, case, false).await;
        let paused = lab.pause().await;
        pinned(&paused, fixture.namespace, None, None, |seek, _| {
            let plan = lower(&fixture.walk(1, false, false).logical(seek.scope()), None);
            let aggregate = lower(
                &aggregate(
                    seek.scope(),
                    fixture.walk(1, false, false).logical(seek.scope()),
                ),
                None,
            );
            let catalog = access_catalog(seek, None);
            let expected = fixture.receipts(seek, &fixture.truth(1, false, false));
            let domain = ReadDomain::scoped(seek.scope(), seek.read());
            let branches = [plan.as_ref(), plan.as_ref()];
            let run = |work: &mut WorkBudget, failure, stop_second, sampled| {
                let declaration = declare(domain, &branches);
                let declaration = if sampled {
                    declaration.approximate(ApproximateCoverage::new(1, Approximation::Sampled))
                } else {
                    declaration
                };
                let mut actual = Vec::new();
                let outcome = execute_required_rows(
                    declaration,
                    work,
                    |_| {
                        Ok(Faulting {
                            inner: scoped(seek, &catalog),
                            failure,
                        })
                    },
                    |branch, _| {
                        if stop_second && branch == BranchId(1) {
                            return Err(QueryStop::Work.into());
                        }
                        Ok(branches[branch.0 as usize])
                    },
                    |_, row, work| {
                        actual.push(observed(&row, seek.scope(), 1, work)?);
                        Ok(RowConsumption::Continue)
                    },
                );
                assert!(
                    actual.iter().all(|row| expected.contains(row)),
                    "admission/join: unsound returned witness"
                );
                (outcome, actual)
            };
            let mut full = budget(EXACT);
            let (outcome, rows) = run(&mut full, Failure::None, false, false);
            exact(&outcome, 2 * expected.len());
            assert_eq!(rows.len(), 2 * expected.len());
            assert_eq!(outcome.exhausted_branches().len(), 2);

            for (resource, cap) in [
                (QueryStop::Work, EXACT.work),
                (QueryStop::Frontier, EXACT.bytes),
                (QueryStop::Rows, EXACT.rows),
            ] {
                let run_at = |limit| {
                    let grant = match resource {
                        QueryStop::Work => Grant {
                            work: limit,
                            ..EXACT
                        },
                        QueryStop::Frontier => Grant {
                            bytes: limit,
                            ..EXACT
                        },
                        QueryStop::Rows => Grant {
                            rows: limit,
                            ..EXACT
                        },
                        _ => unreachable!("only ledger grants have integer boundaries"),
                    };
                    let mut work = open_budget(grant)?;
                    Ok::<_, QueryStop>(run(&mut work, Failure::None, false, false).0)
                };
                // Keep the exact and stopped observations at the ends of the
                // bracket. A fresh read can visit different hash chains.
                let (mut low, mut high) = (0, cap);
                while low < high {
                    let mid = low + (high - low) / 2;
                    match run_at(mid) {
                        Ok(outcome)
                            if matches!(outcome.status(), ReadStatus::ExhaustedExact(_)) =>
                        {
                            exact(&outcome, rows.len());
                            high = mid;
                        }
                        result => {
                            match result {
                                Err(stop) => assert_eq!(stop, resource),
                                Ok(outcome) => assert!(
                                    matches!(outcome.status(),
                                        ReadStatus::Incomplete(IncompleteCause::Ledger(reasons))
                                            if reasons.contains(IncompleteReason::Stopped(resource))),
                                    "access: {resource:?} grant of {mid} returned {outcome:?}"
                                ),
                            }
                            low = mid + 1;
                        }
                    }
                }
            }

            let mut omitted = false;
            let complete = execute_required_rows(
                declare(domain, &[&plan]),
                &mut budget(EXACT),
                |_| Ok(scoped(seek, &catalog)),
                |_, _| Ok(plan.as_ref()),
                |_, row, _| {
                    let mut display = budget(Grant { work: 0, ..EXACT });
                    omitted |= row.visit_witnesses(&mut display, |_| {
                        panic!("an empty evidence grant emitted a witness")
                    });
                    Ok(RowConsumption::Continue)
                },
            );
            exact(&complete, expected.len());
            assert_eq!(
                omitted,
                !expected.is_empty(),
                "evidence projection: evidence grant only bounds display"
            );

            let (partial, first) = run(&mut budget(EXACT), Failure::None, true, false);
            assert!(matches!(partial.status(), ReadStatus::Incomplete(_)));
            assert_eq!(first.len(), expected.len());
            let (frontier, remaining) = partial.outstanding().unwrap();
            assert_eq!(frontier, BranchFrontier::Unopened);
            assert_eq!(remaining[0].id(), BranchId(1));

            let outcome = execute_required_rows(
                declare(domain, &[&aggregate]),
                &mut budget(Grant { work: 0, ..EXACT }),
                |_| Ok(scoped(seek, &catalog)),
                |_, _| Ok(aggregate.as_ref()),
                |_, _, _| panic!("rank/page: incomplete aggregate published a count"),
            );
            assert!(matches!(outcome.status(), ReadStatus::Incomplete(_)));

            for failure in [Failure::Primary, Failure::Source] {
                if !expected.is_empty() {
                    let (fault, _) = run(&mut budget(EXACT), failure, false, false);
                    assert!(
                        matches!(fault.status(), ReadStatus::Faulted(_)),
                        "access/admission: {fault:?}"
                    );
                }
            }
            let (sample, _) = run(&mut budget(EXACT), Failure::None, false, true);
            assert!(matches!(sample.status(), ReadStatus::Approximate(coverage)
                if coverage.coverage() == Approximation::Sampled && coverage.population() == 1));

            let deadline = QueryDeadline::new(Instant::now(), Arc::default());
            let mut elapsed =
                WorkBudget::new(EXACT.rows, EXACT.work, EXACT.bytes, deadline).unwrap();
            assert!(matches!(
                run(&mut elapsed, Failure::None, false, false).0.status(),
                ReadStatus::Incomplete(_)
            ));
            let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(true));
            let deadline = QueryDeadline::new(Instant::now() + EXACT.within, cancelled);
            let mut cancelled =
                WorkBudget::new(EXACT.rows, EXACT.work, EXACT.bytes, deadline).unwrap();
            assert!(matches!(
                run(&mut cancelled, Failure::None, false, false).0.status(),
                ReadStatus::Cancelled
            ));
        });
        if let Some(proof) = fixture
            .truth(1, false, false)
            .into_iter()
            .flat_map(|answer| answer.proof)
            .next()
        {
            let edge = proof.source;
            let source = fixture.sources[&edge];
            let mut log = fixture.log.clone();
            let revocation = fixture.head + 1;
            log.record(Entry {
                scope: SCOPE,
                version: revocation,
                publication: Publication::Committed(revocation),
                write: Write::Custody {
                    memory: edge,
                    admitted: false,
                },
            });
            let truth = log
                .answers(pin(fixture.head), 0, &[hops(1, false)])
                .unwrap();
            paused.with_records(SPACE, fixture.namespace, |identity, scope, txn, keys| {
                let admission = |row: &brain_metadata::tables::memory::MemoryMetadata| {
                    row.memory_id().raw() != source
                };
                let read = ScopedRead::open(
                    txn,
                    scope,
                    Some(fixture.cutoff),
                    None,
                    ReadAdmission::new(keys, &|_, _| true, &admission),
                )
                .unwrap();
                let seek = ScopedSeek::new(read, QueryScope::from_authorized(identity));
                let catalog = access_catalog(&seek, None);
                let plan = lower(&fixture.walk(1, false, false).logical(seek.scope()), None);
                assert_eq!(
                    paths(&seek, &catalog, &[&plan]),
                    fixture.receipts(&seek, truth.rows()),
                    "admission: current custody must apply to an older recorded cut"
                );
            });
        }
    }
}

#[tokio::test]
async fn generated_page_concatenation_is_pin_and_order_stable() {
    for case in cases() {
        eprintln!("read-path rank/page: {case:?}");
        let mut lab = Lab::boot(Setup::default()).await;
        let fixture = Fixture::write(&mut lab, case, true).await;
        let paused = lab.pause().await;
        pinned(
            &paused,
            fixture.namespace,
            Some(fixture.cutoff),
            None,
            |seek, _| {
                let catalog = access_catalog(seek, None);
                let query = Arc::new(
                    RowPlan::new(
                        seek.scope(),
                        RowOperator::Order(Box::new([ascending(END)])),
                        vec![fixture.walk(DEPTH, false, false).logical(seek.scope())],
                    )
                    .unwrap(),
                );
                let expected = fixture.receipts(seek, &fixture.truth(DEPTH, false, false));
                let domain = ReadDomain::scoped(seek.scope(), seek.read());
                let binding = PageBinding::new(domain, [1; 32], None, 1);
                let expires = Instant::now() + EXACT.within;
                let deadline = QueryDeadline::new(expires, Arc::default());
                let limit = NonZeroUsize::new(expected.len().max(1)).unwrap();
                let grant = OperatorBudget::new(
                    EXACT.rows as u64,
                    EXACT.work as u64,
                    EXACT.bytes as u64,
                    EXACT.rows as u64,
                );
                let start = |limit| {
                    execute_read_page(
                        binding,
                        expires,
                        PageRequest::new(&query, binding, limit, &deadline),
                        grant,
                        scoped(seek, &catalog),
                        |pin, _| Ok(*pin),
                    )
                };
                let mut observation = budget(EXACT);
                let observe = |rows: &[PulledRow], work: &mut WorkBudget| {
                    rows.iter()
                        .map(|row| observed(row, seek.scope(), 1, work).unwrap())
                        .collect::<Vec<_>>()
                };

                let PageOutcome::Final(page) = start(limit) else {
                    panic!("rank/page: a full page must exhaust")
                };
                let unpaged = observe(page.rows(), &mut observation);
                assert!(unpaged
                    .windows(2)
                    .all(|rows| rows[0].value <= rows[1].value));
                let mut multiset = unpaged.clone();
                multiset.sort();
                assert_eq!(multiset, expected, "rank/page: full proofs");

                let request = || PageRequest::new(&query, binding, NonZeroUsize::MIN, &deadline);
                let mut step = start(NonZeroUsize::MIN);
                let mut concatenated = Vec::new();
                loop {
                    match step {
                        PageOutcome::Final(page) => {
                            concatenated.extend(observe(page.rows(), &mut observation));
                            break;
                        }
                        PageOutcome::Pending { page, next } => {
                            assert_eq!(page.rows().len(), 1);
                            concatenated.extend(observe(page.rows(), &mut observation));
                            step = next.resume(request(), |pin, _| Ok(*pin));
                        }
                        _ => panic!("rank/page: a valid continuation refused"),
                    }
                }
                assert_eq!(
                    concatenated, unpaged,
                    "rank/page: stable tie-break and no gaps or repeats"
                );

                if expected.len() > 1 {
                    let PageOutcome::Pending { next, .. } = start(NonZeroUsize::MIN) else {
                        unreachable!()
                    };
                    let changed = PageBinding::new(domain, [1; 32], None, 2);
                    assert!(matches!(
                        next.resume(request(), |_, _| Ok(changed)),
                        PageOutcome::Incomplete(PageIncomplete::BindingChanged)
                    ));
                    let PageOutcome::Pending { next, .. } = start(NonZeroUsize::MIN) else {
                        unreachable!()
                    };
                    assert!(matches!(
                        next.resume(request(), |_, _| Err(PageAccessError::Revoked)),
                        PageOutcome::Incomplete(PageIncomplete::AccessRevoked)
                    ));
                }
            },
        );
    }
}

#[tokio::test]
async fn generated_native_structured_and_cue_reads_follow_the_same_truth() {
    for case in cases() {
        eprintln!("read-path binding and evidence projection: {case:?}");
        let mut lab = Lab::boot(Setup::default().compose_attempts(1)).await;
        let fixture = Fixture::write(&mut lab, case, false).await;
        let Some(subject) = fixture.entities.get(&0).copied() else {
            let cue = lab
                .recall(&format!("Which {}?", fixture.case.name(0)))
                .await;
            assert!(cue.frame.claims.is_empty() && cue.frame.cell.is_none());
            lab.stop().await;
            continue;
        };
        let edge = fixture
            .case
            .edges(false)
            .into_iter()
            .find(|edge| edge.from == 0 && edge.predicate == PREDICATE)
            .unwrap();
        let cell = ResolvedCell {
            subject,
            predicate: fixture.claims[&edge.id].1.clone(),
        };
        let declared = vec![Hop {
            predicate: Some(PREDICATE),
            reverse: false,
            time: None,
        }];
        let expected = fixture
            .log
            .answers(pin(fixture.head), 0, &[declared])
            .unwrap();
        let expected_citations: BTreeMap<_, _> = expected
            .rows()
            .iter()
            .flat_map(|row| &row.proof)
            .map(|p| (fixture.claims[&p.fact].0, fixture.sources[&p.source]))
            .collect();

        let result = lab
            .recall_cell(cell.clone(), Some(fixture.cutoff))
            .await
            .frame;
        assert_eq!(result.cell, Some(cell.clone()), "binding: declared cell");
        assert!(
            result.claims_next_cursor.is_empty(),
            "rank/page: generated cell should fit"
        );
        assert_eq!(
            result.claims.len(),
            expected_citations.len(),
            "evidence projection: cell membership"
        );
        for claim in result.claims {
            assert_eq!(
                claim.evidence,
                [expected_citations[&claim.statement_id]],
                "evidence projection: source"
            );
        }

        let anchor = fixture.case.name(0);
        let verb = fixture.case.predicate(PREDICATE);
        assert_eq!(
            fixture
                .log
                .view(pin(fixture.head))
                .unwrap()
                .bind(&[&anchor]),
            Binding::Unique(0)
        );
        let known: BTreeSet<_> = fixture.sources.values().copied().collect();
        for cue in [
            format!("What does {anchor} {verb}?"),
            format!("{verb} from {anchor}"),
            format!("{anchor} then {verb} then {verb}"),
            format!(
                "{anchor}: {}",
                std::iter::repeat_n(verb.as_str(), DEPTH)
                    .collect::<Vec<_>>()
                    .join(" then ")
            ),
        ] {
            let mut request = recall_request(SPACE, &cue);
            request.include_graph = true;
            let response = lab.recall_with(request).await;
            assert!(
                response.frame.cell.is_none(),
                "binding: free cue must preserve its public mode"
            );
            assert!(
                response.ids().iter().all(|source| known.contains(source)),
                "evidence projection: cue returned a source from outside its admitted log"
            );
            for path in response.frame.paths.iter() {
                let Some((&start, _)) = fixture
                    .entities
                    .iter()
                    .find(|(_, id)| **id == path.anchor().entity.id)
                else {
                    panic!("binding: path anchor is outside the generated domain");
                };
                let steps: Vec<_> = path
                    .edges()
                    .iter()
                    .map(|edge| Hop {
                        predicate: None,
                        reverse: edge.direction
                            == brain_protocol::ops::memory::PathDirectionWire::Backward,
                        time: None,
                    })
                    .collect();
                let truth = fixture
                    .log
                    .answers(pin(fixture.head), start, &[steps])
                    .unwrap();
                assert!(
                    truth
                        .rows()
                        .iter()
                        .any(|answer| answer.proof.len() == path.edges().len()
                            && answer
                                .proof
                                .iter()
                                .zip(path.edges())
                                .all(|(proof, edge)| proves(&fixture, proof.fact, edge)
                                    && edge
                                        .memories
                                        .iter()
                                        .all(|memory| fixture.sources[&proof.source]
                                            == memory.memory_id))),
                    "evidence projection: cue proof does not follow admitted ordered occurrences"
                );
            }
        }

        let mut rejected = Vec::new();
        for (suffix, reply) in [
            (1, crate::harness::Reply::Content("[".into())),
            (2, crate::harness::Reply::Status(503)),
        ] {
            let name = format!("{anchor}X{suffix}broken");
            let memory = Memory::new(format!("{name} {verb}."));
            let written = lab.write_reply(&memory, reply).await;
            assert!(
                matches!(written.end, crate::harness::WriteEnd::Halted { .. }),
                "storage: provider did not publish a derivation for {name}"
            );
            rejected.push(written.memory);
            let recall = lab.recall(&format!("What does {name} {verb}?")).await;
            assert!(
                recall.frame.cell.is_none() && recall.frame.claims.is_empty(),
                "binding: missing derivation"
            );
            assert!(
                recall
                    .frame
                    .paths
                    .iter()
                    .all(|path| path.edges().iter().all(|edge| edge
                        .memories
                        .iter()
                        .all(|memory| !rejected.contains(&memory.memory_id)))),
                "evidence projection: a failed derivation furnished a path"
            );
        }

        let actor_id = DEPTH as Id + fixture.case.skew + fixture.case.noise + 2;
        let event_id = fixture.case.name(actor_id);
        let actor_kind = kind(&fixture.case, actor_id);
        let anchor_kind = kind(&fixture.case, 0);
        let at = "2026-03-04";
        let event_label = fixture.case.predicate(PREDICATE + 2);
        let event_text = format!("{event_id} {event_label} {anchor} on {at}");
        let event = crate::harness::Fact::new(&event_text, &event_label, &event_label)
            .subject(Role::named(&event_id, actor_kind))
            .object(Role::named(&anchor, anchor_kind))
            .at(crate::harness::Time::day(at, at));
        let composition = Composition::new()
            .name(&event_id, actor_kind)
            .name(&anchor, anchor_kind)
            .fact(event);
        let written = lab
            .write(&Memory::new(event_text), &composition)
            .await
            .settled();
        let actor = lab.entity(&event_id).await.entity_id;
        let operand = EventOperandWire::new([EntityId::from_bytes(actor)], []).unwrap();
        let event_count = lab
            .recall_event(EventOperatorWire::CountDistinct {
                operand,
                projection: EventProjectionWire::EventId {},
            })
            .await;
        assert!(
            matches!(event_count, EventResultWire::CompleteCount { total: 1, witnesses, .. }
            if witnesses.as_slice().iter().any(|witness| witness.memory_id == written.memory)),
            "evidence projection: generated event count or witness"
        );

        lab.retract_claim(fixture.claims[&edge.id].0).await;
        let recalled = lab
            .recall_cell(cell.clone(), Some(fixture.cutoff))
            .await
            .frame;
        assert!(
            recalled
                .claims
                .iter()
                .any(|claim| claim.statement_id == fixture.claims[&edge.id].0),
            "admission: record cut must retain the corrected claim's previous image"
        );
        let paused = lab.pause().await;
        paused.with_records(
            SPACE,
            fixture.namespace,
            |identity, row_scope, txn, keys| {
                let deadline = QueryDeadline::new(Instant::now() + EXACT.within, Arc::default());
                let scope = QueryScope::from_authorized(identity);
                let claim_cell =
                    brain_planner::query::ClaimCell::new(subject, &cell.predicate).unwrap();
                let logical = brain_planner::plan::recall::bind_cell(scope, &claim_cell).unwrap();
                let intent = RequiredIntent::one(RequiredProjection::Claims, logical).unwrap();
                let visible = |_, _| true;
                let admits = |_: &brain_metadata::tables::memory::MemoryMetadata| true;
                let policy =
                    RecallReadPolicy::new(keys, &visible, &admits, &deadline, fixture.cutoff)
                        .with_record_as_of(Some(fixture.cutoff));
                let resident = ResidentRecallRead::open(txn, row_scope, policy).unwrap();
                let mut actual = BTreeMap::new();
                let outcome = resident.execute_required_claims(
                    &intent,
                    RequiredCoverage::Covered,
                    &mut budget(EXACT),
                    |_, row, work| {
                        row.visit_required_proof(work, |witness, _| {
                            let from = witness
                                .source()
                                .expect("required claim must cite an admitted source");
                            assert_eq!(from.scope, scope);
                            actual.insert(witness.row().id, u128::from_be_bytes(from.id));
                            Ok(())
                        })?;
                        Ok(RowConsumption::Continue)
                    },
                );
                exact(&outcome, expected_citations.len());
                assert_eq!(
                    actual, expected_citations,
                    "admission/join: required seam disagreed with native cell"
                );
            },
        );
    }
}

#[tokio::test]
async fn typed_proof_reads_keep_the_native_recall_contract() {
    use brain_protocol::ops::memory::{AnswerShapeWire, RecallRelevanceWire};

    let case = cases()
        .into_iter()
        .find(|case| case.edges(false).iter().any(|edge| edge.from == 0))
        .expect("native fixture has an anchored edge");
    let mut lab = Lab::boot(Setup::default()).await;
    let fixture = Fixture::write(&mut lab, case, false).await;
    let edge = fixture
        .case
        .edges(false)
        .into_iter()
        .find(|edge| edge.from == 0 && edge.predicate == PREDICATE)
        .expect("native fixture has a declared predicate");
    let cell = ResolvedCell {
        subject: fixture.entities[&0],
        predicate: fixture.claims[&edge.id].1.clone(),
    };
    let mut request = Lab::cell_request(cell.clone(), Some(fixture.cutoff));
    request.trace = false;
    request.include_text = false;
    let frame = lab.recall_with(request).await.frame;
    let oracle = fixture
        .log
        .answers(
            pin(fixture.head),
            0,
            &[vec![Hop {
                predicate: Some(PREDICATE),
                reverse: false,
                time: None,
            }]],
        )
        .unwrap();
    let expected: BTreeMap<_, _> = oracle
        .rows()
        .iter()
        .flat_map(|row| &row.proof)
        .map(|proof| {
            (
                fixture.claims[&proof.fact].0,
                vec![fixture.sources[&proof.source]],
            )
        })
        .collect();
    let actual: BTreeMap<_, _> = frame
        .claims
        .iter()
        .map(|claim| (claim.statement_id, claim.evidence.clone()))
        .collect();
    assert_eq!(actual, expected);
    assert_eq!(frame.cell, Some(cell.clone()));
    assert_eq!(frame.shape, AnswerShapeWire::Set);
    assert_eq!(frame.relevance, RecallRelevanceWire::Unjudged);
    assert!(frame.is_final && frame.claims_next_cursor.is_empty());
    assert!(frame.trace.is_none() && frame.premise.is_none() && frame.event_result.is_none());
    assert!(frame.sets.is_empty() && frame.paths.is_empty());

    lab.retract_claim(fixture.claims[&edge.id].0).await;
    let retained = lab
        .recall_cell(cell.clone(), Some(fixture.cutoff))
        .await
        .frame;
    assert_eq!(retained.shape, frame.shape);
    assert_eq!(retained.claims, frame.claims);
    assert_eq!(retained.cell, frame.cell);
    let current = lab.recall_cell(cell, None).await.frame;
    assert!(current
        .claims
        .iter()
        .all(|claim| claim.statement_id != fixture.claims[&edge.id].0));

    let cue = lab
        .recall(&format!(
            "{} {}",
            fixture.case.name(0),
            fixture.case.predicate(PREDICATE)
        ))
        .await
        .frame;
    assert_eq!(cue.shape, AnswerShapeWire::Passages);
    assert!(cue.is_final && cue.trace.is_some());
    assert!(cue.cell.is_none() && cue.claims.is_empty() && cue.claims_next_cursor.is_empty());
    assert!(cue.event_result.is_none());
    lab.stop().await;
}

#[derive(Debug, Eq, PartialEq)]
enum NativeValue {
    Entity(Key),
    Text(String),
}

#[derive(Debug, Eq, PartialEq)]
struct NativeHop {
    entry: Key,
    exit: Option<Key>,
    witnesses: Vec<StoredProof>,
}

#[derive(Debug, Eq, PartialEq)]
struct NativeProof {
    branch: u32,
    value: NativeValue,
    hops: Vec<NativeHop>,
}

fn observe_native_proofs(
    result: &brain_planner::executor::ResidentProofResult<'_, '_, '_, ()>,
) -> Vec<NativeProof> {
    use brain_planner::executor::ResidentProofResult;
    use brain_planner::plan::recall::AnswerRole;
    use brain_planner::query::{AnswerAtom, IdentityType};

    let ResidentProofResult::Bound(result) = result else {
        return Vec::new();
    };
    result
        .page_proofs()
        .filter_map(|proof| {
            let value = match proof.record() {
                [AnswerAtom::Scalar(Scalar::Identity(IdentityType::Entity, id))] => {
                    NativeValue::Entity(*id)
                }
                [AnswerAtom::Object(StatementObject::Entity(id))] => {
                    NativeValue::Entity(id.to_bytes())
                }
                [AnswerAtom::Object(StatementObject::Value(brain_core::StatementValue::Text(
                    text,
                )))] => NativeValue::Text(text.clone()),
                _ => return None,
            };
            let hops = proof
                .derivation()
                .occurrences()
                .iter()
                .filter_map(|occurrence| {
                    let operand = |expected| {
                        occurrence
                            .roles()
                            .iter()
                            .find(|(role, _)| *role == expected)
                            .and_then(|(_, value)| match value {
                                Scalar::Identity(IdentityType::Entity, id) => Some(*id),
                                _ => None,
                            })
                    };
                    let entry =
                        operand(AnswerRole::Entry).or_else(|| operand(AnswerRole::Subject))?;
                    let exit = operand(AnswerRole::Exit).or_else(|| operand(AnswerRole::Object));
                    let witnesses = occurrence
                        .witnesses()
                        .iter()
                        .filter_map(|witness| {
                            let coordinate = witness.coordinate();
                            let source = coordinate.source()?;
                            Some(StoredProof {
                                occurrence: coordinate.occurrence().0,
                                claim: coordinate.row().id,
                                claim_stamp: coordinate.row().recorded_from,
                                source: source.id,
                                source_stamp: source.recorded_from,
                            })
                        })
                        .collect();
                    Some(NativeHop {
                        entry,
                        exit,
                        witnesses,
                    })
                })
                .collect();
            Some(NativeProof {
                branch: proof.branch().0,
                value,
                hops,
            })
        })
        .collect()
}

/// Required branches and delivery observed on the same native request the SDK receives.
#[derive(Clone, Default, Debug)]
struct CueProofTrace {
    id: u128,
    branches: u64,
    sources: u64,
    projected: u64,
    exhausted: u64,
    status: String,
}

impl tracing::field::Visit for CueProofTrace {
    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        match field.name() {
            "required_branches_declared" => self.branches = value,
            "coverage_reserved" => self.sources = value,
            "proof_projected" => self.projected = value,
            "exhausted_branches" => self.exhausted = value,
            _ => {}
        }
    }

    fn record_u128(&mut self, field: &tracing::field::Field, value: u128) {
        if field.name() == "request_id" {
            self.id = value;
        }
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "status" {
            self.status = value.to_owned();
        }
    }

    fn record_debug(&mut self, _: &tracing::field::Field, _: &dyn std::fmt::Debug) {}
}

#[derive(Clone, Default)]
struct CueProofObserver(Arc<std::sync::Mutex<Vec<CueProofTrace>>>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for CueProofObserver {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        if event
            .metadata()
            .fields()
            .field("required_branches_declared")
            .is_some()
        {
            let mut trace = CueProofTrace::default();
            event.record(&mut trace);
            self.0.lock().unwrap().push(trace);
        }
    }
}

impl CueProofObserver {
    async fn recall(
        &self,
        client: &brain_db_sdk::BrainClient,
        request: brain_db_sdk::wire::types::RecallRequest,
    ) -> (
        brain_db_sdk::wire::types::RecallResponseFrame,
        CueProofTrace,
    ) {
        let response = client
            .recall_frames(&request, &brain_db_sdk::CallOptions::default())
            .await
            .expect("native SDK cue recall");
        let mut frames = response.value;
        assert_eq!(frames.len(), 1);
        let mut traces = self.0.lock().unwrap();
        let index = traces
            .iter()
            .position(|trace| trace.id == response.server_request_id.0)
            .unwrap_or_else(|| {
                panic!(
                    "native request {} has no proof observation in {traces:?}",
                    response.server_request_id.0
                )
            });
        (frames.pop().unwrap(), traces.swap_remove(index))
    }
}

fn assert_checked_path(
    frame: &brain_db_sdk::wire::types::RecallResponseFrame,
    proof: &NativeProof,
    relations: &[&str],
) {
    use brain_db_sdk::wire::types::{ClaimValueWire, PathDirectionWire, RelationClassWire};

    let [path] = &frame.paths[..] else {
        panic!("expected one checked path, got {:?}", frame.paths);
    };
    assert!(path.is_complete());
    assert_eq!(path.score(), 0.0);
    assert_eq!(path.truncated_steps(), 0);
    let trace = frame.trace.as_ref().expect("requested native trace");
    assert!(trace.walk.is_none(), "checked proof entered discovery walk");
    assert_eq!(path.anchor().entity.id, proof.hops[0].entry);
    assert_eq!(path.anchor().operand, 0);
    assert!(!path.anchor().ambiguous);
    assert_eq!(path.edges().len(), proof.hops.len());
    assert_eq!(path.edges().len(), relations.len());
    for ((edge, hop), label) in path.edges().iter().zip(&proof.hops).zip(relations) {
        let [witness] = hop.witnesses.as_slice() else {
            panic!("expected a single admitted witness for {hop:?}");
        };
        assert_eq!(
            edge.evidence,
            brain_db_sdk::wire::types::PathEdgeEvidenceWire::Claim {
                statement_id: witness.claim
            }
        );
        assert_eq!(edge.relation.label, *label);
        assert_eq!(edge.relation.class, RelationClassWire::Declared);
        assert_eq!(edge.direction, PathDirectionWire::Forward);
        assert_eq!(edge.from.id, hop.entry);
        if let Some(exit) = hop.exit {
            assert!(matches!(&edge.to, ClaimValueWire::Entity { entity, .. } if entity.id == exit));
        }
        let [citation] = &edge.memories[..] else {
            panic!("expected one delivered citation on {edge:?}");
        };
        assert_eq!(citation.memory_id, u128::from_be_bytes(witness.source));
        let source = frame
            .memories
            .iter()
            .find(|hit| hit.memory_id == citation.memory_id)
            .expect("the checked citation is present in the native evidence page");
        assert!(source
            .claims
            .iter()
            .any(|claim| claim.relation == edge.relation
                && claim
                    .sources
                    .first()
                    .iter()
                    .any(|source| source.memory_id == citation.memory_id)));
    }
    match (&proof.value, path.answer()) {
        (NativeValue::Entity(expected), Some(ClaimValueWire::Entity { entity, .. })) => {
            assert_eq!(entity.id, *expected);
        }
        (NativeValue::Text(expected), Some(ClaimValueWire::Literal { text })) => {
            assert_eq!(text, expected);
        }
        (expected, answer) => panic!("checked proof {expected:?} has unexpected answer {answer:?}"),
    }
    assert_eq!(path.answer(), path.edges().last().map(|edge| &edge.to));
}

fn assert_no_checked_path(frame: &brain_db_sdk::wire::types::RecallResponseFrame) {
    assert!(
        frame.paths.is_empty()
            || frame
                .trace
                .as_ref()
                .is_some_and(|trace| trace.walk.is_some()),
        "a request without a checked proof published {:?}",
        frame.paths
    );
}

fn checked_request(cue: &str, want: WantWire) -> RecallRequest {
    RecallRequest {
        want: Some(want),
        act_as: None,
        include_graph: true,
        ..recall_request(SPACE, cue)
    }
}

async fn checked_recall(
    client: &mut crate::support_derived::Client,
    request: RecallRequest,
) -> RecallResponseFrame {
    let limit = request.max_results as usize;
    let (_, response) = client.call(RequestBody::Recall(request)).await;
    let ResponseBody::Recall(frame) = response else {
        panic!("expected checked recall response: {response:?}");
    };
    assert!(
        frame.is_final,
        "the bounded evidence page must fit one frame"
    );
    assert!(frame.memories.len() <= limit);
    assert!(frame.cell.is_none() && frame.event_result.is_none());
    assert!(
        frame.checked_answer.is_some(),
        "checked result was not published"
    );
    frame
}

fn checked_entity_id(value: &CheckedValueWire) -> Key {
    match value {
        CheckedValueWire::Claim {
            value: NativeClaimValue::Entity { entity, .. },
        } => entity.id,
        CheckedValueWire::Statement {
            value: StatementObjectWire::EntityRef(id),
        } => *id,
        _ => panic!("expected checked entity value, got {value:?}"),
    }
}

fn assert_required_prefix(frame: &RecallResponseFrame, sources: impl IntoIterator<Item = u128>) {
    let expected: BTreeSet<_> = sources.into_iter().collect();
    let prefix: BTreeSet<_> = frame
        .memories
        .iter()
        .take(expected.len())
        .map(|hit| hit.memory_id)
        .collect();
    assert_eq!(
        prefix, expected,
        "required proof sources must precede optional hits"
    );
}

#[tokio::test]
async fn sdk_cue_recall_preserves_required_proofs_under_ranking() {
    use brain_db_sdk::wire::types::{
        AnswerShapeWire, ClaimValueWire, PremiseStateWire, RecallTraceSlot,
        RecallTraceSlotResolution,
    };
    use brain_db_sdk::RecallBuilder;
    use tracing_subscriber::prelude::*;

    let proof_results = Arc::new(std::sync::Mutex::new(BTreeMap::new()));
    let captured = Arc::clone(&proof_results);
    assert!(
        brain_planner::executor::install_required_cue_proof_observer(move |request, result| {
            let proofs = observe_native_proofs(result);
            if !proofs.is_empty() {
                captured.lock().unwrap().insert(request.0, proofs);
            }
        })
    );
    let observer = CueProofObserver::default();
    let observer_layer = observer
        .clone()
        .with_filter(tracing_subscriber::filter::filter_fn(|meta| {
            meta.fields().field("required_branches_declared").is_some()
        }));
    tracing::subscriber::set_global_default(tracing_subscriber::registry().with(observer_layer))
        .expect("capture resident execution across the listener workers");
    let mut lab = Lab::boot(Setup::default()).await;
    lab.declare_schema(
        r#"namespace scenario_lab
         define entity_type Organization {}
         define entity_type Place {}
         define entity_type Beacon {}
         define label_group proof_referents {
             kind: Entity
             labels: [station: "named place" -> Place,
                      fleet: "named organisation or group" -> Organization]
         }
         define predicate routes {
             kind: Fact subject: Entity<Organization> object: Entity<Place>
             fact_types: [State, Relationship]
             roles: [fleet: required Entity<Organization> slot subject,
                     station: required Entity<Place> slot object]
             inverse: { predicate: routed_by roles: [fleet, station] }
         }
         define predicate routed_by {
             kind: Fact subject: Entity<Place> object: Entity<Organization>
             fact_types: [State, Relationship]
             roles: [station: required Entity<Place> slot subject,
                     fleet: required Entity<Organization> slot object]
             inverse: { predicate: routes roles: [station, fleet] }
         }
         define predicate measures {
             kind: Fact subject: Entity<Place> object: Value<text>
             fact_types: [State, Relationship]
             roles: [station: required Entity<Place> slot subject, reading: required text slot object]
         }
         define predicate maintains {
             kind: Fact subject: Entity<Place> object: Entity<Beacon>
             fact_types: [State, Relationship]
             roles: [station: required Entity<Place> slot subject,
                     instrument: required Entity<Beacon> slot object]
         }
         define predicate calibrates {
             kind: Event subject: Entity<Place> object: Value<text>
             fact_types: [Event]
             roles: [station: required Entity<Place> slot subject,
                     instrument: required text slot object]
         }
         define predicate audits {
             kind: Fact subject: Entity<Organization> object: Value<text>
             fact_types: [State]
             roles: [fleet: required Entity<Organization> slot subject, reading: required text slot object]
         }"#,
    ).await;
    let case = cases().into_iter().next().expect("generated case");
    let anchor = case.name(0);
    let site = case.name(1);
    let route = format!("{anchor} routes {site}");
    let datum = format!("{site} measures {site}");
    let route_source = lab
        .write(
            &Memory::new(&route).said_on("2001-03-01"),
            &Composition::new()
                .name(&anchor, Kind::Organization)
                .name(&site, Kind::Place)
                .fact(
                    crate::harness::Fact::new(&route, "routes", "routes")
                        .subject(Role::named(&anchor, Kind::Organization))
                        .object(Role::named(&site, Kind::Place)),
                ),
        )
        .await
        .settled();
    let datum_source = lab
        .write(
            &Memory::new(&datum).said_on("2001-03-02"),
            &Composition::new(),
        )
        .await
        .settled();
    let station_id = lab
        .entities()
        .await
        .into_iter()
        .find(|entity| is_named(entity, &site))
        .expect("derived station")
        .entity_id;
    let mut writer = lab
        .space_client(SPACE, brain_metadata::api_keys::bits::FULL)
        .await;
    let (_, receipt) = writer
        .call(brain_protocol::RequestBody::StatementCreate(
            brain_protocol::StatementCreateRequest {
                subject: station_id,
                object: StatementObjectWire::Value(brain_protocol::StatementValueWire::Text(
                    site.clone(),
                )),
                kind: brain_protocol::StatementKindWire::Fact,
                predicate: "scenario_lab:measures".into(),
                confidence: 1.0,
                evidence: EvidenceRefWire::Inline(vec![datum_source.memory.to_be_bytes()]),
                extractor_id: 0,
                valid_from_unix_nanos: 1,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 1,
                session_id: 0,
                act_as: None,
            },
        ))
        .await;
    assert!(
        matches!(receipt, brain_protocol::ResponseBody::StatementCreate(_)),
        "{receipt:?}"
    );
    let log = {
        let mut log = Log::default();
        let mut version = 0;
        let mut append = |at, write| {
            version += 1;
            log.record(Entry {
                scope: SCOPE,
                version,
                publication: Publication::Committed(at),
                write,
            });
        };
        for id in 0..=1 {
            append(1, Write::Entity(id));
            append(
                2,
                Write::Memory {
                    id,
                    said: Some(i64::from(id)),
                },
            );
        }
        for (id, object) in [(0, Value::Entity(1)), (1, Value::Text(site.clone()))] {
            append(
                3,
                Write::Fact(Fact {
                    id,
                    subject: id,
                    object,
                    predicate: id + PREDICATE,
                    times: Times::default(),
                    affirmative: true,
                    asserted: true,
                }),
            );
            append(
                3,
                Write::Source {
                    fact: id,
                    memory: id,
                },
            );
        }
        log
    };
    let entities = lab.entities().await;
    let modeled = [anchor.as_str(), site.as_str()].map(|name| {
        entities
            .iter()
            .find(|entity| is_named(entity, name))
            .unwrap()
            .entity_id
    });
    let mut checked_versions = BTreeSet::new();
    let client = lab.sdk_recall_client().await;
    let cue = |text: &str| {
        RecallBuilder::new(text)
            .max_results(10)
            .include_text(true)
            .trace(true)
    };
    let single = format!("{anchor} routes");
    let chain = format!("{anchor} routes measures");
    let one = Hop {
        predicate: Some(PREDICATE),
        reverse: false,
        time: None,
    };
    let two = Hop {
        predicate: Some(PREDICATE + 1),
        reverse: false,
        time: None,
    };
    let source_ids = [route_source.memory, datum_source.memory];
    for (noise, count) in [("quiet", 0), ("saturated", 11)] {
        for index in 0..count {
            let text = format!("{single} {chain} {noise} {index}");
            lab.write(&Memory::new(text), &Composition::new())
                .await
                .settled();
        }
        for (text, hops) in [(&single, vec![one]), (&chain, vec![one, two])] {
            let mut branches = vec![hops];
            if text == &chain {
                let inverse = Hop {
                    predicate: Some(PREDICATE + 2),
                    reverse: true,
                    time: None,
                };
                branches.push(vec![inverse, two]);
            }
            let expected = log.answers(pin(3), 0, &branches).unwrap();
            let expected = &expected.rows()[0];
            let (frame, trace) = observer.recall(&client, cue(text).build()).await;
            assert_eq!(frame.shape, AnswerShapeWire::Passages);
            assert!(frame.cell.is_none() && frame.claims.is_empty() && frame.is_final);
            assert_eq!(
                (trace.branches, trace.exhausted, trace.projected),
                (branches.len() as u64, branches.len() as u64, 1),
                "{text:?}: {trace:?}; {:?}",
                frame
                    .trace
                    .as_ref()
                    .and_then(|t| t.diagnostics.multihop.as_ref())
                    .and_then(|t| t.slots.as_ref())
            );
            assert_eq!(trace.sources as usize, expected.proof.len());
            let proofs = proof_results
                .lock()
                .unwrap()
                .remove(&trace.id)
                .expect("typed proof of this request");
            let [proof] = proofs.as_slice() else {
                panic!("unexpected published proofs: {proofs:?}")
            };
            let expected_value = match &expected.value {
                Value::Entity(id) => NativeValue::Entity(modeled[*id as usize]),
                Value::Text(text) => NativeValue::Text(text.clone()),
                value => panic!("unexpected oracle value: {value:?}"),
            };
            assert_eq!((proof.branch, &proof.value), (0, &expected_value));
            assert_eq!(proof.hops.len(), expected.proof.len());
            if text == &chain {
                assert_checked_path(&frame, proof, &["routes", "measures"]);
            } else {
                assert_no_checked_path(&frame);
            }
            for (hop, expected) in proof.hops.iter().zip(&expected.proof) {
                assert_eq!(hop.entry, modeled[expected.fact as usize]);
                let exit = (expected.fact == 0).then_some(modeled[1]);
                assert_eq!(hop.exit, exit);
                let [witness] = hop.witnesses.as_slice() else {
                    panic!("one source per fixture hop")
                };
                assert_eq!(
                    witness.source,
                    source_ids[expected.source as usize].to_be_bytes()
                );
                checked_versions.insert(witness.clone());
            }
            assert_eq!(
                frame
                    .memories
                    .iter()
                    .take(expected.proof.len())
                    .map(|hit| hit.memory_id)
                    .collect::<BTreeSet<_>>(),
                expected
                    .proof
                    .iter()
                    .map(|hop| source_ids[hop.source as usize])
                    .collect()
            );
            assert!(frame.memories.len() <= 10);
            assert_eq!(
                frame.premise.as_ref().map(|premise| premise.state),
                Some(PremiseStateWire::Supported)
            );
            let terminal = frame
                .memories
                .iter()
                .find(|hit| {
                    hit.memory_id == source_ids[expected.proof.last().unwrap().source as usize]
                })
                .unwrap();
            assert!(
                terminal
                    .claims
                    .iter()
                    .any(|claim| match (&claim.value, &expected.value) {
                        (ClaimValueWire::Entity { entity, .. }, Value::Entity(1)) =>
                            entity.name.as_deref() == Some(site.as_str()),
                        (ClaimValueWire::Literal { text }, Value::Text(expected)) =>
                            text == expected,
                        _ => false,
                    }),
                "required terminal claim omitted from SDK hit: {:?}",
                terminal.claims
            );
        }
    }

    let single_checked =
        checked_recall(&mut writer, checked_request(&single, WantWire::Checked)).await;
    let Some(CheckedAnswerWire::Value { row }) = single_checked.checked_answer.as_deref() else {
        panic!("expected checked single value: {single_checked:?}");
    };
    assert_eq!(checked_entity_id(&row.value), station_id);
    assert_eq!(&row.sources[..], &[route_source.memory]);
    assert_required_prefix(&single_checked, [route_source.memory]);

    let chain_checked =
        checked_recall(&mut writer, checked_request(&chain, WantWire::Checked)).await;
    let Some(CheckedAnswerWire::Value { row }) = chain_checked.checked_answer.as_deref() else {
        panic!("expected checked chain value: {chain_checked:?}");
    };
    assert!(
        matches!(&row.value, CheckedValueWire::Claim { value: NativeClaimValue::Literal { text } }
            if text == &site),
        "{row:?}"
    );
    assert_eq!(
        row.sources.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from(source_ids)
    );
    assert_required_prefix(&chain_checked, source_ids);
    let [path] = &chain_checked.paths[..] else {
        panic!("expected checked chain path: {:?}", chain_checked.paths);
    };
    assert!(path.is_complete());
    assert!(chain_checked
        .trace
        .as_ref()
        .is_some_and(|trace| trace.walk.is_none()));
    assert_eq!(path.edges().len(), 2);

    let mut short_request = checked_request(&chain, WantWire::Checked);
    short_request.max_results = 1;
    let short_checked = checked_recall(&mut writer, short_request).await;
    assert_eq!(
        short_checked.checked_answer.as_deref(),
        Some(&CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::PageBudget
        })
    );
    assert!(!short_checked.evidence_complete && short_checked.paths.is_empty());

    let window = brain_db_sdk::wire::types::RecallTimeWindowWire::range(
        Some(crate::harness::noon_nanos("2001-03-02") as i64),
        None,
    );
    let (_, boosted) = observer
        .recall(&client, cue(&chain).time_window(window).build())
        .await;
    assert_eq!(
        (boosted.branches, boosted.exhausted, boosted.sources),
        (2, 2, 2),
        "{boosted:?}"
    );
    // The required terminal has no known event time. A dated source cannot
    // satisfy a hard event-time predicate on its behalf.
    let mut request = cue(&chain).build();
    request.age_bound_unix_nanos = Some(1);
    let (hard_frame, hard) = observer.recall(&client, request).await;
    assert_eq!(
        (hard.branches, hard.exhausted, hard.sources),
        (2, 2, 0),
        "{hard:?}"
    );
    assert_no_checked_path(&hard_frame);

    let (short, trace) = observer
        .recall(&client, cue(&chain).max_results(1).build())
        .await;
    assert_eq!(
        (
            trace.branches,
            trace.exhausted,
            trace.sources,
            trace.projected
        ),
        (2, 2, 0, 1),
        "{trace:?}"
    );
    assert!(short.memories.is_empty() && !short.evidence_complete && short.trace.is_some());
    assert!(
        short.paths.is_empty(),
        "the checked evidence grant was refused"
    );
    let (historical_frame, historical) = observer
        .recall(&client, cue(&chain).as_of(route_source.ingested_at).build())
        .await;
    assert_eq!(historical.status, "history_unavailable");
    assert_no_checked_path(&historical_frame);
    let (empty, trace) = observer
        .recall(&client, cue(&format!("{anchor} audits")).build())
        .await;
    assert_eq!(
        (trace.branches, trace.exhausted, trace.projected),
        (1, 1, 0),
        "{trace:?}"
    );
    assert_eq!(
        empty.premise.as_ref().map(|premise| premise.state),
        Some(PremiseStateWire::NoEvidence)
    );
    assert_no_checked_path(&empty);

    let extra_site = case.name(2);
    let extra_route = format!("{anchor} routes {extra_site}");
    let extra = lab
        .write(
            &Memory::new(&extra_route).said_on("2001-03-04"),
            &Composition::new()
                .name(&anchor, Kind::Organization)
                .name(&extra_site, Kind::Place)
                .fact(
                    crate::harness::Fact::new(&extra_route, "routes", "routes")
                        .subject(Role::named(&anchor, Kind::Organization))
                        .object(Role::named(&extra_site, Kind::Place)),
                ),
        )
        .await
        .settled();
    let denied_value = format!("unconfirmed{}", case.seed);
    let denied = format!("{extra_site} measures {denied_value}");
    lab.write(
        &Memory::new(&denied),
        &Composition::new().name(&extra_site, Kind::Place).fact(
            crate::harness::Fact::new(&denied, "measures", "measures")
                .subject(Role::named(&extra_site, Kind::Place))
                .object(Role::literal(&denied_value))
                .negative(),
        ),
    )
    .await
    .settled();
    let (joined, trace) = observer.recall(&client, cue(&chain).build()).await;
    assert_eq!(
        (trace.exhausted, trace.projected, trace.sources),
        (2, 1, 2),
        "{trace:?}"
    );
    let prefix: BTreeSet<_> = joined
        .memories
        .iter()
        .take(2)
        .map(|hit| hit.memory_id)
        .collect();
    assert_eq!(prefix, BTreeSet::from(source_ids));
    assert!(!prefix.contains(&extra.memory));
    let proofs = proof_results.lock().unwrap().remove(&trace.id).unwrap();
    let [proof] = proofs.as_slice() else {
        panic!("the denied branch must leave one checked proof: {proofs:?}");
    };
    assert_checked_path(&joined, proof, &["routes", "measures"]);

    let extra_station_id = lab
        .entities()
        .await
        .into_iter()
        .find(|entity| is_named(entity, &extra_site))
        .expect("second station")
        .entity_id;
    let membership = format!("{anchor} routes place");
    let list = checked_recall(
        &mut writer,
        checked_request(&membership, WantWire::CheckedList),
    )
    .await;
    let Some(CheckedAnswerWire::List { rows }) = list.checked_answer.as_deref() else {
        panic!("expected two checked members: {list:?}");
    };
    let members = rows
        .iter()
        .map(|row| (checked_entity_id(&row.value), row.sources.to_vec()))
        .collect::<BTreeMap<_, _>>();
    assert_eq!(
        members,
        BTreeMap::from([
            (station_id, vec![route_source.memory]),
            (extra_station_id, vec![extra.memory]),
        ])
    );
    assert_required_prefix(&list, [route_source.memory, extra.memory]);

    let count = checked_recall(
        &mut writer,
        checked_request(&membership, WantWire::CheckedCount),
    )
    .await;
    let Some(CheckedAnswerWire::Count {
        count: total,
        sources,
    }) = count.checked_answer.as_deref()
    else {
        panic!("expected a checked count: {count:?}");
    };
    assert_eq!(*total, 2);
    assert_eq!(
        sources.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([route_source.memory, extra.memory])
    );
    assert_required_prefix(&count, [route_source.memory, extra.memory]);

    let entities = lab.entities().await;
    let holder = entities
        .iter()
        .find(|entity| is_named(entity, &anchor))
        .unwrap();
    let station = entities
        .iter()
        .find(|entity| is_named(entity, &site))
        .unwrap();
    let alias = format!("Fleet{}Alias", case.seed);
    for (at, entity) in [holder, station].into_iter().enumerate() {
        let (_, reply) = writer
            .call(brain_protocol::RequestBody::EntityUpdate(
                brain_protocol::EntityUpdateRequest {
                    entity_id: entity.entity_id,
                    canonical_name: entity.canonical_name.clone().unwrap(),
                    aliases: vec![alias.clone()],
                    attributes_blob: Vec::new(),
                    act_as: None,
                },
            ))
            .await;
        assert!(
            matches!(reply, brain_protocol::ResponseBody::EntityUpdate(_)),
            "{reply:?}"
        );
        let alias_cue = format!("{alias} routes measures");
        let (frame, trace) = observer.recall(&client, cue(&alias_cue).build()).await;
        if at == 0 {
            assert_eq!((trace.branches, trace.sources), (2, 2), "{trace:?}");
            assert_eq!(
                frame
                    .memories
                    .iter()
                    .take(2)
                    .map(|hit| hit.memory_id)
                    .collect::<BTreeSet<_>>(),
                BTreeSet::from(source_ids),
            );
        } else {
            assert_eq!(
                (trace.status.as_str(), trace.branches, trace.projected),
                ("ambiguous", 0, 0),
                "{trace:?}"
            );
            assert_no_checked_path(&frame);
            let ambiguity =
                checked_recall(&mut writer, checked_request(&alias_cue, WantWire::Checked)).await;
            assert_eq!(
                ambiguity.checked_answer.as_deref(),
                Some(&CheckedAnswerWire::Ambiguous)
            );
        }
    }

    // The subject and object types admit the inverse orientation only when
    // the requested roles can be joined. Rank cannot turn it into a witness.
    let inverse = format!("{site} routes measures");
    let (inverse_frame, trace) = observer.recall(&client, cue(&inverse).build()).await;
    assert_eq!((trace.branches, trace.projected), (0, 0), "{trace:?}");
    assert_no_checked_path(&inverse_frame);

    let pending = Memory::new(format!("{anchor} audits rejected{}", case.seed));
    let negative = Composition::new().name(&anchor, Kind::Organization).fact(
        crate::harness::Fact::new(&pending.text, "audits", "audits")
            .subject(Role::named(&anchor, Kind::Organization))
            .object(Role::literal(&format!("rejected{}", case.seed)))
            .negative(),
    );
    lab.composer.record(&pending.text, negative.reply());
    lab.composer
        .delay(&pending.text, crate::harness::lab::WRITE_DEADLINE / 12);
    let ack = lab.encode_in(SPACE, &pending, false).await;
    let audit = format!("{anchor} audits");
    let (stopped, trace) = observer.recall(&client, cue(&audit).build()).await;
    assert_eq!(
        (trace.status.as_str(), trace.branches, trace.exhausted),
        ("pending_publication", 1, 0),
        "{trace:?}"
    );
    assert!(!stopped.evidence_complete);
    assert_no_checked_path(&stopped);
    let negative_source = lab.follow(ack).await.settled();
    let (denial, trace) = observer.recall(&client, cue(&audit).build()).await;
    assert_eq!(
        (trace.branches, trace.exhausted, trace.projected),
        (1, 1, 1),
        "{trace:?}"
    );
    assert_eq!(
        denial.memories.first().map(|hit| hit.memory_id),
        Some(negative_source.memory)
    );
    assert_eq!(
        denial.premise.as_ref().map(|premise| premise.state),
        Some(PremiseStateWire::Unknown)
    );
    assert_no_checked_path(&denial);

    let denied_target = case.name(3);
    let denied_route = format!("{anchor} routes {denied_target}");
    let denied_source = lab
        .write(
            &Memory::new(&denied_route),
            &Composition::new()
                .name(&anchor, Kind::Organization)
                .name(&denied_target, Kind::Place)
                .fact(
                    crate::harness::Fact::new(&denied_route, "routes", "routes")
                        .subject(Role::named(&anchor, Kind::Organization))
                        .object(Role::named(&denied_target, Kind::Place))
                        .negative(),
                ),
        )
        .await
        .settled();
    let (denial, trace) = observer.recall(&client, cue(&denied_route).build()).await;
    assert_eq!(
        (trace.branches, trace.exhausted, trace.sources),
        (1, 1, 1),
        "{trace:?}"
    );
    assert_eq!(
        denial.memories.first().map(|hit| hit.memory_id),
        Some(denied_source.memory)
    );
    assert_eq!(
        denial.premise.as_ref().map(|premise| premise.state),
        Some(PremiseStateWire::Contradicted)
    );
    assert_no_checked_path(&denial);

    let (_, types) = writer
        .call(brain_protocol::RequestBody::EntityTypeList(
            brain_protocol::EntityTypeListRequest {
                limit: brain_protocol::ENTITY_TYPE_LIST_MAX_LIMIT,
                cursor: Vec::new(),
                act_as: None,
            },
        ))
        .await;
    let brain_protocol::ResponseBody::EntityTypeList(types) = types else {
        panic!("expected the declared beacon type: {types:?}");
    };
    let beacon_type = types
        .items
        .iter()
        .find(|row| row.type_qname == "scenario_lab:Beacon")
        .unwrap_or_else(|| panic!("missing space-local beacon type in {:?}", types.items))
        .entity_type_id;
    let beacon = case.name(4);
    let (_, entity) = writer
        .call(brain_protocol::RequestBody::EntityCreate(
            brain_protocol::EntityCreateRequest {
                entity_type_id: beacon_type,
                canonical_name: beacon.clone(),
                aliases: Vec::new(),
                attributes_blob: Vec::new(),
                session_id: 0,
                act_as: None,
            },
        ))
        .await;
    let brain_protocol::ResponseBody::EntityCreate(beacon_entity) = entity else {
        panic!("expected a typed beacon entity: {entity:?}");
    };
    let maintenance = format!("{site} maintains {beacon}");
    let maintenance_source = lab
        .write(&Memory::new(&maintenance), &Composition::new())
        .await
        .settled();
    let (_, receipt) = writer
        .call(brain_protocol::RequestBody::StatementCreate(
            brain_protocol::StatementCreateRequest {
                subject: station_id,
                object: StatementObjectWire::EntityRef(beacon_entity.entity_id),
                kind: brain_protocol::StatementKindWire::Fact,
                predicate: "scenario_lab:maintains".into(),
                confidence: 1.0,
                evidence: EvidenceRefWire::Inline(vec![maintenance_source.memory.to_be_bytes()]),
                extractor_id: 0,
                valid_from_unix_nanos: 1,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 1,
                session_id: 0,
                act_as: None,
            },
        ))
        .await;
    let brain_protocol::ResponseBody::StatementCreate(maintenance_claim) = receipt else {
        panic!("expected an admitted maintenance claim: {receipt:?}");
    };
    let qualified = format!("{anchor} routes maintains beacon");
    let (frame, trace) = observer.recall(&client, cue(&qualified).build()).await;
    assert_eq!((trace.exhausted, trace.projected, trace.sources), (2, 1, 2));
    let slots = frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.multihop.as_ref())
        .and_then(|trace| trace.slots.as_ref())
        .expect("traced class-qualified cue");
    assert!(slots.rows.iter().any(|slot| matches!(
        slot,
        RecallTraceSlot::AnswerType {
            resolution: RecallTraceSlotResolution::Resolved { value }
        } if *value == beacon_type
    )));
    let proofs = proof_results.lock().unwrap().remove(&trace.id).unwrap();
    let [proof] = proofs.as_slice() else {
        panic!("expected one class-qualified checked proof: {proofs:?}");
    };
    assert_eq!(proof.value, NativeValue::Entity(beacon_entity.entity_id));
    assert_checked_path(&frame, proof, &["routes", "maintains"]);
    let terminal = &frame.paths[0].edges()[1];
    assert_eq!(
        terminal.evidence,
        brain_db_sdk::wire::types::PathEdgeEvidenceWire::Claim {
            statement_id: maintenance_claim.statement_id
        }
    );
    assert_eq!(terminal.memories[0].memory_id, maintenance_source.memory);

    let calibration_value = format!("instrument {}", case.seed);
    let calibration = format!("On 2001-03-02, {site} calibrates {calibration_value}");
    let calibration_source = lab
        .write(
            &Memory::new(&calibration).said_on("2001-03-02"),
            &Composition::new().name(&site, Kind::Place).fact(
                crate::harness::Fact::new(&calibration, "calibrates", "calibrates")
                    .subject(Role::named(&site, Kind::Place))
                    .object(Role::literal(&calibration_value))
                    .at(crate::harness::Time::day("2001-03-02", "2001-03-02")),
            ),
        )
        .await
        .settled();
    assert!(
        lab.statements().await.iter().any(|statement| {
            statement.predicate == "scenario_lab:calibrates"
                && statement.kind == brain_protocol::StatementKindWire::Event
                && statement.subject == station_id
        }),
        "the declared timed event must be projected by extraction"
    );
    let timed_cue = format!("{site} calibrates");
    let mut timed = checked_request(&timed_cue, WantWire::Checked);
    timed.age_bound_unix_nanos = Some(crate::harness::noon_nanos("2001-03-01"));
    let in_window = checked_recall(&mut writer, timed.clone()).await;
    let Some(CheckedAnswerWire::Value { row }) = in_window.checked_answer.as_deref() else {
        panic!("expected the event in the checked time window: {in_window:?}");
    };
    assert!(
        matches!(&row.value, CheckedValueWire::Claim { value: NativeClaimValue::Literal { text } }
            if text == &calibration_value),
        "{row:?}"
    );
    assert_eq!(&row.sources[..], &[calibration_source.memory]);
    timed.age_bound_unix_nanos = Some(crate::harness::noon_nanos("2001-03-03"));
    let outside_window = checked_recall(&mut writer, timed).await;
    assert!(
        matches!(
            outside_window.checked_answer.as_deref(),
            Some(CheckedAnswerWire::Absent | CheckedAnswerWire::Incomplete { .. })
        ),
        "an event outside its checked time window cannot answer: {outside_window:?}"
    );

    let second_maintenance = format!("{extra_site} maintains {beacon}");
    let second_maintenance_source = lab
        .write(&Memory::new(&second_maintenance), &Composition::new())
        .await
        .settled();
    let (_, receipt) = writer
        .call(RequestBody::StatementCreate(
            brain_protocol::StatementCreateRequest {
                subject: extra_station_id,
                object: StatementObjectWire::EntityRef(beacon_entity.entity_id),
                kind: brain_protocol::StatementKindWire::Fact,
                predicate: "scenario_lab:maintains".into(),
                confidence: 1.0,
                evidence: EvidenceRefWire::Inline(vec![second_maintenance_source
                    .memory
                    .to_be_bytes()]),
                extractor_id: 0,
                valid_from_unix_nanos: 1,
                valid_to_unix_nanos: 0,
                event_at_unix_nanos: 0,
                schema_version: 1,
                session_id: 0,
                act_as: None,
            },
        ))
        .await;
    assert!(
        matches!(receipt, ResponseBody::StatementCreate(_)),
        "{receipt:?}"
    );
    let distinct = checked_recall(
        &mut writer,
        checked_request(&qualified, WantWire::CheckedCount),
    )
    .await;
    assert!(
        matches!(
            distinct.checked_answer.as_deref(),
            Some(CheckedAnswerWire::Count { count: 1, .. })
        ),
        "two independent paths to one entity count once: {distinct:?}"
    );

    let disputed_route = format!("{anchor} does not route to {extra_site}");
    let disputed_source = lab
        .write(
            &Memory::new(&disputed_route).said_on("2001-03-04"),
            &Composition::new()
                .name(&anchor, Kind::Organization)
                .name(&extra_site, Kind::Place)
                .fact(
                    crate::harness::Fact::new(&disputed_route, "routes", "routes")
                        .subject(Role::named(&anchor, Kind::Organization))
                        .object(Role::named(&extra_site, Kind::Place))
                        .negative(),
                ),
        )
        .await
        .settled();
    let routes: Vec<_> = lab
        .claims_of(modeled[0])
        .await
        .into_iter()
        .filter(|claim| claim.predicate == "scenario_lab:routes")
        .collect();
    for (source, affirmed) in [(extra.memory, true), (disputed_source.memory, false)] {
        assert!(
            routes.iter().any(|claim| {
                claim.object == StatementObjectWire::EntityRef(extra_station_id)
                    && claim.state == ClaimStateWire::Contested
                    && crate::harness::is_affirmed(claim) == affirmed
                    && matches!(&claim.evidence, EvidenceRefWire::Inline(ids)
                        if ids.contains(&source.to_be_bytes()))
            }),
            "both readings of the same member must be stored as contested: {routes:?}"
        );
    }
    assert!(
        routes.iter().any(|claim| {
            claim.object == StatementObjectWire::EntityRef(station_id)
                && claim.state == ClaimStateWire::Current
        }),
        "the other member stays current: {routes:?}"
    );
    for want in [WantWire::CheckedList, WantWire::CheckedCount] {
        let dispute = checked_recall(&mut writer, checked_request(&membership, want)).await;
        assert_eq!(
            dispute.checked_answer.as_deref(),
            Some(&CheckedAnswerWire::Ambiguous),
            "a contested member cannot certify the rest of the population: {want:?}"
        );
        assert!(dispute.paths.is_empty());
        assert!(
            dispute.memories.iter().any(|memory| {
                memory.memory_id == extra.memory
                    && memory
                        .claims
                        .iter()
                        .any(|claim| claim.currency == ClaimCurrencyWire::Contested)
            }),
            "the disputed proof retains its citing memory and currency: {want:?}"
        );
    }
    let mut ordinary_request = checked_request(&extra_route, WantWire::Passages);
    ordinary_request.want = None;
    let ordinary = writer.call(RequestBody::Recall(ordinary_request)).await.1;
    let ResponseBody::Recall(ordinary) = ordinary else {
        panic!("expected ordinary recall: {ordinary:?}");
    };
    assert!(ordinary.checked_answer.is_none());
    assert!(ordinary.memories.iter().any(|memory| {
        memory.memory_id == extra.memory || memory.memory_id == disputed_source.memory
    }));

    drop(client);
    let lab = lab.pause().await;
    let namespace = MemoryId::from_raw(route_source.memory).namespace();
    lab.with_records(SPACE, namespace, |_, scope, txn, _| {
        let versions = VersionRead::open(txn, scope, None).unwrap();
        for witness in checked_versions {
            assert_eq!(
                witness.claim_stamp,
                stamp(
                    &versions,
                    VersionRow::Statement(StatementId::from_bytes(witness.claim))
                )
            );
            assert_eq!(
                witness.source_stamp,
                stamp(
                    &versions,
                    VersionRow::Memory(MemoryId::from_be_bytes(witness.source))
                )
            );
        }
    });
}

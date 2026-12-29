//! The reference consumes the generated writes. The executor sees only the
//! database and the admitted storage cursor.

#[path = "query_engine/answer_proof_properties.rs"]
mod answer_proof_properties;
#[path = "query_engine/generated.rs"]
mod generated;
#[path = "query_engine/read_path_properties.rs"]
mod read_path_properties;
#[path = "query_engine/reference.rs"]
mod reference;

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{EntityId, MemoryId, StatementObject};
use brain_metadata::query_access::ReadWork;
use brain_metadata::query_access::{ClaimEnd, IndexKey, ReadAdmission, ScopedRead};
use brain_metadata::space_stats::{
    IndexCounts, IndexPrefix, ObservedPrefixCount, PostingEnd, PrefixCount, PrefixPublication,
};
use brain_planner::executor::QueryDeadline;
use brain_planner::query::RowAccessBounds;
use brain_planner::query::{
    execute_rows, AdmittedRow, AggregateExpr, Completion, Depth, Direction, Expansion, Expr, Field,
    IdentityType, IncompleteReason, JoinKey, JoinKind, NullOrder, Operand, OperatorBudget,
    PathSemantics, PhysicalPlan, PhysicalRowPlan, PinnedRowStats, PullError, QueryBudget,
    QueryFault, QueryScope, QueryStop, ReadGrant, ReadRequest, ReadSource, RelationOccurrence,
    RowIdentity, RowOperator, RowPlan, RowShape, RowStatistics, RowStep, Scalar, ScalarType,
    ScopedSeek, SeekConstraint, SortDirection, SortKey, TopKScope, Var, VersionedRow, Witness,
    WorkBudget,
};
use brain_protocol::{
    EvidenceRefWire, RequestBody, ResolvedCell, ResponseBody, StatementCreateRequest,
    StatementKindWire, StatementObjectWire, StatementValueWire,
};
use proptest::prelude::*;
use proptest::test_runner::{Config, RngAlgorithm, TestRng, TestRunner};
use redb::ReadableTableMetadata;

use crate::harness::lab::{PausedLab, WRITE_DEADLINE};
use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, Written, OTHER, SPACE};
use reference::{Citation, Edge, Key, Log, Operation, Path};

const SEED: Var = Var(0);
const FROM: Var = Var(1);
const TO: Var = Var(2);
const END: Var = Var(3);
const COUNT: Var = Var(4);
const MIN: Var = Var(5);
const MAX: Var = Var(6);
const MEMBER: Var = Var(7);
const ENTITY: ScalarType = ScalarType::Identity(IdentityType::Entity);
const SUBJECT: &str = "claims-by-subject";
const OBJECT: &str = "claims-by-object";
const CLAIMS: &str = "claims";
const CORROBORATED: &str = "corroborated_preference";
const NAMES: [&str; 7] = ["Aster", "Birch", "Cedar", "Dahlia", "Elm", "Fir", "Ginkgo"];

#[derive(Clone, Copy, Debug)]
struct Input {
    from: usize,
    to: usize,
    predicate: bool,
}

impl Input {
    fn write(self, stamp: usize) -> (Memory, Composition) {
        let from = NAMES[self.from];
        let to = NAMES[self.to];
        let (verb, base) = if self.predicate {
            ("routes", "route")
        } else {
            ("links", "link")
        };
        let clause = format!("{from} {verb} {to}");
        let fact = Fact::new(&clause, base, base)
            .subject(Role::named(from, Kind::Organization))
            .object(Role::named(to, Kind::Organization));
        (
            Memory::new(format!("{clause}. Publication {stamp:08}.")),
            Composition::new()
                .name(from, Kind::Organization)
                .name(to, Kind::Organization)
                .fact(fact),
        )
    }
}

fn inputs(extra: impl IntoIterator<Item = (usize, usize, bool)>) -> Vec<Input> {
    let mut unique = std::collections::BTreeSet::new();
    (0..4)
        .map(|from| (from, from + 1, false))
        .chain([(0, 1, true), (2, 0, false), (5, 6, false)])
        .chain(extra)
        .filter(|&(from, to, predicate)| from != to && unique.insert((from, to, predicate)))
        .map(|(from, to, predicate)| Input {
            from,
            to,
            predicate,
        })
        .collect()
}

fn now() -> u64 {
    u64::try_from(
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )
    .unwrap()
}

struct Fixture {
    lab: Lab,
    names: Vec<Key>,
    log: Log,
    namespace: brain_core::NamespaceId,
    first_cutoff: u64,
    old: (Edge, String),
}

async fn populate(mut lab: Lab, edges: &[Input], concurrently: bool) -> Fixture {
    lab.create_other_space().await;
    let (memory, composition) = edges[0].write(0);
    let first = lab.write(&memory, &composition).await.settled();
    let first_cutoff = now();
    // Identical spellings in a different generation must never bind this plan.
    lab.write_in(OTHER, &memory, &composition).await.settled();
    let remaining: Vec<_> = edges
        .iter()
        .enumerate()
        .skip(1)
        .map(|(i, edge)| edge.write(i))
        .collect();
    let mut writes = vec![first];
    if concurrently {
        writes.extend(lab.write_together(&remaining, 4).await);
    } else {
        for (memory, composition) in &remaining {
            writes.push(lab.write(memory, composition).await);
        }
    }
    let names: Vec<_> = {
        let entities = lab.entities().await;
        NAMES
            .iter()
            .map(|name| {
                entities
                    .iter()
                    .find(|row| row.canonical_name.as_deref() == Some(name))
                    .unwrap_or_else(|| panic!("{name} must bind in the written generation"))
                    .entity_id
            })
            .collect()
    };
    let statements = lab.statements().await;
    let mut log = Log::default();
    let mut old = None;
    for (index, (input, written)) in edges.iter().zip(writes).enumerate() {
        let Written { memory, .. } = written.settled();
        let (from, to) = (names[input.from], names[input.to]);
        let matched = statements
            .iter()
            .find(|row| {
                let EvidenceRefWire::Inline(citations) = &row.evidence;
                row.subject == from
                    && row.object == StatementObjectWire::EntityRef(to)
                    && citations.contains(&memory.to_be_bytes())
            })
            .unwrap_or_else(|| panic!("source {index} must publish its generated edge"));
        let edge = Edge {
            from,
            to,
            claim: matched.statement_id,
            source: memory,
        };
        log.append(if index == 0 { 0 } else { 1 }, Operation::Publish(edge));
        if index == 0 {
            old = Some((edge, matched.predicate.clone()));
        }
    }
    let old = old.unwrap();
    let namespace = MemoryId::from_raw(old.0.source).namespace();
    Fixture {
        lab,
        names,
        log,
        namespace,
        first_cutoff,
        old,
    }
}

fn entity(id: Key) -> Scalar {
    Scalar::Identity(IdentityType::Entity, id)
}

fn ascending(var: Var) -> SortKey {
    SortKey {
        var,
        direction: SortDirection::Ascending,
        nulls: NullOrder::Last,
    }
}

fn source(name: &str, occurrence: u32, fields: &[Var], key: Option<Var>) -> ReadSource {
    ReadSource::new(
        name,
        RelationOccurrence(occurrence),
        RowShape::new(
            fields
                .iter()
                .map(|&var| Field::required(var, ENTITY))
                .collect(),
        )
        .unwrap(),
        key.into_iter().map(ascending).collect(),
    )
    .unwrap()
}

#[derive(Clone, Copy)]
struct Walk {
    seed: Key,
    target: Option<Key>,
    reverse: bool,
    depth: usize,
}

impl Walk {
    fn logical(self, scope: QueryScope) -> RowPlan {
        let node = |operator, inputs| RowPlan::new(scope, operator, inputs).unwrap();
        let seed = node(
            RowOperator::Seek {
                source: source("entity", 0, &[SEED], Some(SEED)),
                constraint: SeekConstraint::Prefix(Box::new([(SEED, entity(self.seed))])),
            },
            vec![],
        );
        let edges = node(
            RowOperator::Scan(source(CLAIMS, 1, &[FROM, TO], None)),
            vec![],
        );
        let path = node(
            RowOperator::Expand(Expansion {
                seed: SEED,
                from: FROM,
                to: TO,
                endpoint: END,
                direction: if self.reverse {
                    Direction::Reverse
                } else {
                    Direction::Forward
                },
                depth: Depth::new(self.depth, self.depth, NonZeroUsize::new(4).unwrap()).unwrap(),
                paths: PathSemantics::Simple,
            }),
            vec![seed, edges],
        );
        match self.target {
            Some(target) => node(
                RowOperator::Filter(Expr::Compare(
                    brain_planner::query::Comparison::Equal,
                    Operand::Field(END),
                    Operand::Literal(entity(target)),
                )),
                vec![path],
            ),
            None => path,
        }
    }
}

struct Catalog {
    scope: QueryScope,
    counts: IndexCounts,
    indexes: [ReadSource; 2],
}

impl RowStatistics for Catalog {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn publication(&self) -> PrefixPublication {
        PrefixPublication {
            selected: self.counts.record(),
            applied: self.counts.record(),
        }
    }

    fn indexes(&self, source: &ReadSource) -> &[ReadSource] {
        if source.name() == CLAIMS {
            &self.indexes
        } else {
            &[]
        }
    }

    fn supports(&self, _: &ReadSource, _: RowAccessBounds<'_>) -> bool {
        true
    }

    fn next_key(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Option<Var> {
        match (source.name(), seek) {
            (SUBJECT | OBJECT, None) => source.order().first().map(|key| key.var),
            _ => None,
        }
    }

    fn prefix(
        &self,
        source: &ReadSource,
        constraint: Option<&SeekConstraint>,
        grant: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        grant.charge().ok()?;
        let endpoint = match constraint {
            Some(SeekConstraint::Prefix(prefix)) => {
                prefix.first().map(|(_, scalar)| (key(scalar), None))
            }
            _ => None,
        };
        let prefix = match source.name() {
            SUBJECT => IndexPrefix::Endpoint(PostingEnd::Forward, endpoint),
            OBJECT => IndexPrefix::Endpoint(PostingEnd::Reverse, endpoint),
            CLAIMS => IndexPrefix::Predicate(None),
            "entity" => {
                return Some(ObservedPrefixCount::Exact(PrefixCount {
                    postings: 1,
                    nonempty_children: 1,
                }));
            }
            _ => unreachable!(),
        };
        Some(ObservedPrefixCount::Exact(
            self.counts.count(prefix).unwrap(),
        ))
    }
}

fn key(value: &Scalar) -> Key {
    let Scalar::Identity(IdentityType::Entity, id) = value else {
        panic!("the plan projects an entity")
    };
    *id
}

fn open_key(request: ReadRequest<'_, '_>) -> Result<IndexKey, PullError> {
    let binding = || {
        request
            .lookup()
            .or_else(|| match request.constraint() {
                Some(SeekConstraint::Prefix(prefix)) => Some(prefix.as_ref()),
                _ => None,
            })
            .and_then(|prefix| prefix.first())
            .map(|(_, value)| EntityId::from_bytes(key(value)))
            .ok_or_else(|| PullError::from(QueryFault::SourceContract))
    };
    match request.source().name() {
        "entity" => Ok(IndexKey::Entity(binding()?)),
        CLAIMS => Ok(IndexKey::Claims),
        SUBJECT | OBJECT => Ok(IndexKey::Endpoint {
            end: if request.source().name() == SUBJECT {
                ClaimEnd::Subject
            } else {
                ClaimEnd::Object
            },
            entity: binding()?,
            predicate: None,
        }),
        _ => Err(QueryFault::SourceContract.into()),
    }
}

#[derive(Clone, Copy)]
struct Grant {
    rows: usize,
    work: usize,
    bytes: usize,
    within: Duration,
}

const EXACT: Grant = Grant {
    rows: 1_000_000,
    work: 10_000_000,
    bytes: 32 * 1024 * 1024,
    within: Duration::from_secs(30),
};

#[derive(Debug)]
struct Output {
    bindings: Vec<Vec<Scalar>>,
    proofs: Vec<Vec<Citation>>,
    completion: Completion,
    stop: Option<QueryStop>,
    charged_rows: usize,
    charged_work: usize,
    peak_frontier: usize,
}

impl Output {
    fn paths(&self) -> Vec<Path> {
        let mut paths: Vec<_> = self
            .bindings
            .iter()
            .zip(&self.proofs)
            .map(|(values, citations)| Path {
                endpoint: key(&values[1]),
                citations: citations.clone(),
            })
            .collect();
        paths.sort_unstable();
        paths
    }

    fn assert_stop(&self, expected: QueryStop) {
        assert_eq!(self.stop, Some(expected));
        let Completion::Incomplete(reasons) = self.completion else {
            panic!("a stopped query must be incomplete")
        };
        assert!(reasons.contains(IncompleteReason::Stopped(expected)));
    }
}

fn execute(seek: &ScopedSeek<'_>, plan: &PhysicalRowPlan, grant: Grant) -> Output {
    let scope = seek.scope();
    let source = seek.source(open_key, |admitted, output, budget| {
        let RowIdentity::Stored(version) = admitted.identity(scope)? else {
            unreachable!()
        };
        match admitted {
            AdmittedRow::Entity(_) => output.push(&entity(version.id))?,
            AdmittedRow::Claim(claim) => {
                let (Some(from), StatementObject::Entity(to)) =
                    (claim.subject().as_entity(), claim.object())
                else {
                    return Ok(false);
                };
                output.push(&entity(from.to_bytes()))?;
                output.push(&entity(to.to_bytes()))?;
                for &memory in claim.evidence().sample() {
                    let source = seek
                        .read()
                        .admitted_source_version(memory, &mut ReadGrant::new(budget)?)
                        .map_err(brain_planner::query::read_error)?
                        .ok_or(QueryFault::SourceContract)?;
                    let witness = Witness::reference(
                        output.contract().occurrences()[0],
                        version,
                        VersionedRow {
                            scope,
                            kind: IdentityType::Memory,
                            id: memory.to_be_bytes(),
                            recorded_from: source.recorded_from(),
                        },
                    )
                    .map_err(QueryFault::from)?;
                    output.witness(witness, budget)?;
                }
            }
        }
        Ok(true)
    });
    let mut budget = WorkBudget::new(
        grant.rows,
        grant.work,
        grant.bytes,
        QueryDeadline::new(Instant::now() + grant.within, Arc::default()),
    )
    .unwrap();
    let mut cursor = execute_rows(plan, &source, &mut budget).unwrap();
    let mut bindings = Vec::new();
    let mut proofs = Vec::new();
    let stop = loop {
        match cursor.next().unwrap() {
            RowStep::Row(row) => {
                let mut citations = Vec::new();
                cursor.visit_required_witnesses(&row, |witness| {
                    let source = witness
                        .source()
                        .expect("a generated edge has a visible citation");
                    assert_eq!(scope, source.scope);
                    citations.push(Citation(witness.row().id, u128::from_be_bytes(source.id)));
                });
                bindings.push(row.row().values().to_vec());
                proofs.push(citations);
            }
            RowStep::Exhausted => break None,
            RowStep::Stopped(stop) => break Some(stop),
        }
    };
    Output {
        bindings,
        proofs,
        stop,
        completion: cursor.completion(),
        charged_rows: grant.rows - cursor.budget().remaining_rows(),
        charged_work: grant.work - cursor.budget().remaining_work(),
        peak_frontier: cursor.budget().peak_frontier_bytes(),
    }
}

fn lower(plan: &RowPlan, stats: Option<PinnedRowStats<'_>>) -> Box<PhysicalRowPlan> {
    let PhysicalPlan::Rows(plan) = PhysicalPlan::lower_rows(
        plan,
        stats,
        QueryBudget::new(OperatorBudget::new(
            EXACT.rows as u64,
            EXACT.rows as u64,
            EXACT.bytes as u64,
            EXACT.rows as u64,
        )),
        Instant::now() + EXACT.within,
    )
    .unwrap() else {
        unreachable!()
    };
    plan
}

fn pinned<T>(
    lab: &PausedLab,
    namespace: brain_core::NamespaceId,
    cutoff: Option<u64>,
    valid_at: Option<u64>,
    run: impl FnOnce(&ScopedSeek<'_>, &Catalog) -> T,
) -> T {
    lab.with_records(SPACE, namespace, |identity, scope, txn, keys| {
        let counts = IndexCounts::open(txn, scope).unwrap();
        let admission = ReadAdmission::new(keys, &|_, _| true, &|_| true)
            .with_evidence_limit(brain_core::nodes::statement::INLINE_EVIDENCE_CAP);
        let read = ScopedRead::open(txn, scope, cutoff, valid_at, admission).unwrap();
        let scope = QueryScope::from_authorized(identity);
        let seek = ScopedSeek::new(read, scope);
        let inventory = Catalog {
            scope,
            counts,
            indexes: [
                source(SUBJECT, 1, &[FROM, TO], Some(FROM)),
                source(OBJECT, 1, &[FROM, TO], Some(TO)),
            ],
        };
        run(&seek, &inventory)
    })
}

async fn native_cell(lab: &mut Lab, edge: Edge, predicate: &str, cutoff: Option<u64>) {
    let observed = lab
        .recall_cell(
            ResolvedCell {
                subject: edge.from,
                predicate: predicate.into(),
            },
            cutoff,
        )
        .await;
    let first = observed
        .frame
        .claims
        .iter()
        .find(|claim| claim.statement_id == edge.claim)
        .unwrap();
    assert!(first.evidence.contains(&edge.source));
}

fn assert_reference(seek: &ScopedSeek<'_>, inventory: &Catalog, walk: Walk, expected: &[Path]) {
    let logical = walk.logical(seek.scope());
    let stats = seek.read().record().map(|record| {
        PinnedRowStats::new(
            inventory,
            PrefixPublication {
                selected: Some(record),
                applied: inventory.publication().applied,
            },
        )
    });
    let planned = lower(&logical, stats);
    assert_eq!(
        planned.explain_row_plan(),
        lower(&logical, stats).explain_row_plan()
    );
    for plan in [lower(&logical, None), planned] {
        let actual = execute(seek, &plan, EXACT);
        assert_eq!(actual.completion, Completion::Complete);
        assert!(actual
            .bindings
            .iter()
            .all(|row| row[0] == entity(walk.seed)));
        assert_eq!(actual.paths(), expected);
    }
    let distinct = RowPlan::new(
        seek.scope(),
        RowOperator::Distinct(Box::new([END])),
        vec![walk.logical(seek.scope())],
    )
    .unwrap();
    let aggregate = RowPlan::new(
        seek.scope(),
        RowOperator::Aggregate {
            group: Box::new([]),
            values: Box::new([
                (COUNT, AggregateExpr::Count { value: None }),
                (MIN, AggregateExpr::Min(END)),
                (MAX, AggregateExpr::Max(END)),
            ]),
        },
        vec![distinct],
    )
    .unwrap();
    let members = reference::distinct_endpoints(expected);
    let absent = Scalar::Null(ENTITY);
    let actual = execute(seek, &lower(&aggregate, stats), EXACT);
    assert_eq!(actual.completion, Completion::Complete);
    assert_eq!(
        actual.bindings,
        [vec![
            Scalar::Unsigned(members.len() as u64),
            members
                .first()
                .copied()
                .map(entity)
                .unwrap_or_else(|| absent.clone()),
            members.last().copied().map(entity).unwrap_or(absent),
        ]]
    );

    let grouped = RowPlan::new(
        seek.scope(),
        RowOperator::Aggregate {
            group: Box::new([END]),
            values: Box::new([(COUNT, AggregateExpr::Count { value: None })]),
        },
        vec![walk.logical(seek.scope())],
    )
    .unwrap();
    let actual = execute(seek, &lower(&grouped, stats), EXACT);
    assert_eq!(actual.completion, Completion::Complete);
    let groups: std::collections::BTreeMap<_, _> = actual
        .bindings
        .iter()
        .map(|row| (key(&row[0]), row[1].clone()))
        .collect();
    let mut expected_groups = std::collections::BTreeMap::new();
    for path in expected {
        let Scalar::Unsigned(count) = expected_groups
            .entry(path.endpoint)
            .or_insert(Scalar::Unsigned(0))
        else {
            unreachable!()
        };
        *count += 1;
    }
    assert_eq!(groups, expected_groups);

    let member = walk.target.unwrap_or(walk.seed);
    let point = RowPlan::new(
        seek.scope(),
        RowOperator::Seek {
            source: source("entity", 2, &[MEMBER], Some(MEMBER)),
            constraint: SeekConstraint::Prefix(Box::new([(MEMBER, entity(member))])),
        },
        vec![],
    )
    .unwrap();
    let join = RowPlan::new(
        seek.scope(),
        RowOperator::Join {
            kind: JoinKind::Semi,
            keys: Box::new([JoinKey {
                left: END,
                right: MEMBER,
            }]),
            residual: None,
        },
        vec![walk.logical(seek.scope()), point],
    )
    .unwrap();
    let actual = execute(seek, &lower(&join, stats), EXACT);
    assert_eq!(actual.completion, Completion::Complete);
    assert_eq!(
        actual.paths(),
        expected
            .iter()
            .filter(|path| path.endpoint == member)
            .cloned()
            .collect::<Vec<_>>()
    );

    let page = RowPlan::new(
        seek.scope(),
        RowOperator::TopK {
            keys: Box::new([ascending(END)]),
            limit: NonZeroUsize::MIN,
            scope: TopKScope::Display,
        },
        vec![logical],
    )
    .unwrap();
    let actual = execute(seek, &lower(&page, stats), EXACT);
    assert_eq!(actual.completion, Completion::Complete);
    assert_eq!(
        actual.bindings.first().map(|row| key(&row[1])),
        members.first().copied(),
    );
    assert!(actual.paths().iter().all(|path| expected.contains(path)));
}

#[test]
fn generated_plans_match_the_reference() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .unwrap();
    let seed = [53; 32];
    let mut runner = TestRunner::new_with_rng(
        Config {
            cases: 3,
            max_shrink_iters: 4,
            failure_persistence: None,
            ..Config::default()
        },
        TestRng::from_seed(RngAlgorithm::ChaCha, &seed),
    );
    let generated = (
        prop::collection::vec((0usize..5, 0usize..5, any::<bool>()), 0..10),
        1usize..=4,
    );
    runner
        .run(&generated, |(extra, depth)| {
            runtime.block_on(async {
                let Fixture {
                    mut lab,
                    names,
                    mut log,
                    namespace,
                    first_cutoff,
                    old,
                } = populate(Lab::boot(Setup::default()).await, &inputs(extra), false).await;
                native_cell(&mut lab, old.0, &old.1, Some(first_cutoff)).await;
                lab.retract_claim(old.0.claim).await;
                log.append(2, Operation::Retract(old.0.claim));
                let lab = lab.pause().await;
                for (cutoff, epoch) in [(Some(first_cutoff), 0), (None, 2)] {
                    pinned(&lab, namespace, cutoff, None, |seek, catalog| {
                        for reverse in [false, true] {
                            let (seed, target) = if reverse {
                                (names[4], names[0])
                            } else {
                                (names[0], names[4])
                            };
                            for target in [None, Some(target), Some(names[6])] {
                                let walk = Walk {
                                    seed,
                                    target,
                                    reverse,
                                    depth,
                                };
                                let expected = log.paths(epoch, seed, target, reverse, depth);
                                assert_reference(seek, catalog, walk, &expected);
                            }
                        }
                    });
                }
            });
            Ok(())
        })
        .unwrap_or_else(|error| panic!("seed {seed:?}: {error}"));
}

/// Linux reports VmHWM in KiB for the scenario process, including its shard.
fn peak_rss_kib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .unwrap()
        .lines()
        .find_map(|line| {
            line.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
        .expect("scenario process peak RSS")
}

fn measure(
    label: &str,
    seek: &ScopedSeek<'_>,
    plan: &PhysicalRowPlan,
    expected: &[Path],
) -> Output {
    const SAMPLES: usize = 100;
    assert_eq!(execute(seek, plan, EXACT).paths(), expected);
    let mut timings = Vec::with_capacity(SAMPLES);
    let mut last = None;
    for _ in 0..SAMPLES {
        let started = Instant::now();
        let output = execute(seek, plan, EXACT);
        timings.push(started.elapsed());
        assert_eq!(output.completion, Completion::Complete);
        assert_eq!(output.paths(), expected);
        last = Some(output);
    }
    timings.sort_unstable();
    let last = last.unwrap();
    println!(
        "{label} samples={SAMPLES} p50_us={} p99_us={} peak_rss_kib={} rows={} work={} frontier_peak_bytes={}",
        timings[49].as_micros(),
        timings[98].as_micros(),
        peak_rss_kib(),
        last.charged_rows,
        last.charged_work,
        last.peak_frontier,
    );
    last
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_large_plans_respect_work_and_visibility() {
    const MEMORIES: usize = 10_000;
    // The batch leaves room in the publisher's stage stream for every write.
    const BATCH: usize = 64;
    const INLINE: usize = brain_core::nodes::statement::INLINE_EVIDENCE_CAP;
    let workload = inputs((0..5).flat_map(|from| {
        (0..5).flat_map(move |to| {
            [false, true]
                .into_iter()
                .map(move |predicate| (from, to, predicate))
        })
    }));
    let Fixture {
        mut lab,
        names,
        log,
        namespace,
        old,
        ..
    } = populate(
        Lab::boot(Setup::default().without_generated_links()).await,
        &workload,
        true,
    )
    .await;
    let mut overflow_sources = Vec::new();
    let mut connected_at = Instant::now();
    lab.renew_primary_connections().await;
    for batch in (0..MEMORIES).step_by(BATCH) {
        if connected_at.elapsed() >= WRITE_DEADLINE {
            connected_at = Instant::now();
            lab.renew_primary_connections().await;
        }
        let memories: Vec<_> = (batch..(batch + BATCH).min(MEMORIES))
            .map(|index| {
                (
                    Memory::new(format!(
                        "Disconnected material indexed under serial {index:08}."
                    )),
                    Composition::new(),
                )
            })
            .collect();
        for written in lab.write_together(&memories, 4).await {
            let written = written.settled();
            if overflow_sources.len() <= INLINE {
                overflow_sources.push(written.memory);
            }
        }
    }
    let from = crate::harness::noon_nanos("2025-01-01");
    let until = crate::harness::noon_nanos("2025-01-02");
    let overflow = extend_evidence(&lab, names[5], from, until, &overflow_sources).await;
    lab.renew_primary_connections().await;
    native_cell(&mut lab, old.0, &old.1, None).await;
    let walk = Walk {
        seed: names[0],
        target: Some(names[4]),
        reverse: false,
        depth: 2,
    };
    let expected = log.paths(1, walk.seed, walk.target, walk.reverse, walk.depth);
    assert!(!expected.is_empty());
    let lab = lab.pause().await;
    let before = pinned(&lab, namespace, None, None, |seek, catalog| {
        let memories = seek
            .read()
            .transaction()
            .open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
            .unwrap();
        assert!(memories.len().unwrap() >= MEMORIES as u64);
        assert_overflow(seek, overflow, &overflow_sources);
        let logical = walk.logical(seek.scope());
        let stats = PinnedRowStats::new(
            catalog,
            PrefixPublication {
                selected: seek.read().record(),
                applied: catalog.publication().applied,
            },
        );
        let plan = lower(&logical, Some(stats));
        let baseline = measure("scan", seek, &lower(&logical, None), &expected);
        let exact = measure("optimized", seek, &plan, &expected);
        assert!(exact.charged_rows <= baseline.charged_rows);
        for (grant, stop) in [
            (
                Grant {
                    rows: exact.charged_rows - 1,
                    ..EXACT
                },
                QueryStop::Rows,
            ),
            (
                Grant {
                    work: exact.charged_work / 2,
                    ..EXACT
                },
                QueryStop::Work,
            ),
            (
                Grant {
                    bytes: 2048,
                    ..EXACT
                },
                QueryStop::Frontier,
            ),
            (
                Grant {
                    within: Duration::ZERO,
                    ..EXACT
                },
                QueryStop::Deadline,
            ),
        ] {
            let bounded = execute(seek, &plan, grant);
            bounded.assert_stop(stop);
            assert!(bounded
                .paths()
                .iter()
                .all(|path| expected.iter().any(|full| {
                    path.endpoint == full.endpoint
                        && path
                            .citations
                            .iter()
                            .all(|citation| full.citations.contains(citation))
                })));
        }
        let count = RowPlan::new(
            seek.scope(),
            RowOperator::Aggregate {
                group: Box::new([]),
                values: Box::new([(COUNT, AggregateExpr::Count { value: None })]),
            },
            vec![logical],
        )
        .unwrap();
        let count = lower(&count, Some(stats));
        let counted = execute(seek, &count, EXACT);
        assert_eq!(counted.completion, Completion::Complete);
        assert_eq!(
            counted.bindings,
            [vec![Scalar::Unsigned(expected.len() as u64)]]
        );
        let clipped = execute(seek, &count, Grant { rows: 1, ..EXACT });
        clipped.assert_stop(QueryStop::Rows);
        assert!(
            clipped.bindings.is_empty(),
            "a truncated input cannot prove a count"
        );
        exact.paths()
    });
    let mut lab = lab.reopen().await;
    native_cell(&mut lab, old.0, &old.1, None).await;
    let lab = lab.pause().await;
    pinned(&lab, namespace, None, None, |seek, catalog| {
        assert_overflow(seek, overflow, &overflow_sources);
        let stats = PinnedRowStats::new(
            catalog,
            PrefixPublication {
                selected: seek.read().record(),
                applied: catalog.publication().applied,
            },
        );
        let plan = lower(&walk.logical(seek.scope()), Some(stats));
        assert_eq!(measure("reopened", seek, &plan, &expected).paths(), before);
    });
    for (at, visible) in [
        (from - 1, false),
        (from, true),
        (until - 1, true),
        (until, false),
    ] {
        pinned(&lab, namespace, None, Some(at), |seek, _| {
            let mut budget = WorkBudget::new(
                EXACT.rows,
                EXACT.work,
                EXACT.bytes,
                QueryDeadline::new(Instant::now() + EXACT.within, Arc::default()),
            )
            .unwrap();
            let id = brain_core::StatementId::from_bytes(overflow);
            let item = seek
                .read()
                .claim(
                    IndexKey::Claim(id),
                    id,
                    None,
                    &mut ReadGrant::new(&mut budget).unwrap(),
                )
                .unwrap();
            assert_eq!(
                matches!(item, brain_metadata::query_access::CursorItem::Claim(_)),
                visible
            );
        });
    }
}

async fn extend_evidence(
    lab: &Lab,
    subject: Key,
    valid_from: u64,
    valid_until: u64,
    sources: &[u128],
) -> Key {
    let mut writer = lab
        .space_client(SPACE, brain_metadata::api_keys::bits::FULL)
        .await;
    let mut claim = None;
    for chunk in sources.chunks(brain_core::nodes::statement::INLINE_EVIDENCE_CAP) {
        let (_, response) = writer
            .call(RequestBody::StatementCreate(StatementCreateRequest {
                subject,
                object: StatementObjectWire::Value(StatementValueWire::Text("Birch".into())),
                kind: StatementKindWire::Preference,
                predicate: format!("{}:{CORROBORATED}", SPACE.namespace),
                confidence: 1.0,
                evidence: EvidenceRefWire::Inline(
                    chunk.iter().map(|memory| memory.to_be_bytes()).collect(),
                ),
                extractor_id: 0,
                valid_from_unix_nanos: valid_from,
                valid_to_unix_nanos: valid_until,
                event_at_unix_nanos: 0,
                schema_version: 1,
                session_id: 0,
                act_as: None,
            }))
            .await;
        let ResponseBody::StatementCreate(created) = response else {
            panic!("citing another source must publish the claim: {response:?}");
        };
        assert!(claim.is_none_or(|prior| prior == created.statement_id));
        claim = Some(created.statement_id);
    }
    claim.expect("at least one source was written")
}

fn assert_overflow(seek: &ScopedSeek<'_>, id: Key, sources: &[u128]) {
    use brain_metadata::query_access::CursorItem;
    let mut budget = WorkBudget::new(
        EXACT.rows,
        EXACT.work,
        EXACT.bytes,
        QueryDeadline::new(Instant::now() + EXACT.within, Arc::default()),
    )
    .unwrap();
    let statement = brain_core::StatementId::from_bytes(id);
    let CursorItem::Claim(claim) = seek
        .read()
        .recorded_claim(
            IndexKey::Claim(statement),
            statement,
            None,
            &mut ReadGrant::new(&mut budget).unwrap(),
        )
        .unwrap()
    else {
        panic!("the corroborated claim must remain visible");
    };
    assert!(claim.evidence().count() as usize >= sources.len());
    assert!(sources
        .iter()
        .all(|source| claim.cites(MemoryId::from_raw(*source))));
}

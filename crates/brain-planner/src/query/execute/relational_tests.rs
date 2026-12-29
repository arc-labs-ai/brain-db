use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_storage::{NamespaceUuid, SpaceIdentity};

use crate::executor::QueryDeadline;
use crate::query::{
    execute_required_rows, execute_rows, AggregateExpr, BranchId, CandidateCoverage, Completion,
    Depth, Direction, EvidenceProjection, Expansion, Expr, Field, IncompleteReason, JoinKey,
    JoinKind, NullOrder, PathSemantics, ProjectedRow, Projection, PullError, QueryFault, QueryStop,
    ReadDeclaration, ReadDomain, ReadOutcome, ReadPinIdentity, ReadRequest, ReadStatus,
    RequiredBranch, RequiredProofEvent, RequiredRowSource, RowConsumption, RowPull, RowSource,
    RowStep, ScalarType, SortDirection, SortKey, TimeAxis, TimeRange, TopKScope, WorkBudget,
};

use super::*;

const SEED: Var = Var(0);
const FROM: Var = Var(1);
const TO: Var = Var(2);
const END: Var = Var(3);
const OTHER: Var = Var(4);
const AMOUNT: Var = Var(5);
const COUNT: Var = Var(6);
const PRESENT: Var = Var(7);
const MIN: Var = Var(8);
const MAX: Var = Var(9);
const ENTITY: ScalarType = ScalarType::Identity(IdentityType::Entity);

struct FixtureRow {
    id: u8,
    values: Vec<Scalar>,
    representative: IdentityType,
    coordinates: Option<Vec<(u8, u64, u8)>>,
}

struct Fixture {
    scope: QueryScope,
    relations: Vec<Vec<FixtureRow>>,
    indexed: Cell<usize>,
    incomplete: bool,
    withheld: Option<u8>,
    missing: Option<u8>,
}

impl Fixture {
    fn new(relations: Vec<Vec<FixtureRow>>) -> Self {
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_u128(1)),
            uuid::Uuid::from_u128(1),
        )
        .unwrap();
        Self {
            scope: QueryScope::from_authorized(identity),
            relations,
            indexed: Cell::new(0),
            incomplete: false,
            withheld: None,
            missing: None,
        }
    }

    fn node(&self, operator: RowOperator, inputs: Vec<PhysicalRowPlan>) -> PhysicalRowPlan {
        PhysicalRowPlan::new(
            self.scope,
            operator,
            inputs,
            OperatorBudget::default(),
            Estimate::Unknown,
        )
        .unwrap()
    }

    fn scan(
        &self,
        name: &str,
        occurrence: u32,
        fields: Vec<Field>,
        order: Vec<SortKey>,
    ) -> PhysicalRowPlan {
        self.node(
            RowOperator::Scan(source(name, occurrence, fields, order)),
            vec![],
        )
    }

    fn stored(&self, id: u8, kind: IdentityType) -> VersionedRow {
        VersionedRow {
            scope: self.scope,
            kind,
            id: [id; 16],
            recorded_from: RecordStamp::new(u64::from(id), 1, 0),
        }
    }
}

fn source(name: &str, occurrence: u32, fields: Vec<Field>, order: Vec<SortKey>) -> ReadSource {
    ReadSource::new(
        name,
        RelationOccurrence(occurrence),
        RowShape::new(fields).unwrap(),
        order,
    )
    .unwrap()
}

fn ascending(var: Var) -> SortKey {
    SortKey {
        var,
        direction: SortDirection::Ascending,
        nulls: NullOrder::Last,
    }
}

impl RowSource for Fixture {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        budget.charge(1)?;
        let source = request.source();
        let contract = request.contract();
        let occurrence = source.occurrence();
        let relation = &self.relations[occurrence.0 as usize];
        let mut rows: Box<dyn Iterator<Item = &FixtureRow>> = if let Some(probe) = request.lookup()
        {
            self.indexed.set(self.indexed.get() + 1);
            let matched = relation
                .iter()
                .filter(|row| {
                    probe.iter().all(|(var, value)| {
                        row.values[contract.shape().position(*var).unwrap()] == *value
                    })
                })
                .collect::<Vec<_>>();
            Box::new(matched.into_iter())
        } else {
            Box::new(relation.iter())
        };
        Ok(Box::new(move |budget: &mut WorkBudget| loop {
            budget.charge(1)?;
            let Some(fixture) = rows.next() else {
                if self.incomplete {
                    budget.mark_incomplete(IncompleteReason::IncompleteSource);
                }
                return Ok(RowStep::Exhausted);
            };
            budget.candidate()?;
            let stored = self.stored(fixture.id, fixture.representative);
            let memory = self.stored(fixture.id, IdentityType::Memory);
            let mut row = ProjectedRow::new(contract, budget)?;
            for value in &fixture.values {
                row.push(value)?;
            }
            if let Some(coordinates) = &fixture.coordinates {
                let mut admitted = false;
                for &(claim, record, source) in coordinates {
                    budget.charge(1)?;
                    if self.withheld == Some(source) {
                        continue;
                    }
                    let claim = VersionedRow {
                        recorded_from: RecordStamp::new(record, 1, 0),
                        ..self.stored(claim, IdentityType::Claim)
                    };
                    row.witness(
                        Witness::reference(
                            occurrence,
                            claim,
                            self.stored(source, IdentityType::Memory),
                        )
                        .unwrap(),
                        budget,
                    )?;
                    admitted = true;
                }
                if !admitted {
                    continue;
                }
            } else {
                row.witness(
                    Witness::new(occurrence, stored, memory, Span::new(0, 1).unwrap()).unwrap(),
                    budget,
                )?;
            }
            return Ok(RowStep::Row(row.finish(RowIdentity::Stored(stored))?));
        }))
    }
}

fn entity(id: u8) -> Scalar {
    Scalar::Identity(IdentityType::Entity, [id; 16])
}

fn row(id: u8, values: impl Into<Vec<Scalar>>) -> FixtureRow {
    FixtureRow {
        id,
        values: values.into(),
        representative: IdentityType::Claim,
        coordinates: None,
    }
}

fn budget(rows: usize, work: usize, bytes: usize) -> WorkBudget {
    WorkBudget::new(
        rows,
        work,
        bytes,
        QueryDeadline::new(
            Instant::now() + Duration::from_secs(30),
            Arc::new(AtomicBool::new(false)),
        ),
    )
    .unwrap()
}

#[derive(Debug, Eq, PartialEq)]
struct ResultRow {
    values: Vec<Scalar>,
    identity: RowIdentity,
    witnesses: Vec<u8>,
}

fn collect(fixture: &Fixture, plan: &PhysicalRowPlan) -> Vec<ResultRow> {
    let mut work = budget(1_000, 20_000, 1 << 20);
    let mut cursor = execute_rows(plan, fixture, &mut work).unwrap();
    let mut result = Vec::new();
    while let RowStep::Row(row) = cursor.next().unwrap() {
        let mut witnesses = Vec::new();
        assert!(!cursor.visit_witnesses(&row, |witness| witnesses.push(witness.row().id[0])));
        result.push(ResultRow {
            values: row.row().values().to_vec(),
            identity: row.row().identity().clone(),
            witnesses,
        });
    }
    assert_eq!(cursor.completion(), Completion::Complete);
    result
}

fn path_plan(
    fixture: &Fixture,
    direction: Direction,
    paths: PathSemantics,
    strategy: ExpansionAccess,
) -> PhysicalRowPlan {
    let start = fixture.scan(
        "seeds",
        0,
        vec![Field::required(SEED, ENTITY)],
        vec![ascending(SEED)],
    );
    let edges = fixture.scan(
        "edges",
        1,
        vec![Field::required(FROM, ENTITY), Field::required(TO, ENTITY)],
        vec![],
    );
    fixture
        .node(
            RowOperator::Expand(Expansion {
                seed: SEED,
                from: FROM,
                to: TO,
                endpoint: END,
                direction,
                depth: Depth::new(2, 4, NonZeroUsize::new(4).unwrap()).unwrap(),
                paths,
            }),
            vec![start, edges],
        )
        .with_choice(RowStrategy::Expand(strategy), None, None)
}

fn edge_lookup(key: Var) -> RowLookup {
    let edge = source(
        "edges-by-endpoint",
        1,
        vec![Field::required(FROM, ENTITY), Field::required(TO, ENTITY)],
        vec![ascending(key)],
    );
    RowLookup::new(edge, Box::new([]), Box::new([key]))
}

#[test]
fn physical_directions_produce_identical_witnesses() {
    for direction in [Direction::Forward, Direction::Reverse] {
        let edges = |id, a, b| {
            row(
                id,
                match direction {
                    Direction::Forward => vec![entity(a), entity(b)],
                    Direction::Reverse => vec![entity(b), entity(a)],
                },
            )
        };
        let fixture = Fixture::new(vec![
            vec![row(10, vec![entity(1)])],
            vec![
                edges(11, 1, 2),
                edges(12, 2, 3),
                edges(13, 3, 4),
                edges(14, 2, 1),
                edges(15, 1, 4),
                edges(16, 2, 2),
            ],
        ]);
        let (entry, exit) = match direction {
            Direction::Forward => (FROM, TO),
            Direction::Reverse => (TO, FROM),
        };
        for paths in [PathSemantics::Simple, PathSemantics::Walk] {
            let mut expected: Vec<_> = collect(
                &fixture,
                &path_plan(
                    &fixture,
                    direction,
                    paths,
                    ExpansionAccess::FromSeed { lookup: None },
                ),
            )
            .into_iter()
            .filter(|row| row.values[1] == entity(4))
            .collect();
            expected.sort_by(|left, right| left.witnesses.cmp(&right.witnesses));
            for strategy in [
                ExpansionAccess::FromSeed {
                    lookup: Some(edge_lookup(entry)),
                },
                ExpansionAccess::FromTerminal {
                    terminal: entity(4),
                    lookup: edge_lookup(exit),
                },
                ExpansionAccess::Split {
                    terminal: entity(4),
                    seed: edge_lookup(entry),
                    reverse: edge_lookup(exit),
                    seed_depth: 1,
                },
            ] {
                let mut actual: Vec<_> =
                    collect(&fixture, &path_plan(&fixture, direction, paths, strategy))
                        .into_iter()
                        .filter(|row| row.values[1] == entity(4))
                        .collect();
                actual.sort_by(|left, right| left.witnesses.cmp(&right.witnesses));
                assert_eq!(actual, expected);
            }
            match paths {
                PathSemantics::Simple => assert_eq!(
                    expected
                        .iter()
                        .map(|result| &result.witnesses)
                        .collect::<Vec<_>>(),
                    vec![&vec![10, 11, 12, 13]]
                ),
                PathSemantics::Walk => {
                    assert!(expected.iter().any(|row| row.witnesses == [10, 11, 14, 15]))
                }
            }
        }
        assert!(fixture.indexed.get() > 0);
    }
}

#[test]
fn parallel_prefixes_remain_joinable() {
    let fixture = Fixture::new(vec![
        vec![row(10, vec![entity(1)])],
        vec![
            row(11, vec![entity(1), entity(2)]),
            row(12, vec![entity(1), entity(2)]),
            row(13, vec![entity(2), entity(4)]),
            row(14, vec![entity(2), entity(4)]),
        ],
        vec![row(20, vec![entity(4)]), row(21, vec![entity(4)])],
    ]);
    let expand = || {
        path_plan(
            &fixture,
            Direction::Forward,
            PathSemantics::Simple,
            ExpansionAccess::Split {
                terminal: entity(4),
                seed: edge_lookup(FROM),
                reverse: edge_lookup(TO),
                seed_depth: 1,
            },
        )
    };
    let right = || {
        fixture.scan(
            "members",
            2,
            vec![Field::required(OTHER, ENTITY)],
            vec![ascending(OTHER)],
        )
    };
    let lookup = || {
        RowLookup::new(
            source(
                "members-by-id",
                2,
                vec![Field::required(OTHER, ENTITY)],
                vec![ascending(OTHER)],
            ),
            Box::new([]),
            Box::new([OTHER]),
        )
    };
    let join = |kind, strategy, left| {
        fixture
            .node(
                RowOperator::Join {
                    kind,
                    keys: Box::new([JoinKey {
                        left: END,
                        right: OTHER,
                    }]),
                    residual: None,
                },
                vec![left, right()],
            )
            .with_choice(RowStrategy::Join(strategy), None, None)
    };
    let mut expected = Vec::new();
    for front in [11, 12] {
        for back in [13, 14] {
            for right in [20, 21] {
                expected.push(vec![10, front, back, right]);
            }
        }
    }
    for strategy in [
        JoinAccess::NestedLoop {
            outer: InputSide::Left,
        },
        JoinAccess::NestedLoop {
            outer: InputSide::Right,
        },
        JoinAccess::Indexed {
            outer: InputSide::Left,
            lookup: lookup(),
        },
        JoinAccess::Hash {
            build: InputSide::Left,
        },
        JoinAccess::Hash {
            build: InputSide::Right,
        },
        JoinAccess::Merge,
    ] {
        let input = fixture.node(
            RowOperator::Order(Box::new([ascending(END)])),
            vec![expand()],
        );
        let plan = join(JoinKind::Inner, strategy, input);
        let mut actual: Vec<_> = collect(&fixture, &plan)
            .into_iter()
            .map(|row| row.witnesses)
            .collect();
        actual.sort();
        assert_eq!(actual, expected);
    }

    let plan = join(
        JoinKind::Semi,
        JoinAccess::Indexed {
            outer: InputSide::Left,
            lookup: lookup(),
        },
        expand(),
    );
    let rows = collect(&fixture, &plan);
    assert_eq!(rows.len(), 4);
    assert!(rows.iter().all(|row| row.witnesses.last() == Some(&20)));

    // A frontier with room for the cursor but not for the join's build side.
    let mut work = budget(1_000, 20_000, 1_024);
    let mut cursor = execute_rows(&plan, &fixture, &mut work).unwrap();
    assert!(matches!(
        cursor.next().unwrap(),
        RowStep::Stopped(QueryStop::Frontier)
    ));
}

fn measurements(fixture: &Fixture) -> PhysicalRowPlan {
    fixture.scan(
        "measurements",
        0,
        vec![
            Field::required(SEED, ENTITY),
            Field::optional(AMOUNT, ScalarType::Integer),
        ],
        vec![ascending(SEED)],
    )
}

fn aggregate_plan(fixture: &Fixture, input: PhysicalRowPlan, group: Box<[Var]>) -> PhysicalRowPlan {
    fixture.node(
        RowOperator::Aggregate {
            group,
            values: Box::new([
                (COUNT, AggregateExpr::Count { value: None }),
                (
                    PRESENT,
                    AggregateExpr::Count {
                        value: Some(AMOUNT),
                    },
                ),
                (MIN, AggregateExpr::Min(AMOUNT)),
                (MAX, AggregateExpr::Max(AMOUNT)),
            ]),
        },
        vec![input],
    )
}

#[test]
fn aggregation_defers_paging() {
    let fixture = Fixture::new(vec![vec![
        row(10, vec![entity(1), Scalar::Integer(9)]),
        row(11, vec![entity(1), Scalar::Integer(3)]),
        row(12, vec![entity(2), Scalar::Null(ScalarType::Integer)]),
        row(13, vec![entity(2), Scalar::Integer(8)]),
        row(14, vec![entity(2), Scalar::Integer(1)]),
    ]]);
    let top = |var, scope| RowOperator::TopK {
        keys: Box::new([SortKey {
            direction: SortDirection::Descending,
            ..ascending(var)
        }]),
        limit: NonZeroUsize::new(1).unwrap(),
        scope,
    };
    let aggregate = aggregate_plan(&fixture, measurements(&fixture), Box::new([SEED]));
    let display = fixture.node(top(COUNT, TopKScope::Display), vec![aggregate]);
    let actual = collect(&fixture, &display);
    assert_eq!(actual.len(), 1);
    assert_eq!(
        actual[0].values,
        vec![
            entity(2),
            Scalar::Unsigned(3),
            Scalar::Unsigned(2),
            Scalar::Integer(1),
            Scalar::Integer(8)
        ]
    );
    assert_eq!(actual[0].witnesses, [12, 13, 14]);

    let scoped = fixture.node(top(AMOUNT, TopKScope::Query), vec![measurements(&fixture)]);
    let actual = collect(&fixture, &aggregate_plan(&fixture, scoped, Box::new([])));
    assert_eq!(
        actual[0].values,
        vec![
            Scalar::Unsigned(1),
            Scalar::Unsigned(1),
            Scalar::Integer(9),
            Scalar::Integer(9)
        ]
    );
    assert_eq!(actual[0].witnesses, [10]);

    let distinct = fixture.node(
        RowOperator::Distinct(Box::new([SEED])),
        vec![measurements(&fixture)],
    );
    let actual = collect(&fixture, &distinct);
    assert_eq!(
        actual.iter().map(|row| &row.witnesses).collect::<Vec<_>>(),
        vec![&vec![10, 11], &vec![12, 13, 14]]
    );
    citation_pressure_preserves_count();
}

fn citation_pressure_preserves_count() {
    let measurements_for_one_group = (1..=120)
        .map(|id| row(id, vec![entity(1), Scalar::Integer(i64::from(id))]))
        .collect();
    let fixture = Fixture::new(vec![measurements_for_one_group]);
    let plan = aggregate_plan(&fixture, measurements(&fixture), Box::new([]));
    let mut grant = budget(120, 20_000, 1 << 14);
    let mut cursor = execute_rows(&plan, &fixture, &mut grant).unwrap();
    let RowStep::Row(row) = cursor.next().unwrap() else {
        panic!("optional citation pressure exhausted the aggregate");
    };
    assert_eq!(row.row().value(COUNT), Some(&Scalar::Unsigned(120)));
    let mut witnesses = Vec::new();
    assert!(cursor.visit_witnesses(&row, |witness| witnesses.push(witness.row().id[0])));
    assert_eq!(witnesses.first(), Some(&1));
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    assert_eq!(cursor.completion(), Completion::Complete);
}

#[test]
fn aggregate_reports_incomplete_inputs() {
    let mut fixture = Fixture::new(vec![vec![row(10, vec![entity(1), Scalar::Integer(4)])]]);
    let plan = aggregate_plan(&fixture, measurements(&fixture), Box::new([]));

    let mut grant = budget(0, 1_000, 1 << 16);
    let mut cursor = execute_rows(&plan, &fixture, &mut grant).unwrap();
    assert!(matches!(
        cursor.next().unwrap(),
        RowStep::Stopped(QueryStop::Rows)
    ));
    assert!(
        matches!(cursor.completion(), Completion::Incomplete(reasons) if reasons.contains(IncompleteReason::Stopped(QueryStop::Rows)))
    );
    drop(cursor);

    fixture.incomplete = true;
    let mut grant = budget(2, 1_000, 1 << 16);
    let mut cursor = execute_rows(&plan, &fixture, &mut grant).unwrap();
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    assert!(
        matches!(cursor.completion(), Completion::Incomplete(reasons) if reasons.contains(IncompleteReason::IncompleteSource))
    );

    let empty = Fixture::new(vec![vec![]]);
    let plan = aggregate_plan(&empty, measurements(&empty), Box::new([]));
    let actual = collect(&empty, &plan);
    let null = Scalar::Null(ScalarType::Integer);
    assert_eq!(
        actual[0].values,
        vec![Scalar::Unsigned(0), Scalar::Unsigned(0), null.clone(), null]
    );
    assert!(actual[0].witnesses.is_empty());
}

#[test]
fn group_keys_preserve_typed_identity() {
    let first = TimeRange::new(TimeAxis::Event, None, Some(7)).unwrap();
    let second = TimeRange::new(TimeAxis::Event, Some(0), Some(7)).unwrap();
    let fixture = Fixture::new(vec![vec![
        row(
            10,
            vec![
                Scalar::Identity(IdentityType::Memory, [1; 16]),
                Scalar::Interval(first),
                Scalar::Integer(4),
            ],
        ),
        row(
            11,
            vec![
                Scalar::Identity(IdentityType::Memory, [1; 16]),
                Scalar::Interval(second),
                Scalar::Integer(5),
            ],
        ),
        row(
            12,
            vec![
                Scalar::Identity(IdentityType::Memory, [1; 16]),
                Scalar::Interval(first),
                Scalar::Integer(9),
            ],
        ),
        row(
            13,
            vec![
                Scalar::Identity(IdentityType::Memory, [1; 16]),
                Scalar::Null(ScalarType::Interval(TimeAxis::Event)),
                Scalar::Integer(7),
            ],
        ),
    ]]);
    let input = fixture.scan(
        "typed-values",
        0,
        vec![
            Field::required(SEED, ScalarType::Identity(IdentityType::Memory)),
            Field::optional(OTHER, ScalarType::Interval(TimeAxis::Event)),
            Field::required(AMOUNT, ScalarType::Integer),
        ],
        vec![],
    );
    let plan = aggregate_plan(&fixture, input, Box::new([SEED, OTHER]));
    let actual = collect(&fixture, &plan);
    assert_eq!(actual.len(), 3);
    assert_eq!(actual[0].values[2], Scalar::Unsigned(2));
    assert_eq!(actual[0].witnesses, [10, 12]);
    assert_ne!(actual[0].identity, actual[1].identity);
    assert_ne!(actual[0].identity, actual[2].identity);
    assert_ne!(actual[1].identity, actual[2].identity);
}

#[test]
fn truncation_survives_downstream_exhaustion() {
    let mut fixture = Fixture::new(vec![
        vec![row(1, vec![entity(1)])],
        vec![row(10, vec![entity(1), entity(2)])],
    ]);
    fixture.incomplete = true;
    let seeds = fixture.scan("seeds", 0, vec![Field::required(SEED, ENTITY)], vec![]);
    let edges = fixture.scan(
        "edges",
        1,
        vec![Field::required(FROM, ENTITY), Field::required(TO, ENTITY)],
        vec![],
    );
    let expand = fixture.node(
        RowOperator::Expand(Expansion {
            seed: SEED,
            from: FROM,
            to: TO,
            endpoint: END,
            direction: Direction::Forward,
            depth: Depth::new(1, 1, NonZeroUsize::MIN).unwrap(),
            paths: PathSemantics::Simple,
        }),
        vec![seeds, edges],
    );
    let filter = fixture.node(
        RowOperator::Filter(Expr::Compare(
            crate::query::Comparison::Equal,
            crate::query::Operand::Field(END),
            crate::query::Operand::Literal(entity(3)),
        )),
        vec![expand],
    );
    let mut work = budget(100, 1_000, 1 << 20);
    let mut cursor = execute_rows(&filter, &fixture, &mut work).unwrap();
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    assert!(
        matches!(cursor.completion(), Completion::Incomplete(reasons)
        if reasons.contains(IncompleteReason::IncompleteSource))
    );
}

#[test]
fn fusion_preserves_admitted_rank_and_provenance() {
    let fixture = Fixture::new(vec![
        vec![
            row(10, vec![entity(1), Scalar::Unsigned(1)]),
            row(11, vec![entity(2), Scalar::Unsigned(2)]),
        ],
        vec![
            row(12, vec![entity(3), Scalar::Unsigned(1)]),
            row(13, vec![entity(2), Scalar::Unsigned(2)]),
        ],
    ]);
    let mut inputs = Vec::new();
    for occurrence in 0..2 {
        let scan = fixture.scan(
            "candidates",
            occurrence,
            vec![
                Field::required(SEED, ENTITY),
                Field::required(OTHER, ScalarType::Unsigned),
            ],
            vec![ascending(OTHER)],
        );
        inputs.push(fixture.node(
            RowOperator::Rank {
                keys: Box::new([ascending(OTHER)]),
                identity: Box::new([SEED]),
                coverage: CandidateCoverage::Exact,
            },
            vec![scan],
        ));
    }
    let plan = fixture.node(
        RowOperator::Fuse {
            rrf_k: std::num::NonZeroU32::MIN,
            candidate_limit: NonZeroUsize::MIN,
        },
        inputs,
    );
    let mut work = budget(100, 1_000, 1 << 20);
    let mut cursor = execute_rows(&plan, &fixture, &mut work).unwrap();
    let RowStep::Row(row) = cursor.next().unwrap() else {
        panic!("expected a ranked row");
    };
    assert_eq!(row.row().value(SEED), Some(&entity(2)));
    assert_eq!(row.rank_score(), Some(2.0 / 3.0));
    let mut witnesses = Vec::new();
    assert!(!cursor.visit_witnesses(&row, |witness| witnesses.push(witness.row().id[0])));
    assert_eq!(witnesses, [11, 13]);
    assert!(matches!(cursor.next().unwrap(), RowStep::Exhausted));
    assert_eq!(cursor.completion(), Completion::Complete);
}

struct RequiredFixture<'a>(&'a Fixture);

impl RowSource for RequiredFixture<'_> {
    fn scope(&self) -> QueryScope {
        self.0.scope()
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        self.0.open(request, budget)
    }
}

impl RequiredRowSource for RequiredFixture<'_> {
    fn read_domain(&self) -> ReadDomain {
        ReadDomain::new(
            self.scope(),
            ReadPinIdentity::new(1),
            Some(RecordStamp::new(u64::MAX, 1, 0)),
            None,
        )
    }

    fn validate_witness(&self, witness: Witness, _: &mut WorkBudget) -> Result<(), PullError> {
        if witness
            .source()
            .is_some_and(|source| self.0.missing == Some(source.id[0]))
        {
            return Err(QueryFault::SourceRead.into());
        }
        Ok(())
    }
}

type Coordinates = (u32, u8, u64, Option<u8>);

#[derive(Debug, Eq, PartialEq)]
struct ExactRow {
    values: Vec<Scalar>,
    proof: Vec<Coordinates>,
}

fn exact_rows(
    fixture: &Fixture,
    plan: &PhysicalRowPlan,
    grant: &mut WorkBudget,
) -> (ReadOutcome, Vec<ExactRow>) {
    let declaration = ReadDeclaration::new(
        RequiredFixture(fixture).read_domain(),
        Box::new([RequiredBranch::new(
            BranchId(0),
            plan.contract().occurrences().into(),
        )]),
    );
    let mut rows = Vec::new();
    let outcome = execute_required_rows(
        declaration,
        grant,
        |_| Ok(RequiredFixture(fixture)),
        |_, _| Ok(plan),
        |_, row, budget| {
            let mut proof = Vec::new();
            row.visit_required_proof(budget, |witness, _| {
                proof.push((
                    witness.occurrence().0,
                    witness.row().id[0],
                    witness.row().recorded_from.recorded_at(),
                    witness.source().map(|source| source.id[0]),
                ));
                Ok(())
            })?;
            rows.push(ExactRow {
                values: row.row().values().to_vec(),
                proof,
            });
            Ok(RowConsumption::Continue)
        },
    );
    (outcome, rows)
}

fn one_unit_short_cannot_traverse_required_proof(fixture: &Fixture, plan: &PhysicalRowPlan) {
    let declaration = ReadDeclaration::new(
        RequiredFixture(fixture).read_domain(),
        Box::new([RequiredBranch::new(
            BranchId(0),
            plan.contract().occurrences().into(),
        )]),
    );
    let mut grant = budget(1_000, 40_000, 1 << 20);
    let mut stopped = false;
    let outcome = execute_required_rows(
        declaration,
        &mut grant,
        |_| Ok(RequiredFixture(fixture)),
        |_, _| Ok(plan),
        |_, row, _| {
            let mut proof_grant = budget(0, 1_000, 1 << 20);
            row.visit_required_proof(&mut proof_grant, |_, _| Ok(()))?;
            let used = 1_000 - proof_grant.remaining_work();
            let mut short = budget(0, used - 1, 1 << 20);
            let result = row.visit_required_proof(&mut short, |_, _| Ok(()));
            stopped = matches!(result, Err(PullError::Stopped(QueryStop::Work)));
            result?;
            Ok(RowConsumption::Continue)
        },
    );
    assert!(stopped);
    assert!(matches!(outcome.status(), ReadStatus::Incomplete(_)));
}

#[derive(Debug, PartialEq, Eq)]
enum ReductionEvent {
    BeginReduction,
    BeginContribution(Scalar),
    Witness(Coordinates),
    EndContribution,
    EndReduction,
}

#[test]
fn required_reductions_preserve_contributing_proof_groups() {
    for (fanout, matched, ordered, reverse, stamp) in [
        (0, true, true, false, 1),
        (2, false, false, false, 1),
        (1, true, true, false, 1),
        (3, true, true, false, 1),
        (3, true, false, true, 8),
        (6, true, false, false, 16),
    ] {
        use ReductionEvent::{BeginContribution, BeginReduction, EndContribution, EndReduction};

        let members: Vec<_> = (0..fanout)
            .map(|index| {
                let id = 30 + index;
                let amount = if index % 2 == 0 {
                    Scalar::Null(ScalarType::Integer)
                } else {
                    Scalar::Integer(-i64::from(id))
                };
                (id, amount)
            })
            .collect();
        let mut claims: Vec<_> = members
            .iter()
            .map(|(id, amount)| FixtureRow {
                coordinates: Some(vec![(*id, stamp + u64::from(*id), 90)]),
                ..row(*id, [entity(u8::from(matched)), amount.clone()])
            })
            .collect();
        if reverse {
            claims.reverse();
        }
        let fixture = Fixture::new(vec![vec![row(10, [entity(2), entity(1)])], claims]);
        let left = fixture.scan(
            "bindings",
            0,
            vec![Field::required(SEED, ENTITY), Field::required(FROM, ENTITY)],
            vec![],
        );
        let right = fixture.scan(
            "versioned-values",
            1,
            vec![
                Field::required(OTHER, ENTITY),
                Field::optional(AMOUNT, ScalarType::Integer),
            ],
            vec![],
        );
        let join = fixture
            .node(
                RowOperator::Join {
                    kind: JoinKind::Inner,
                    keys: Box::new([JoinKey {
                        left: FROM,
                        right: OTHER,
                    }]),
                    residual: None,
                },
                vec![left, right],
            )
            .with_choice(
                RowStrategy::Join(JoinAccess::NestedLoop {
                    outer: InputSide::Left,
                }),
                None,
                None,
            );
        let join = if ordered {
            fixture.node(RowOperator::Order(Box::new([ascending(SEED)])), vec![join])
        } else {
            join
        };
        let distinct = fixture.node(RowOperator::Distinct(Box::new([SEED])), vec![join]);
        let plan = fixture.node(
            RowOperator::Aggregate {
                group: Box::new([]),
                values: Box::new([(COUNT, AggregateExpr::Count { value: None })]),
            },
            vec![distinct],
        );
        let has_member = matched && !members.is_empty();
        let mut expected = vec![BeginReduction];
        let mut expected_flat = Vec::new();
        if has_member {
            expected.extend([BeginContribution(entity(2)), BeginReduction]);
            for (id, amount) in members {
                let coordinates = [
                    (0, 10, 10, Some(10)),
                    (1, id, stamp + u64::from(id), Some(90)),
                ];
                expected.push(BeginContribution(amount));
                expected.extend(coordinates.map(ReductionEvent::Witness));
                expected.push(EndContribution);
                expected_flat.extend(coordinates);
            }
            expected.extend([EndReduction, EndContribution]);
        }
        expected.push(EndReduction);

        let declaration = ReadDeclaration::new(
            RequiredFixture(&fixture).read_domain(),
            Box::new([RequiredBranch::new(
                BranchId(0),
                plan.contract().occurrences().into(),
            )]),
        );
        let mut grant = budget(1_000, 40_000, 1 << 20);
        let mut seen = 0;
        let coordinate = |witness: Witness| {
            (
                witness.occurrence().0,
                witness.row().id[0],
                witness.row().recorded_from.recorded_at(),
                witness.source().map(|source| source.id[0]),
            )
        };
        let outcome = execute_required_rows(
            declaration,
            &mut grant,
            |_| Ok(RequiredFixture(&fixture)),
            |_, _| Ok(&plan),
            |_, row, work| {
                seen += 1;
                assert_eq!(
                    row.row().value(COUNT),
                    Some(&Scalar::Unsigned(u64::from(has_member)))
                );
                let before = work.remaining_work();
                let mut events = Vec::new();
                row.visit_required_proof_groups(work, |event, _| {
                    events.push(match event {
                        RequiredProofEvent::BeginReduction => BeginReduction,
                        RequiredProofEvent::BeginContribution(binding) => {
                            let var = if binding.value(AMOUNT).is_some() {
                                AMOUNT
                            } else {
                                SEED
                            };
                            BeginContribution(binding.value(var).unwrap().clone())
                        }
                        RequiredProofEvent::Witness(witness) => {
                            ReductionEvent::Witness(coordinate(*witness))
                        }
                        RequiredProofEvent::EndContribution => EndContribution,
                        RequiredProofEvent::EndReduction => EndReduction,
                    });
                    Ok(())
                })?;
                let traversal_work = before - work.remaining_work();
                assert_eq!(events, expected);
                let mut flat = Vec::new();
                row.visit_required_proof(work, |witness, _| {
                    flat.push(coordinate(witness));
                    Ok(())
                })?;
                assert_eq!(flat, expected_flat);
                let mut short = budget(0, traversal_work - 1, 1 << 20);
                assert!(matches!(
                    row.visit_required_proof_groups(&mut short, |_, _| Ok(())),
                    Err(PullError::Stopped(QueryStop::Work))
                ));
                assert!(matches!(
                    row.visit_required_proof_groups(
                        work,
                        |_, _| Err(QueryFault::SourceRead.into())
                    ),
                    Err(PullError::Fault(QueryFault::SourceRead))
                ));
                Ok(RowConsumption::Continue)
            },
        );
        assert!(
            matches!(outcome.status(), ReadStatus::ExhaustedExact(_)),
            "{outcome:?}"
        );
        assert_eq!(seen, 1);
    }
}

#[test]
fn canonical_joins_preserve_ordered_versioned_proof_multisets() {
    for (fanout, irrelevant, permutations, withheld, stamp) in [
        (0, 0, false, None, 1),
        (1, 0, false, None, 1),
        (3, 0, false, None, 1),
        (3, 12, false, None, 1),
        (3, 12, true, None, 8),
        (3, 12, true, Some(92), 8),
    ] {
        let mut right = Vec::new();
        let mut expected = Vec::new();
        for i in 0..fanout {
            let claim = 30 + i;
            let mut coordinates = vec![(claim, stamp, 91), (claim, stamp, 92)];
            for (version, sources) in [
                (stamp, vec![91, 92]),
                (stamp + 1, vec![92]),
                (stamp, vec![93]),
            ] {
                let mut proof = vec![(2, 10, 10, Some(10))];
                proof.extend(
                    sources
                        .into_iter()
                        .filter(|source| Some(*source) != withheld)
                        .map(|source| (0, claim, version, Some(source))),
                );
                if proof.len() > 1 {
                    expected.push(proof);
                }
            }
            right.push(FixtureRow {
                coordinates: Some(coordinates.clone()),
                ..row(claim, [entity(1)])
            });
            coordinates.reverse();
            coordinates.push(coordinates[0]);
            right.push(FixtureRow {
                representative: IdentityType::Relation,
                coordinates: Some(coordinates),
                ..row(60 + i, [entity(1)])
            });
            right.push(FixtureRow {
                coordinates: Some(vec![(claim, stamp + 1, 92)]),
                ..row(claim, [entity(1)])
            });
            right.push(FixtureRow {
                coordinates: Some(vec![(claim, stamp, 93)]),
                ..row(claim, [entity(1)])
            });
        }
        if permutations {
            right.reverse();
        }
        right.extend((0..irrelevant).map(|i| row(100 + i, [entity(3)])));
        let spelling = if permutations { "e\u{301}" } else { "é" };
        let mut fixture = Fixture::new(vec![
            right,
            vec![],
            vec![row(10, [entity(1), Scalar::Text(spelling.into())])],
        ]);
        fixture.withheld = withheld;
        let fields = vec![Field::required(OTHER, ENTITY)];
        let lookup = || {
            RowLookup::new(
                source(
                    "versions-by-canonical-id",
                    0,
                    fields.clone(),
                    vec![ascending(OTHER)],
                ),
                Box::new([]),
                Box::new([OTHER]),
            )
        };
        let plan = |strategy| {
            fixture.node(
                RowOperator::Project(Projection {
                    values: Box::new([SEED, OTHER]),
                    evidence: EvidenceProjection::None,
                    premise: Box::new([]),
                }),
                vec![fixture
                    .node(
                        RowOperator::Join {
                            kind: JoinKind::Inner,
                            keys: Box::new([JoinKey {
                                left: SEED,
                                right: OTHER,
                            }]),
                            residual: None,
                        },
                        vec![
                            fixture.scan(
                                "canonical-seeds",
                                2,
                                vec![
                                    Field::required(SEED, ENTITY),
                                    Field::required(PRESENT, ScalarType::Text),
                                ],
                                vec![ascending(SEED)],
                            ),
                            fixture.scan(
                                "assertion-versions",
                                0,
                                fields.clone(),
                                vec![ascending(OTHER)],
                            ),
                        ],
                    )
                    .with_choice(RowStrategy::Join(strategy), None, None)],
            )
        };
        expected.sort();
        for strategy in [
            JoinAccess::NestedLoop {
                outer: InputSide::Left,
            },
            JoinAccess::NestedLoop {
                outer: InputSide::Right,
            },
            JoinAccess::Indexed {
                outer: InputSide::Left,
                lookup: lookup(),
            },
            JoinAccess::Hash {
                build: InputSide::Left,
            },
            JoinAccess::Hash {
                build: InputSide::Right,
            },
            JoinAccess::Merge,
        ] {
            let mut grant = budget(1_000, 40_000, 1 << 20);
            let plan = plan(strategy);
            let (status, rows) = exact_rows(&fixture, &plan, &mut grant);
            assert!(
                matches!(status.status(), ReadStatus::ExhaustedExact(_)),
                "{status:?}"
            );
            assert!(rows.iter().all(|row| row.values == [entity(1), entity(1)]));
            let mut actual: Vec<_> = rows.into_iter().map(|row| row.proof).collect();
            actual.sort();
            assert_eq!(actual, expected);
        }

        let plan = plan(JoinAccess::Hash {
            build: InputSide::Right,
        });
        if fanout != 0 {
            one_unit_short_cannot_traverse_required_proof(&fixture, &plan);
            fixture.missing = Some(91);
            let mut grant = budget(1_000, 40_000, 1 << 20);
            let (status, _) = exact_rows(&fixture, &plan, &mut grant);
            assert!(
                matches!(status.status(), ReadStatus::Faulted(_)),
                "{status:?}"
            );
        }
    }
}

#[test]
fn simple_paths_preserve_parallel_prefixes_and_typed_terminals() {
    for (fanout, extra, flip) in [
        (0, 0, false),
        (1, 0, false),
        (3, 0, false),
        (3, 15, false),
        (3, 15, true),
    ] {
        let direction = if flip {
            Direction::Reverse
        } else {
            Direction::Forward
        };
        let (entry, exit) = if flip { (TO, FROM) } else { (FROM, TO) };
        let edge = |id, from, to| {
            row(
                id,
                if flip {
                    [entity(to), entity(from)]
                } else {
                    [entity(from), entity(to)]
                },
            )
        };
        let mut links: Vec<_> = (0..fanout).map(|i| edge(20 + i, 1, 2)).collect();
        links.extend((0..fanout).map(|i| edge(30 + i, 2, 4)));
        links.extend([edge(41, 2, 1), edge(42, 1, 4), edge(43, 2, 2)]);
        links.extend((0..extra).map(|i| edge(60 + i, 5, 4)));
        if flip {
            links.reverse();
        }
        let fixture = Fixture::new(vec![vec![row(10, [entity(1)])], links]);
        let mut expected = Vec::new();
        for first in 0..fanout {
            for second in 0..fanout {
                expected.push(vec![10, 20 + first, 30 + second]);
            }
        }
        for access in [
            ExpansionAccess::FromSeed { lookup: None },
            ExpansionAccess::FromSeed {
                lookup: Some(edge_lookup(entry)),
            },
            ExpansionAccess::FromTerminal {
                terminal: entity(4),
                lookup: edge_lookup(exit),
            },
            ExpansionAccess::Split {
                terminal: entity(4),
                seed: edge_lookup(entry),
                reverse: edge_lookup(exit),
                seed_depth: 1,
            },
        ] {
            let plan = path_plan(&fixture, direction, PathSemantics::Simple, access);
            let mut grant = budget(2_000, 80_000, 1 << 20);
            let (status, rows) = exact_rows(&fixture, &plan, &mut grant);
            assert!(
                matches!(status.status(), ReadStatus::ExhaustedExact(_)),
                "{status:?}"
            );
            let mut actual: Vec<Vec<_>> = rows
                .into_iter()
                .filter(|row| row.values[1] == entity(4))
                .map(|row| {
                    assert_eq!(
                        row.proof.iter().map(|part| part.0).collect::<Vec<_>>(),
                        [0, 1, 1]
                    );
                    row.proof.into_iter().map(|part| part.1).collect()
                })
                .collect();
            actual.sort();
            assert_eq!(actual, expected);
        }
    }

    for terminal in [
        Scalar::Text("ϕ".into()),
        Scalar::Integer(-7),
        Scalar::Unsigned(7),
        Scalar::Bool(false),
        Scalar::Null(ScalarType::Text),
        Scalar::said_at(-5),
    ] {
        let fixture = Fixture::new(vec![
            vec![row(10, [entity(1)])],
            vec![
                row(20, [entity(1), terminal.clone()]),
                row(21, [entity(1), terminal.clone()]),
            ],
        ]);
        let fields = vec![
            Field::required(FROM, ENTITY),
            Field::optional(TO, terminal.scalar_type()),
        ];
        let lookup = RowLookup::new(
            source("terminal-values", 1, fields.clone(), vec![ascending(TO)]),
            Box::new([]),
            Box::new([TO]),
        );
        for access in [
            ExpansionAccess::FromSeed { lookup: None },
            ExpansionAccess::FromTerminal {
                terminal: terminal.clone(),
                lookup,
            },
        ] {
            let plan = fixture
                .node(
                    RowOperator::Expand(Expansion {
                        seed: SEED,
                        from: FROM,
                        to: TO,
                        endpoint: END,
                        direction: Direction::Forward,
                        depth: Depth::new(1, 1, NonZeroUsize::MIN).unwrap(),
                        paths: PathSemantics::Simple,
                    }),
                    vec![
                        fixture.scan("seeds", 0, vec![Field::required(SEED, ENTITY)], vec![]),
                        fixture.scan("values", 1, fields.clone(), vec![]),
                    ],
                )
                .with_choice(RowStrategy::Expand(access), None, None);
            let mut grant = budget(100, 10_000, 1 << 20);
            let (status, rows) = exact_rows(&fixture, &plan, &mut grant);
            assert!(
                matches!(status.status(), ReadStatus::ExhaustedExact(_)),
                "{status:?}"
            );
            assert_eq!(
                rows,
                [20, 21].map(|id| ExactRow {
                    values: vec![entity(1), terminal.clone()],
                    proof: vec![(0, 10, 10, Some(10)), (1, id, u64::from(id), Some(id))],
                })
            );
        }
    }
}

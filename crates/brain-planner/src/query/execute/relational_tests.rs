use std::cell::Cell;
use std::num::NonZeroUsize;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_storage::{NamespaceUuid, SpaceIdentity};

use crate::executor::QueryDeadline;
use crate::query::{
    execute_rows, AggregateExpr, CandidateCoverage, Completion, Depth, Direction, Expansion, Expr,
    Field, IncompleteReason, JoinKey, JoinKind, NullOrder, PathSemantics, ProjectedRow, PullError,
    QueryStop, ReadRequest, RowPull, RowSource, RowStep, ScalarType, SortDirection, SortKey,
    TimeAxis, TimeRange, TopKScope, WorkBudget,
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
}

struct Fixture {
    scope: QueryScope,
    relations: Vec<Vec<FixtureRow>>,
    indexed: Cell<usize>,
    incomplete: bool,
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
        Ok(Box::new(move |budget: &mut WorkBudget| {
            budget.charge(1)?;
            let Some(fixture) = rows.next() else {
                if self.incomplete {
                    budget.mark_incomplete(IncompleteReason::IncompleteSource);
                }
                return Ok(RowStep::Exhausted);
            };
            budget.candidate()?;
            let stored = self.stored(fixture.id, IdentityType::Claim);
            let memory = self.stored(fixture.id, IdentityType::Memory);
            let mut row = ProjectedRow::new(contract, budget)?;
            for value in &fixture.values {
                row.push(value)?;
            }
            row.witness(
                Witness::new(occurrence, stored, memory, Span::new(0, 1).unwrap()).unwrap(),
                budget,
            )?;
            Ok(RowStep::Row(row.finish(RowIdentity::Stored(stored))?))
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

    let mut work = budget(1_000, 20_000, 512);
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

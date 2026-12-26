use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::*;

fn bound(generation: u128, cue: Option<&str>, dimension: Option<usize>) -> BoundQuery {
    let identity = SpaceIdentity::new(
        NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001")
            .expect("valid test namespace"),
        SpaceId(Uuid::from_u128(1)),
        Uuid::from_u128(generation),
    )
    .expect("valid test identity");
    BoundQuery::new(
        QueryScope::from_authorized(identity),
        cue,
        dimension,
        RowPredicateSummary::Unfiltered,
        1,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query")
}

fn scan(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::ScopeScan(ScopeScan::new(query).unwrap())
}

fn lexical(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::LexicalTopK(LexicalTopK::new(query, 1).unwrap())
}

#[test]
fn ann_topk_rejects_zero_or_oversized_k() {
    let query = bound(1, Some("cue"), Some(384));
    let max = MAX_LOGICAL_K;
    assert_eq!(AnnTopK::new(&query, 384, 0), Err(LogicalPlanError::ZeroK));
    assert_eq!(LexicalTopK::new(&query, 0), Err(LogicalPlanError::ZeroK));
    let actual = max + 1;
    let error = LogicalPlanError::KTooLarge { actual, max };
    assert_eq!(AnnTopK::new(&query, 384, actual), Err(error));
    assert_eq!(LexicalTopK::new(&query, actual), Err(error));
    assert_eq!(AnnTopK::new(&query, 384, max).unwrap().k().get(), max);
    assert_eq!(LexicalTopK::new(&query, max).unwrap().k().get(), max);
}

#[test]
fn ann_topk_rejects_wrong_vector_dim() {
    let query = bound(1, Some("cue"), Some(384));
    for actual in [0, 383, 385] {
        assert_eq!(
            AnnTopK::new(&query, actual, 1),
            Err(LogicalPlanError::VectorDimensionMismatch {
                expected: 384,
                actual,
            })
        );
    }
    let zero = bound(1, Some("cue"), Some(0));
    assert_eq!(
        ScopeScan::new(&zero),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    assert_eq!(
        AnnTopK::new(&zero, 0, 1),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    assert_eq!(
        LexicalTopK::new(&zero, 1),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    let no_vector = bound(1, Some("cue"), None);
    assert_eq!(
        AnnTopK::new(&no_vector, 384, 1),
        Err(LogicalPlanError::MissingBoundVector)
    );
    let no_cue = bound(1, None, Some(384));
    assert_eq!(
        LexicalTopK::new(&no_cue, 1),
        Err(LogicalPlanError::MissingCue)
    );
    assert_eq!(
        AnnTopK::new(&no_cue, 384, 1)
            .unwrap()
            .vector_dimension()
            .get(),
        384
    );
}

#[test]
fn fuse_rejects_children_from_different_scopes() {
    let first = bound(1, Some("cue"), Some(384));
    let second = bound(2, Some("cue"), None);
    assert_eq!(
        Fuse::new(vec![lexical(&first), lexical(&second)]),
        Err(LogicalPlanError::ScopeMismatch)
    );
    let fused = Fuse::new(vec![
        LogicalPlan::AnnTopK(AnnTopK::new(&first, 384, 1).unwrap()),
        lexical(&first),
    ])
    .unwrap();
    assert_eq!(fused.inputs().len(), 2);
    assert_eq!(LogicalPlan::Fuse(fused).scope(), first.scope());
    assert_eq!(Fuse::new(vec![]), Err(LogicalPlanError::EmptyFuse));
    assert_eq!(
        Fuse::new((0..=MAX_FUSE_INPUTS).map(|_| lexical(&first)).collect()),
        Err(LogicalPlanError::FuseFanoutTooLarge {
            actual: MAX_FUSE_INPUTS + 1,
            max: MAX_FUSE_INPUTS,
        })
    );
    assert_eq!(
        Fuse::new(vec![scan(&first)]),
        Err(LogicalPlanError::IncompatibleInput { operator: "Fuse" })
    );
}

#[test]
fn logical_constructors_accept_valid_graph_claim_txn() {
    let query = bound(1, Some("cue"), None);
    assert!(GraphExpand::new(lexical(&query), 1, 1).is_ok());
    assert!(ClaimLookup::new(&query, ClaimCell::new([1; 16], "ns:name").unwrap()).is_ok());
    assert!(TxnOverlay::new(lexical(&query)).is_ok());
}

#[test]
fn claim_lookup_requires_declared_cell() {
    assert_eq!(
        ClaimCell::new([0; 16], "ns:name"),
        Err(LogicalPlanError::NilClaimSubject)
    );
    for predicate in ["", "name", ":name", "ns:", "ns:na me", "ns:a:b", "ns name"] {
        assert_eq!(
            ClaimCell::new([1; 16], predicate),
            Err(LogicalPlanError::MalformedClaimPredicate),
            "{predicate:?}"
        );
    }
    let cell = ClaimCell::new([1; 16], "ns:name").unwrap();
    assert_eq!(cell.subject(), &[1; 16]);
    assert_eq!(cell.predicate(), "ns:name");
    let query = bound(1, None, None);
    let lookup = ClaimLookup::new(&query, cell).unwrap();
    assert_eq!(lookup.scope(), query.scope());
}

#[test]
fn claim_cap_refuses_over_limit() {
    assert_eq!(
        crate::recall_limits::CLAIM_ROWS,
        crate::resolution::CELL_ROW_CAP
    );
    let query = bound(1, None, None);
    let lookup = ClaimLookup::new(&query, ClaimCell::new([1; 16], "ns:name").unwrap()).unwrap();
    assert_eq!(lookup.admit_cell_read(false), Ok(()));
    assert_eq!(
        lookup.admit_cell_read(true),
        Err(LogicalPlanError::ClaimCellOverCap {
            limit: crate::recall_limits::CLAIM_ROWS
        })
    );
}

#[test]
fn graph_expand_refuses_zero_or_over_limit_bounds() {
    let query = bound(1, Some("cue"), None);
    for (parameter, actual) in [("depth", 0), ("fanout", 0)] {
        let (depth, fanout) = if parameter == "depth" {
            (actual, 1)
        } else {
            (1, actual)
        };
        assert_eq!(
            GraphExpand::new(lexical(&query), depth, fanout),
            Err(LogicalPlanError::ZeroBound { parameter })
        );
    }
    for (parameter, limit) in [
        ("depth", crate::recall_limits::GRAPH_DEPTH),
        ("fanout", crate::recall_limits::GRAPH_FANOUT),
    ] {
        let (depth, fanout) = if parameter == "depth" {
            (limit + 1, 1)
        } else {
            (1, limit + 1)
        };
        assert_eq!(
            GraphExpand::new(lexical(&query), depth, fanout),
            Err(LogicalPlanError::BoundTooLarge {
                parameter,
                actual: limit + 1,
                limit,
            })
        );
    }
}

#[test]
fn fuse_refuses_more_than_four_inputs() {
    let query = bound(1, Some("cue"), None);
    assert_eq!(
        Fuse::new((0..=MAX_FUSE_INPUTS).map(|_| lexical(&query)).collect()),
        Err(LogicalPlanError::FuseFanoutTooLarge {
            actual: MAX_FUSE_INPUTS + 1,
            max: MAX_FUSE_INPUTS,
        })
    );
}

#[test]
fn limit_rejects_zero() {
    let query = bound(1, Some("cue"), None);
    assert_eq!(Limit::new(lexical(&query), 0), Err(LogicalPlanError::ZeroK));
    let max = MAX_LOGICAL_K;
    assert_eq!(
        Limit::new(lexical(&query), max + 1),
        Err(LogicalPlanError::KTooLarge {
            actual: max + 1,
            max,
        })
    );
    assert_eq!(
        Limit::new(scan(&query), 1),
        Err(LogicalPlanError::IncompatibleInput { operator: "Limit" })
    );
    assert_eq!(
        Hydrate::new(scan(&query), false),
        Err(LogicalPlanError::IncompatibleInput {
            operator: "Hydrate",
        })
    );
    let predicate = RowPredicateSummary::Filtered;
    let filter = Filter::new(lexical(&query), predicate).unwrap();
    assert_eq!(filter.predicate(), predicate);
    assert_eq!(filter.input().scope(), query.scope());
    let limit = Limit::new(LogicalPlan::Filter(filter), max).unwrap();
    assert_eq!(limit.limit().get(), max);
    assert_eq!(limit.input().scope(), query.scope());
    let hydrated = Hydrate::new(LogicalPlan::Limit(limit), true).unwrap();
    assert!(hydrated.include_edges());
    assert_eq!(hydrated.input().scope(), query.scope());
    let hydrated = LogicalPlan::Hydrate(hydrated);
    assert_eq!(hydrated.scope(), query.scope());
    assert_eq!(
        Filter::new(hydrated, predicate),
        Err(LogicalPlanError::IncompatibleInput { operator: "Filter" })
    );
}

#[test]
fn invalid_bindings_cannot_reach_execution() {
    use std::ops::Bound;

    use super::super::{
        Estimate, OperatorBudget, PhysicalRow, PhysicalRowError, PhysicalRowPlan, ProvenanceHandle,
        RowIdentity, VersionedRow,
    };

    let scope = bound(1, None, None).scope();
    let other_scope = bound(2, None, None).scope();
    let entity = Var(0);
    let occurred = Var(1);
    let missing = Var(2);
    let count = Var(3);
    let earliest = Var(4);
    let entity_type = ScalarType::Identity(IdentityType::Entity);
    let event_type = ScalarType::Time(TimeAxis::Event);
    let occurrence = RelationOccurrence(0);
    let order = |var| SortKey {
        var,
        direction: SortDirection::Ascending,
        nulls: NullOrder::Last,
    };
    let source = ReadSource::new(
        "occurrences_by_time",
        occurrence,
        RowShape::new(vec![
            Field::optional(occurred, event_type),
            Field::required(entity, entity_type),
        ])
        .unwrap(),
        vec![order(occurred)],
    )
    .unwrap();
    let scan = |scope| RowPlan::new(scope, RowOperator::Scan(source.clone()), vec![]).unwrap();
    let operator = |op, inputs| RowPlan::new(scope, op, inputs);

    assert_eq!(
        operator(
            RowOperator::Seek {
                source: source.clone(),
                constraint: SeekConstraint::Range {
                    prefix: Box::new([]),
                    field: occurred,
                    lower: Bound::Included(Scalar::Time(TimeAxis::Record, 0)),
                    upper: Bound::Unbounded,
                },
            },
            vec![],
        ),
        Err(BindingError::TypeMismatch {
            expected: event_type,
            actual: ScalarType::Time(TimeAxis::Record),
        }
        .into()),
    );
    assert!(operator(
        RowOperator::Seek {
            source: source.clone(),
            constraint: SeekConstraint::Empty
        },
        vec![]
    )
    .is_ok());
    assert_eq!(
        operator(
            RowOperator::Filter(Expr::IsNull(Operand::Field(missing))),
            vec![scan(scope)]
        ),
        Err(BindingError::Unbound(missing).into()),
    );

    let join = |left, right| RowOperator::Join {
        kind: JoinKind::Inner,
        keys: Box::new([JoinKey { left, right }]),
        residual: None,
    };
    assert_eq!(
        operator(join(entity, entity), vec![scan(scope), scan(other_scope)]),
        Err(RowPlanError::ScopeMismatch),
    );
    assert_eq!(
        operator(join(entity, occurred), vec![scan(scope), scan(scope)]),
        Err(BindingError::TypeMismatch {
            expected: entity_type,
            actual: event_type
        }
        .into()),
    );
    assert_eq!(
        operator(join(entity, entity), vec![scan(scope), scan(scope)]),
        Err(BindingError::DuplicateBinding(occurred).into()),
    );

    let one = NonZeroUsize::MIN;
    let relation = || {
        let relation = ReadSource::new(
            "edges",
            RelationOccurrence(1),
            RowShape::new(vec![
                Field::required(Var(5), entity_type),
                Field::required(Var(6), ScalarType::Identity(IdentityType::Occurrence)),
            ])
            .unwrap(),
            vec![],
        )
        .unwrap();
        operator(RowOperator::Scan(relation), vec![]).unwrap()
    };
    let expand = |direction| {
        RowOperator::Expand(Expansion {
            seed: entity,
            from: Var(5),
            to: Var(6),
            endpoint: Var(7),
            direction,
            depth: Depth::new(1, 1, one).unwrap(),
            paths: PathSemantics::Simple,
        })
    };
    let expanded = operator(expand(Direction::Forward), vec![scan(scope), relation()]).unwrap();
    assert_eq!(
        expanded.contract().occurrences(),
        &[occurrence, RelationOccurrence(1)]
    );
    assert!(matches!(
        operator(expand(Direction::Reverse), vec![scan(scope), relation()]),
        Err(RowPlanError::Binding(BindingError::TypeMismatch { .. }))
    ));
    assert_eq!(Depth::new(0, 2, one), Err(RowPlanError::InvalidDepth));

    let aggregate = || RowOperator::Aggregate {
        group: Box::new([entity]),
        values: Box::new([
            (count, AggregateExpr::Count { value: None }),
            (earliest, AggregateExpr::Min(occurred)),
        ]),
    };
    let top = |scope| RowOperator::TopK {
        keys: Box::new([order(occurred)]),
        limit: one,
        scope,
    };
    let limited = operator(top(TopKScope::Display), vec![scan(scope)]).unwrap();
    assert_eq!(
        operator(aggregate(), vec![limited]),
        Err(RowPlanError::IncompleteSetInput)
    );
    let scoped = operator(top(TopKScope::Query), vec![scan(scope)]).unwrap();
    let reduced = operator(aggregate(), vec![scoped]).unwrap();
    assert_eq!(
        reduced.contract().shape().field(count),
        Ok(Field::required(count, ScalarType::Unsigned))
    );
    assert_eq!(
        reduced.contract().shape().field(earliest),
        Ok(Field::optional(earliest, event_type))
    );

    let fuse = || RowOperator::Fuse {
        rrf_k: std::num::NonZeroU32::MIN,
        candidate_limit: one,
    };
    assert_eq!(
        operator(fuse(), vec![scan(scope)]),
        Err(RowPlanError::IncompatibleRankedInputs)
    );
    let rank = |coverage| RowOperator::Rank {
        keys: Box::new([order(occurred)]),
        identity: Box::new([entity]),
        coverage,
    };
    let exact = operator(rank(CandidateCoverage::Exact), vec![scan(scope)]).unwrap();
    let approx = operator(rank(CandidateCoverage::Approximate), vec![scan(scope)]).unwrap();
    let ranked = operator(fuse(), vec![exact, approx]).unwrap();
    assert_eq!(ranked.contract().coverage(), CandidateCoverage::Approximate);
    let project = |values, evidence| {
        RowOperator::Project(Projection {
            values,
            premise: Box::new([]),
            evidence,
        })
    };
    assert_eq!(
        operator(
            project(Box::new([missing]), EvidenceProjection::None),
            vec![scan(scope)]
        ),
        Err(BindingError::Unbound(missing).into()),
    );
    assert_eq!(
        operator(
            project(
                Box::new([count]),
                EvidenceProjection::Occurrences(Box::new([RelationOccurrence(9)]))
            ),
            vec![reduced]
        ),
        Err(RowPlanError::UnboundOccurrence(RelationOccurrence(9))),
    );
    let projected = operator(
        project(Box::new([entity]), EvidenceProjection::All),
        vec![ranked],
    )
    .unwrap();
    assert_eq!(
        operator(
            RowOperator::Filter(Expr::IsNull(Operand::Field(entity))),
            vec![projected]
        ),
        Err(RowPlanError::AfterProjection),
    );

    let budget = OperatorBudget::new(1, 1, 0, 0);
    let physical = || {
        PhysicalRowPlan::new(
            scope,
            RowOperator::Scan(source.clone()),
            vec![],
            budget,
            Estimate::Exact(1),
        )
        .unwrap()
    };
    assert_eq!(
        PhysicalRowPlan::new(
            scope,
            RowOperator::Order(Box::new([order(missing)])),
            vec![physical()],
            budget,
            Estimate::Unknown
        ),
        Err(BindingError::Unbound(missing).into()),
    );
    let physical = physical();
    let id = Scalar::Identity(IdentityType::Entity, Uuid::from_u128(1).into_bytes());
    let wrong_scope = RowIdentity::Stored(VersionedRow {
        scope: other_scope,
        kind: IdentityType::Entity,
        id: Uuid::from_u128(1).into_bytes(),
        recorded_from: brain_metadata::RecordStamp::new(1, 1, 0),
    });
    let values = || Box::new([id.clone(), Scalar::Null(event_type)]);
    assert_eq!(
        PhysicalRow::new(physical.contract(), wrong_scope, values(), None),
        Err(PhysicalRowError::ScopeMismatch),
    );
    let identity = RowIdentity::Derived(Box::new([]));
    assert_eq!(
        PhysicalRow::new(
            physical.contract(),
            identity.clone(),
            Box::new([Scalar::Null(entity_type), Scalar::Null(event_type)]),
            None
        ),
        Err(BindingError::NullBinding(entity).into()),
    );
    let handle = ProvenanceHandle(0);
    let row = PhysicalRow::new(physical.contract(), identity, values(), Some(handle)).unwrap();
    assert_eq!(row.provenance(), Some(handle));

    let range = TimeRange::new(TimeAxis::Event, Some(0), Some(10)).unwrap();
    let within = Expr::Contains(range, Operand::Field(occurred));
    let outside = Expr::Not(Box::new(within));
    assert_eq!(outside.evaluate(|var| row.value(var)), Ok(Truth::Unknown));
    let at_end = Scalar::Time(TimeAxis::Event, 10);
    assert_eq!(outside.evaluate(|_| Some(&at_end)), Ok(Truth::True));
}

use std::collections::{BTreeMap, BTreeSet};

use super::proofs::{
    Arm, Cardinality, Coverage, Decision, Delivery, Execution, Finite, Grounds, Image, Input,
    Multiplicity, PageAdmission, Premise, PremiseGap, PremiseVerdict, Rank, RankPool, Reader,
    Reason, ResultCount, RivalRule, Sources, Stop, Time, TypedValue, Visit,
};
use super::{Id, Pin, Publication, TimeAxis, TimeFilter, Times, Value, Write};
use crate::query_engine::generated::{
    cases, pin, proof_arm, proof_fact, proof_occurrence, proof_paging, proof_request, ProofLog,
    SCOPE,
};

fn expect_scalar(value: Value) -> Decision {
    Decision::Complete(TypedValue::Scalar(value))
}

pub fn typed_paths_keep_roles_sources_and_rank_independent() {
    for case in cases() {
        let depths = [1, 2, 4];
        for depth in depths {
            let value = Value::Integer(-i64::from(case.seed));
            let mut fixture = case.proof_case(depth, case.skew.max(1), true, false, value.clone());
            fixture
                .request
                .bindings
                .insert(0, Input::Spelling(vec![fixture.alias.clone()]));
            let first = &fixture.request.arms[0].occurrences[0];
            fixture.request.arms[0].premise = Some(Premise {
                occurrence: first.id,
                subject_role: first.subject.id,
                target_role: first.object.id,
                expected: if depth == 1 {
                    value.clone()
                } else {
                    Value::Entity(1)
                },
                rivals: RivalRule::None,
            });
            let page = proof_paging(1, 2, 128);
            let read = fixture.writes.log.proof_read(
                pin(2),
                &fixture.request,
                &Execution::default(),
                &fixture.rank,
                &page,
            );
            assert_eq!(read.pin, pin(2));
            assert_eq!(read.decision, expect_scalar(value.clone()));
            assert_eq!(read.premises[&case.seed], PremiseVerdict::Supported);
            assert_eq!(read.required.len(), 1);
            let bundle = &read.required[0];
            assert_eq!(bundle.bindings[&0], Value::Entity(0));
            assert_eq!(bundle.key.member, value);
            let expected: Vec<_> = (0..depth)
                .zip(&fixture.images)
                .map(|(occurrence, &(fact, source))| (occurrence, fact, source, occurrence))
                .collect();
            assert_eq!(bundle.key.coordinates, expected);
            assert_eq!(
                bundle.witnesses.last().unwrap().roles[&(2 * (depth - 1) + 1)],
                value
            );
            assert_eq!(read.pages[0].sources.len(), if depth == 1 { 1 } else { 2 });
            assert_eq!(
                read.pages[0].bytes,
                2 + 3 + 2 * depth as usize + 5 * read.pages[0].sources.len()
            );
            assert_eq!(read.pages[0].reader, Reader::Render);
            assert!(read.pages[0].optional.is_empty());

            let permuted = case.proof_case(depth, case.skew.max(1), true, true, value.clone());
            let mut forward = fixture.rank.clone();
            forward.stop = Some(Stop::Deadline);
            let page = proof_paging(128, 128, 4096);
            let read = fixture.writes.log.proof_read(
                pin(2),
                &fixture.request,
                &Execution::default(),
                &forward,
                &page,
            );
            let reverse = fixture.writes.log.proof_read(
                pin(2),
                &fixture.request,
                &Execution::default(),
                &permuted.rank,
                &page,
            );
            assert_eq!(read.required, reverse.required);
            assert_eq!(read.pages[0].optional, reverse.pages[0].optional);
            assert_eq!(read.pages[0].optional_stop, Some(Stop::Deadline));
            assert_eq!(read.pages[0].optional_omissions, ResultCount::AtLeast(0));
            let mut order: Vec<_> = fixture
                .rank
                .hits
                .iter()
                .map(|hit| (-hit.score, hit.source))
                .collect();
            order.sort();
            assert_eq!(
                read.pages[0]
                    .optional
                    .iter()
                    .map(|hit| (-hit.score, hit.source))
                    .collect::<Vec<_>>(),
                order
            );
            assert_eq!(read.decision, reverse.decision);
        }
    }
}

pub fn alternative_proofs_pack_atomically_and_resume_in_key_order() {
    let mut writes = ProofLog::default();
    for id in 0..=4 {
        writes.committed(1, Write::Entity(id));
    }
    let value = Value::Text("λ".into());
    let mut add = |arm: Id, middle: Id, first: Id| {
        let start = proof_occurrence(arm, 0, 0, 1);
        let end = proof_occurrence(arm, 1, 1, 2);
        let mut coordinates = Vec::new();
        for (occ, subject, object, id) in [
            (&start, 0, Value::Entity(middle), first),
            (&end, middle, value.clone(), first + 1),
        ] {
            let fact = writes.assertion(2, proof_fact(id, occ, subject, object));
            let source = writes.image(2, id, None, 5);
            writes.cite(2, fact, source, 0, []);
            coordinates.push((occ.id, fact, source, 0));
        }
        (vec![start, end], coordinates)
    };
    let (first, expected_first) = add(7, 1, 10);
    let (_, extra) = add(7, 2, 20);
    let (second, expected_second) = add(17, 3, 30);
    let third = vec![proof_occurrence(27, 0, 0, 2)];
    let mut request = proof_request(vec![
        proof_arm(9, 1, second),
        proof_arm(3, 0, first),
        proof_arm(5, 2, third),
    ]);
    let rank = RankPool {
        hits: vec![Rank {
            source: extra[0].2,
            score: 100,
            excerpt_bytes: Some(9),
        }],
        provider_available: true,
        stop: None,
    };
    let evaluate = |request: &_, page: &_| {
        writes
            .log
            .proof_read(pin(2), request, &Execution::default(), &rank, page)
    };
    let small = proof_paging(4, 2, 19);
    let read = evaluate(&request, &small);
    assert_eq!(
        read.coverage,
        BTreeMap::from([
            (3, Coverage::Exhausted),
            (5, Coverage::ExhaustedEmpty),
            (9, Coverage::Exhausted)
        ])
    );
    assert_eq!(
        read.required
            .iter()
            .map(|bundle| bundle.key.coordinates.clone())
            .collect::<Vec<_>>(),
        [expected_first.clone(), expected_second.clone()]
    );
    let [first, second] = read.pages.as_slice() else {
        panic!("two atomic proof pages")
    };
    assert_eq!(
        first.delivery,
        Delivery::Pending {
            after: read.required[0].key.clone()
        }
    );
    assert_eq!(first.reader, Reader::Wait);
    assert_eq!(first.pending_bundles, ResultCount::Exact(1));
    assert_eq!(first.pending_incidences, ResultCount::Exact(2));
    assert_eq!(first.owed.values().copied().collect::<Vec<_>>(), [(1, 2)]);
    assert!(first.optional.is_empty());
    assert_eq!(second.pending_bundles, ResultCount::Exact(0));
    assert_eq!(second.reader, Reader::Render);
    assert_eq!(read.decision, expect_scalar(value.clone()));
    let wide = evaluate(&request, &proof_paging(4, 5, 64));
    assert_eq!(wide.pages.len(), 1);
    assert_eq!(
        wide.pages[0].bundles,
        read.pages
            .iter()
            .flat_map(|p| p.bundles.clone())
            .collect::<Vec<_>>()
    );
    assert_eq!(wide.pages[0].optional, rank.hits);

    for tight in [
        proof_paging(0, 2, 19),
        proof_paging(4, 1, 19),
        proof_paging(4, 2, 18),
    ] {
        let read = evaluate(&request, &tight);
        assert_eq!(read.decision, Decision::Insufficient(Reason::ProofTooWide));
        assert_eq!(
            read.pages[0].delivery,
            Delivery::TooWide {
                slots: 1,
                sources: 2,
                bytes: 19
            }
        );
        assert!(read.pages[0].bundles.is_empty());
    }
    for (admission, reason) in [
        (
            PageAdmission::Stop(Stop::Expired),
            Reason::Coverage(Stop::Expired),
        ),
        (
            PageAdmission::Stop(Stop::ChangedBinding),
            Reason::Coverage(Stop::ChangedBinding),
        ),
        (PageAdmission::Missing, Reason::MissingPage),
        (
            PageAdmission::Revoked(BTreeSet::from([expected_first[0].2])),
            Reason::Coverage(Stop::Source),
        ),
        (
            PageAdmission::Revoked(BTreeSet::from([expected_second[0].2])),
            Reason::Coverage(Stop::Source),
        ),
    ] {
        let mut paging = small.clone();
        paging.admissions = vec![PageAdmission::Open, admission];
        let read = evaluate(&request, &paging);
        assert_eq!(read.decision, Decision::Insufficient(reason));
        assert!(read.pages[1].bundles.is_empty());
        assert!(read.pages[1].optional.is_empty());
        assert_eq!(read.pages[1].reader, Reader::Diagnose);
    }

    request.arms[1].witnesses = Multiplicity::Corroborate(2);
    let read = evaluate(&request, &proof_paging(8, 8, 128));
    assert_eq!(read.required[1].key.coordinates, extra);
    request.arms[1].witnesses = Multiplicity::Corroborate(3);
    let read = evaluate(&request, &proof_paging(8, 8, 128));
    assert_eq!(read.decision, Decision::Insufficient(Reason::Corroboration));
    assert_eq!(read.unmet.values().copied().collect::<Vec<_>>(), [1]);
}

pub fn incompatible_bindings_and_unopened_arms_are_distinct() {
    let mut writes = ProofLog::default();
    for id in 0..4 {
        writes.committed(1, Write::Entity(id));
    }
    let first = proof_occurrence(11, 0, 0, 1);
    let last = proof_occurrence(11, 1, 1, 2);
    let premise = Premise {
        occurrence: first.id,
        subject_role: first.subject.id,
        target_role: first.object.id,
        expected: Value::Entity(1),
        rivals: RivalRule::None,
    };
    for (id, occ, subject, object) in [
        (1, &first, 0, Value::Entity(1)),
        (2, &last, 2, Value::Integer(8)),
    ] {
        let source = writes.image(2, id, None, 5);
        let fact = writes.assertion(2, proof_fact(id, occ, subject, object.clone()));
        writes.cite(
            2,
            fact,
            source,
            0,
            [
                (occ.subject.id, Value::Entity(subject)),
                (occ.object.id, object),
            ],
        );
    }
    let mut request = proof_request(vec![proof_arm(1, 0, vec![first.clone(), last])]);
    let evaluate = |request: &_, execution: &_| {
        writes.log.proof_read(
            pin(2),
            request,
            execution,
            &RankPool::default(),
            &proof_paging(4, 4, 128),
        )
    };
    let exact = evaluate(&request, &Execution::default());
    assert_eq!(exact.coverage[&1], Coverage::ExhaustedEmpty);
    assert_eq!(exact.decision, Decision::ScopedAbsence);
    assert_eq!(exact.pages[0].reader, Reader::Abstain);
    request.certify_absence = false;
    assert_eq!(
        evaluate(&request, &Execution::default()).decision,
        Decision::Insufficient(Reason::AbsenceUncertified)
    );
    request.certify_absence = true;
    for stop in [
        Stop::Unopened,
        Stop::Window,
        Stop::PendingPublication,
        Stop::Seek,
    ] {
        let cut = evaluate(
            &request,
            &Execution {
                branches: BTreeMap::from([(1, Visit::Unopened(stop))]),
                finalization: None,
            },
        );
        assert_eq!(cut.coverage[&1], Coverage::Unopened(stop));
        assert_eq!(cut.pages[0].pending_bundles, ResultCount::AtLeast(0));
        assert_eq!(cut.decision, Decision::Insufficient(Reason::Coverage(stop)));
    }
    request.arms[0].premise = Some(premise.clone());
    assert_eq!(
        evaluate(&request, &Execution::default()).premises[&1],
        PremiseVerdict::Uncertain(PremiseGap::NoWitness)
    );
    request.arms[0] = Arm {
        premise: Some(premise),
        ..proof_arm(1, 0, vec![first])
    };
    assert_eq!(
        evaluate(&request, &Execution::default()).premises[&1],
        PremiseVerdict::Supported
    );
    let cancelled = evaluate(
        &request,
        &Execution {
            branches: BTreeMap::new(),
            finalization: Some(Stop::Cancelled),
        },
    );
    assert_eq!(
        cancelled.decision,
        Decision::Insufficient(Reason::Coverage(Stop::Cancelled))
    );
    let cut = |work| {
        evaluate(
            &request,
            &Execution {
                branches: BTreeMap::from([(
                    1,
                    Visit::Bounded {
                        work,
                        stop: Stop::Work,
                    },
                )]),
                finalization: None,
            },
        )
    };
    assert_eq!(cut(3).decision, expect_scalar(Value::Entity(1)));
    assert_eq!(
        cut(2).decision,
        Decision::Insufficient(Reason::Coverage(Stop::Work))
    );
}

pub fn corrections_and_rivals_follow_pinned_time_and_attribution() {
    let mut writes = ProofLog::default();
    for id in 0..=2 {
        writes.committed(1, Write::Entity(id));
    }
    let mut occurrence = proof_occurrence(13, 0, 0, 1);
    let old_source = writes.image(2, 10, Some(-8), 5);
    let mut old = proof_fact(3, &occurrence, 0, Value::Integer(-7));
    old.times = Times {
        asserted: Some(12),
        event: Some(4),
        valid_from: Some(0),
        valid_until: Some(10),
        said: None,
    };
    let old_fact = writes.assertion(2, old.clone());
    writes.cite(
        2,
        old_fact,
        old_source,
        4,
        [
            (occurrence.subject.id, Value::Entity(0)),
            (occurrence.object.id, old.object.clone()),
        ],
    );
    let current_source = writes.image(3, 10, Some(-5), 5);
    let current = super::Fact {
        object: Value::Integer(7),
        ..old.clone()
    };
    let current_fact = writes.assertion(3, current.clone());
    writes.cite(
        3,
        current_fact,
        current_source,
        5,
        [
            (occurrence.subject.id, Value::Entity(0)),
            (occurrence.object.id, current.object.clone()),
        ],
    );
    let wrong_source = writes.image(3, 12, None, 5);
    for (id, subject, object, asserted) in [
        (10, 1, Value::Integer(7), true),
        (11, 1, Value::Entity(0), true),
        (12, 0, Value::Integer(7), false),
    ] {
        let fact = writes.assertion(
            3,
            super::Fact {
                asserted,
                ..proof_fact(id, &occurrence, subject, object)
            },
        );
        writes.cite(
            3,
            fact,
            wrong_source,
            id,
            [(occurrence.subject.id, Value::Entity(0))],
        );
    }
    let unrelated = writes.image(4, 17, Some(-3), 5);
    let rival = super::Fact {
        id: 4,
        object: Value::Integer(9),
        ..current.clone()
    };
    let rival_fact = writes.assertion(4, rival.clone());
    writes.cite(
        4,
        rival_fact,
        unrelated,
        0,
        [
            (occurrence.subject.id, Value::Entity(0)),
            (occurrence.object.id, rival.object.clone()),
        ],
    );
    let denial = writes.assertion(
        5,
        super::Fact {
            id: 5,
            affirmative: false,
            ..current
        },
    );
    writes.cite(
        5,
        denial,
        current_source,
        6,
        [
            (occurrence.subject.id, Value::Entity(0)),
            (occurrence.object.id, Value::Integer(7)),
        ],
    );
    let unknown = writes.assertion(6, super::Fact { id: 6, ..old });
    writes.cite(6, unknown, wrong_source, 8, []);
    let wide = proof_paging(8, 8, 128);
    let evaluate = |writes: &ProofLog, pin: Pin, request: &_, execution: &_| {
        writes
            .log
            .proof_read(pin, request, execution, &RankPool::default(), &wide)
    };
    occurrence.time = Some(Time {
        filter: TimeFilter {
            axis: TimeAxis::Event,
            start: 4,
            end: 5,
        },
        include_unknown: false,
    });
    let mut request = proof_request(vec![proof_arm(1, 0, vec![occurrence.clone()])]);
    let early = evaluate(&writes, pin(2), &request, &Execution::default());
    assert_eq!(early.decision, expect_scalar(Value::Integer(-7)));
    let image = &early.required[0].witnesses[0];
    assert_eq!(
        (image.fact, image.source, image.citation),
        (old_fact, old_source, 4)
    );
    assert_eq!(
        (image.publication, image.source_publication),
        (Publication::Committed(2), Publication::Committed(2))
    );
    assert_eq!(
        (image.times.event, image.times.said, image.times.asserted),
        (Some(4), Some(-8), Some(12))
    );
    assert_eq!(
        evaluate(
            &writes,
            Pin {
                valid: 10,
                ..pin(2)
            },
            &request,
            &Execution::default()
        )
        .decision,
        Decision::ScopedAbsence
    );
    let revised = evaluate(&writes, pin(3), &request, &Execution::default());
    assert_eq!(revised.decision, expect_scalar(Value::Integer(7)));
    assert_eq!(
        revised.required[0].key.coordinates,
        [(0, current_fact, current_source, 5)]
    );
    let conflict = evaluate(&writes, pin(4), &request, &Execution::default());
    assert_eq!(conflict.decision, Decision::AmbiguousValues);
    assert_eq!(
        conflict
            .required
            .iter()
            .map(|b| b.key.member.clone())
            .collect::<Vec<_>>(),
        [Value::Integer(7), Value::Integer(9)]
    );
    let mut bound = request.clone();
    bound.arms[0].premise = Some(Premise {
        occurrence: occurrence.id,
        subject_role: occurrence.subject.id,
        target_role: occurrence.object.id,
        expected: Value::Integer(7),
        rivals: RivalRule::Denial,
    });
    assert_eq!(
        evaluate(&writes, pin(3), &bound, &Execution::default()).premises[&1],
        PremiseVerdict::Supported
    );
    let contested = evaluate(&writes, pin(5), &bound, &Execution::default());
    assert_eq!(contested.premises[&1], PremiseVerdict::Contested);
    assert_eq!(contested.decision, Decision::Contested);
    assert!(contested
        .required
        .iter()
        .any(|b| b.key.grounds == Grounds::Rival && b.witnesses[0].fact == denial));
    bound.arms[0].premise = Some(Premise {
        expected: Value::Integer(8),
        rivals: RivalRule::Exclusive,
        ..bound.arms[0].premise.clone().unwrap()
    });
    assert_eq!(
        evaluate(&writes, pin(4), &bound, &Execution::default()).decision,
        Decision::Contradicted
    );
    bound.arms[0].premise = Some(Premise {
        expected: Value::Integer(-7),
        rivals: RivalRule::None,
        ..bound.arms[0].premise.clone().unwrap()
    });
    assert_eq!(
        evaluate(&writes, pin(6), &bound, &Execution::default()).decision,
        Decision::Insufficient(Reason::Premise(PremiseGap::Attribution))
    );

    occurrence.time = Some(Time {
        filter: TimeFilter {
            axis: TimeAxis::Said,
            start: -8,
            end: -5,
        },
        include_unknown: false,
    });
    request.arms[0].occurrences = vec![occurrence.clone()];
    assert_eq!(
        evaluate(&writes, pin(3), &request, &Execution::default()).decision,
        Decision::ScopedAbsence
    );
    assert_eq!(
        evaluate(&writes, pin(2), &request, &Execution::default()).decision,
        expect_scalar(Value::Integer(-7))
    );
    occurrence.time = Some(Time {
        filter: TimeFilter {
            axis: TimeAxis::Said,
            start: -8,
            end: -5,
        },
        include_unknown: true,
    });
    request.arms[0].occurrences = vec![occurrence];
    assert_eq!(
        evaluate(&writes, pin(6), &request, &Execution::default()).decision,
        expect_scalar(Value::Integer(-7))
    );

    writes.committed(
        7,
        Write::Custody {
            memory: 10,
            admitted: false,
        },
    );
    assert_eq!(
        evaluate(&writes, pin(2), &request, &Execution::default()).decision,
        Decision::ScopedAbsence
    );
    writes.committed(8, Write::Floor(3));
    assert_eq!(
        evaluate(&writes, pin(2), &request, &Execution::default()).decision,
        Decision::Insufficient(Reason::Coverage(Stop::History))
    );
}

pub fn typed_reductions_and_binding_preserve_dispositions() {
    let mut writes = ProofLog::default();
    for id in 0..=1 {
        writes.committed(1, Write::Entity(id));
        writes.committed(
            1,
            Write::Alias {
                entity: id,
                spelling: "Δ".into(),
            },
        );
    }
    writes.committed(
        1,
        Write::Alias {
            entity: 0,
            spelling: "δ\u{301}".into(),
        },
    );
    let mut occurrence = proof_occurrence(19, 0, 0, 1);
    occurrence.sources = Sources::All;
    let mut values = vec![
        Value::Integer(4),
        Value::WideInteger(i128::MAX),
        Value::Float(Finite::new(4.0)),
        Value::SignedTime(-4),
        Value::Text("4".into()),
        Value::Bytes(vec![4]),
        Value::Null,
    ];
    for (id, value) in (1..).zip(&values) {
        let source = writes.image(2, id, None, 5);
        let fact = writes.assertion(2, proof_fact(id, &occurrence, 0, value.clone()));
        writes.cite(2, fact, source, 0, []);
        writes.cite(2, fact, source, 1, []);
    }
    let sibling = Image {
        scope: SCOPE + 1,
        id: 80,
        version: writes.write(
            SCOPE + 1,
            Publication::Committed(2),
            Write::Evidence {
                id: 80,
                said: None,
                bytes: 1,
            },
        ),
    };
    writes.committed(3, Write::Redirect { from: 1, to: 0 });
    writes.write(SCOPE, Publication::Pending(7), Write::Retract(1));
    writes.write(SCOPE, Publication::Aborted, Write::Retract(2));
    let mut request = proof_request(vec![
        proof_arm(1, 0, vec![occurrence.clone()]),
        proof_arm(2, 1, vec![occurrence.clone()]),
    ]);
    request
        .bindings
        .insert(0, Input::Spelling(vec!["Δ".into(), "δ\u{301}".into()]));
    request.cardinality = Cardinality::Set { include_null: true };
    request.arms[0].witnesses = Multiplicity::All;
    let evaluate = |writes: &ProofLog, pin, request: &_, rank: &_| {
        writes.log.proof_read(
            pin,
            request,
            &Execution::default(),
            rank,
            &proof_paging(32, 32, 4096),
        )
    };
    let rank = RankPool {
        hits: vec![Rank {
            source: sibling,
            score: 100,
            excerpt_bytes: None,
        }],
        ..RankPool::default()
    };
    let ambiguous = evaluate(&writes, pin(2), &request, &rank);
    assert_eq!(ambiguous.decision, Decision::AmbiguousInterpretation);
    assert_eq!(ambiguous.pages[0].reader, Reader::Diagnose);
    let resolved = evaluate(&writes, pin(3), &request, &rank);
    values.sort();
    assert_eq!(
        resolved.decision,
        Decision::Complete(TypedValue::Set(values.clone()))
    );
    assert_eq!(resolved.required.len(), values.len() * 2);
    assert!(resolved.required.iter().all(|b| b.witnesses.len() == 2));
    assert_eq!(resolved.pages[0].sources.len(), values.len());
    assert_eq!(resolved.pages[0].optional_omissions, ResultCount::Exact(0));
    request.cardinality = Cardinality::Count {
        include_null: false,
    };
    let count = evaluate(
        &writes,
        Pin {
            pending: Some(7),
            ..pin(3)
        },
        &request,
        &rank,
    );
    assert_eq!(count.decision, Decision::Complete(TypedValue::Count(5)));
    let exhaustive_empty = evaluate(
        &writes,
        pin(1),
        &proof_request(vec![proof_arm(1, 0, vec![occurrence.clone()])]),
        &rank,
    );
    assert_eq!(exhaustive_empty.decision, Decision::ScopedAbsence);
    request.bindings.insert(0, Input::Exact(Value::Entity(0)));
    assert_eq!(
        evaluate(&writes, pin(1), &request, &rank).decision,
        Decision::Complete(TypedValue::Count(0))
    );
    request.cardinality = Cardinality::Exists;
    assert_eq!(
        evaluate(&writes, pin(1), &request, &rank).decision,
        expect_scalar(Value::Boolean(false))
    );

    let broken_fact = writes.assertion(4, proof_fact(15, &occurrence, 0, Value::Null));
    let missing = Image {
        scope: SCOPE,
        id: 60,
        version: 0,
    };
    writes.cite(4, broken_fact, missing, 0, []);
    assert_eq!(
        evaluate(&writes, pin(4), &request, &rank).decision,
        Decision::Insufficient(Reason::Coverage(Stop::Source))
    );

    request.arms[0].output = 99;
    assert_eq!(
        evaluate(&writes, pin(3), &request, &rank).decision,
        Decision::Insufficient(Reason::InvalidDeclaration)
    );
    request.arms.clear();
    let optional = writes.image(5, 65, None, 4);
    let rank = RankPool {
        hits: vec![Rank {
            source: optional,
            score: 1,
            excerpt_bytes: Some(32),
        }],
        provider_available: true,
        stop: None,
    };
    let discovery = writes.log.proof_read(
        pin(5),
        &request,
        &Execution::default(),
        &rank,
        &proof_paging(1, 1, 7),
    );
    assert_eq!(discovery.decision, Decision::Discovery);
    assert_eq!(
        discovery.pages[0].reader,
        Reader::Episodic { provider_calls: 1 }
    );
    assert_eq!(discovery.pages[0].optional[0].excerpt_bytes, None);
    assert_eq!(discovery.pages[0].omitted_excerpts, 1);
}
